/*
    WebGPU backend implementation.
    Note: Use ClangFormat to format this file.
*/

#include "quant_tensor_webgpu.h"

#include "quant_tensor_backend_impl.h"
#include "quant_tensor_impl.h"
#include "webgpu-backend-shader-lib.hpp"
#include "quant_tensor.h"

#ifdef __EMSCRIPTEN__
#    include <emscripten/emscripten.h>
#endif

#include <webgpu/webgpu_cpp.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
#    include <iomanip>
#endif
#if defined(QUANT_TENSOR_WEBGPU_DEBUG) || defined(QUANT_TENSOR_WEBGPU_CPU_PROFILE) || defined(QUANT_TENSOR_WEBGPU_GPU_PROFILE)
#    include <iostream>
#endif
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#define ROUNDUP_POW2(x, pow2) (((x) + ((pow2) - 1)) & ~((pow2) - 1))
#define CEIL_DIV(M, N)        (((M) + (N) - 1) / (N))

// Return a rectangular grid of workgroups with minimal over-provisioned workgroups.
// Assumes that the total number of workgroups does not exceed max_per_dim^2.
static inline void compute_2d_workgroups(uint32_t total_wg, uint32_t max_per_dim, uint32_t & wg_x, uint32_t & wg_y) {
    wg_y = std::max(1u, CEIL_DIV(total_wg, max_per_dim));
    wg_x = CEIL_DIV(total_wg, wg_y);
}

static inline uint32_t quant_tensor_webgpu_u32_from_f32(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

#ifdef QUANT_TENSOR_WEBGPU_DEBUG
#    define WEBGPU_LOG_DEBUG(msg)  std::cout << msg << std::endl
#    define WEBGPU_DEBUG_BUF_ELEMS 512
#else
#    define WEBGPU_LOG_DEBUG(msg) ((void) 0)
#endif  // QUANT_TENSOR_WEBGPU_DEBUG

#ifdef QUANT_TENSOR_WEBGPU_CPU_PROFILE
// total timing (aggregated)
#    define WEBGPU_CPU_PROFILE_TOTAL_START(id) auto cpu_total_start_##id = std::chrono::high_resolution_clock::now();

#    define WEBGPU_CPU_PROFILE_TOTAL_END(id, ctx)                                                         \
        auto   cpu_total_end_##id = std::chrono::high_resolution_clock::now();                            \
        double cpu_total_time_##id =                                                                      \
            std::chrono::duration<double, std::milli>(cpu_total_end_##id - cpu_total_start_##id).count(); \
        (ctx)->cpu_time_ms[#id] += cpu_total_time_##id;
// fine-grained timing (not included in totals)
#    define WEBGPU_CPU_PROFILE_DETAIL_START(id) auto cpu_detail_start_##id = std::chrono::high_resolution_clock::now();

#    define WEBGPU_CPU_PROFILE_DETAIL_END(id, ctx)                                                          \
        auto   cpu_detail_end_##id = std::chrono::high_resolution_clock::now();                             \
        double cpu_detail_time_##id =                                                                       \
            std::chrono::duration<double, std::milli>(cpu_detail_end_##id - cpu_detail_start_##id).count(); \
        (ctx)->cpu_detail_ms[#id] += cpu_detail_time_##id;
#else
#    define WEBGPU_CPU_PROFILE_TOTAL_START(id)
#    define WEBGPU_CPU_PROFILE_TOTAL_END(id, ctx)
#    define WEBGPU_CPU_PROFILE_DETAIL_START(id)
#    define WEBGPU_CPU_PROFILE_DETAIL_END(id, ctx)
#endif  // QUANT_TENSOR_WEBGPU_CPU_PROFILE

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
#    define WEBGPU_MAX_PROFILE_QUERY_COUNT        4096u
#    define WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES (WEBGPU_MAX_PROFILE_QUERY_COUNT * sizeof(uint64_t))
#endif

/* Constants */

#define WEBGPU_DEFAULT_COMMAND_SUBMIT_BATCH_SIZE 64u
#define WEBGPU_NUM_PARAM_SLOT_SAFETY_MARGIN      10u
#define WEBGPU_RUNTIME_WAIT_TIMEOUT_MS           30000u
#define WEBGPU_RUNTIME_WAIT_TIMEOUT_NS           (WEBGPU_RUNTIME_WAIT_TIMEOUT_MS * 1e6)
#define WEBGPU_PARAMS_BUF_SIZE_BYTES             256  // enough for 64 parameters
#define WEBGPU_SET_ROWS_ERROR_BUF_SIZE_BYTES     4
#define WEBGPU_STORAGE_BUF_BINDING_MULT          4    // a storage buffer binding size must be a multiple of 4

/* End Constants */

// This is a "fake" base pointer, since WebGPU buffers do not have pointers to
// their locations.
static void * const webgpu_ptr_base = (void *) (uintptr_t) 0x1000;  // NOLINT

static size_t quant_tensor_webgpu_tensor_offset(const quant_tensor_tensor * tensor) {
    const quant_tensor_tensor * base_tensor = tensor->view_src ? tensor->view_src : tensor;
    return (size_t) ((uintptr_t) base_tensor->data - (uintptr_t) webgpu_ptr_base) + tensor->view_offs;
}

/* Struct definitions */

// Forward reference
static void quant_tensor_webgpu_create_buffer(wgpu::Device &    device,
                                      wgpu::Buffer &    buffer,
                                      size_t            size,
                                      wgpu::BufferUsage usage,
                                      const char *      label);

// Slot-based parameter arena for compute graph encoding. Each encoded kernel
// gets a unique uniform-buffer slice within the current batch, and the slot
// cursor is reset immediately after that batch is submitted.
struct webgpu_param_arena {
    wgpu::Buffer buffer;
    size_t       slot_stride = 0;
    size_t       slot_size   = 0;
    uint32_t     slot_count  = 0;
    uint32_t     next_slot   = 0;

    void init(wgpu::Device device, size_t slot_size, uint32_t slot_count, size_t alignment) {
        this->slot_stride = ROUNDUP_POW2(slot_size, alignment);
        this->slot_size   = slot_size;
        this->slot_count  = slot_count;
        this->next_slot   = 0;

        quant_tensor_webgpu_create_buffer(device, buffer, this->slot_stride * slot_count,
                                  wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform, "quant_tensor_webgpu_param_arena");
    }

    size_t alloc_slot(size_t size) {
        QUANT_TENSOR_ASSERT(size <= slot_size);
        if (next_slot >= slot_count) {
            QUANT_TENSOR_ABORT("quant_tensor_webgpu: parameter arena exhausted while encoding a batch");
        }

        return slot_stride * next_slot++;
    }

    void reset() { next_slot = 0; }

    void cleanup() {
        if (buffer) {
            buffer.Destroy();
            buffer = nullptr;
        }
    }

    ~webgpu_param_arena() { this->cleanup(); }
};

struct webgpu_encoded_op {
    uint32_t num_kernels = 0;
#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    std::vector<std::string> pipeline_names;
#endif
};

struct webgpu_dispatch_desc {
    webgpu_pipeline                   pipeline;
    std::vector<uint32_t>             params;
    std::vector<wgpu::BindGroupEntry> bind_group_entries;
    std::pair<uint32_t, uint32_t>     workgroups = { 1, 1 };
};

struct webgpu_capabilities {
    wgpu::Limits limits;
    bool         supports_subgroups       = false;
    bool         supports_subgroup_matrix = false;
    bool         supports_dot_product     = false;

    uint32_t sg_mat_m = 0;
    uint32_t sg_mat_n = 0;
    uint32_t sg_mat_k = 0;

    uint32_t subgroup_size     = 0;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
};

// Stores global webgpu members
struct webgpu_global_context_struct {
    wgpu::Instance instance;
    wgpu::Adapter  adapter;
    wgpu::Device   device;
    wgpu::Queue    queue;
    uint32_t       command_submit_batch_size = WEBGPU_DEFAULT_COMMAND_SUBMIT_BATCH_SIZE;
    uint32_t       max_inflight_batches      = UINT32_MAX;

    webgpu_capabilities  capabilities;
    // Shared buffer to move data from device to host
    wgpu::Buffer         get_tensor_staging_buf;
    // Global mutex for get_tensor
    std::recursive_mutex mutex;

    wgpu::Buffer    memset_params_buf;
    webgpu_pipeline memset_pipeline;

    // Packed source data and write descriptors for set_tensor_n
    wgpu::Buffer    set_tensor_n_src_buf;
    wgpu::Buffer    set_tensor_n_descs_buf;
    webgpu_pipeline set_tensor_n_pipeline;

    std::string vendor;

    // QT-UNVERIFIED-GPU: We should rework the CPU profiling time handling to make it more useful. ref: https://github.com/quant-tensor-org/llama.cpp/pull/22050
#ifdef QUANT_TENSOR_WEBGPU_CPU_PROFILE
    // Profiling: labeled CPU time in ms (total)
    std::unordered_map<std::string, double> cpu_time_ms;
    // Profiling: detailed CPU time in ms
    std::unordered_map<std::string, double> cpu_detail_ms;
#endif

#ifdef QUANT_TENSOR_WEBGPU_DEBUG
    wgpu::Buffer debug_host_buf;
    wgpu::Buffer debug_dev_buf;
#endif

    ~webgpu_global_context_struct() {
        if (this->get_tensor_staging_buf) {
            this->get_tensor_staging_buf.Destroy();
            this->get_tensor_staging_buf = nullptr;
        }
        if (this->memset_params_buf) {
            this->memset_params_buf.Destroy();
            this->memset_params_buf = nullptr;
        }
        if (this->set_tensor_n_src_buf) {
            this->set_tensor_n_src_buf.Destroy();
            this->set_tensor_n_src_buf = nullptr;
        }
        if (this->set_tensor_n_descs_buf) {
            this->set_tensor_n_descs_buf.Destroy();
            this->set_tensor_n_descs_buf = nullptr;
        }
#ifdef QUANT_TENSOR_WEBGPU_DEBUG
        if (this->debug_host_buf) {
            this->debug_host_buf.Destroy();
            this->debug_host_buf = nullptr;
        }
        if (this->debug_dev_buf) {
            this->debug_dev_buf.Destroy();
            this->debug_dev_buf = nullptr;
        }
#endif
    }
};

typedef std::shared_ptr<webgpu_global_context_struct> webgpu_global_context;

// All the base objects needed to run operations on a WebGPU device
struct webgpu_context_struct {
    // Points to global instances owned by quant_tensor_backend_webgpu_reg_context
    webgpu_global_context global_ctx;

    std::unique_ptr<quant_tensor_webgpu_shader_lib> shader_lib;

    webgpu_param_arena       param_arena;
    wgpu::Buffer             set_rows_dev_error_buf;
    wgpu::Buffer             set_rows_host_error_buf;
    wgpu::CommandEncoder     active_command_encoder;
    wgpu::ComputePassEncoder active_compute_pass;
    bool                     batch_compute_passes = true;

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    // Profiling: per-shader GPU time in ms
    std::unordered_map<std::string, double> shader_gpu_time_ms;
    wgpu::Buffer                            profile_timestamp_dev_buf;
    wgpu::Buffer                            profile_timestamp_host_buf;
    wgpu::QuerySet                          profile_timestamp_query_set;
    uint32_t                                profile_timestamp_query_count = 0;
#endif

    ~webgpu_context_struct() {
#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
        if (this->profile_timestamp_host_buf) {
            this->profile_timestamp_host_buf.Destroy();
            this->profile_timestamp_host_buf = nullptr;
        }
        if (this->profile_timestamp_dev_buf) {
            this->profile_timestamp_dev_buf.Destroy();
            this->profile_timestamp_dev_buf = nullptr;
        }
        if (this->profile_timestamp_query_set) {
            this->profile_timestamp_query_set.Destroy();
            this->profile_timestamp_query_set = nullptr;
        }
#endif
        if (this->set_rows_host_error_buf) {
            this->set_rows_host_error_buf.Destroy();
            this->set_rows_host_error_buf = nullptr;
        }
        if (this->set_rows_dev_error_buf) {
            this->set_rows_dev_error_buf.Destroy();
            this->set_rows_dev_error_buf = nullptr;
        }
    }
};

typedef std::shared_ptr<webgpu_context_struct> webgpu_context;

// Metadata required for the quant_tensor backend registration/discovery interface
struct quant_tensor_backend_webgpu_reg_context {
    // Since the Instance is a global entrypoint into the WebGPU API, it lives here
    webgpu_global_context webgpu_global_ctx;
    size_t                device_count;
    const char *          name;
};

// Per-device struct for the global logical device interface
struct quant_tensor_backend_webgpu_device_context {
    webgpu_global_context webgpu_global_ctx;
    std::string           device_name;
    std::string           device_desc;
};

// Per-thread data required to actually run WebGPU operations in a backend instance
struct quant_tensor_backend_webgpu_context {
    webgpu_context webgpu_ctx;
    std::string    name;
};

// Per-thread data related to buffers
struct quant_tensor_backend_webgpu_buffer_context {
    wgpu::Buffer          buffer;
    std::string           label;
    webgpu_global_context global_ctx;

    quant_tensor_backend_webgpu_buffer_context(wgpu::Buffer buf, std::string lbl, webgpu_global_context global_ctx_) :
        buffer(std::move(buf)),
        label(std::move(lbl)),
        global_ctx(std::move(global_ctx_)) {}
};

/* WebGPU object initializations */

static webgpu_pipeline quant_tensor_webgpu_create_pipeline(wgpu::Device &                           device,
                                                   const char *                             shader_code,
                                                   const char *                             label,
                                                   const std::vector<wgpu::ConstantEntry> & constants = {}) {
    wgpu::ShaderSourceWGSL shader_source;
    shader_source.code = shader_code;

    wgpu::ShaderModuleDescriptor shader_desc;
    shader_desc.nextInChain = &shader_source;

    wgpu::ShaderModule shader_module = device.CreateShaderModule(&shader_desc);

    wgpu::ComputePipelineDescriptor pipeline_desc;
    pipeline_desc.label              = label;
    pipeline_desc.compute.module     = shader_module;
    pipeline_desc.compute.entryPoint = "main";   // Entry point in the WGSL code
    pipeline_desc.layout             = nullptr;  // nullptr means auto layout
    if (constants.size() > 0) {
        pipeline_desc.compute.constants     = constants.data();
        pipeline_desc.compute.constantCount = constants.size();
    }
    return { device.CreateComputePipeline(&pipeline_desc), label };
}

static void quant_tensor_webgpu_create_buffer(wgpu::Device &    device,
                                      wgpu::Buffer &    buffer,
                                      size_t            size,
                                      wgpu::BufferUsage usage,
                                      const char *      label) {
    wgpu::BufferDescriptor buffer_desc;
    buffer_desc.size             = size;
    buffer_desc.usage            = usage;
    buffer_desc.label            = label;
    buffer_desc.mappedAtCreation = false;

    // QT-UNVERIFIED-GPU: error handling
    buffer = device.CreateBuffer(&buffer_desc);
}

static wgpu::Buffer quant_tensor_webgpu_tensor_buf(const quant_tensor_tensor * tensor) {
    quant_tensor_backend_webgpu_buffer_context * ctx = (quant_tensor_backend_webgpu_buffer_context *) tensor->buffer->context;
    return ctx->buffer;
}

// Binding offset for a tensor: the largest aligned offset at or before the tensor whose
// distance to the tensor is a whole number of type blocks, so shaders can index the
// misalignment in elements even for block quantized types.
static size_t quant_tensor_webgpu_tensor_align_offset(const quant_tensor_tensor * t, size_t alignment) {
    const size_t offset    = quant_tensor_webgpu_tensor_offset(t);
    const size_t type_size = quant_tensor_type_size(t->type);
    size_t       aligned   = offset & ~(alignment - 1);
    while ((offset - aligned) % type_size != 0) {
        QUANT_TENSOR_ASSERT(aligned >= alignment);
        aligned -= alignment;
    }
    return aligned;
}

static size_t quant_tensor_webgpu_tensor_misalignment(const quant_tensor_tensor * t, size_t alignment) {
    return quant_tensor_webgpu_tensor_offset(t) - quant_tensor_webgpu_tensor_align_offset(t, alignment);
}

static size_t quant_tensor_webgpu_tensor_misalignment(webgpu_context & ctx, const quant_tensor_tensor * t) {
    return quant_tensor_webgpu_tensor_misalignment(t, ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);
}

static size_t quant_tensor_webgpu_tensor_align_offset(webgpu_context & ctx, const quant_tensor_tensor * t) {
    return quant_tensor_webgpu_tensor_align_offset(t, ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);
}

static size_t quant_tensor_webgpu_tensor_binding_size(const quant_tensor_tensor * t, size_t alignment) {
    return ROUNDUP_POW2(quant_tensor_nbytes(t) + quant_tensor_webgpu_tensor_misalignment(t, alignment),
                        WEBGPU_STORAGE_BUF_BINDING_MULT);
}

static size_t quant_tensor_webgpu_tensor_binding_size(webgpu_context & ctx, const quant_tensor_tensor * t) {
    return quant_tensor_webgpu_tensor_binding_size(t, ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);
}

static bool quant_tensor_webgpu_tensor_binding_overlap(const webgpu_global_context & global_ctx,
                                               const quant_tensor_tensor *           a,
                                               const quant_tensor_tensor *           b) {
    if (a->buffer != b->buffer) {
        return false;
    }

    const size_t alignment = global_ctx->capabilities.limits.minStorageBufferOffsetAlignment;
    const size_t a_offset  = quant_tensor_webgpu_tensor_align_offset(a, alignment);
    const size_t b_offset  = quant_tensor_webgpu_tensor_align_offset(b, alignment);
    return a_offset < b_offset + quant_tensor_webgpu_tensor_binding_size(b, alignment) &&
           b_offset < a_offset + quant_tensor_webgpu_tensor_binding_size(a, alignment);
}

static bool quant_tensor_webgpu_tensor_binding_overlap_range(const webgpu_global_context & global_ctx,
                                                     quant_tensor_tensor *                 tensor,
                                                     quant_tensor_backend_buffer_t         buffer,
                                                     size_t                        offset,
                                                     size_t                        size) {
    if (tensor->buffer != buffer) {
        return false;
    }

    const size_t alignment     = global_ctx->capabilities.limits.minStorageBufferOffsetAlignment;
    const size_t tensor_offset = quant_tensor_webgpu_tensor_align_offset(tensor, alignment);
    return tensor_offset < offset + size && offset < tensor_offset + quant_tensor_webgpu_tensor_binding_size(tensor, alignment);
}

struct quant_tensor_webgpu_merged_binding_range {
    size_t offset;
    size_t size;
};

static quant_tensor_webgpu_merged_binding_range quant_tensor_webgpu_tensor_merged_binding_range(
    webgpu_context &                     ctx,
    std::initializer_list<quant_tensor_tensor *> tensors) {
    size_t merged_offset = SIZE_MAX;
    size_t merged_end    = 0;

    for (quant_tensor_tensor * tensor : tensors) {
        const size_t bind_offset = quant_tensor_webgpu_tensor_align_offset(ctx, tensor);
        const size_t bind_end    = bind_offset + quant_tensor_webgpu_tensor_binding_size(ctx, tensor);

        merged_offset = std::min(merged_offset, bind_offset);
        merged_end    = std::max(merged_end, bind_end);
    }

    return { merged_offset, merged_end - merged_offset };
}

static uint32_t quant_tensor_webgpu_tensor_merged_element_offset(const quant_tensor_tensor *                      tensor,
                                                         const quant_tensor_webgpu_merged_binding_range & merged_range) {
    return (uint32_t) ((quant_tensor_webgpu_tensor_offset(tensor) - merged_range.offset) / quant_tensor_type_size(tensor->type));
}

static wgpu::BindGroupEntry quant_tensor_webgpu_make_bind_group_entry(uint32_t     binding,
                                                              wgpu::Buffer buffer,
                                                              uint64_t     offset,
                                                              uint64_t     size) {
    wgpu::BindGroupEntry entry = {};
    entry.binding              = binding;
    entry.buffer               = std::move(buffer);
    entry.offset               = offset;
    entry.size                 = size;
    return entry;
}

static wgpu::BindGroupEntry quant_tensor_webgpu_make_tensor_bind_group_entry(webgpu_context & ctx,
                                                                     uint32_t         binding,
                                                                     quant_tensor_tensor *    tensor) {
    return quant_tensor_webgpu_make_bind_group_entry(binding, quant_tensor_webgpu_tensor_buf(tensor),
                                             quant_tensor_webgpu_tensor_align_offset(ctx, tensor),
                                             quant_tensor_webgpu_tensor_binding_size(ctx, tensor));
}

/** End WebGPU object initializations */

/** WebGPU Actions */

template <typename T>
static void quant_tensor_backend_webgpu_check_wait_status(wgpu::WaitStatus wait_status,
                                                  T                callback_status,
                                                  T                success_status,
                                                  const char *     wait_name,
                                                  const char *     failure_name,
                                                  const char *     callback_message) {
    if (wait_status == wgpu::WaitStatus::TimedOut) {
        QUANT_TENSOR_ABORT("quant_tensor_webgpu: %s timed out after %u ms\n", wait_name, WEBGPU_RUNTIME_WAIT_TIMEOUT_MS);
    }
    if (wait_status == wgpu::WaitStatus::Error) {
        QUANT_TENSOR_ABORT("quant_tensor_webgpu: %s failed\n", wait_name);
    }
    if (callback_status != success_status) {
        QUANT_TENSOR_ABORT("quant_tensor_webgpu: %s failed with status %d: %s\n", failure_name, static_cast<int>(callback_status),
                   callback_message);
    }
}

// QT-UNVERIFIED-GPU: these next two functions may want tuning across different platforms and workloads,
static uint32_t quant_tensor_backend_webgpu_get_max_inflight_batches() {
    return UINT32_MAX;
}

static uint32_t quant_tensor_backend_webgpu_get_command_submit_batch_size() {
    return WEBGPU_DEFAULT_COMMAND_SUBMIT_BATCH_SIZE;
}

static void quant_tensor_backend_webgpu_wait_queue(webgpu_global_context & ctx) {
    wgpu::QueueWorkDoneStatus callback_status = wgpu::QueueWorkDoneStatus::Error;
    std::string               callback_message;

    const wgpu::WaitStatus wait_status = ctx->instance.WaitAny(
        ctx->queue.OnSubmittedWorkDone(
            wgpu::CallbackMode::AllowSpontaneous,
            [&callback_status, &callback_message](wgpu::QueueWorkDoneStatus status, wgpu::StringView message) {
                callback_status  = status;
                callback_message = std::string(message);
            }),
        WEBGPU_RUNTIME_WAIT_TIMEOUT_NS);

    quant_tensor_backend_webgpu_check_wait_status(wait_status, callback_status, wgpu::QueueWorkDoneStatus::Success,
                                          "Queue wait", "Queue work", callback_message.c_str());
}

static void quant_tensor_backend_webgpu_map_buffer(webgpu_global_context & ctx,
                                           wgpu::Buffer &          buffer,
                                           wgpu::MapMode           mode,
                                           size_t                  offset,
                                           size_t                  size) {
    wgpu::MapAsyncStatus callback_status = wgpu::MapAsyncStatus::Error;
    std::string          callback_message;

    const wgpu::WaitStatus wait_status = ctx->instance.WaitAny(
        buffer.MapAsync(mode, offset, size, wgpu::CallbackMode::AllowSpontaneous,
                        [&callback_status, &callback_message](wgpu::MapAsyncStatus status, wgpu::StringView message) {
                            callback_status  = status;
                            callback_message = std::string(message);
                        }),
        WEBGPU_RUNTIME_WAIT_TIMEOUT_NS);

    quant_tensor_backend_webgpu_check_wait_status(wait_status, callback_status, wgpu::MapAsyncStatus::Success,
                                          "Buffer map wait", "Buffer map", callback_message.c_str());
}

static void quant_tensor_backend_webgpu_submit_commands(webgpu_context &          ctx,
                                                const wgpu::CommandBuffer commands,
                                                uint32_t &                num_inflight_batches) {
    if (num_inflight_batches >= ctx->global_ctx->max_inflight_batches) {
        quant_tensor_backend_webgpu_wait_queue(ctx->global_ctx);
        num_inflight_batches = 0;
    }

    ctx->global_ctx->queue.Submit(1, &commands);
    num_inflight_batches++;
}

#ifdef QUANT_TENSOR_WEBGPU_DEBUG
// This function adds debugging information to shaders, as WebGPU does not support printing directly.
// To use, add a bind group entry to the setup for the shader you are debugging, add the buffer and
// debug statements in the shader, and then call this function after encoding the commands and submitting them.
static void quant_tensor_backend_webgpu_debug(webgpu_global_context & ctx) {
    wgpu::CommandEncoder encoder = ctx->device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(ctx->debug_dev_buf, 0, ctx->debug_host_buf, 0, ctx->debug_host_buf.GetSize());
    wgpu::CommandBuffer commands = encoder.Finish();
    ctx->queue.Submit(1, &commands);
    quant_tensor_backend_webgpu_map_buffer(ctx, ctx->debug_host_buf, wgpu::MapMode::Read, 0, ctx->debug_host_buf.GetSize());
    const float * debug_data = (const float *) ctx->debug_host_buf.GetConstMappedRange();
    std::cout << "debug[0]: " << debug_data[0] << "\n";
    ctx->debug_host_buf.Unmap();
}
#endif

static webgpu_encoded_op quant_tensor_backend_webgpu_build_multi(webgpu_context &                          ctx,
                                                         const std::vector<webgpu_dispatch_desc> & dispatches) {
    webgpu_encoded_op            result = {};
    std::vector<wgpu::BindGroup> bind_groups;
    std::vector<size_t>          param_offsets;
    result.num_kernels = dispatches.size();

    for (size_t i = 0; i < dispatches.size(); i++) {
        const webgpu_dispatch_desc & dispatch     = dispatches[i];
        const size_t                 param_size   = dispatch.params.size() * sizeof(uint32_t);
        const size_t                 param_offset = ctx->param_arena.alloc_slot(param_size);

        std::vector<wgpu::BindGroupEntry> entries            = dispatch.bind_group_entries;
        uint32_t                          params_binding_num = entries.size();
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(params_binding_num, ctx->param_arena.buffer, param_offset,
                                                            ctx->param_arena.slot_size));

        wgpu::BindGroupDescriptor bind_group_desc;
        bind_group_desc.layout     = dispatch.pipeline.pipeline.GetBindGroupLayout(0);
        bind_group_desc.entryCount = entries.size();
        bind_group_desc.entries    = entries.data();
        bind_group_desc.label      = dispatch.pipeline.name.c_str();
        bind_groups.push_back(ctx->global_ctx->device.CreateBindGroup(&bind_group_desc));
        param_offsets.push_back(param_offset);
    }

    for (size_t i = 0; i < param_offsets.size(); i++) {
        ctx->global_ctx->queue.WriteBuffer(ctx->param_arena.buffer, param_offsets[i], dispatches[i].params.data(),
                                           dispatches[i].params.size() * sizeof(uint32_t));
    }

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    for (size_t i = 0; i < dispatches.size(); i++) {
        QUANT_TENSOR_ASSERT(ctx->profile_timestamp_query_count + 2 <= WEBGPU_MAX_PROFILE_QUERY_COUNT);
        const uint32_t query_begin = ctx->profile_timestamp_query_count++;
        const uint32_t query_end   = ctx->profile_timestamp_query_count++;

        wgpu::PassTimestampWrites ts_writes   = {};
        ts_writes.querySet                    = ctx->profile_timestamp_query_set;
        ts_writes.beginningOfPassWriteIndex   = query_begin;
        ts_writes.endOfPassWriteIndex         = query_end;
        wgpu::ComputePassDescriptor pass_desc = {};
        pass_desc.timestampWrites             = &ts_writes;

        wgpu::ComputePassEncoder pass = ctx->active_command_encoder.BeginComputePass(&pass_desc);

        pass.SetPipeline(dispatches[i].pipeline.pipeline);
        pass.SetBindGroup(0, bind_groups[i]);
        pass.DispatchWorkgroups(dispatches[i].workgroups.first, dispatches[i].workgroups.second, 1);
        pass.End();
        result.pipeline_names.push_back(dispatches[i].pipeline.name);
    }
#else
    for (size_t i = 0; i < dispatches.size(); i++) {
        if (ctx->batch_compute_passes) {
            ctx->active_compute_pass.SetPipeline(dispatches[i].pipeline.pipeline);
            ctx->active_compute_pass.SetBindGroup(0, bind_groups[i]);
            ctx->active_compute_pass.DispatchWorkgroups(dispatches[i].workgroups.first, dispatches[i].workgroups.second,
                                                        1);
        } else {
            wgpu::ComputePassEncoder pass = ctx->active_command_encoder.BeginComputePass();
            pass.SetPipeline(dispatches[i].pipeline.pipeline);
            pass.SetBindGroup(0, bind_groups[i]);
            pass.DispatchWorkgroups(dispatches[i].workgroups.first, dispatches[i].workgroups.second, 1);
            pass.End();
        }
    }
#endif

    return result;
}

static webgpu_encoded_op quant_tensor_backend_webgpu_build(webgpu_context &                  ctx,
                                                   webgpu_pipeline &                 pipeline,
                                                   std::vector<uint32_t>             params,
                                                   std::vector<wgpu::BindGroupEntry> bind_group_entries,
                                                   uint32_t                          wg_x,
                                                   uint32_t                          wg_y = 1) {
    return quant_tensor_backend_webgpu_build_multi(
        ctx, {
                 { pipeline, std::move(params), std::move(bind_group_entries), { wg_x, wg_y } },
    });
}

static void quant_tensor_backend_webgpu_buffer_memset(webgpu_global_context & ctx,
                                              wgpu::Buffer &          buf,
                                              uint32_t                value,
                                              size_t                  offset,
                                              size_t                  size) {
    std::lock_guard<std::recursive_mutex> lock(ctx->mutex);

    const size_t max_bind_size = ctx->capabilities.limits.maxStorageBufferBindingSize;
    const size_t max_wg_size   = ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    while (size > 0) {
        const size_t align_offset = offset & ~(ctx->capabilities.limits.minStorageBufferOffsetAlignment - 1);
        const size_t lead         = offset - align_offset;
        const size_t chunk_size   = std::min(size, max_bind_size - lead);
        const size_t bind_size    = ROUNDUP_POW2(chunk_size + lead, WEBGPU_STORAGE_BUF_BINDING_MULT);

        std::vector<uint32_t>             params  = { (uint32_t) lead, (uint32_t) chunk_size, value };
        std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_bind_group_entry(0, buf, align_offset,
                                                                                        bind_size) };
        uint32_t                          wg_x;
        uint32_t                          wg_y;
        uint32_t                          n_values = CEIL_DIV(chunk_size + lead, sizeof(uint32_t));
        uint32_t                          total_wg = CEIL_DIV(n_values, max_wg_size);
        compute_2d_workgroups(total_wg, ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

        ctx->queue.WriteBuffer(ctx->memset_params_buf, 0, params.data(), params.size() * sizeof(uint32_t));

        wgpu::BindGroupEntry params_entry = {};
        params_entry.binding              = 1;
        params_entry.buffer               = ctx->memset_params_buf;
        params_entry.offset               = 0;
        params_entry.size                 = WEBGPU_PARAMS_BUF_SIZE_BYTES;
        entries.push_back(params_entry);

        wgpu::BindGroupDescriptor bind_group_desc;
        bind_group_desc.layout     = ctx->memset_pipeline.pipeline.GetBindGroupLayout(0);
        bind_group_desc.entryCount = entries.size();
        bind_group_desc.entries    = entries.data();
        bind_group_desc.label      = ctx->memset_pipeline.name.c_str();
        wgpu::BindGroup bind_group = ctx->device.CreateBindGroup(&bind_group_desc);

        wgpu::CommandEncoder     encoder = ctx->device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass    = encoder.BeginComputePass();
        pass.SetPipeline(ctx->memset_pipeline.pipeline);
        pass.SetBindGroup(0, bind_group);
        pass.DispatchWorkgroups(wg_x, wg_y, 1);
        pass.End();

        wgpu::CommandBuffer              command  = encoder.Finish();
        std::vector<wgpu::CommandBuffer> commands = { command };
        ctx->queue.Submit(commands.size(), commands.data());

        offset += chunk_size;
        size -= chunk_size;
    }
}

/** End WebGPU Actions */

/** QUANT_TENSOR Backend Interface */

static const char * quant_tensor_backend_webgpu_name(quant_tensor_backend_t backend) {
    quant_tensor_backend_webgpu_context * ctx = (quant_tensor_backend_webgpu_context *) backend->context;
    return ctx->name.c_str();
}

static void quant_tensor_backend_webgpu_free(quant_tensor_backend_t backend) {
    quant_tensor_backend_webgpu_context * ctx = (quant_tensor_backend_webgpu_context *) backend->context;
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_free(" << ctx->name << ")");

#ifdef QUANT_TENSOR_WEBGPU_CPU_PROFILE
    std::cout << "\n[quant_tensor_webgpu cpu profiling summary]\n";
    double total_cpu = 0.0;
    for (const auto & kv : ctx->webgpu_ctx->global_ctx->cpu_time_ms) {
        total_cpu += kv.second;
    }
    std::cout << "quant_tensor_webgpu: total cpu time: " << total_cpu << " ms\n";
    std::cout << "quant_tensor_webgpu: cpu breakdown:\n";
    for (const auto & kv : ctx->webgpu_ctx->global_ctx->cpu_time_ms) {
        double pct = (total_cpu > 0.0) ? (kv.second / total_cpu * 100.0) : 0.0;
        std::cout << "quant_tensor_webgpu:  " << kv.first << ": " << kv.second << " ms (" << pct << "%)\n";
    }
    if (ctx->webgpu_ctx->global_ctx->cpu_detail_ms.size() > 0) {
        std::cout << "quant_tensor_webgpu: cpu detailed breakdown:\n";
    }
    for (const auto & kv : ctx->webgpu_ctx->global_ctx->cpu_detail_ms) {
        double pct = (total_cpu > 0.0) ? (kv.second / total_cpu * 100.0) : 0.0;
        std::cout << "quant_tensor_webgpu:  " << kv.first << ": " << kv.second << " ms (" << pct << "%)\n";
    }
#endif

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    std::cout << "\n[quant_tensor_webgpu gpu profiling summary]\n";
    double total_gpu = 0.0;
    for (const auto & kv : ctx->webgpu_ctx->shader_gpu_time_ms) {
        total_gpu += kv.second;
    }
    std::cout << "quant_tensor_webgpu: total gpu time (all shaders): " << total_gpu << " ms\n";
    std::cout << "\nquant_tensor_webgpu: gpu breakdown:\n";
    for (const auto & kv : ctx->webgpu_ctx->shader_gpu_time_ms) {
        double pct = (total_gpu > 0.0) ? (kv.second / total_gpu * 100.0) : 0.0;
        std::cout << "quant_tensor_webgpu:  " << kv.first << ": " << kv.second << " ms (" << std::fixed << std::setprecision(2)
                  << pct << "%)\n";
    }
#endif

#if defined(QUANT_TENSOR_WEBGPU_CPU_PROFILE) && defined(QUANT_TENSOR_WEBGPU_GPU_PROFILE)
    std::cout << "quant_tensor_webgpu: gpu/cpu ratio: " << (total_cpu > 0.0 ? total_gpu / total_cpu : 0.0) << "\n";
#endif

    delete ctx;
    delete backend;
}

static webgpu_encoded_op quant_tensor_webgpu_cpy(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_cpy_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    std::vector<uint32_t> params = {
        ne, (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        // Convert byte-strides to element-strides
        (uint32_t) (src->nb[0] / quant_tensor_type_size(src->type)), (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)), (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
        (uint32_t) (dst->nb[0] / quant_tensor_type_size(dst->type)), (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)), (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        // Logical shapes
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1], (uint32_t) dst->ne[2]
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_set(webgpu_context & ctx,
                                         quant_tensor_tensor *    src0,
                                         quant_tensor_tensor *    src1,
                                         quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_set_pipeline(shader_lib_ctx);

    auto *     decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());
    const bool inplace   = decisions->inplace;

    const uint32_t ne            = inplace ? (uint32_t) quant_tensor_nelements(src1) : (uint32_t) quant_tensor_nelements(dst);
    const uint32_t dst_type_size = (uint32_t) quant_tensor_type_size(dst->type);

    std::vector<uint32_t> params = {
        ne,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (((const int32_t *) dst->op_params)[3] / dst_type_size),

        (uint32_t) (src1->nb[0] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),

        1u,
        (uint32_t) (((const int32_t *) dst->op_params)[0] / dst_type_size),
        (uint32_t) (((const int32_t *) dst->op_params)[1] / dst_type_size),
        (uint32_t) (((const int32_t *) dst->op_params)[2] / dst_type_size),

        (uint32_t) src1->ne[0],
        (uint32_t) src1->ne[1],
        (uint32_t) src1->ne[2],
        (uint32_t) src1->ne[3],
    };

    std::vector<wgpu::BindGroupEntry> entries;
    uint32_t                          binding_index = 0;
    if (!inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
        binding_index++;
    }
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_index, src1));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_index + 1, dst));

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_arange(webgpu_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_arange_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    const uint32_t        ne     = (uint32_t) quant_tensor_nelements(dst);
    std::vector<uint32_t> params = {
        ne,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 0)),
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 2)),
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, dst),
    };

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_col2im_1d(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    webgpu_pipeline pipeline   = ctx->shader_lib->get_col2im_1d_pipeline(shader_lib_ctx);
    auto *          decisions  = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    std::vector<uint32_t> params = {
        (uint32_t) quant_tensor_nelements(dst),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / sizeof(float)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / sizeof(float)),
        (uint32_t) src->ne[0],
        (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0],
        (uint32_t) (src->ne[0] / dst->ne[1]),
        (uint32_t) quant_tensor_get_op_params_i32(dst, 0),
        (uint32_t) quant_tensor_get_op_params_i32(dst, 2),
    };
    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst) };
    uint32_t                          wg_x;
    uint32_t                          wg_y;
    const uint32_t                    total_wg = CEIL_DIV(quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_conv_transpose_1d(webgpu_context & ctx,
                                                       quant_tensor_tensor *    kernel,
                                                       quant_tensor_tensor *    input,
                                                       quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = kernel;
    webgpu_pipeline pipeline                      = ctx->shader_lib->get_conv_transpose_1d_pipeline(shader_lib_ctx);
    const auto *    decisions   = static_cast<const quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());
    const uint32_t  tile        = decisions->wg_size;
    const uint32_t  stride      = quant_tensor_get_op_params_i32(dst, 0);
    const uint32_t  phases      = std::min(stride, (uint32_t) dst->ne[0]);
    const uint32_t  time_tiles  = CEIL_DIV(CEIL_DIV(dst->ne[0], stride), tile);
    const uint32_t  total_tiles = time_tiles * phases * CEIL_DIV(dst->ne[1], tile);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, kernel) / quant_tensor_type_size(kernel->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, input) / sizeof(float)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / sizeof(float)),
        (uint32_t) kernel->ne[0],
        (uint32_t) kernel->ne[1],
        (uint32_t) kernel->ne[2],
        (uint32_t) input->ne[0],
        (uint32_t) dst->ne[0],
        stride,
        phases,
        time_tiles,
        total_tiles,
    };
    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, kernel),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, input),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst),
    };
    uint32_t wg_x;
    uint32_t wg_y;
    compute_2d_workgroups(total_tiles, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x,
                          wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_pad(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_pad_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    const uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    std::vector<uint32_t> params = {
        ne,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        // Strides (in elements)
        (uint32_t) (src->nb[0] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
        // Shapes
        (uint32_t) src->ne[0],
        (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) src->ne[3],
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
        (uint32_t) dst->ne[3],
    };
    for (int i = 0; i < 4; i++) {
        if (dst->op == QUANT_TENSOR_OP_ROLL) {
            // Circular padding with unchanged dimensions implements a roll.
            const int64_t shift = quant_tensor_get_op_params_i32(dst, i);
            params.push_back((uint32_t) (shift < 0 ? shift + src->ne[i] : shift));
            params.push_back(0);
        } else {
            params.push_back((uint32_t) quant_tensor_get_op_params_i32(dst, 2 * i));
            params.push_back((uint32_t) quant_tensor_get_op_params_i32(dst, 2 * i + 1));
        }
    }

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_pool1d(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_pool1d_pipeline(shader_lib_ctx);

    const uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    std::vector<uint32_t> params = {
        ne,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / sizeof(float)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / sizeof(float)),
        (uint32_t) src->ne[0],
        (uint32_t) dst->ne[0],
        (uint32_t) quant_tensor_get_op_params_i32(dst, 1),
        (uint32_t) quant_tensor_get_op_params_i32(dst, 2),
        (uint32_t) quant_tensor_get_op_params_i32(dst, 3),
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    uint32_t       wg_x;
    uint32_t       wg_y;
    const uint32_t total_wg = CEIL_DIV(ne, shader_lib_ctx.max_wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, std::move(params), std::move(entries), wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_pool2d(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_pool2d_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    const uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    std::vector<uint32_t> params = {
        ne,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) src->ne[0],
        (uint32_t) src->ne[1],
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) quant_tensor_get_op_params_i32(dst, 1),  // k0
        (uint32_t) quant_tensor_get_op_params_i32(dst, 2),  // k1
        (uint32_t) quant_tensor_get_op_params_i32(dst, 3),  // s0
        (uint32_t) quant_tensor_get_op_params_i32(dst, 4),  // s1
        (uint32_t) quant_tensor_get_op_params_i32(dst, 5),  // p0
        (uint32_t) quant_tensor_get_op_params_i32(dst, 6),  // p1
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_solve_tri(webgpu_context & ctx,
                                               quant_tensor_tensor *    src0,
                                               quant_tensor_tensor *    src1,
                                               quant_tensor_tensor *    dst) {
    // Only the default left/lower/non-uni variant is implemented here;
    // other variants are implemented by the CPU backend (loud elsewhere).
    if (!(((const int32_t *) dst->op_params)[0] == 1 && ((const int32_t *) dst->op_params)[1] == 1 && ((const int32_t *) dst->op_params)[2] == 0)) {
        QUANT_TENSOR_ABORT("SOLVE_TRI variant unsupported on this backend (CPU backend only)");
    }
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size        = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    shader_lib_ctx.wg_mem_limit_bytes = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize;

    webgpu_pipeline pipeline = ctx->shader_lib->get_solve_tri_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

        (uint32_t) (src0->nb[0] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),

        (uint32_t) (src1->nb[0] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),

        (uint32_t) (dst->nb[0] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),

        (uint32_t) src1->ne[0],
        (uint32_t) dst->ne[2],
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst),
    };

    const uint32_t wg_x = CEIL_DIV((uint32_t) src1->ne[0], decisions->wg_size);
    const uint32_t wg_y = (uint32_t) (dst->ne[2] * dst->ne[3]);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_conv_2d(webgpu_context & ctx,
                                             quant_tensor_tensor *    src0,
                                             quant_tensor_tensor *    src1,
                                             quant_tensor_tensor *    dst) {
    const int32_t s0 = quant_tensor_get_op_params_i32(dst, 0);
    const int32_t s1 = quant_tensor_get_op_params_i32(dst, 1);
    const int32_t p0 = quant_tensor_get_op_params_i32(dst, 2);
    const int32_t p1 = quant_tensor_get_op_params_i32(dst, 3);
    const int32_t d0 = quant_tensor_get_op_params_i32(dst, 4);
    const int32_t d1 = quant_tensor_get_op_params_i32(dst, 5);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

        (uint32_t) (src0->nb[0] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),

        (uint32_t) (src1->nb[0] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),

        (uint32_t) (dst->nb[0] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),

        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        (uint32_t) src0->ne[2],

        (uint32_t) src1->ne[0],
        (uint32_t) src1->ne[1],

        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
        (uint32_t) dst->ne[3],

        (uint32_t) s0,
        (uint32_t) s1,
        (uint32_t) p0,
        (uint32_t) p1,
        (uint32_t) d0,
        (uint32_t) d1,
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst),
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_conv2d_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV((uint32_t) quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

// Same param/binding layout as conv_2d; the shader differs
static webgpu_encoded_op quant_tensor_webgpu_conv_2d_dw(webgpu_context & ctx,
                                                quant_tensor_tensor *    src0,
                                                quant_tensor_tensor *    src1,
                                                quant_tensor_tensor *    dst) {
    const int32_t s0 = quant_tensor_get_op_params_i32(dst, 0);
    const int32_t s1 = quant_tensor_get_op_params_i32(dst, 1);
    const int32_t p0 = quant_tensor_get_op_params_i32(dst, 2);
    const int32_t p1 = quant_tensor_get_op_params_i32(dst, 3);
    const int32_t d0 = quant_tensor_get_op_params_i32(dst, 4);
    const int32_t d1 = quant_tensor_get_op_params_i32(dst, 5);

    // Scalar params matching conv2d_dw.wgsl (weight src0 [KW,KH,1,C], input src1, output dst).
    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

        (uint32_t) quant_tensor_nelements(dst),
        (uint32_t) dst->ne[2],
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) src1->ne[0],
        (uint32_t) src1->ne[1],
        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],

        (uint32_t) s0,
        (uint32_t) s1,
        (uint32_t) p0,
        (uint32_t) p1,
        (uint32_t) d0,
        (uint32_t) d1,
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst),
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    // Input layout: contiguous -> WHCN, contiguous-channels -> CWHN
    const bool      whcn      = quant_tensor_is_contiguous(src1);
    webgpu_pipeline pipeline  = ctx->shader_lib->get_conv2d_dw_pipeline(shader_lib_ctx, whcn);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV((uint32_t) quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_im2col(webgpu_context & ctx,
                                            quant_tensor_tensor *    src0,
                                            quant_tensor_tensor *    src1,
                                            quant_tensor_tensor *    dst) {
    const int32_t s0    = quant_tensor_get_op_params_i32(dst, 0);
    const int32_t s1    = quant_tensor_get_op_params_i32(dst, 1);
    const int32_t p0    = quant_tensor_get_op_params_i32(dst, 2);
    const int32_t p1    = quant_tensor_get_op_params_i32(dst, 3);
    const int32_t d0    = quant_tensor_get_op_params_i32(dst, 4);
    const int32_t d1    = quant_tensor_get_op_params_i32(dst, 5);
    const bool    is_2D = quant_tensor_get_op_params_i32(dst, 6) == 1;

    const uint32_t KW = src0->ne[0];
    const uint32_t KH = is_2D ? src0->ne[1] : 1;
    const uint32_t IC = is_2D ? src0->ne[2] : src0->ne[1];

    const uint32_t IW = src1->ne[0];
    const uint32_t IH = is_2D ? src1->ne[1] : 1;
    const uint32_t N  = is_2D ? src1->ne[3] : src1->ne[2];

    const uint32_t OW = dst->ne[1];
    const uint32_t OH = is_2D ? dst->ne[2] : 1;

    const uint32_t si0 = (uint32_t) (src1->nb[0] / quant_tensor_type_size(src1->type));
    const uint32_t si1 = is_2D ? (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)) : 0;
    const uint32_t si2 = is_2D ? (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)) :
                                 (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type));
    const uint32_t si3 = is_2D ? (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)) :
                                 (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type));

    const uint32_t so0 = (uint32_t) (dst->nb[0] / quant_tensor_type_size(dst->type));
    const uint32_t so1 = (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type));
    const uint32_t so2 = is_2D ? (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)) : 0;
    const uint32_t so3 = is_2D ? (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)) :
                                 (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type));

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

        si0,
        si1,
        si2,
        si3,
        so0,
        so1,
        so2,
        so3,

        KW,
        KH,
        IC,

        IW,
        IH,
        N,

        OW,
        OH,

        (uint32_t) s0,
        (uint32_t) s1,
        (uint32_t) p0,
        (uint32_t) p1,
        (uint32_t) d0,
        (uint32_t) d1,
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src1),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_im2col_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV((uint32_t) quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_ssm_conv(webgpu_context & ctx,
                                              quant_tensor_tensor *    src0,
                                              quant_tensor_tensor *    src1,
                                              quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_ssm_conv_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_ssm_conv_shader_decisions *>(pipeline.context.get());

    const uint32_t token_tiles = CEIL_DIV((uint32_t) dst->ne[1], decisions->tokens_per_wg);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),

        (uint32_t) (dst->nb[0] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),

        (uint32_t) src1->ne[0],
        (uint32_t) src0->ne[1],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
        token_tiles,
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst),
    };

    const uint32_t wg_x = CEIL_DIV((uint32_t) src0->ne[1], decisions->block_size);
    const uint32_t wg_y = token_tiles * (uint32_t) dst->ne[2];
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_ssm_scan(webgpu_context & ctx,
                                              quant_tensor_tensor *    src0,
                                              quant_tensor_tensor *    src1,
                                              quant_tensor_tensor *    src2,
                                              quant_tensor_tensor *    src3,
                                              quant_tensor_tensor *    src4,
                                              quant_tensor_tensor *    src5,
                                              quant_tensor_tensor *    src6,
                                              quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.src3                           = src3;
    shader_lib_ctx.src4                           = src4;
    shader_lib_ctx.src5                           = src5;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size        = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    shader_lib_ctx.supports_subgroups = ctx->global_ctx->capabilities.supports_subgroups;

    uint8_t xbc_overlap = 0;
    if (quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src1, src4)) {
        xbc_overlap |= 0b110;  // x/B
    }
    if (quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src1, src5)) {
        xbc_overlap |= 0b101;  // x/C
    }
    if (quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src4, src5)) {
        xbc_overlap |= 0b011;  // B/C
    }

    webgpu_pipeline pipeline  = ctx->shader_lib->get_ssm_scan_pipeline(shader_lib_ctx, xbc_overlap);
    auto *          decisions = static_cast<quant_tensor_webgpu_ssm_scan_shader_decisions *>(pipeline.context.get());
    xbc_overlap               = decisions->xbc_overlap;

    uint32_t offset_x   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type));
    uint32_t offset_dt  = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src2) / quant_tensor_type_size(src2->type));
    uint32_t offset_A   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src3) / quant_tensor_type_size(src3->type));
    uint32_t offset_B   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src4) / quant_tensor_type_size(src4->type));
    uint32_t offset_C   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src5) / quant_tensor_type_size(src5->type));
    uint32_t offset_ids = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src6) / quant_tensor_type_size(src6->type));

    quant_tensor_webgpu_merged_binding_range xbc_merged_range = {};

    if (xbc_overlap == 0b110) {  // x/B
        xbc_merged_range = quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src1, src4 });
        offset_x         = quant_tensor_webgpu_tensor_merged_element_offset(src1, xbc_merged_range);
        offset_B         = quant_tensor_webgpu_tensor_merged_element_offset(src4, xbc_merged_range);
    } else if (xbc_overlap == 0b011) {  // B/C
        xbc_merged_range = quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src4, src5 });
        offset_B         = quant_tensor_webgpu_tensor_merged_element_offset(src4, xbc_merged_range);
        offset_C         = quant_tensor_webgpu_tensor_merged_element_offset(src5, xbc_merged_range);
    } else if (xbc_overlap == 0b111) {  // x/B/C
        xbc_merged_range = quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src1, src4, src5 });
        offset_x         = quant_tensor_webgpu_tensor_merged_element_offset(src1, xbc_merged_range);
        offset_B         = quant_tensor_webgpu_tensor_merged_element_offset(src4, xbc_merged_range);
        offset_C         = quant_tensor_webgpu_tensor_merged_element_offset(src5, xbc_merged_range);
    }

    QUANT_TENSOR_ASSERT(xbc_overlap == 0 || xbc_overlap == 0b110 || xbc_overlap == 0b011 || xbc_overlap == 0b111);

    size_t xbc_bind_offset = 0;
    size_t xbc_bind_size   = 0;
    if (xbc_overlap > 0) {
        xbc_bind_offset = xbc_merged_range.offset;
        xbc_bind_size   = xbc_merged_range.size;
    }

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        offset_x,
        offset_dt,
        offset_A,
        offset_B,
        offset_C,
        offset_ids,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),

        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),

        (uint32_t) (src2->nb[1] / quant_tensor_type_size(src2->type)),
        (uint32_t) (src2->nb[2] / quant_tensor_type_size(src2->type)),

        (uint32_t) src3->ne[0],
        (uint32_t) (src3->nb[1] / quant_tensor_type_size(src3->type)),

        (uint32_t) (src4->nb[1] / quant_tensor_type_size(src4->type)),
        (uint32_t) (src4->nb[2] / quant_tensor_type_size(src4->type)),
        (uint32_t) (src4->nb[3] / quant_tensor_type_size(src4->type)),

        (uint32_t) (src5->nb[1] / quant_tensor_type_size(src5->type)),
        (uint32_t) (src5->nb[2] / quant_tensor_type_size(src5->type)),
        (uint32_t) (src5->nb[3] / quant_tensor_type_size(src5->type)),

        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        (uint32_t) src0->ne[2],
        (uint32_t) src4->ne[1],
        (uint32_t) src1->ne[2],
        (uint32_t) quant_tensor_nelements(src1),
        (uint32_t) quant_tensor_get_op_params_i32(dst, 0),
    };

    uint32_t binding_num = 0;

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src0),
    };
    // xbc_merged binding
    if (xbc_overlap > 0) {
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(binding_num++, quant_tensor_webgpu_tensor_buf(src1),
                                                            xbc_bind_offset, xbc_bind_size));
    }
    // x
    if (!(xbc_overlap & 0b100)) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src1));
    }
    // B
    if (!(xbc_overlap & 0b010)) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src4));
    }
    // C
    if (!(xbc_overlap & 0b001)) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src5));
    }

    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src2));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src3));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, src6));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num++, dst));

    const uint32_t total_wg       = (uint32_t) (src0->ne[1] * src0->ne[2] * src1->ne[3]);
    const uint32_t max_wg_per_dim = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;
    uint32_t       wg_x;
    uint32_t       wg_y;
    compute_2d_workgroups(total_wg, max_wg_per_dim, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_gated_delta_net(webgpu_context & ctx,
                                                     quant_tensor_tensor *    src0,
                                                     quant_tensor_tensor *    src1,
                                                     quant_tensor_tensor *    src2,
                                                     quant_tensor_tensor *    src3,
                                                     quant_tensor_tensor *    src4,
                                                     quant_tensor_tensor *    src5,
                                                     quant_tensor_tensor *    dst,
                                                     quant_tensor_tensor *    dst_fuse) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.src3                           = src3;
    shader_lib_ctx.src4                           = src4;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.dst_fuse                       = dst_fuse;
    shader_lib_ctx.max_wg_size         = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    shader_lib_ctx.max_storage_buffers = ctx->global_ctx->capabilities.limits.maxStorageBuffersPerShaderStage;

    webgpu_pipeline pipeline = ctx->shader_lib->get_gated_delta_net_pipeline(shader_lib_ctx);

    const uint32_t s_v      = (uint32_t) src2->ne[0];
    const uint32_t h        = (uint32_t) src2->ne[1];
    const uint32_t n_tokens = (uint32_t) src2->ne[2];
    const uint32_t n_seqs   = (uint32_t) src2->ne[3];
    const uint32_t K        = (uint32_t) quant_tensor_get_op_params_i32(dst, 0);
    const float    scale    = 1.0f / sqrtf((float) s_v);
    uint32_t       scale_u32;
    memcpy(&scale_u32, &scale, sizeof(scale_u32));

    // replay of pending tokens, see quant_tensor_gated_delta_net_ext
    quant_tensor_tensor * pend_k  = dst->src[6];
    quant_tensor_tensor * pend_v  = dst->src[7];
    quant_tensor_tensor * pend_gb = dst->src[8];
    quant_tensor_tensor * n_rep   = dst->src[9];

    std::vector<uint32_t> params = {
        h,
        n_tokens,
        n_seqs,
        s_v * h * n_tokens * n_seqs,

        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),

        (uint32_t) (src2->nb[1] / quant_tensor_type_size(src2->type)),
        (uint32_t) (src2->nb[2] / quant_tensor_type_size(src2->type)),
        (uint32_t) (src2->nb[3] / quant_tensor_type_size(src2->type)),

        (uint32_t) (src4->nb[1] / quant_tensor_type_size(src4->type)),
        (uint32_t) (src4->nb[2] / quant_tensor_type_size(src4->type)),
        (uint32_t) (src4->nb[3] / quant_tensor_type_size(src4->type)),

        (uint32_t) src0->ne[1],
        (uint32_t) (src2->ne[3] / src0->ne[3]),
        K,
        scale_u32,
        dst_fuse ? (uint32_t) (dst_fuse->nb[2] / quant_tensor_type_size(dst_fuse->type)) : 0,
        dst_fuse ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst_fuse) / quant_tensor_type_size(dst_fuse->type)) : 0,

        pend_k ? (uint32_t) quant_tensor_get_op_params_i32(dst, 1) : 0,  // n_pend
        pend_k ? (uint32_t) quant_tensor_get_op_params_i32(dst, 2) : 0,  // keep

        pend_k ? (uint32_t) (pend_k->nb[1] / quant_tensor_type_size(pend_k->type)) : 0,
        pend_k ? (uint32_t) (pend_k->nb[2] / quant_tensor_type_size(pend_k->type)) : 0,
        pend_k ? (uint32_t) (pend_k->nb[3] / quant_tensor_type_size(pend_k->type)) : 0,

        pend_v ? (uint32_t) (pend_v->nb[1] / quant_tensor_type_size(pend_v->type)) : 0,
        pend_v ? (uint32_t) (pend_v->nb[2] / quant_tensor_type_size(pend_v->type)) : 0,
        pend_v ? (uint32_t) (pend_v->nb[3] / quant_tensor_type_size(pend_v->type)) : 0,

        pend_gb ? (uint32_t) (pend_gb->nb[1] / quant_tensor_type_size(pend_gb->type)) : 0,
        pend_gb ? (uint32_t) (pend_gb->nb[2] / quant_tensor_type_size(pend_gb->type)) : 0,
        pend_gb ? (uint32_t) (pend_gb->nb[3] / quant_tensor_type_size(pend_gb->type)) : 0,
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0), quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, src2), quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 3, src3),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 4, src4), quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 5, dst),
    };

    if (dst_fuse) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 6, dst_fuse));
    }

    if (!quant_tensor_webgpu_gated_delta_net_split_replay(dst, dst_fuse != nullptr, shader_lib_ctx.max_storage_buffers)) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), src5));
        if (pend_k) {
            entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), pend_k));
            entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), pend_v));
            entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), pend_gb));
            entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), n_rep));
        }
        return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, h, n_seqs);
    }

    // split replay: a first pass runs the pending tokens and writes the state where the main pass starts
    webgpu_pipeline replay_pipeline = ctx->shader_lib->get_gated_delta_net_replay_pipeline(shader_lib_ctx);

    quant_tensor_tensor * state_dst = dst_fuse ? dst_fuse : dst;

    std::vector<uint32_t> replay_params = {
        h,
        (uint32_t) src0->ne[1],
        dst_fuse ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst_fuse) / quant_tensor_type_size(dst_fuse->type)) :
                   s_v * h * n_tokens * n_seqs,
        (uint32_t) quant_tensor_get_op_params_i32(dst, 1),  // n_pend

        (uint32_t) (pend_k->nb[1] / quant_tensor_type_size(pend_k->type)),
        (uint32_t) (pend_k->nb[2] / quant_tensor_type_size(pend_k->type)),
        (uint32_t) (pend_k->nb[3] / quant_tensor_type_size(pend_k->type)),

        (uint32_t) (pend_v->nb[1] / quant_tensor_type_size(pend_v->type)),
        (uint32_t) (pend_v->nb[2] / quant_tensor_type_size(pend_v->type)),
        (uint32_t) (pend_v->nb[3] / quant_tensor_type_size(pend_v->type)),

        (uint32_t) (pend_gb->nb[1] / quant_tensor_type_size(pend_gb->type)),
        (uint32_t) (pend_gb->nb[2] / quant_tensor_type_size(pend_gb->type)),
        (uint32_t) (pend_gb->nb[3] / quant_tensor_type_size(pend_gb->type)),
    };

    std::vector<wgpu::BindGroupEntry> replay_entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src5),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, pend_k),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, pend_v),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 3, pend_gb),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 4, n_rep),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 5, state_dst),
    };

    return quant_tensor_backend_webgpu_build_multi(
        ctx, {
                 { replay_pipeline, std::move(replay_params), std::move(replay_entries), { h, n_seqs } },
                 { pipeline,        std::move(params),        std::move(entries),        { h, n_seqs } },
    });
}

static std::optional<webgpu_encoded_op> quant_tensor_webgpu_set_rows(webgpu_context & ctx,
                                                             quant_tensor_tensor *    src,
                                                             quant_tensor_tensor *    idx,
                                                             quant_tensor_tensor *    dst) {
    // For set rows specifically, we need to check if src and idx are empty
    // tensors.
    if (quant_tensor_is_empty(src) || quant_tensor_is_empty(idx)) {
        return std::nullopt;
    }

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.src1                           = idx;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_set_rows_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_set_rows_shader_decisions *>(pipeline.context.get());

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, idx) / quant_tensor_type_size(idx->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        // Convert byte-strides to element-strides
        (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)), (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)), (uint32_t) (idx->nb[0] / quant_tensor_type_size(idx->type)),
        (uint32_t) (idx->nb[1] / quant_tensor_type_size(idx->type)), (uint32_t) (idx->nb[2] / quant_tensor_type_size(idx->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)), (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        // Shape of src
        (uint32_t) src->ne[0], (uint32_t) src->ne[1], (uint32_t) src->ne[2], (uint32_t) src->ne[3],
        // Shape of idx
        (uint32_t) (idx->ne[1]), (uint32_t) (idx->ne[2])
    };

    std::vector<wgpu::BindGroupEntry> entries;
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, idx));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst));

    if (decisions->i64_idx) {
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(3, ctx->set_rows_dev_error_buf, 0,
                                                            ctx->set_rows_dev_error_buf.GetSize()));
    }

    uint32_t threads;
    if (quant_tensor_is_quantized(dst->type)) {
        const uint32_t blocks_per_row = src->ne[0] / quant_tensor_blck_size(dst->type);
        threads =
            (src->ne[1] * src->ne[2] * src->ne[3]) * (decisions->pair_blocks ? (blocks_per_row / 2) : blocks_per_row);
    } else if (decisions->vec4) {
        threads = (src->ne[1] * src->ne[2] * src->ne[3]) * (src->ne[0] / 4);
    } else {
        threads = src->ne[0] * src->ne[1] * src->ne[2] * src->ne[3];
    }
    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(threads, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

// Workgroup size is a common constant
static std::vector<wgpu::ConstantEntry> quant_tensor_webgpu_wg_size_entry(uint32_t wg_size) {
    std::vector<wgpu::ConstantEntry> constants(1);
    constants[0].key   = "wg_size";
    constants[0].value = wg_size;
    return constants;
}

static webgpu_encoded_op quant_tensor_webgpu_get_rows(webgpu_context & ctx,
                                              quant_tensor_tensor *    src,
                                              quant_tensor_tensor *    idx,
                                              quant_tensor_tensor *    dst) {
    const bool float_parallel = src->type == QUANT_TENSOR_TYPE_F32 || src->type == QUANT_TENSOR_TYPE_F16 || src->type == QUANT_TENSOR_TYPE_I32;

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.src1                           = nullptr;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    const uint32_t offset_src  = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type));
    const uint32_t offset_dst  = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type));
    const uint32_t stride_src1 = (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type));
    const uint32_t stride_src2 = (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type));
    const uint32_t stride_src3 = (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type));

    const bool vec4_aligned = offset_src % 4 == 0 && offset_dst % 4 == 0 && stride_src1 % 4 == 0 &&
                              stride_src2 % 4 == 0 && stride_src3 % 4 == 0;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_get_rows_pipeline(shader_lib_ctx, vec4_aligned);
    auto *          decisions = static_cast<quant_tensor_webgpu_get_rows_shader_decisions *>(pipeline.context.get());

    std::vector<uint32_t> params = { offset_src,
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, idx) / quant_tensor_type_size(idx->type)),
                                     offset_dst,
                                     stride_src1,
                                     stride_src2,
                                     stride_src3,
                                     (uint32_t) (idx->nb[0] / quant_tensor_type_size(idx->type)),
                                     (uint32_t) (idx->nb[1] / quant_tensor_type_size(idx->type)),
                                     (uint32_t) (idx->nb[2] / quant_tensor_type_size(idx->type)),
                                     (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
                                     (uint32_t) dst->ne[0],
                                     (uint32_t) dst->ne[1],
                                     (uint32_t) dst->ne[2],
                                     (uint32_t) dst->ne[3],
                                     (uint32_t) (idx->ne[1]),
                                     (uint32_t) (idx->ne[2]) };

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, idx),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst) };

    uint32_t blocks_per_row = (uint32_t) (dst->ne[0] / (decisions->vectorized ? 4 : 1));
    uint32_t total_rows     = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    uint32_t total_threads  = float_parallel ? blocks_per_row * total_rows : total_rows;
    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(total_threads, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static void quant_tensor_webgpu_quantize_q8_dispatch(webgpu_context &                    ctx,
                                             quant_tensor_tensor *                       src0,
                                             quant_tensor_tensor *                       src1,
                                             quant_tensor_tensor *                       dst,
                                             std::vector<webgpu_dispatch_desc> & dispatches) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};

    shader_lib_ctx.src0               = src0;
    shader_lib_ctx.src1               = src1;
    shader_lib_ctx.dst                = dst;
    shader_lib_ctx.max_wg_size        = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    shader_lib_ctx.supports_subgroups = ctx->global_ctx->capabilities.supports_subgroups;

    webgpu_pipeline qq8_pipeline = ctx->shader_lib->get_quantize_q8_pipeline(shader_lib_ctx);

    // quantize_q8 pipeline
    const size_t dst_offset           = quant_tensor_webgpu_tensor_offset(dst);
    const size_t q8_src1_align_offset = ROUNDUP_POW2(
        dst_offset + quant_tensor_nbytes(dst), ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);
    const size_t q8_src1_binding_size = ROUNDUP_POW2(
        src1->ne[3] * src1->ne[2] * src1->ne[1] * (36 /* sizeof(q8_1) */ * (src1->ne[0] / /* block_size */ 32)),
        WEBGPU_STORAGE_BUF_BINDING_MULT);

    std::vector<uint32_t> q8_params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),
        (uint32_t) src1->ne[0],
        (uint32_t) src1->ne[1],
        (uint32_t) src1->ne[2],
        (uint32_t) src1->ne[3],
    };

    std::vector<wgpu::BindGroupEntry> q8_entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src1),
        quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(dst), q8_src1_align_offset, q8_src1_binding_size)
    };

    auto q8_decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(qq8_pipeline.context.get());

    uint32_t       q8_wg_size     = q8_decisions->wg_size;
    uint32_t       q8_wg_x        = 1;
    uint32_t       q8_wg_y        = 1;
    const uint32_t wg_per_vec     = (src0->ne[0] / 4 + (q8_wg_size - 1)) / q8_wg_size;
    const uint32_t q8_total_wg    = src1->ne[1] * src1->ne[2] * src1->ne[3] * wg_per_vec;
    const uint32_t max_wg_per_dim = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;
    compute_2d_workgroups(q8_total_wg, max_wg_per_dim, q8_wg_x, q8_wg_y);

    dispatches.push_back({
        qq8_pipeline, std::move(q8_params), std::move(q8_entries), { q8_wg_x, q8_wg_y }
    });
}

static webgpu_encoded_op quant_tensor_webgpu_mul_mat(webgpu_context & ctx,
                                             quant_tensor_tensor *    src0,
                                             quant_tensor_tensor *    src1,
                                             quant_tensor_tensor *    dst) {
    // Determine if this is a mat-vec operation
    bool use_mat_vec = (dst->ne[1] <= QUANT_TENSOR_WEBGPU_MUL_MAT_VEC_MAX_ROWS);

    // use MMVQ path for mat-vec
    bool use_mmvq = quant_tensor_webgpu_can_use_mmvq(
        src0, src1, src1->ne[1], ctx->global_ctx->capabilities.supports_dot_product, ctx->global_ctx->vendor);

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};

    shader_lib_ctx.src0                     = src0;
    shader_lib_ctx.src1                     = src1;
    shader_lib_ctx.dst                      = dst;
    shader_lib_ctx.max_wg_size              = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    shader_lib_ctx.supports_subgroups       = ctx->global_ctx->capabilities.supports_subgroups;
    shader_lib_ctx.supports_subgroup_matrix = ctx->global_ctx->capabilities.supports_subgroup_matrix;
    shader_lib_ctx.sg_mat_m                 = ctx->global_ctx->capabilities.sg_mat_m;
    shader_lib_ctx.sg_mat_n                 = ctx->global_ctx->capabilities.sg_mat_n;
    shader_lib_ctx.sg_mat_k                 = ctx->global_ctx->capabilities.sg_mat_k;
    shader_lib_ctx.min_subgroup_size        = ctx->global_ctx->capabilities.min_subgroup_size;
    shader_lib_ctx.max_subgroup_size        = ctx->global_ctx->capabilities.max_subgroup_size;
    shader_lib_ctx.supports_dot_product     = ctx->global_ctx->capabilities.supports_dot_product;
    shader_lib_ctx.vendor                   = ctx->global_ctx->vendor;

    // Get or create pipeline
    webgpu_pipeline                   pipeline;
    std::vector<webgpu_dispatch_desc> dispatches;
    const bool src_overlap = quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src0, src1) && !use_mmvq;

    if (use_mat_vec) {
        if (use_mmvq) {
            quant_tensor_webgpu_quantize_q8_dispatch(ctx, src0, src1, dst, dispatches);
        }
        pipeline = ctx->shader_lib->get_mul_mat_vec_pipeline(shader_lib_ctx, src_overlap);
    } else {
        pipeline = ctx->shader_lib->get_mul_mat_fast_pipeline(shader_lib_ctx, src_overlap);
    }

    uint32_t offset_src0   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type));
    uint32_t offset_src1   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type));
    size_t   merged_offset = 0;
    size_t   merged_size   = 0;
    if (src_overlap) {
        const quant_tensor_webgpu_merged_binding_range merged_range =
            quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src0, src1 });
        merged_offset = merged_range.offset;
        merged_size   = merged_range.size;
        offset_src0   = quant_tensor_webgpu_tensor_merged_element_offset(src0, merged_range);
        offset_src1   = quant_tensor_webgpu_tensor_merged_element_offset(src1, merged_range);
    }

    // Build params
    std::vector<uint32_t> params = { offset_src0,
                                     offset_src1,
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     (uint32_t) dst->ne[0],
                                     (uint32_t) dst->ne[1],
                                     (uint32_t) src0->ne[0],
                                     (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) src0->ne[2],
                                     (uint32_t) src0->ne[3],
                                     (uint32_t) (src1->ne[2] / src0->ne[2]),
                                     (uint32_t) (src1->ne[3] / src0->ne[3]) };

    // Build bind group entries
    std::vector<wgpu::BindGroupEntry> entries = {};
    if (use_mmvq) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
        auto & mmvq_qq8_entry = dispatches[0].bind_group_entries[1];
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(dst), mmvq_qq8_entry.offset,
                                                            mmvq_qq8_entry.size));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst));
    } else if (src_overlap) {
        entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), merged_offset, merged_size));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    } else {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst));
    }

    // Calculate workgroup dimensions
    uint32_t       wg_x           = 1;
    uint32_t       wg_y           = 1;
    const uint32_t max_wg_per_dim = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;

    if (use_mat_vec) {
        auto * decisions = static_cast<quant_tensor_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());

        uint32_t batches       = dst->ne[2] * dst->ne[3];
        uint32_t output_groups = CEIL_DIV(dst->ne[0], decisions->outputs_per_wg);
        uint32_t total_wg      = output_groups * batches;
        compute_2d_workgroups(total_wg, max_wg_per_dim, wg_x, wg_y);
    } else {
        auto * decisions = static_cast<quant_tensor_webgpu_mul_mat_shader_decisions *>(pipeline.context.get());

        // Fast-path tiled/subgroup calculations
        uint32_t wg_m;
        uint32_t wg_n;
        if (decisions->use_subgroup_matrix) {
            uint32_t wg_m_sg_tile =
                decisions->subgroup_m * decisions->subgroup_matrix_m * ctx->global_ctx->capabilities.sg_mat_m;
            wg_m = CEIL_DIV(dst->ne[0], wg_m_sg_tile);
            uint32_t wg_n_sg_tile =
                decisions->subgroup_n * decisions->subgroup_matrix_n * ctx->global_ctx->capabilities.sg_mat_n;
            wg_n = CEIL_DIV(dst->ne[1], wg_n_sg_tile);
        } else {
            uint32_t tile_m_s = decisions->tile_m * decisions->wg_size_m;
            uint32_t tile_n_s = decisions->tile_n * decisions->wg_size_n;
            wg_m              = CEIL_DIV(dst->ne[0], tile_m_s);
            wg_n              = CEIL_DIV(dst->ne[1], tile_n_s);
        }
        uint32_t total_wg = wg_m * wg_n * dst->ne[2] * dst->ne[3];
        compute_2d_workgroups(total_wg, max_wg_per_dim, wg_x, wg_y);
    }

    dispatches.push_back({
        pipeline, std::move(params), std::move(entries), { wg_x, wg_y }
    });

    return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
}

static webgpu_encoded_op quant_tensor_webgpu_mul_mat_id_vec(webgpu_context & ctx,
                                                    quant_tensor_tensor *    src0,
                                                    quant_tensor_tensor *    src1,
                                                    quant_tensor_tensor *    src2,
                                                    quant_tensor_tensor *    dst) {
    const uint32_t param_n_expert      = (uint32_t) src0->ne[2];
    const uint32_t param_n_expert_used = (uint32_t) dst->ne[1];

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.supports_subgroups             = ctx->global_ctx->capabilities.supports_subgroups;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_mul_mat_id_vec_pipeline(shader_lib_ctx);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src2) / quant_tensor_type_size(src2->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        param_n_expert,
        param_n_expert_used,
        (uint32_t) src1->ne[1],
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), quant_tensor_webgpu_tensor_align_offset(ctx, src0),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, src0)),
        quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(src1), quant_tensor_webgpu_tensor_align_offset(ctx, src1),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, src1)),
        quant_tensor_webgpu_make_bind_group_entry(2, quant_tensor_webgpu_tensor_buf(src2), quant_tensor_webgpu_tensor_align_offset(ctx, src2),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, src2)),
        quant_tensor_webgpu_make_bind_group_entry(3, quant_tensor_webgpu_tensor_buf(dst), quant_tensor_webgpu_tensor_align_offset(ctx, dst),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, dst)),
    };

    uint32_t wg_x = 1;
    uint32_t wg_y = 1;

    auto * decisions = static_cast<quant_tensor_webgpu_mul_mat_vec_shader_decisions *>(pipeline.context.get());

    const uint32_t max_wg_per_dim = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;
    uint32_t       output_groups  = CEIL_DIV(dst->ne[0], decisions->outputs_per_wg);
    uint32_t       total_wg       = output_groups * param_n_expert_used;
    compute_2d_workgroups(total_wg, max_wg_per_dim, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

// upper bound on the number of slot tiles emitted by mul_mat_id_gather.wgsl
static uint32_t quant_tensor_webgpu_mul_mat_id_max_tiles(const quant_tensor_tensor * dst) {
    const uint32_t n_expert = (uint32_t) dst->src[0]->ne[2];
    const uint32_t n_slots  = (uint32_t) (dst->ne[1] * dst->ne[2]);  // n_expert_used * n_tokens

    return CEIL_DIV(n_slots, WEBGPU_MUL_MAT_TILE_N * WEBGPU_MUL_MAT_WG_SIZE_N) + std::min(n_expert, n_slots);
}

// tile count followed by (expert, first slot, n slots) per tile
static size_t quant_tensor_webgpu_mul_mat_id_tiles_nbytes(const quant_tensor_tensor * dst) {
    return (1 + 3 * (size_t) quant_tensor_webgpu_mul_mat_id_max_tiles(dst)) * sizeof(uint32_t);
}

static webgpu_encoded_op quant_tensor_webgpu_mul_mat_id(webgpu_context & ctx,
                                                quant_tensor_tensor *    src0,
                                                quant_tensor_tensor *    src1,
                                                quant_tensor_tensor *    src2,
                                                quant_tensor_tensor *    dst) {
    // we can use mat-vec fast path
    if (dst->ne[2] == 1) {
        return quant_tensor_webgpu_mul_mat_id_vec(ctx, src0, src1, src2, dst);
    }

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    // Get or create pipeline
    webgpu_pipeline gather_pipeline;
    webgpu_pipeline main_pipeline;

    std::vector<webgpu_dispatch_desc> dispatches;

    gather_pipeline = ctx->shader_lib->get_mul_mat_id_gather_pipeline(shader_lib_ctx);
    main_pipeline   = ctx->shader_lib->get_mul_mat_id_pipeline(shader_lib_ctx);

    const uint32_t param_n_expert      = (uint32_t) src0->ne[2];
    const uint32_t param_n_expert_used = (uint32_t) dst->ne[1];
    const uint32_t param_n_tokens      = (uint32_t) dst->ne[2];

    // params for mul_mat_id_gather.wgsl
    std::vector<uint32_t> gather_params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src2) / quant_tensor_type_size(src2->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        param_n_expert,
        param_n_expert_used,
        param_n_tokens,
        (uint32_t) (src2->nb[1] / quant_tensor_type_size(src2->type)),
        (uint32_t) dst->ne[0],
    };

    const size_t dst_offset       = quant_tensor_webgpu_tensor_offset(dst);
    const size_t ids_cache_nbytes = src2->ne[0] * src1->ne[2] * sizeof(uint32_t);
    const size_t ids_tiles_nbytes = quant_tensor_webgpu_mul_mat_id_tiles_nbytes(dst);

    const size_t ids_cache_align_offset = ROUNDUP_POW2(
        dst_offset + quant_tensor_nbytes(dst), ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);
    const size_t ids_tiles_align_offset =
        ROUNDUP_POW2(ids_cache_align_offset + ids_cache_nbytes,
                     ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);

    const size_t ids_cache_bind_size = ROUNDUP_POW2(ids_cache_nbytes, WEBGPU_STORAGE_BUF_BINDING_MULT);
    const size_t ids_tiles_bind_size = ROUNDUP_POW2(ids_tiles_nbytes, WEBGPU_STORAGE_BUF_BINDING_MULT);

    // bind group entries for mul_mat_id_gather.wgsl
    std::vector<wgpu::BindGroupEntry> gather_entries = {
        quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src2), quant_tensor_webgpu_tensor_align_offset(ctx, src2),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, src2)),
        quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(dst), ids_cache_align_offset, ids_cache_bind_size),
        quant_tensor_webgpu_make_bind_group_entry(2, quant_tensor_webgpu_tensor_buf(dst), ids_tiles_align_offset, ids_tiles_bind_size),
        quant_tensor_webgpu_make_bind_group_entry(3, quant_tensor_webgpu_tensor_buf(dst), quant_tensor_webgpu_tensor_align_offset(ctx, dst),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, dst)),
    };

    dispatches.push_back({
        gather_pipeline, std::move(gather_params), std::move(gather_entries), { 1, 1 }
    });

    // params for mul_mat_id.wgsl
    std::vector<uint32_t> main_params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        param_n_expert,
        param_n_expert_used,
        param_n_tokens,
        (uint32_t) src1->ne[1],
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
    };

    // bind group entries for mul_mat_id.wgsl
    std::vector<wgpu::BindGroupEntry> main_entries = {
        quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), quant_tensor_webgpu_tensor_align_offset(ctx, src0),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, src0)),
        quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(src1), quant_tensor_webgpu_tensor_align_offset(ctx, src1),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, src1)),
        quant_tensor_webgpu_make_bind_group_entry(2, quant_tensor_webgpu_tensor_buf(dst), quant_tensor_webgpu_tensor_align_offset(ctx, dst),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, dst)),
        quant_tensor_webgpu_make_bind_group_entry(3, quant_tensor_webgpu_tensor_buf(dst), ids_cache_align_offset, ids_cache_bind_size),
        quant_tensor_webgpu_make_bind_group_entry(4, quant_tensor_webgpu_tensor_buf(dst), ids_tiles_align_offset, ids_tiles_bind_size),
    };

    // Calculate workgroup dimensions
    uint32_t wg_x = 1;
    uint32_t wg_y = 1;

    auto * main_decisions = static_cast<quant_tensor_webgpu_mul_mat_shader_decisions *>(main_pipeline.context.get());

    // must match `TILE_N_SLOTS` of mul_mat_id_gather.wgsl
    QUANT_TENSOR_ASSERT(main_decisions->tile_n * main_decisions->wg_size_n == WEBGPU_MUL_MAT_TILE_N * WEBGPU_MUL_MAT_WG_SIZE_N);

    const uint32_t tile_m_s = main_decisions->tile_m * main_decisions->wg_size_m;
    const uint32_t wg_m     = CEIL_DIV(dst->ne[0], tile_m_s);
    const uint32_t total_wg = wg_m * quant_tensor_webgpu_mul_mat_id_max_tiles(dst);

    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

    dispatches.push_back({
        main_pipeline, std::move(main_params), std::move(main_entries), { wg_x, wg_y }
    });

    return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
}

static webgpu_encoded_op quant_tensor_webgpu_mul_mat_scale(webgpu_context & ctx, quant_tensor_tensor * dst) {
    quant_tensor_tensor *       scale = const_cast<quant_tensor_tensor *>(quant_tensor_get_src_scale(dst, 0));
    const quant_tensor_tensor * src0  = dst->src[0];
    quant_tensor_tensor *       ids   = dst->op == QUANT_TENSOR_OP_MUL_MAT_ID ? dst->src[2] : nullptr;

    QUANT_TENSOR_ASSERT(scale->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(dst->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(dst));

    const bool per_channel_expert = ids && scale->ne[0] == dst->ne[0] && scale->ne[1] == src0->ne[2];
    const bool per_expert         = ids && (quant_tensor_nelements(scale) == src0->ne[2] || per_channel_expert);
    const bool per_channel = per_expert ? per_channel_expert : scale->ne[0] == dst->ne[0] && quant_tensor_nelements(scale) > 1;

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_mul_mat_scale_pipeline(shader_lib_ctx, ids != nullptr);

    const size_t   s_ts   = quant_tensor_type_size(scale->type);
    const uint32_t n_rows = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, scale) / s_ts),
        ids ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, ids) / quant_tensor_type_size(ids->type)) : 0,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        per_channel ? (uint32_t) (scale->nb[0] / s_ts) : 0,
        per_expert ? (uint32_t) ((per_channel_expert ? scale->nb[1] : scale->nb[0]) / s_ts) : 0,
        ids ? (uint32_t) (ids->nb[0] / quant_tensor_type_size(ids->type)) : 0,
        ids ? (uint32_t) (ids->nb[1] / quant_tensor_type_size(ids->type)) : 0,
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
        n_rows,
    };

    std::vector<wgpu::BindGroupEntry> entries;
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, scale));
    if (ids) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, ids));
    }
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), dst));

    uint32_t wg_x = 1;
    uint32_t wg_y = 1;
    compute_2d_workgroups(n_rows, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_apply_mul_mat_scale(webgpu_context &  ctx,
                                                         quant_tensor_tensor *     dst,
                                                         webgpu_encoded_op op) {
    if (quant_tensor_get_src_scale(dst, 0) == nullptr) {
        return op;
    }
    webgpu_encoded_op scale_op = quant_tensor_webgpu_mul_mat_scale(ctx, dst);
    op.num_kernels += scale_op.num_kernels;
#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    op.pipeline_names.insert(op.pipeline_names.end(), scale_op.pipeline_names.begin(), scale_op.pipeline_names.end());
#endif
    return op;
}

struct quant_tensor_webgpu_flash_attn_op {
    quant_tensor_webgpu_shader_lib_context    shader_lib_ctx = {};
    std::vector<uint32_t>             params;
    std::vector<wgpu::BindGroupEntry> entries;
    size_t                            kv_bind_offset = 0;
    size_t                            kv_bind_size   = 0;
    bool                              has_mask       = false;
    bool                              has_sinks      = false;
    bool                              kv_overlap     = false;
};

static bool quant_tensor_webgpu_flash_attn_use_vec_path(const webgpu_global_context & global_ctx,
                                                const quant_tensor_tensor *           Q,
                                                const quant_tensor_tensor *           K,
                                                const quant_tensor_tensor *           V,
                                                int64_t                       n_q) {
    const size_t storage_offset_alignment = global_ctx->capabilities.limits.minStorageBufferOffsetAlignment;

    const bool k_float_vec4_aligned = (K->type != QUANT_TENSOR_TYPE_F16 && K->type != QUANT_TENSOR_TYPE_F32) ||
                                      quant_tensor_webgpu_flash_attn_float_vec4_aligned(K, storage_offset_alignment);
    const bool v_float_vec4_aligned = (V->type != QUANT_TENSOR_TYPE_F16 && V->type != QUANT_TENSOR_TYPE_F32) ||
                                      quant_tensor_webgpu_flash_attn_float_vec4_aligned(V, storage_offset_alignment);

    const uint32_t k_vec_head_align =
        quant_tensor_is_quantized(K->type) ? quant_tensor_blck_size(K->type) : QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_KV_VEC_WIDTH;
    const uint32_t v_vec_head_align =
        quant_tensor_is_quantized(V->type) ? quant_tensor_blck_size(V->type) : QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_KV_VEC_WIDTH;
    const bool kv_vec_head_dims_aligned = Q->ne[0] % k_vec_head_align == 0 && V->ne[0] % v_vec_head_align == 0;

    return global_ctx->capabilities.supports_subgroups && (n_q < QUANT_TENSOR_WEBGPU_FLASH_ATTN_VEC_MAX_SEQ_LEN) &&
           kv_vec_head_dims_aligned && k_float_vec4_aligned && v_float_vec4_aligned;
}

static quant_tensor_webgpu_flash_attn_op quant_tensor_webgpu_flash_attn_prepare(webgpu_context & ctx,
                                                                quant_tensor_tensor *    Q,
                                                                quant_tensor_tensor *    K,
                                                                quant_tensor_tensor *    V,
                                                                quant_tensor_tensor *    mask,
                                                                quant_tensor_tensor *    sinks,
                                                                quant_tensor_tensor *    dst) {
    float scale         = quant_tensor_get_op_params_f32(dst, 0);
    float max_bias      = quant_tensor_get_op_params_f32(dst, 1);
    float logit_softcap = quant_tensor_get_op_params_f32(dst, 2);
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }
    float n_head_log2 = float(1u << (uint32_t) floor(log2(Q->ne[2])));
    float m0          = powf(2.0f, -(max_bias) / n_head_log2);
    float m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    quant_tensor_webgpu_flash_attn_op op               = {};
    op.shader_lib_ctx.src0                     = Q;
    op.shader_lib_ctx.src1                     = K;
    op.shader_lib_ctx.src2                     = V;
    op.shader_lib_ctx.src3                     = mask;
    op.shader_lib_ctx.src4                     = sinks;
    op.shader_lib_ctx.dst                      = dst;
    op.shader_lib_ctx.supports_subgroups       = ctx->global_ctx->capabilities.supports_subgroups;
    op.shader_lib_ctx.supports_subgroup_matrix = ctx->global_ctx->capabilities.supports_subgroup_matrix;
    op.shader_lib_ctx.max_wg_size              = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    op.shader_lib_ctx.wg_mem_limit_bytes       = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize;
    op.shader_lib_ctx.sg_mat_m                 = ctx->global_ctx->capabilities.sg_mat_m;
    op.shader_lib_ctx.sg_mat_n                 = ctx->global_ctx->capabilities.sg_mat_n;
    op.shader_lib_ctx.sg_mat_k                 = ctx->global_ctx->capabilities.sg_mat_k;
    op.shader_lib_ctx.min_subgroup_size        = ctx->global_ctx->capabilities.min_subgroup_size;
    op.shader_lib_ctx.max_subgroup_size        = ctx->global_ctx->capabilities.max_subgroup_size;

    op.has_mask   = mask != nullptr;
    op.has_sinks  = sinks != nullptr;
    op.kv_overlap = quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, K, V);

    uint32_t offset_k = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, K) / quant_tensor_type_size(K->type));
    uint32_t offset_v = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, V) / quant_tensor_type_size(V->type));
    if (op.kv_overlap) {
        const quant_tensor_webgpu_merged_binding_range merged_range = quant_tensor_webgpu_tensor_merged_binding_range(ctx, { K, V });
        op.kv_bind_offset                                   = merged_range.offset;
        op.kv_bind_size                                     = merged_range.size;
        offset_k                                            = quant_tensor_webgpu_tensor_merged_element_offset(K, merged_range);
        offset_v                                            = quant_tensor_webgpu_tensor_merged_element_offset(V, merged_range);
    }

    op.params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, Q) / quant_tensor_type_size(Q->type)),
        offset_k,
        offset_v,
        op.has_mask ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, mask) / quant_tensor_type_size(mask->type)) : 0,
        op.has_sinks ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, sinks) / quant_tensor_type_size(sinks->type)) : 0,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) Q->ne[2],                              // number of heads
        (uint32_t) Q->ne[1],                              // sequence length (Q)
        (uint32_t) K->ne[1],                              // sequence length (K/V)
        (uint32_t) (Q->nb[1] / quant_tensor_type_size(Q->type)),  // stride (elements/blocks) of Q in dimension 1
        (uint32_t) (Q->nb[2] / quant_tensor_type_size(Q->type)),  // stride (elements/blocks) of Q in dimension 2
        (uint32_t) (Q->nb[3] / quant_tensor_type_size(Q->type)),  // stride (elements/blocks) of Q in dimension 3
        (uint32_t) (K->nb[1] / quant_tensor_type_size(K->type)),  // stride (elements/blocks) of K in dimension 1
        (uint32_t) (K->nb[2] / quant_tensor_type_size(K->type)),  // stride (elements/blocks) of K in dimension 2
        (uint32_t) (K->nb[3] / quant_tensor_type_size(K->type)),  // stride (elements/blocks) of K in dimension 3
        (uint32_t) (V->nb[1] / quant_tensor_type_size(V->type)),  // stride (elements/blocks) of V in dimension 1
        (uint32_t) (V->nb[2] / quant_tensor_type_size(V->type)),  // stride (elements/blocks) of V in dimension 2
        (uint32_t) (V->nb[3] / quant_tensor_type_size(V->type)),  // stride (elements/blocks) of V in dimension 3
        op.has_mask ? (uint32_t) (mask->nb[3] / quant_tensor_type_size(mask->type)) : 0,  // stride of mask dim 3
        op.has_mask ? (uint32_t) (mask->nb[2] / quant_tensor_type_size(mask->type)) : 0,  // stride of mask dim 2
        op.has_mask ? (uint32_t) mask->ne[2] : 1u,  // mask heads, broadcast over the Q heads
        op.has_mask ? (uint32_t) mask->ne[3] : 1u,  // mask batches, broadcast over the Q batches
        (uint32_t) (Q->ne[2] / K->ne[2]),           // repeat factor for K/V in dim 2 (MHA/MQA/GQA)
        quant_tensor_webgpu_u32_from_f32(scale),            // scale (possibly adjusted for logit softcap)
        quant_tensor_webgpu_u32_from_f32(max_bias),
        quant_tensor_webgpu_u32_from_f32(logit_softcap),
        quant_tensor_webgpu_u32_from_f32(n_head_log2),
        quant_tensor_webgpu_u32_from_f32(m0),
        quant_tensor_webgpu_u32_from_f32(m1)
    };
    op.entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, Q),
    };
    if (op.kv_overlap) {
        op.entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(K), op.kv_bind_offset, op.kv_bind_size));
    } else {
        op.entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, K));
        op.entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, V));
    }
    uint32_t binding_index = op.kv_overlap ? 2u : 3u;
    if (op.has_mask) {
        op.entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_index++, mask));
    }
    if (op.has_sinks) {
        op.entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_index++, sinks));
    }
    op.entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_index++, dst));

    return op;
}

static uint32_t quant_tensor_webgpu_flash_attn_vec_nwg(uint32_t vec_nwg_cap, uint32_t kv_tile, uint32_t seq_len_kv) {
    uint32_t       nwg     = 1u;
    const uint64_t kv_span = (uint64_t) kv_tile;
    while ((2u * nwg * kv_span) < (uint64_t) seq_len_kv && nwg < vec_nwg_cap) {
        nwg <<= 1;
    }
    return std::min(nwg, vec_nwg_cap);
}

static webgpu_encoded_op quant_tensor_webgpu_flash_attn_direct(webgpu_context & ctx, const quant_tensor_webgpu_flash_attn_op & op) {
    webgpu_pipeline pipeline    = ctx->shader_lib->get_flash_attn_pipeline(op.shader_lib_ctx, op.kv_overlap);
    auto *          decisions   = static_cast<quant_tensor_webgpu_flash_attn_decisions *>(pipeline.context.get());
    uint32_t        wg_per_head = CEIL_DIV(op.shader_lib_ctx.src0->ne[1], decisions->q_tile);
    uint32_t        wg_x        = wg_per_head * op.shader_lib_ctx.src0->ne[2] * op.shader_lib_ctx.src0->ne[3];
    return quant_tensor_backend_webgpu_build(ctx, pipeline, op.params, op.entries, wg_x);
}

static webgpu_encoded_op quant_tensor_webgpu_flash_attn_vec(webgpu_context &          ctx,
                                                    quant_tensor_tensor *             Q,
                                                    quant_tensor_tensor *             K,
                                                    quant_tensor_tensor *             V,
                                                    quant_tensor_tensor *             mask,
                                                    quant_tensor_tensor *             sinks,
                                                    quant_tensor_tensor *             dst,
                                                    quant_tensor_webgpu_flash_attn_op op) {
    webgpu_pipeline pipeline  = ctx->shader_lib->get_flash_attn_vec_pipeline(op.shader_lib_ctx, op.kv_overlap);
    auto *          decisions = static_cast<quant_tensor_webgpu_flash_attn_vec_decisions *>(pipeline.context.get());

    wgpu::Buffer blk_buf         = {};
    uint64_t     blk_size_bytes  = 0;
    uint32_t     blk_nblk0       = 0;
    uint32_t     blk_nblk1       = 0;
    uint32_t     blk_batch_count = 0;

    const uint32_t vec_nwg_cap = ctx->global_ctx->capabilities.min_subgroup_size;
    uint32_t       nwg         = quant_tensor_webgpu_flash_attn_vec_nwg(vec_nwg_cap, decisions->kv_tile, (uint32_t) K->ne[1]);
    const uint64_t nrows       = (uint64_t) Q->ne[1] * Q->ne[2] * Q->ne[3];
    const bool     use_vec_reduce = nwg > 1u;
    QUANT_TENSOR_ASSERT(nrows <= UINT32_MAX);

    uint64_t     tmp_stats_base  = 0;
    uint64_t     tmp_size_bytes  = 0;
    wgpu::Buffer tmp_buf         = {};
    uint64_t     tmp_bind_offset = 0;
    uint64_t     tmp_bind_size   = 0;
    const size_t align_bytes     = ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment;
    const size_t dst_offset      = quant_tensor_webgpu_tensor_offset(dst);
    size_t       scratch_offset  = ROUNDUP_POW2(dst_offset + quant_tensor_nbytes(dst), align_bytes);

    if (use_vec_reduce) {
        const uint64_t tmp_data_elems  = nrows * (uint64_t) V->ne[0] * nwg;
        const uint64_t tmp_stats_elems = nrows * 2u * nwg;
        tmp_stats_base                 = tmp_data_elems;
        tmp_size_bytes =
            ROUNDUP_POW2((tmp_data_elems + tmp_stats_elems) * sizeof(float), WEBGPU_STORAGE_BUF_BINDING_MULT);
        QUANT_TENSOR_ASSERT(tmp_stats_base <= UINT32_MAX);
        tmp_buf         = quant_tensor_webgpu_tensor_buf(dst);
        tmp_bind_offset = scratch_offset;
        tmp_bind_size   = tmp_size_bytes;
        scratch_offset  = ROUNDUP_POW2(scratch_offset + tmp_size_bytes, align_bytes);
    } else {
        // nwg==1 writes final dst directly in vec-split; bind tmp to a tiny non-overlapping scratch region.
        tmp_size_bytes  = WEBGPU_STORAGE_BUF_BINDING_MULT;
        tmp_buf         = quant_tensor_webgpu_tensor_buf(dst);
        tmp_bind_offset = scratch_offset;
        tmp_bind_size   = tmp_size_bytes;
        scratch_offset  = ROUNDUP_POW2(scratch_offset + tmp_size_bytes, align_bytes);
    }

    webgpu_pipeline                   blk_pipeline;
    std::vector<uint32_t>             blk_params;
    std::vector<wgpu::BindGroupEntry> blk_entries;
    if (op.has_mask) {
        blk_nblk0                   = CEIL_DIV((uint32_t) K->ne[1], decisions->kv_tile);
        blk_nblk1                   = (uint32_t) Q->ne[1];
        blk_buf                     = quant_tensor_webgpu_tensor_buf(dst);
        const uint32_t stride_mask3 = (uint32_t) (mask->nb[3] / quant_tensor_type_size(mask->type));
        const uint32_t stride_mask2 = (uint32_t) (mask->nb[2] / quant_tensor_type_size(mask->type));
        const uint32_t mask_ne2     = (uint32_t) mask->ne[2];
        blk_batch_count             = (uint32_t) (mask->ne[3] * mask_ne2);
        const uint64_t blk_elems    = (uint64_t) blk_nblk0 * blk_nblk1 * blk_batch_count;
        blk_size_bytes              = ROUNDUP_POW2(blk_elems * sizeof(uint32_t), WEBGPU_STORAGE_BUF_BINDING_MULT);
        const quant_tensor_webgpu_shader_lib_context blk_shader_ctx = op.shader_lib_ctx;
        blk_pipeline = ctx->shader_lib->get_flash_attn_blk_pipeline(blk_shader_ctx, decisions->kv_tile);

        blk_params = {
            (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, mask) / quant_tensor_type_size(mask->type)),  // offset_mask
            (uint32_t) Q->ne[1],                                                                   // seq_len_q
            (uint32_t) K->ne[1],                                                                   // seq_len_kv
            stride_mask3,                                                                          // stride_mask3
            stride_mask2,                                                                          // stride_mask2
            mask_ne2,                                                                              // mask_ne2
            blk_nblk0,                                                                             // nblk0
            blk_nblk1,                                                                             // nblk1
        };
        blk_entries = {
            quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(mask),
                                              quant_tensor_webgpu_tensor_align_offset(ctx, mask),
                                              quant_tensor_webgpu_tensor_binding_size(ctx, mask)),
            quant_tensor_webgpu_make_bind_group_entry(1, blk_buf, scratch_offset, blk_size_bytes),
        };
        scratch_offset = ROUNDUP_POW2(scratch_offset + blk_size_bytes, align_bytes);
    }

    std::vector<uint32_t> split_params = op.params;
    if (op.has_mask) {
        split_params.push_back(0u);                     // blk_base
        split_params.push_back(blk_nblk0);              // blk_nblk0
        split_params.push_back(blk_nblk1);              // blk_nblk1
    }
    split_params.push_back(0u);                         // tmp_data_base
    split_params.push_back((uint32_t) tmp_stats_base);  // tmp_stats_base
    split_params.push_back(nwg);                        // nwg

    std::vector<wgpu::BindGroupEntry> split_entries = {
        quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(Q), quant_tensor_webgpu_tensor_align_offset(ctx, Q),
                                          quant_tensor_webgpu_tensor_binding_size(ctx, Q)),
    };
    if (op.kv_overlap) {
        split_entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(K), op.kv_bind_offset, op.kv_bind_size));
    } else {
        split_entries.push_back(quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(K),
                                                                  quant_tensor_webgpu_tensor_align_offset(ctx, K),
                                                                  quant_tensor_webgpu_tensor_binding_size(ctx, K)));
        split_entries.push_back(quant_tensor_webgpu_make_bind_group_entry(2, quant_tensor_webgpu_tensor_buf(V),
                                                                  quant_tensor_webgpu_tensor_align_offset(ctx, V),
                                                                  quant_tensor_webgpu_tensor_binding_size(ctx, V)));
    }
    uint32_t split_binding_index = op.kv_overlap ? 2u : 3u;
    if (op.has_mask) {
        split_entries.push_back(quant_tensor_webgpu_make_bind_group_entry(split_binding_index++, quant_tensor_webgpu_tensor_buf(mask),
                                                                  quant_tensor_webgpu_tensor_align_offset(ctx, mask),
                                                                  quant_tensor_webgpu_tensor_binding_size(ctx, mask)));
    }
    if (op.has_sinks) {
        split_entries.push_back(quant_tensor_webgpu_make_bind_group_entry(split_binding_index++, quant_tensor_webgpu_tensor_buf(sinks),
                                                                  quant_tensor_webgpu_tensor_align_offset(ctx, sinks),
                                                                  quant_tensor_webgpu_tensor_binding_size(ctx, sinks)));
    }
    if (op.has_mask) {
        split_entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(split_binding_index++, blk_buf, blk_entries[1].offset, blk_size_bytes));
    }
    split_entries.push_back(
        quant_tensor_webgpu_make_bind_group_entry(split_binding_index++, tmp_buf, tmp_bind_offset, tmp_bind_size));
    split_entries.push_back(quant_tensor_webgpu_make_bind_group_entry(split_binding_index++, quant_tensor_webgpu_tensor_buf(dst),
                                                              quant_tensor_webgpu_tensor_align_offset(ctx, dst),
                                                              quant_tensor_webgpu_tensor_binding_size(ctx, dst)));

    webgpu_pipeline                   reduce_pipeline;
    std::vector<uint32_t>             reduce_params;
    std::vector<wgpu::BindGroupEntry> reduce_entries;
    if (use_vec_reduce) {
        const uint32_t reduce_sg_size = ctx->global_ctx->capabilities.max_subgroup_size;
        const uint32_t reduce_wg_size = std::max(
            reduce_sg_size,
            (uint32_t) std::min<uint64_t>((uint64_t) nwg * reduce_sg_size,
                                          ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup));
        quant_tensor_webgpu_shader_lib_context reduce_shader_ctx = op.shader_lib_ctx;
        reduce_shader_ctx.max_wg_size                    = reduce_wg_size;
        reduce_pipeline = ctx->shader_lib->get_flash_attn_vec_reduce_pipeline(reduce_shader_ctx);

        reduce_params = {
            (uint32_t) nrows,                                                                    // nrows
            (uint32_t) Q->ne[1],                                                                 // seq_len_q
            (uint32_t) Q->ne[2],                                                                 // n_heads
            (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),  // offset_dst
            nwg,                                                                                 // nwg
            0u,                                                                                  // tmp_data_base
            (uint32_t) tmp_stats_base,                                                           // tmp_stats_base
        };

        reduce_entries = {
            quant_tensor_webgpu_make_bind_group_entry(0, tmp_buf, tmp_bind_offset, tmp_size_bytes),
            quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(dst), quant_tensor_webgpu_tensor_align_offset(ctx, dst),
                                              quant_tensor_webgpu_tensor_binding_size(ctx, dst)),
        };
    }

    uint32_t       wg_x           = Q->ne[1] * Q->ne[2] * Q->ne[3];
    const uint64_t split_wg_total = (uint64_t) wg_x * nwg;
    QUANT_TENSOR_ASSERT(split_wg_total <= UINT32_MAX);

    std::vector<webgpu_dispatch_desc> dispatches;

    if (op.has_mask) {
        dispatches.push_back({
            blk_pipeline, std::move(blk_params), std::move(blk_entries), { blk_nblk0, blk_nblk1 * blk_batch_count }
        });
    }
    dispatches.push_back({
        pipeline, std::move(split_params), std::move(split_entries), { (uint32_t) split_wg_total, 1u }
    });
    if (use_vec_reduce) {
        dispatches.push_back({
            reduce_pipeline, std::move(reduce_params), std::move(reduce_entries), { (uint32_t) nrows, 1u }
        });
    }

    return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
}

static webgpu_encoded_op quant_tensor_webgpu_flash_attn(webgpu_context & ctx,
                                                quant_tensor_tensor *    Q,
                                                quant_tensor_tensor *    K,
                                                quant_tensor_tensor *    V,
                                                quant_tensor_tensor *    mask,
                                                quant_tensor_tensor *    sinks,
                                                quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_flash_attn_op op = quant_tensor_webgpu_flash_attn_prepare(ctx, Q, K, V, mask, sinks, dst);
    if (quant_tensor_webgpu_flash_attn_use_vec_path(ctx->global_ctx, Q, K, V, Q->ne[1])) {
        return quant_tensor_webgpu_flash_attn_vec(ctx, Q, K, V, mask, sinks, dst, std::move(op));
    }
    return quant_tensor_webgpu_flash_attn_direct(ctx, op);
}

static webgpu_encoded_op quant_tensor_webgpu_unary_op(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    bool is_unary = dst->op == QUANT_TENSOR_OP_UNARY;

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.src1                           = nullptr;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_unary_pipeline(shader_lib_ctx);

    auto *     decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());
    const bool inplace   = decisions->inplace;

    uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    std::vector<uint32_t> params = { ne,
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (src->nb[0] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
                                     (uint32_t) src->ne[0],
                                     (uint32_t) src->ne[1],
                                     (uint32_t) src->ne[2] };

    quant_tensor_tensor * effective_src = src;
    if (is_unary) {
        quant_tensor_unary_op unary_op = quant_tensor_get_unary_op(dst);
        switch (unary_op) {
            case QUANT_TENSOR_UNARY_OP_XIELU:
                {
                    // Get float parameters and reinterpret their bit patterns as uint32_t
                    // for passing through the params buffer
                    float alpha_n = quant_tensor_get_op_params_f32(dst, 1);
                    float alpha_p = quant_tensor_get_op_params_f32(dst, 2);
                    float beta    = quant_tensor_get_op_params_f32(dst, 3);
                    float eps     = quant_tensor_get_op_params_f32(dst, 4);
                    params.push_back(quant_tensor_webgpu_u32_from_f32(alpha_n));
                    params.push_back(quant_tensor_webgpu_u32_from_f32(alpha_p));
                    params.push_back(quant_tensor_webgpu_u32_from_f32(beta));
                    params.push_back(quant_tensor_webgpu_u32_from_f32(eps));
                    break;
                }
            default:
                break;
        }
    } else if (dst->op == QUANT_TENSOR_OP_CLAMP) {
        float clamp_min = quant_tensor_get_op_params_f32(dst, 0);
        float clamp_max = quant_tensor_get_op_params_f32(dst, 1);
        params.push_back(quant_tensor_webgpu_u32_from_f32(clamp_min));
        params.push_back(quant_tensor_webgpu_u32_from_f32(clamp_max));
    } else if (dst->op == QUANT_TENSOR_OP_FILL) {
        float fill_val = quant_tensor_get_op_params_f32(dst, 0);
        params.push_back(quant_tensor_webgpu_u32_from_f32(fill_val));
        effective_src = dst;  // fill simply fills dst
    }

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, effective_src),
    };
    if (!inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_binary_op(webgpu_context & ctx,
                                               quant_tensor_tensor *    src0,
                                               quant_tensor_tensor *    src1,
                                               quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    const bool      src_overlap = quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src0, src1);
    webgpu_pipeline pipeline    = ctx->shader_lib->get_binary_pipeline(shader_lib_ctx, src_overlap);
    auto *          decisions   = static_cast<quant_tensor_webgpu_binary_shader_decisions *>(pipeline.context.get());

    uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    size_t src0_webgpu_tensor_align_offset = quant_tensor_webgpu_tensor_align_offset(ctx, src0);
    size_t src1_webgpu_tensor_align_offset = quant_tensor_webgpu_tensor_align_offset(ctx, src1);

    uint32_t offset_src0   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type));
    uint32_t offset_src1   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type));
    size_t   merged_offset = 0;
    size_t   merged_size   = 0;
    if (decisions->src_overlap) {
        const quant_tensor_webgpu_merged_binding_range merged_range =
            quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src0, src1 });
        merged_offset = merged_range.offset;
        merged_size   = merged_range.size;
        offset_src0   = quant_tensor_webgpu_tensor_merged_element_offset(src0, merged_range);
        offset_src1   = quant_tensor_webgpu_tensor_merged_element_offset(src1, merged_range);
    }

    std::vector<uint32_t> params = {
        ne,
        offset_src0,
        offset_src1,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src0->nb[0] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[0] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),
        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        (uint32_t) src0->ne[2],
        (uint32_t) src1->ne[0],
        (uint32_t) src1->ne[1],
        (uint32_t) src1->ne[2],
        (uint32_t) src1->ne[3],
    };

    std::vector<wgpu::BindGroupEntry> entries;

    if (decisions->src_overlap) {
        entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), merged_offset, merged_size));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    } else {
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0),
                                                            src0_webgpu_tensor_align_offset,
                                                            quant_tensor_webgpu_tensor_binding_size(ctx, src0)));
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(src1),
                                                            src1_webgpu_tensor_align_offset,
                                                            quant_tensor_webgpu_tensor_binding_size(ctx, src1)));
        if (!decisions->inplace && !decisions->overlap) {
            entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst));
        }
    }

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_add_id(webgpu_context & ctx,
                                            quant_tensor_tensor *    src0,
                                            quant_tensor_tensor *    src1,
                                            quant_tensor_tensor *    src2,
                                            quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_add_id_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src2) / quant_tensor_type_size(src2->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
        (uint32_t) (src2->nb[0] / quant_tensor_type_size(src2->type)),
        (uint32_t) (src2->nb[1] / quant_tensor_type_size(src2->type)),
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
    };

    std::vector<wgpu::BindGroupEntry> entries;

    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1));
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, src2));

    if (!decisions->inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 3, dst));
    }

    uint32_t       wg_x           = 1;
    uint32_t       wg_y           = 1;
    uint32_t       total_wg       = quant_tensor_nrows(dst);
    const uint32_t max_wg_per_dim = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;
    compute_2d_workgroups(total_wg, max_wg_per_dim, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_concat(webgpu_context & ctx,
                                            quant_tensor_tensor *    src0,
                                            quant_tensor_tensor *    src1,
                                            quant_tensor_tensor *    dst) {
    uint32_t ne  = (uint32_t) quant_tensor_nelements(dst);
    uint32_t dim = (uint32_t) dst->op_params[0];
    if (quant_tensor_nbytes(src0) == 0 && quant_tensor_nbytes(src1) == 0) {
        return {};
    }

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    const bool      src_overlap = quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src0, src1) ||
                                  quant_tensor_nbytes(src0) == 0 || quant_tensor_nbytes(src1) == 0;
    webgpu_pipeline pipeline    = ctx->shader_lib->get_concat_pipeline(shader_lib_ctx, src_overlap);
    auto *          decisions   = static_cast<quant_tensor_webgpu_binary_shader_decisions *>(pipeline.context.get());

    uint32_t offset_src0   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type));
    uint32_t offset_src1   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type));
    size_t   merged_offset = 0;
    size_t   merged_size   = 0;
    if (decisions->src_overlap) {
        if (quant_tensor_nbytes(src0) == 0) {
            merged_offset = quant_tensor_webgpu_tensor_align_offset(ctx, src1);
            merged_size   = quant_tensor_webgpu_tensor_binding_size(ctx, src1);
            offset_src0   = 0;
            offset_src1   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type));
        } else if (quant_tensor_nbytes(src1) == 0) {
            merged_offset = quant_tensor_webgpu_tensor_align_offset(ctx, src0);
            merged_size   = quant_tensor_webgpu_tensor_binding_size(ctx, src0);
            offset_src0   = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type));
            offset_src1   = 0;
        } else {
            const quant_tensor_webgpu_merged_binding_range merged_range =
                quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src0, src1 });
            merged_offset = merged_range.offset;
            merged_size   = merged_range.size;
            offset_src0   = quant_tensor_webgpu_tensor_merged_element_offset(src0, merged_range);
            offset_src1   = quant_tensor_webgpu_tensor_merged_element_offset(src1, merged_range);
        }
    }

    std::vector<uint32_t> params = { ne,
                                     offset_src0,
                                     offset_src1,
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (src0->nb[0] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src1->nb[0] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)),
                                     (uint32_t) dst->ne[0],
                                     (uint32_t) dst->ne[1],
                                     (uint32_t) dst->ne[2],
                                     dim,
                                     (uint32_t) src0->ne[dim] };

    std::vector<wgpu::BindGroupEntry> entries = {};
    if (decisions->src_overlap) {
        entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), merged_offset, merged_size));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    } else {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_repeat(webgpu_context & ctx, quant_tensor_tensor * src0, quant_tensor_tensor * dst) {
    uint32_t ne = (uint32_t) quant_tensor_nelements(dst);

    std::vector<uint32_t> params = { ne,
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) /
                                                 quant_tensor_type_size(src0->type)),
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (src0->nb[0] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
                                     (uint32_t) (src0->ne[0]),
                                     (uint32_t) (src0->ne[1]),
                                     (uint32_t) (src0->ne[2]),
                                     (uint32_t) (src0->ne[3]),
                                     (uint32_t) (dst->ne[0]),
                                     (uint32_t) (dst->ne[1]),
                                     (uint32_t) (dst->ne[2]) };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_repeat_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(ne, decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static std::optional<webgpu_encoded_op> quant_tensor_webgpu_rms_norm_mul(webgpu_context & ctx,
                                                                 quant_tensor_tensor *    rn_src,
                                                                 quant_tensor_tensor *    rn_dst,
                                                                 quant_tensor_tensor *    mul_src0,
                                                                 quant_tensor_tensor *    mul_src1,
                                                                 quant_tensor_tensor *    dst) {
    quant_tensor_tensor * mul_src;

    if (quant_tensor_webgpu_tensor_equal(rn_dst, mul_src0)) {
        mul_src = mul_src1;
    } else if (quant_tensor_webgpu_tensor_equal(rn_dst, mul_src1)) {
        mul_src = mul_src0;
    } else {
        QUANT_TENSOR_ABORT("rms_norm must be equal to the one of mul_src0 and mul_src1");
    }

    uint32_t offset_rn_src = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, rn_src) / quant_tensor_type_size(rn_src->type));
    uint32_t offset_mul_src =
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, mul_src) / quant_tensor_type_size(mul_src->type));
    size_t merged_offset = 0;
    size_t merged_size   = 0;

    std::vector<uint32_t> params = {
        offset_rn_src,
        offset_mul_src,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (rn_src->nb[1] / quant_tensor_type_size(rn_src->type)),
        (uint32_t) (rn_src->nb[2] / quant_tensor_type_size(rn_src->type)),
        (uint32_t) (rn_src->nb[3] / quant_tensor_type_size(rn_src->type)),
        (uint32_t) (mul_src->nb[1] / quant_tensor_type_size(mul_src->type)),
        (uint32_t) (mul_src->nb[2] / quant_tensor_type_size(mul_src->type)),
        (uint32_t) (mul_src->nb[3] / quant_tensor_type_size(mul_src->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) mul_src->ne[0],
        (uint32_t) mul_src->ne[1],
        (uint32_t) mul_src->ne[2],
        (uint32_t) mul_src->ne[3],
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
        (uint32_t) dst->ne[3],
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(rn_dst, 0))  // epsilon, treated as f32 in the shader
    };

    std::vector<wgpu::BindGroupEntry> entries;

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = rn_src;
    shader_lib_ctx.src1                           = mul_src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    const bool      src_overlap = quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, rn_src, mul_src);
    webgpu_pipeline pipeline    = ctx->shader_lib->get_rms_norm_mul_pipeline(shader_lib_ctx, src_overlap);
    auto *          decisions   = static_cast<quant_tensor_webgpu_rms_norm_mul_shader_decisions *>(pipeline.context.get());

    if (decisions->src_overlap) {
        const quant_tensor_webgpu_merged_binding_range merged_range =
            quant_tensor_webgpu_tensor_merged_binding_range(ctx, { rn_src, mul_src });
        merged_offset  = merged_range.offset;
        merged_size    = merged_range.size;
        offset_rn_src  = quant_tensor_webgpu_tensor_merged_element_offset(rn_src, merged_range);
        offset_mul_src = quant_tensor_webgpu_tensor_merged_element_offset(mul_src, merged_range);
        params[0]      = offset_rn_src;
        params[1]      = offset_mul_src;
    }

    if (decisions->inplace || decisions->overlap) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, rn_src));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, mul_src));
    } else if (decisions->src_overlap) {
        entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(rn_src), merged_offset, merged_size));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    } else {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, rn_src));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, mul_src));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    compute_2d_workgroups(quant_tensor_nrows(dst), ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x,
                          wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_group_norm(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    const size_t          src_type_size = quant_tensor_type_size(src->type);
    const size_t          dst_type_size = quant_tensor_type_size(dst->type);
    const uint32_t        num_groups    = (uint32_t) quant_tensor_get_op_params_i32(dst, 0);
    std::vector<uint32_t> params        = {
        (uint32_t) src->ne[0],
        (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) src->ne[3],
        num_groups,
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 1)),
        (uint32_t) (src->nb[1] / src_type_size),
        (uint32_t) (src->nb[0] / src_type_size),
        (uint32_t) (src->nb[2] / src_type_size),
        (uint32_t) (src->nb[3] / src_type_size),
        (uint32_t) (dst->nb[1] / dst_type_size),
        (uint32_t) (dst->nb[0] / dst_type_size),
        (uint32_t) (dst->nb[2] / dst_type_size),
        (uint32_t) (dst->nb[3] / dst_type_size),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / src_type_size),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / dst_type_size),
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    webgpu_pipeline pipeline   = ctx->shader_lib->get_group_norm_pipeline(shader_lib_ctx);
    auto *          decisions  = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src) };
    if (!decisions->inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    }
    uint32_t wg_x;
    uint32_t wg_y;
    compute_2d_workgroups(num_groups * (uint32_t) src->ne[3],
                          ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_row_norm(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) src->ne[0],
        (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        (uint32_t) src->ne[3],
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 0))  // epsilon, treated as f32 in the shader
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_row_norm_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src) };
    if (!decisions->inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    compute_2d_workgroups(quant_tensor_nrows(src), ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x,
                          wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_rope(webgpu_context & ctx,
                                          quant_tensor_tensor *    src0,
                                          quant_tensor_tensor *    src1,
                                          quant_tensor_tensor *    src2,
                                          quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_rope_pipeline(shader_lib_ctx);

    auto * decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    const bool inplace         = decisions->inplace;
    const int  has_freq_factor = (src2 != nullptr);

    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    memcpy(&freq_base, (int32_t *) dst->op_params + 5, sizeof(float));
    memcpy(&freq_scale, (int32_t *) dst->op_params + 6, sizeof(float));
    memcpy(&ext_factor, (int32_t *) dst->op_params + 7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params + 8, sizeof(float));
    memcpy(&beta_fast, (int32_t *) dst->op_params + 9, sizeof(float));
    memcpy(&beta_slow, (int32_t *) dst->op_params + 10, sizeof(float));

    int sections[4];
    memcpy(sections, (int32_t *) dst->op_params + 11, 4 * sizeof(int));

    float theta_scale = powf(freq_base, -2.0f / n_dims);

    float corr_dims[2];
    quant_tensor_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, quant_tensor_rope_get_truncate(dst),
                             corr_dims);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)),
        src2 != nullptr ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src2) / quant_tensor_type_size(src2->type)) : 0,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) quant_tensor_nelements(src0) / 2,
        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        (uint32_t) src0->ne[2],
        (uint32_t) n_dims,
        (uint32_t) mode,
        quant_tensor_webgpu_u32_from_f32(theta_scale),
        quant_tensor_webgpu_u32_from_f32(attn_factor),
        quant_tensor_webgpu_u32_from_f32(freq_scale),
        quant_tensor_webgpu_u32_from_f32(ext_factor),
        quant_tensor_webgpu_u32_from_f32(corr_dims[0]),
        quant_tensor_webgpu_u32_from_f32(corr_dims[1]),
        (uint32_t) sections[0],
        (uint32_t) sections[1],
        (uint32_t) sections[2],
        (uint32_t) sections[3],
        (uint32_t) n_offs
    };

    std::vector<wgpu::BindGroupEntry> entries     = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0),
                                                      quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1) };
    uint32_t                          dst_binding = 2;
    if (has_freq_factor) {
        dst_binding = 3;
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 2, src2));
    }
    if (!inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, dst_binding, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_glu(webgpu_context & ctx,
                                         quant_tensor_tensor *    src0,
                                         quant_tensor_tensor *    src1,
                                         quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    const bool      src_overlap = src1 != nullptr && quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src0, src1);
    webgpu_pipeline pipeline    = ctx->shader_lib->get_glu_pipeline(shader_lib_ctx, src_overlap);

    auto * decisions = static_cast<quant_tensor_webgpu_glu_shader_decisions *>(pipeline.context.get());

    const int split = (src1 != nullptr);

    uint32_t offset_src0 = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type));
    uint32_t offset_src1 =
        src1 != nullptr ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)) : 0;
    size_t merged_offset = 0;
    size_t merged_size   = 0;
    if (decisions->src_overlap) {
        const quant_tensor_webgpu_merged_binding_range merged_range =
            quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src0, src1 });
        merged_offset = merged_range.offset;
        merged_size   = merged_range.size;
        offset_src0   = quant_tensor_webgpu_tensor_merged_element_offset(src0, merged_range);
        offset_src1   = quant_tensor_webgpu_tensor_merged_element_offset(src1, merged_range);
    }

    std::vector<uint32_t> params = {
        offset_src0,
        offset_src1,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
        src1 != nullptr ? (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)) :
                          (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        src1 != nullptr ? (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)) :
                          (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        src1 != nullptr ? (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)) :
                          (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) quant_tensor_nelements(dst),
        (uint32_t) dst->ne[0],
        (uint32_t) dst->ne[1],
        (uint32_t) dst->ne[2],
        (uint32_t) ((int32_t *) dst->op_params)[1],                // swapped
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 2)),  // alpha, for swiglu_oai
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 3)),  // limit
    };

    std::vector<wgpu::BindGroupEntry> entries;
    uint32_t                          dst_binding = 1;
    if (decisions->src_overlap) {
        entries.push_back(
            quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), merged_offset, merged_size));
    } else {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
    }
    if (split && !decisions->src_overlap) {
        dst_binding = 2;
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1));
    }
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, dst_binding, dst));

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_scale(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.src1                           = nullptr;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_scale_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    // params unchanged
    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
        (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) quant_tensor_nelements(dst),
        (uint32_t) src->ne[0],
        (uint32_t) src->ne[1],
        (uint32_t) src->ne[2],
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 0)),  // scale
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 1))   // bias
    };

    // bindgroups unchanged
    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src) };

    if (!decisions->inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV(quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_soft_max(webgpu_context & ctx,
                                              quant_tensor_tensor *    src0,
                                              quant_tensor_tensor *    src1,
                                              quant_tensor_tensor *    src2,
                                              quant_tensor_tensor *    dst) {
    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src0;
    shader_lib_ctx.src1                           = src1;
    shader_lib_ctx.src2                           = src2;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_soft_max_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    const bool inplace     = decisions->inplace;
    const int  has_mask    = (src1 != nullptr);
    const int  has_sink    = (src2 != nullptr);
    float      max_bias    = quant_tensor_get_op_params_f32(dst, 1);
    float      n_head_log2 = float(1u << (uint32_t) floor(log2(src0->ne[2])));
    float      m0          = powf(2.0f, -(max_bias) / n_head_log2);
    float      m1          = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    std::vector<uint32_t> params = {
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src0) / quant_tensor_type_size(src0->type)),
        has_mask ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src1) / quant_tensor_type_size(src1->type)) : 0,
        has_sink ? (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src2) / quant_tensor_type_size(src2->type)) : 0,
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
        (uint32_t) (src0->nb[1] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[2] / quant_tensor_type_size(src0->type)),
        (uint32_t) (src0->nb[3] / quant_tensor_type_size(src0->type)),
        has_mask ? (uint32_t) (src1->nb[1] / quant_tensor_type_size(src1->type)) : 0,
        has_mask ? (uint32_t) (src1->nb[2] / quant_tensor_type_size(src1->type)) : 0,
        has_mask ? (uint32_t) (src1->nb[3] / quant_tensor_type_size(src1->type)) : 0,
        (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
        (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),
        (uint32_t) src0->ne[0],
        (uint32_t) src0->ne[1],
        (uint32_t) src0->ne[2],
        has_mask ? (uint32_t) src1->ne[2] : 0,
        has_mask ? (uint32_t) src1->ne[3] : 0,
        quant_tensor_webgpu_u32_from_f32(quant_tensor_get_op_params_f32(dst, 0)),  // scale
        quant_tensor_webgpu_u32_from_f32(max_bias),
        quant_tensor_webgpu_u32_from_f32(n_head_log2),
        quant_tensor_webgpu_u32_from_f32(m0),
        quant_tensor_webgpu_u32_from_f32(m1),
        (uint32_t) quant_tensor_nrows(dst)
    };

    std::vector<wgpu::BindGroupEntry> entries     = { quant_tensor_webgpu_make_bind_group_entry(
        0, quant_tensor_webgpu_tensor_buf(src0), quant_tensor_webgpu_tensor_align_offset(ctx, src0),
        quant_tensor_webgpu_tensor_binding_size(ctx, src0)) };
    uint32_t                          binding_num = 1;
    if (has_mask) {
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(binding_num, quant_tensor_webgpu_tensor_buf(src1),
                                                            quant_tensor_webgpu_tensor_align_offset(ctx, src1),
                                                            quant_tensor_webgpu_tensor_binding_size(ctx, src1)));
        binding_num++;
    }
    if (has_sink) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num, src2));
        binding_num++;
    }
    if (!inplace) {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, binding_num, dst));
    }

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = quant_tensor_nrows(dst);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_argmax(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    std::vector<uint32_t> params = { (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     (uint32_t) src->ne[0] };

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst) };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_argmax_pipeline(shader_lib_ctx);
    uint32_t        wg_x     = quant_tensor_nelements(dst);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x);
}

static webgpu_encoded_op quant_tensor_webgpu_count_equal(webgpu_context & ctx,
                                                 quant_tensor_tensor *    src0,
                                                 quant_tensor_tensor *    src1,
                                                 quant_tensor_tensor *    dst) {
    const uint32_t                    ne         = quant_tensor_nelements(src0);
    const uint32_t                    offset_dst = quant_tensor_webgpu_tensor_misalignment(ctx, dst);
    std::vector<webgpu_dispatch_desc> dispatches;
    // Reset both words of the I64 result before accumulating partial counts.
    dispatches.push_back({
        ctx->global_ctx->memset_pipeline,
        { offset_dst, sizeof(int64_t), 0 },
        { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, dst) },
        { 1, 1 }
    });

    if (ne == 0) {
        return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
    }

    const bool      src_overlap = quant_tensor_webgpu_tensor_binding_overlap(ctx->global_ctx, src0, src1);
    webgpu_pipeline pipeline    = ctx->shader_lib->get_count_equal_pipeline(src_overlap);

    uint32_t                          offset_src0 = quant_tensor_webgpu_tensor_misalignment(ctx, src0) / sizeof(int32_t);
    uint32_t                          offset_src1 = quant_tensor_webgpu_tensor_misalignment(ctx, src1) / sizeof(int32_t);
    std::vector<wgpu::BindGroupEntry> entries;
    if (src_overlap) {
        const quant_tensor_webgpu_merged_binding_range range = quant_tensor_webgpu_tensor_merged_binding_range(ctx, { src0, src1 });
        offset_src0                                  = quant_tensor_webgpu_tensor_merged_element_offset(src0, range);
        offset_src1                                  = quant_tensor_webgpu_tensor_merged_element_offset(src1, range);
        entries.push_back(quant_tensor_webgpu_make_bind_group_entry(0, quant_tensor_webgpu_tensor_buf(src0), range.offset, range.size));
    } else {
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src0));
        entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, src1));
    }
    entries.push_back(quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, entries.size(), dst));
    std::vector<uint32_t> params = { offset_src0, offset_src1, offset_dst / (uint32_t) sizeof(uint32_t), ne };
    uint32_t              wg_x;
    uint32_t              wg_y;
    const uint32_t        total_wg = CEIL_DIV(ne, QUANT_TENSOR_WEBGPU_COUNT_EQUAL_WG_SIZE);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    dispatches.push_back({
        pipeline, std::move(params), std::move(entries), { wg_x, wg_y }
    });
    return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
}

static webgpu_encoded_op quant_tensor_webgpu_argsort(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    bool is_top_k = dst->op == QUANT_TENSOR_OP_TOP_K;

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.src1                           = nullptr;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size        = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    shader_lib_ctx.wg_mem_limit_bytes = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupStorageSize;

    webgpu_pipeline argsort_pipeline = ctx->shader_lib->get_argsort_pipeline(shader_lib_ctx);
    auto * argsort_decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(argsort_pipeline.context.get());

    webgpu_pipeline argsort_merge_pipeline = ctx->shader_lib->get_argsort_merge_pipeline(shader_lib_ctx);

    const uint32_t src_ne0 = (uint32_t) src->ne[0];
    const uint32_t nrows   = (uint32_t) quant_tensor_nrows(src);
    const uint32_t npr     = CEIL_DIV(src_ne0, argsort_decisions->wg_size);
    const uint32_t block_size =
        is_top_k ? std::min(argsort_decisions->wg_size, (uint32_t) dst->ne[0]) : argsort_decisions->wg_size;
    uint32_t out_ne0 = src_ne0;
    if (is_top_k) {
        if (npr > 1) {
            const uint32_t last_tile = src_ne0 - (npr - 1) * argsort_decisions->wg_size;
            out_ne0                  = (npr - 1) * block_size + std::min(last_tile, block_size);
        } else {
            out_ne0 = block_size;
        }
    }

    uint32_t merge_len    = block_size;
    uint32_t merge_passes = 0;
    while (merge_len < out_ne0) {
        merge_len <<= 1;
        merge_passes++;
    }

    const bool start_in_tmp = (merge_passes % 2) == 1;

    const size_t dst_offset = quant_tensor_webgpu_tensor_offset(dst);
    const size_t idx_nbytes = out_ne0 * quant_tensor_nrows(dst) * sizeof(int32_t);
    const size_t tmp_offset =
        ROUNDUP_POW2(dst_offset + idx_nbytes, ctx->global_ctx->capabilities.limits.minStorageBufferOffsetAlignment);
    const size_t tmp_binding_size = ROUNDUP_POW2(idx_nbytes, WEBGPU_STORAGE_BUF_BINDING_MULT);
    const size_t dst_binding_size =
        ROUNDUP_POW2(idx_nbytes + quant_tensor_webgpu_tensor_misalignment(ctx, dst), WEBGPU_STORAGE_BUF_BINDING_MULT);

    const uint32_t offset_src  = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type));
    const uint32_t offset_dst  = (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type));
    const uint32_t offset_tmp  = 0;
    const uint32_t stride_src1 = (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type));
    const uint32_t stride_src2 = (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type));
    const uint32_t stride_src3 = (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type));
    const uint32_t stride_idx1 = out_ne0;
    const uint32_t stride_idx2 = out_ne0 * (uint32_t) dst->ne[1];
    const uint32_t stride_idx3 = stride_idx2 * (uint32_t) dst->ne[2];

    std::vector<webgpu_dispatch_desc> dispatches;

    const uint32_t init_offset       = start_in_tmp ? offset_tmp : offset_dst;
    const size_t   init_align_offset = start_in_tmp ? tmp_offset : quant_tensor_webgpu_tensor_align_offset(ctx, dst);
    const size_t   init_binding_size = start_in_tmp ? tmp_binding_size : dst_binding_size;

    std::vector<uint32_t> init_params = {
        offset_src,  init_offset, stride_src1, stride_src2,           stride_src3,           stride_idx1,
        stride_idx2, stride_idx3, src_ne0,     (uint32_t) src->ne[1], (uint32_t) src->ne[2], out_ne0,
        block_size,  npr,         nrows
    };

    uint32_t       wg_x_init;
    uint32_t       wg_y_init;
    const uint32_t total_wg_init  = npr * nrows;
    const uint32_t max_wg_per_dim = ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;
    compute_2d_workgroups(total_wg_init, max_wg_per_dim, wg_x_init, wg_y_init);

    std::vector<wgpu::BindGroupEntry> init_entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
        quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(dst), init_align_offset, init_binding_size)
    };

    dispatches.push_back({
        argsort_pipeline, std::move(init_params), std::move(init_entries), { wg_x_init, wg_y_init }
    });

    if (merge_passes == 0) {
        return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
    }

    bool     in_is_tmp = start_in_tmp;
    uint32_t len       = block_size;
    while (len < out_ne0) {
        const uint32_t nm = CEIL_DIV(out_ne0, 2 * len);

        const bool     out_is_tmp  = !in_is_tmp;
        const uint32_t offset_in   = in_is_tmp ? offset_tmp : offset_dst;
        const uint32_t offset_out  = out_is_tmp ? offset_tmp : offset_dst;
        const size_t   align_in    = in_is_tmp ? tmp_offset : quant_tensor_webgpu_tensor_align_offset(ctx, dst);
        const size_t   align_out   = out_is_tmp ? tmp_offset : quant_tensor_webgpu_tensor_align_offset(ctx, dst);
        const size_t   size_in     = in_is_tmp ? tmp_binding_size : dst_binding_size;
        const size_t   size_out    = out_is_tmp ? tmp_binding_size : dst_binding_size;
        const uint32_t top_k_out   = (is_top_k && nm == 1) ? (uint32_t) dst->ne[0] : out_ne0;
        const uint32_t stride_out1 = top_k_out;
        const uint32_t stride_out2 = top_k_out * (uint32_t) dst->ne[1];
        const uint32_t stride_out3 = stride_out2 * (uint32_t) dst->ne[2];

        std::vector<uint32_t> merge_params = { offset_src,
                                               offset_in,
                                               offset_out,
                                               stride_src1,
                                               stride_src2,
                                               stride_src3,
                                               stride_idx1,
                                               stride_idx2,
                                               stride_idx3,
                                               stride_out1,
                                               stride_out2,
                                               stride_out3,
                                               out_ne0,
                                               (uint32_t) src->ne[1],
                                               (uint32_t) src->ne[2],
                                               top_k_out,
                                               len,
                                               nm,
                                               nrows };

        std::vector<wgpu::BindGroupEntry> merge_entries = {
            quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
            quant_tensor_webgpu_make_bind_group_entry(1, quant_tensor_webgpu_tensor_buf(dst), align_in, size_in),
            quant_tensor_webgpu_make_bind_group_entry(2, quant_tensor_webgpu_tensor_buf(dst), align_out, size_out)
        };

        uint32_t       wg_x_merge;
        uint32_t       wg_y_merge;
        const uint32_t total_wg_merge = nm * nrows;
        compute_2d_workgroups(total_wg_merge, max_wg_per_dim, wg_x_merge, wg_y_merge);

        dispatches.push_back({
            argsort_merge_pipeline, std::move(merge_params), std::move(merge_entries), { wg_x_merge, wg_y_merge }
        });

        len <<= 1;
        in_is_tmp = !in_is_tmp;
    }

    return quant_tensor_backend_webgpu_build_multi(ctx, dispatches);
}

static webgpu_encoded_op quant_tensor_webgpu_cumsum(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    std::vector<uint32_t> params = { (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
                                     (uint32_t) src->ne[0],
                                     (uint32_t) src->ne[1],
                                     (uint32_t) src->ne[2],
                                     (uint32_t) quant_tensor_nrows(dst) };

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst) };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.src1                           = nullptr;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_cumsum_pipeline(shader_lib_ctx);
    uint32_t        wg_x;
    uint32_t        wg_y;
    uint32_t        total_wg = quant_tensor_nrows(dst);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_timestep_embedding(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    const int dim        = quant_tensor_get_op_params_i32(dst, 0);
    const int max_period = quant_tensor_get_op_params_i32(dst, 1);
    QUANT_TENSOR_ASSERT(dim >= 1);
    QUANT_TENSOR_ASSERT(max_period > 0);

    std::vector<uint32_t> params = {
        (uint32_t) dim,
        quant_tensor_webgpu_u32_from_f32((float) max_period),
        (uint32_t) src->ne[0],
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
        (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
    };

    std::vector<wgpu::BindGroupEntry> entries = {
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
        quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst),
    };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_timestep_embedding_pipeline(shader_lib_ctx);

    // Each thread calculates both sin and cos for a given frequency,
    // so divide params.dim by 2.
    const uint32_t invocation_count = (uint32_t) src->ne[0] * (dim == 1 ? 1 : dim / 2);
    const uint32_t workgroups       = CEIL_DIV(invocation_count, shader_lib_ctx.max_wg_size);

    uint32_t wg_x, wg_y;
    compute_2d_workgroups(workgroups, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x,
                          wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static webgpu_encoded_op quant_tensor_webgpu_sum_rows(webgpu_context & ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    bool                  total_sum = dst->op == QUANT_TENSOR_OP_SUM;
    std::vector<uint32_t> params = { (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),
                                     total_sum ? 0 : (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
                                     total_sum ? 0 : (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
                                     total_sum ? 0 : (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),
                                     total_sum ? static_cast<uint32_t>(quant_tensor_nelements(src)) : (uint32_t) src->ne[0],
                                     total_sum ? 1 : (uint32_t) src->ne[1],
                                     total_sum ? 1 : (uint32_t) src->ne[2],
                                     total_sum ? 1 : (uint32_t) quant_tensor_nrows(dst) };

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst) };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline = ctx->shader_lib->get_sum_rows_pipeline(shader_lib_ctx);

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = total_sum ? 1 : quant_tensor_nrows(dst);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);
    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

static bool quant_tensor_webgpu_can_fuse_rms_norm_mul(const struct quant_tensor_cgraph * cgraph, int node_idx) {
    if (!quant_tensor_can_fuse(cgraph, node_idx, { QUANT_TENSOR_OP_RMS_NORM, QUANT_TENSOR_OP_MUL })) {
        return false;
    }

    // additional constraints specific to this fusion
    const quant_tensor_tensor * rms_norm = cgraph->nodes[node_idx];
    const quant_tensor_tensor * mul      = cgraph->nodes[node_idx + 1];

    QUANT_TENSOR_ASSERT(rms_norm->src[0]->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(rms_norm->type == QUANT_TENSOR_TYPE_F32);
    // rms_norm only supports f32
    if (mul->src[0]->type != QUANT_TENSOR_TYPE_F32 || mul->src[1]->type != QUANT_TENSOR_TYPE_F32 || mul->type != QUANT_TENSOR_TYPE_F32) {
        return false;
    }
    // if rms_norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !quant_tensor_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }
    // rms_norm shader assumes contiguous rows
    if (!quant_tensor_is_contiguous_rows(mul->src[0]) || !quant_tensor_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    return true;
}

static bool quant_tensor_webgpu_can_fuse_gdn_cache(const webgpu_global_context & global_ctx,
                                           const struct quant_tensor_cgraph *    cgraph,
                                           int                           node_idx,
                                           int &                         num_encoded_ops) {
    const quant_tensor_tensor * gdn = cgraph->nodes[node_idx];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != QUANT_TENSOR_OP_GATED_DELTA_NET || gdn->type != QUANT_TENSOR_TYPE_F32 || (gdn->flags & QUANT_TENSOR_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const quant_tensor_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = quant_tensor_get_op_params_i32(gdn, 0);  // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);  // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = quant_tensor_row_size(QUANT_TENSOR_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const quant_tensor_tensor * cpy     = nullptr;
    int                 cpy_idx = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const quant_tensor_tensor * n = cgraph->nodes[j];
        if (quant_tensor_op_is_empty(n->op) || quant_tensor_is_empty(n)) {
            continue;
        }
        if (n->op != QUANT_TENSOR_OP_CPY || (n->flags & QUANT_TENSOR_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        cpy     = n;
        cpy_idx = j;
    }
    if (cpy == nullptr) {
        return false;
    }

    const quant_tensor_tensor * cpy_src = cpy->src[0];  // view of the gdn snapshot tail
    const quant_tensor_tensor * cpy_dst = cpy->src[1];  // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (cpy_src->op != QUANT_TENSOR_OP_VIEW || cpy_src->view_src != gdn || cpy_src->view_offs != tail_off ||
        !quant_tensor_is_contiguous(cpy_src)) {
        return false;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). quant_tensor_cpy pins src to the same element count.
    const std::array<int64_t, QUANT_TENSOR_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (cpy_dst->op != QUANT_TENSOR_OP_VIEW || cpy_dst->type != QUANT_TENSOR_TYPE_F32 || cpy_dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), cpy_dst->ne) ||
        cpy_dst->nb[0] != quant_tensor_type_size(QUANT_TENSOR_TYPE_F32) || cpy_dst->nb[1] != (size_t) quant_tensor_row_size(QUANT_TENSOR_TYPE_F32, D)) {
        return false;
    }

    // the input state can be read straight from the cache the kernel writes to; webgpu rejects a
    // writable binding that overlaps another binding of the same dispatch
    if (quant_tensor_webgpu_tensor_binding_overlap(global_ctx, gdn->src[5], cpy_dst)) {
        return false;
    }

    num_encoded_ops = cpy_idx - node_idx + 1;

    return true;
}

static webgpu_encoded_op quant_tensor_webgpu_upscale(webgpu_context ctx, quant_tensor_tensor * src, quant_tensor_tensor * dst) {
    const uint32_t        mode_flags = (uint32_t) quant_tensor_get_op_params_i32(dst, 0);
    std::vector<uint32_t> params = { (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, src) / quant_tensor_type_size(src->type)),
                                     (uint32_t) (quant_tensor_webgpu_tensor_misalignment(ctx, dst) / quant_tensor_type_size(dst->type)),

                                     (uint32_t) (src->nb[0] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[1] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[2] / quant_tensor_type_size(src->type)),
                                     (uint32_t) (src->nb[3] / quant_tensor_type_size(src->type)),

                                     (uint32_t) (dst->nb[0] / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (dst->nb[1] / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (dst->nb[2] / quant_tensor_type_size(dst->type)),
                                     (uint32_t) (dst->nb[3] / quant_tensor_type_size(dst->type)),

                                     (uint32_t) src->ne[0],
                                     (uint32_t) src->ne[1],
                                     (uint32_t) src->ne[2],
                                     (uint32_t) src->ne[3],

                                     (uint32_t) dst->ne[0],
                                     (uint32_t) dst->ne[1],
                                     (uint32_t) dst->ne[2],
                                     (uint32_t) dst->ne[3],

                                     mode_flags };

    std::vector<wgpu::BindGroupEntry> entries = { quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 0, src),
                                                  quant_tensor_webgpu_make_tensor_bind_group_entry(ctx, 1, dst) };

    quant_tensor_webgpu_shader_lib_context shader_lib_ctx = {};
    shader_lib_ctx.src0                           = src;
    shader_lib_ctx.dst                            = dst;
    shader_lib_ctx.max_wg_size = ctx->global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;

    webgpu_pipeline pipeline  = ctx->shader_lib->get_upscale_pipeline(shader_lib_ctx);
    auto *          decisions = static_cast<quant_tensor_webgpu_generic_shader_decisions *>(pipeline.context.get());

    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t total_wg = CEIL_DIV((uint32_t) quant_tensor_nelements(dst), decisions->wg_size);
    compute_2d_workgroups(total_wg, ctx->global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension, wg_x, wg_y);

    return quant_tensor_backend_webgpu_build(ctx, pipeline, params, entries, wg_x, wg_y);
}

// Returns the encoded command, or std::nullopt if the operation is a no-op
static std::optional<webgpu_encoded_op> quant_tensor_webgpu_encode(webgpu_context ctx,
                                                           quant_tensor_cgraph *  cgraph,
                                                           int            node_idx,
                                                           int &          num_encoded_ops) {
    quant_tensor_tensor ** nodes = cgraph->nodes;
    quant_tensor_tensor *  node  = nodes[node_idx];

    if (quant_tensor_is_empty(node)) {
        return std::nullopt;
    }
    if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
        return std::nullopt;
    }
    WEBGPU_LOG_DEBUG("quant_tensor_webgpu_encode(" << node << ", " << quant_tensor_op_name(node->op) << ")");

    quant_tensor_tensor * src0 = node->src[0];
    quant_tensor_tensor * src1 = node->src[1];
    quant_tensor_tensor * src2 = node->src[2];

    switch (node->op) {
            // no-ops
        case QUANT_TENSOR_OP_NONE:
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_PERMUTE:
        case QUANT_TENSOR_OP_TRANSPOSE:
        case QUANT_TENSOR_OP_RESHAPE:
            return std::nullopt;
        case QUANT_TENSOR_OP_DUP:
        case QUANT_TENSOR_OP_CPY:
        case QUANT_TENSOR_OP_CONT:
            return quant_tensor_webgpu_cpy(ctx, src0, node);
        case QUANT_TENSOR_OP_SET:
            return quant_tensor_webgpu_set(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_SET_ROWS:
            return quant_tensor_webgpu_set_rows(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_GET_ROWS:
            return quant_tensor_webgpu_get_rows(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_MUL_MAT:
            return quant_tensor_webgpu_apply_mul_mat_scale(ctx, node, quant_tensor_webgpu_mul_mat(ctx, src0, src1, node));
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            return quant_tensor_webgpu_apply_mul_mat_scale(ctx, node, quant_tensor_webgpu_mul_mat_id(ctx, src0, src1, src2, node));
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            return quant_tensor_webgpu_flash_attn(ctx, src0, src1, src2, node->src[3], node->src[4], node);
        case QUANT_TENSOR_OP_ADD:
        case QUANT_TENSOR_OP_SUB:
        case QUANT_TENSOR_OP_MUL:
        case QUANT_TENSOR_OP_DIV:
            return quant_tensor_webgpu_binary_op(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_ADD_ID:
            return quant_tensor_webgpu_add_id(ctx, src0, src1, src2, node);
        case QUANT_TENSOR_OP_CONCAT:
            return quant_tensor_webgpu_concat(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_REPEAT:
            return quant_tensor_webgpu_repeat(ctx, src0, node);
        case QUANT_TENSOR_OP_GROUP_NORM:
            return quant_tensor_webgpu_group_norm(ctx, src0, node);
        case QUANT_TENSOR_OP_RMS_NORM:
            if (quant_tensor_webgpu_can_fuse_rms_norm_mul(cgraph, node_idx)) {
                num_encoded_ops        = 2;
                quant_tensor_tensor * mul_node = nodes[node_idx + 1];
                return quant_tensor_webgpu_rms_norm_mul(ctx, src0, node, mul_node->src[0], mul_node->src[1], mul_node);
            } else {
                return quant_tensor_webgpu_row_norm(ctx, src0, node);
            }
        case QUANT_TENSOR_OP_NORM:
        case QUANT_TENSOR_OP_L2_NORM:
            return quant_tensor_webgpu_row_norm(ctx, src0, node);
        case QUANT_TENSOR_OP_ROPE:
            return quant_tensor_webgpu_rope(ctx, src0, src1, src2, node);
        case QUANT_TENSOR_OP_GLU:
            return quant_tensor_webgpu_glu(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_SCALE:
            return quant_tensor_webgpu_scale(ctx, src0, node);
        case QUANT_TENSOR_OP_SOFT_MAX:
            return quant_tensor_webgpu_soft_max(ctx, src0, src1, src2, node);
        case QUANT_TENSOR_OP_UNARY:
        case QUANT_TENSOR_OP_CLAMP:
        case QUANT_TENSOR_OP_FILL:
        case QUANT_TENSOR_OP_LOG:
        case QUANT_TENSOR_OP_SQR:
        case QUANT_TENSOR_OP_SQRT:
        case QUANT_TENSOR_OP_SIN:
        case QUANT_TENSOR_OP_COS:
        case QUANT_TENSOR_OP_DIAG:
        case QUANT_TENSOR_OP_TRI:
            return quant_tensor_webgpu_unary_op(ctx, src0, node);
        case QUANT_TENSOR_OP_SOLVE_TRI:
            return quant_tensor_webgpu_solve_tri(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_SSM_CONV:
            return quant_tensor_webgpu_ssm_conv(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_SSM_SCAN:
            return quant_tensor_webgpu_ssm_scan(ctx, src0, src1, src2, node->src[3], node->src[4], node->src[5], node->src[6],
                                        node);
        case QUANT_TENSOR_OP_GATED_DELTA_NET:
            if (quant_tensor_webgpu_can_fuse_gdn_cache(ctx->global_ctx, cgraph, node_idx, num_encoded_ops)) {
                quant_tensor_tensor * dst_fuse = cgraph->nodes[node_idx + num_encoded_ops - 1]->src[1];
                return quant_tensor_webgpu_gated_delta_net(ctx, src0, src1, src2, node->src[3], node->src[4], node->src[5],
                                                   node, dst_fuse);
            } else {
                return quant_tensor_webgpu_gated_delta_net(ctx, src0, src1, src2, node->src[3], node->src[4], node->src[5],
                                                   node, nullptr);
            }
        case QUANT_TENSOR_OP_ARANGE:
            return quant_tensor_webgpu_arange(ctx, node);
        case QUANT_TENSOR_OP_POOL_1D:
            return quant_tensor_webgpu_pool1d(ctx, src0, node);
        case QUANT_TENSOR_OP_POOL_2D:
            return quant_tensor_webgpu_pool2d(ctx, src0, node);
        case QUANT_TENSOR_OP_COL2IM_1D:
            return quant_tensor_webgpu_col2im_1d(ctx, src0, node);
        case QUANT_TENSOR_OP_CONV_TRANSPOSE_1D:
            return quant_tensor_webgpu_conv_transpose_1d(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_ROLL:
        case QUANT_TENSOR_OP_PAD_REFLECT_1D:
        case QUANT_TENSOR_OP_PAD:
            return quant_tensor_webgpu_pad(ctx, src0, node);
        case QUANT_TENSOR_OP_COUNT_EQUAL:
            return quant_tensor_webgpu_count_equal(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_ARGMAX:
            return quant_tensor_webgpu_argmax(ctx, src0, node);
        case QUANT_TENSOR_OP_ARGSORT:
        case QUANT_TENSOR_OP_TOP_K:
            // we reuse the same argsort implementation for top_k
            return quant_tensor_webgpu_argsort(ctx, src0, node);
        case QUANT_TENSOR_OP_CUMSUM:
            return quant_tensor_webgpu_cumsum(ctx, src0, node);
        case QUANT_TENSOR_OP_SUM:
        case QUANT_TENSOR_OP_SUM_ROWS:
        case QUANT_TENSOR_OP_MEAN:
            return quant_tensor_webgpu_sum_rows(ctx, src0, node);
        case QUANT_TENSOR_OP_CONV_2D:
            return quant_tensor_webgpu_conv_2d(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_CONV_2D_DW:
            return quant_tensor_webgpu_conv_2d_dw(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_IM2COL:
            return quant_tensor_webgpu_im2col(ctx, src0, src1, node);
        case QUANT_TENSOR_OP_UPSCALE:
            return quant_tensor_webgpu_upscale(ctx, src0, node);
        case QUANT_TENSOR_OP_TIMESTEP_EMBEDDING:
            return quant_tensor_webgpu_timestep_embedding(ctx, src0, node);
        default:
            return std::nullopt;
    }
}

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
static void quant_tensor_backend_webgpu_collect_profile_results(webgpu_context &                 ctx,
                                                        const std::vector<std::string> & pipeline_names,
                                                        uint32_t &                       num_inflight_batches) {
    if (pipeline_names.empty()) {
        return;
    }

    wgpu::CommandEncoder encoder = ctx->global_ctx->device.CreateCommandEncoder();
    encoder.ResolveQuerySet(ctx->profile_timestamp_query_set, 0, ctx->profile_timestamp_query_count,
                            ctx->profile_timestamp_dev_buf, 0);
    encoder.CopyBufferToBuffer(ctx->profile_timestamp_dev_buf, 0, ctx->profile_timestamp_host_buf, 0,
                               ctx->profile_timestamp_query_count * sizeof(uint64_t));

    wgpu::CommandBuffer profile_commands = encoder.Finish();
    quant_tensor_backend_webgpu_submit_commands(ctx, profile_commands, num_inflight_batches);

    const size_t mapped_size = ctx->profile_timestamp_query_count * sizeof(uint64_t);
    QUANT_TENSOR_ASSERT(ctx->profile_timestamp_query_count == 2 * pipeline_names.size());

    quant_tensor_backend_webgpu_map_buffer(ctx->global_ctx, ctx->profile_timestamp_host_buf, wgpu::MapMode::Read, 0,
                                   mapped_size);
    const uint64_t * ts_data = (const uint64_t *) ctx->profile_timestamp_host_buf.GetConstMappedRange(0, mapped_size);

    for (size_t i = 0; i < pipeline_names.size(); ++i) {
        // WebGPU timestamps are in ns; convert to ms.
        const double elapsed_ms = double(ts_data[2 * i + 1] - ts_data[2 * i]) * 1e-6;
        ctx->shader_gpu_time_ms[pipeline_names[i]] += elapsed_ms;
    }

    ctx->profile_timestamp_host_buf.Unmap();
}
#endif

// Don't bother checking set_rows index overflow for now, since practically the WebGPU doesn't need to support
// models that would require it right now.
static void quant_tensor_backend_webgpu_check_set_rows(webgpu_context & ctx, uint32_t & num_inflight_batches) {
#ifdef QUANT_TENSOR_WEBGPU_CHECK_SET_ROWS
    wgpu::CommandEncoder encoder = ctx->global_ctx->device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(ctx->set_rows_dev_error_buf, 0, ctx->set_rows_host_error_buf, 0,
                               ctx->set_rows_host_error_buf.GetSize());
    wgpu::CommandBuffer commands = encoder.Finish();
    quant_tensor_backend_webgpu_submit_commands(ctx, commands, num_inflight_batches);
    quant_tensor_backend_webgpu_map_buffer(ctx->global_ctx, ctx->set_rows_host_error_buf, wgpu::MapMode::Read, 0,
                                   ctx->set_rows_host_error_buf.GetSize());
    const uint32_t * error_data = (const uint32_t *) ctx->set_rows_host_error_buf.GetConstMappedRange();
    if (*error_data) {
        QUANT_TENSOR_ABORT("quant_tensor_webgpu: SET_ROWS index > 2^32, unsupported.");
    }
    ctx->set_rows_host_error_buf.Unmap();
#else
    QUANT_TENSOR_UNUSED(ctx);
    QUANT_TENSOR_UNUSED(num_inflight_batches);
#endif
}

static quant_tensor_status quant_tensor_backend_webgpu_graph_compute(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph) {
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_graph_compute(" << cgraph->n_nodes << " nodes)");

    quant_tensor_backend_webgpu_context * backend_ctx = (quant_tensor_backend_webgpu_context *) backend->context;
    webgpu_context                ctx         = backend_ctx->webgpu_ctx;

    WEBGPU_CPU_PROFILE_TOTAL_START(graph_compute);

    std::vector<webgpu_encoded_op> commands;

    uint32_t num_batched_kernels  = 0;
    uint32_t num_inflight_batches = 0;
    bool     contains_set_rows    = false;
    int      num_encoded_ops      = 1;
    int      node_idx             = 0;

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    ctx->profile_timestamp_query_count = 0;
    std::vector<std::string> profile_pipeline_names;
#endif

    ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
    if (ctx->batch_compute_passes) {
        ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
    }

    while (node_idx < cgraph->n_nodes) {
        if (cgraph->nodes[node_idx]->op == QUANT_TENSOR_OP_SET_ROWS) {
            contains_set_rows = true;
        }
        if (auto cmd = quant_tensor_webgpu_encode(ctx, cgraph, node_idx, num_encoded_ops)) {
            commands.push_back(*cmd);
            num_batched_kernels += cmd.value().num_kernels;
#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
            profile_pipeline_names.insert(profile_pipeline_names.end(), cmd->pipeline_names.begin(),
                                          cmd->pipeline_names.end());
#endif
        }

        if (num_batched_kernels >= ctx->global_ctx->command_submit_batch_size) {
            if (ctx->active_compute_pass) {
                ctx->active_compute_pass.End();
            }
            num_batched_kernels                = 0;
            wgpu::CommandBuffer batch_commands = ctx->active_command_encoder.Finish();
            quant_tensor_backend_webgpu_submit_commands(ctx, batch_commands, num_inflight_batches);

            // reset state for next batch
            ctx->active_command_encoder = ctx->global_ctx->device.CreateCommandEncoder();
            if (ctx->batch_compute_passes) {
                ctx->active_compute_pass = ctx->active_command_encoder.BeginComputePass();
            }
            ctx->param_arena.reset();
            commands.clear();
#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
            // flush before the next batch can overflow the QuerySet
            if (ctx->profile_timestamp_query_count + 2 * ctx->global_ctx->command_submit_batch_size >=
                WEBGPU_MAX_PROFILE_QUERY_COUNT) {
                quant_tensor_backend_webgpu_collect_profile_results(ctx, profile_pipeline_names, num_inflight_batches);
                // reset profile timestamp state
                ctx->profile_timestamp_query_count = 0;
                profile_pipeline_names.clear();
            }
#endif
        }

        node_idx += num_encoded_ops;
        num_encoded_ops = 1;
    }

    if (ctx->active_compute_pass) {
        ctx->active_compute_pass.End();
        ctx->active_compute_pass = nullptr;
    }

    if (num_batched_kernels > 0) {
        wgpu::CommandBuffer batch_commands = ctx->active_command_encoder.Finish();
        quant_tensor_backend_webgpu_submit_commands(ctx, batch_commands, num_inflight_batches);
        ctx->param_arena.reset();
        commands.clear();
    }
    ctx->active_command_encoder = nullptr;

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    quant_tensor_backend_webgpu_collect_profile_results(ctx, profile_pipeline_names, num_inflight_batches);
#endif

    if (contains_set_rows) {
        quant_tensor_backend_webgpu_check_set_rows(ctx, num_inflight_batches);
    }

    WEBGPU_CPU_PROFILE_TOTAL_END(graph_compute, ctx->global_ctx);
    return QUANT_TENSOR_STATUS_SUCCESS;
}

struct quant_tensor_backend_webgpu_event_context {
    webgpu_global_context global_ctx;
    wgpu::Future          future;
    bool                  recorded = false;
};

static quant_tensor_backend_event_t quant_tensor_backend_webgpu_device_event_new(quant_tensor_backend_dev_t device) {
    quant_tensor_backend_webgpu_device_context * dev_ctx = (quant_tensor_backend_webgpu_device_context *) device->context;

    auto * event_ctx      = new quant_tensor_backend_webgpu_event_context();
    event_ctx->global_ctx = dev_ctx->webgpu_global_ctx;

    auto * event   = new quant_tensor_backend_event;
    event->device  = device;
    event->context = event_ctx;
    return event;
}

static void quant_tensor_backend_webgpu_device_event_free(quant_tensor_backend_dev_t dev, quant_tensor_backend_event_t event) {
    QUANT_TENSOR_UNUSED(dev);
    delete static_cast<quant_tensor_backend_webgpu_event_context *>(event->context);
    delete event;
}

static void quant_tensor_backend_webgpu_device_event_synchronize(quant_tensor_backend_dev_t dev, quant_tensor_backend_event_t event) {
    QUANT_TENSOR_UNUSED(dev);
    quant_tensor_backend_webgpu_event_context * event_ctx = (quant_tensor_backend_webgpu_event_context *) event->context;
    if (!event_ctx->recorded) {
        return;
    }
    wgpu::WaitStatus status =
        event_ctx->global_ctx->instance.WaitAny(event_ctx->future, WEBGPU_RUNTIME_WAIT_TIMEOUT_NS);
    if (status == wgpu::WaitStatus::TimedOut) {
        QUANT_TENSOR_ABORT("quant_tensor_webgpu: event_synchronize timed out after %u ms\n", WEBGPU_RUNTIME_WAIT_TIMEOUT_MS);
    }
    event_ctx->recorded = false;
}

static void quant_tensor_backend_webgpu_event_record(quant_tensor_backend_t backend, quant_tensor_backend_event_t event) {
    quant_tensor_backend_webgpu_context *       backend_ctx = (quant_tensor_backend_webgpu_context *) backend->context;
    quant_tensor_backend_webgpu_event_context * event_ctx   = (quant_tensor_backend_webgpu_event_context *) event->context;

    event_ctx->future = backend_ctx->webgpu_ctx->global_ctx->queue.OnSubmittedWorkDone(
        wgpu::CallbackMode::AllowSpontaneous, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {});
    event_ctx->recorded = true;
}

static void quant_tensor_backend_webgpu_event_wait(quant_tensor_backend_t backend, quant_tensor_backend_event_t event) {
    QUANT_TENSOR_UNUSED(backend);
    quant_tensor_backend_webgpu_device_event_synchronize(nullptr, event);
}

static void quant_tensor_backend_webgpu_set_tensor_async(quant_tensor_backend_t backend,
                                                 quant_tensor_tensor *  tensor,
                                                 const void *   data,
                                                 size_t         offset,
                                                 size_t         size) {
    QUANT_TENSOR_UNUSED(backend);
    auto * buf_ctx      = (quant_tensor_backend_webgpu_buffer_context *) tensor->buffer->context;
    size_t total_offset = quant_tensor_webgpu_tensor_offset(tensor) + offset;

    // Write aligned portion
    buf_ctx->global_ctx->queue.WriteBuffer(buf_ctx->buffer, total_offset, data, (size / 4) * 4);

    if (size % 4 != 0) {
        // If size is not a multiple of 4, we need to memset the remaining bytes
        size_t remaining_size = size % 4;

        // pack the remaining bytes into a uint32_t
        uint32_t val32 = 0;

        for (size_t i = 0; i < remaining_size; i++) {
            ((uint8_t *) &val32)[i] = ((const uint8_t *) data)[size - remaining_size + i];
        }
        // memset the remaining bytes
        quant_tensor_backend_webgpu_buffer_memset(buf_ctx->global_ctx, buf_ctx->buffer, val32,
                                          total_offset + (size - remaining_size), remaining_size);
    }
}

static void quant_tensor_backend_webgpu_synchronize(quant_tensor_backend_t backend) {
    quant_tensor_backend_webgpu_context * backend_ctx = (quant_tensor_backend_webgpu_context *) backend->context;
    quant_tensor_backend_webgpu_wait_queue(backend_ctx->webgpu_ctx->global_ctx);
}

static quant_tensor_backend_i quant_tensor_backend_webgpu_i = {
    /* .get_name                = */ quant_tensor_backend_webgpu_name,
    /* .free                    = */ quant_tensor_backend_webgpu_free,
    /* .set_tensor_async        = */ quant_tensor_backend_webgpu_set_tensor_async,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ quant_tensor_backend_webgpu_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ quant_tensor_backend_webgpu_graph_compute,
    /* .event_record            = */ quant_tensor_backend_webgpu_event_record,
    /* .event_wait              = */ quant_tensor_backend_webgpu_event_wait,
    /* .graph_optimize          = */ NULL,
};

/* End QUANT_TENSOR Backend Interface */

/* QUANT_TENSOR Backend Buffer Interface */

static void quant_tensor_backend_webgpu_buffer_free_buffer(quant_tensor_backend_buffer_t buffer) {
    quant_tensor_backend_webgpu_buffer_context * ctx = static_cast<quant_tensor_backend_webgpu_buffer_context *>(buffer->context);
    if (ctx != nullptr && ctx->buffer != nullptr) {
        ctx->buffer.Destroy();
        delete ctx;
    }
}

// Returns the "fake" base pointer.
static void * quant_tensor_backend_webgpu_buffer_get_base(quant_tensor_backend_buffer_t buffer) {
    QUANT_TENSOR_UNUSED(buffer);
    return webgpu_ptr_base;
}

static void quant_tensor_backend_webgpu_buffer_memset_tensor(quant_tensor_backend_buffer_t buffer,
                                                     quant_tensor_tensor *         tensor,
                                                     uint8_t               value,
                                                     size_t                offset,
                                                     size_t                size) {
    if (size == 0) {
        WEBGPU_LOG_DEBUG(
            "quant_tensor_backend_webgpu_buffer_memset_tensor: size is zero, "
            "nothing to do.");
        return;
    }

    WEBGPU_CPU_PROFILE_TOTAL_START(memset_tensor);

    quant_tensor_backend_webgpu_buffer_context * buf_ctx = (quant_tensor_backend_webgpu_buffer_context *) buffer->context;

    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_memset_tensor(" << buf_ctx->label << ", " << tensor << ", " << value
                                                                 << ", " << offset << ", " << size << ")");

    size_t total_offset = quant_tensor_webgpu_tensor_offset(tensor) + offset;

    // set all bytes of a u32 to the same 1 byte value
    uint32_t val32 = (uint32_t) value * 0x01010101;
    quant_tensor_backend_webgpu_buffer_memset(buf_ctx->global_ctx, buf_ctx->buffer, val32, total_offset, size);
    WEBGPU_CPU_PROFILE_TOTAL_END(memset_tensor, buf_ctx->global_ctx);
}

static void quant_tensor_backend_webgpu_buffer_set_tensor(quant_tensor_backend_buffer_t buffer,
                                                  quant_tensor_tensor *         tensor,
                                                  const void *          data,
                                                  size_t                offset,
                                                  size_t                size) {
    WEBGPU_CPU_PROFILE_TOTAL_START(set_tensor);
    quant_tensor_backend_webgpu_buffer_context * buf_ctx = (quant_tensor_backend_webgpu_buffer_context *) buffer->context;

    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_set_tensor(" << buf_ctx->label << ", " << tensor << ", " << data
                                                              << ", " << offset << ", " << size << ")");

    size_t total_offset = quant_tensor_webgpu_tensor_offset(tensor) + offset;

    // WriteBuffer needs the offset and the size to be multiples of 4.
    // Write the misaligned head bytes using compute memset, then increment total_offset
    // and data pointer so that they are 4-aligned.
    if (total_offset % 4 != 0) {
        size_t lane = total_offset % 4;  // in-word lane the head starts at (the tail below always starts at 0)
        size_t head = std::min<size_t>(4 - lane, size);

        // Pack head bytes into a uint32_t
        uint32_t head_val = 0;
        for (size_t i = 0; i < head; i++) {
            ((uint8_t *) &head_val)[lane + i] = ((const uint8_t *) data)[i];
        }
        quant_tensor_backend_webgpu_buffer_memset(buf_ctx->global_ctx, buf_ctx->buffer, head_val, total_offset, head);

        total_offset += head;
        size -= head;
        data = (const uint8_t *) data + head;
    }

    if (size > 0) {
        buf_ctx->global_ctx->queue.WriteBuffer(buf_ctx->buffer, total_offset, data, (size / 4) * 4);
    }

    if (size % 4 != 0) {
        // If size is not a multiple of 4, we need to memset the remaining bytes
        size_t remaining_size = size % 4;

        // pack the remaining bytes into a uint32_t
        uint32_t val32 = 0;

        for (size_t i = 0; i < remaining_size; i++) {
            ((uint8_t *) &val32)[i] = ((const uint8_t *) data)[size - remaining_size + i];
        }
        // memset the remaining bytes
        quant_tensor_backend_webgpu_buffer_memset(buf_ctx->global_ctx, buf_ctx->buffer, val32,
                                          total_offset + (size - remaining_size), remaining_size);
    }
    WEBGPU_CPU_PROFILE_TOTAL_END(set_tensor, buf_ctx->global_ctx);
}

static void quant_tensor_backend_webgpu_buffer_set_tensor_n(quant_tensor_backend_buffer_t        buffer,
                                                    struct quant_tensor_tensor * const * tensors,
                                                    const void * const *         data,
                                                    const size_t *               offsets,
                                                    const size_t *               sizes,
                                                    size_t                       n_tensors) {
    WEBGPU_CPU_PROFILE_TOTAL_START(set_tensor_n);
    quant_tensor_backend_webgpu_buffer_context * buf_ctx = (quant_tensor_backend_webgpu_buffer_context *) buffer->context;
    webgpu_global_context &              ctx     = buf_ctx->global_ctx;

    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_set_tensor_n(" << buf_ctx->label << ", " << (const void *) tensors
                                                                << ", " << (const void *) data << ", " << offsets
                                                                << ", " << sizes << ", " << n_tensors << ")");

    const size_t max_binding_size = ctx->capabilities.limits.maxStorageBufferBindingSize;
    const size_t max_wg_per_dim   = ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;

    std::lock_guard<std::recursive_mutex> lock(ctx->mutex);

    std::vector<uint8_t>  src;    // we use src to copy the data of many tensors
    std::vector<uint32_t> descs;  // [dst offset in bytes, src offset in words, size in bytes, unused]
    wgpu::Buffer          dst_buf;

    auto grow_buffer = [&ctx](wgpu::Buffer & buf, size_t size, const char * label) {
        if (buf == nullptr || buf.GetSize() < size) {
            if (buf) {
                buf.Destroy();
            }
            quant_tensor_webgpu_create_buffer(ctx->device, buf, size, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Storage,
                                      label);
        }
    };

    auto flush_tensors = [&]() {
        if (descs.empty()) {
            return;
        }

        src.resize(ROUNDUP_POW2(src.size(), 4));
        const size_t descs_size = descs.size() * sizeof(uint32_t);
        const size_t n_dsts     = descs.size() / 4;

        grow_buffer(ctx->set_tensor_n_src_buf, src.size(), "set_tensor_n_src_buf");
        grow_buffer(ctx->set_tensor_n_descs_buf, descs_size, "set_tensor_n_descs_buf");
        ctx->queue.WriteBuffer(ctx->set_tensor_n_src_buf, 0, src.data(), src.size());
        ctx->queue.WriteBuffer(ctx->set_tensor_n_descs_buf, 0, descs.data(), descs_size);

        std::vector<wgpu::BindGroupEntry> entries = {
            quant_tensor_webgpu_make_bind_group_entry(0, dst_buf, 0, dst_buf.GetSize()),
            quant_tensor_webgpu_make_bind_group_entry(1, ctx->set_tensor_n_src_buf, 0, src.size()),
            quant_tensor_webgpu_make_bind_group_entry(2, ctx->set_tensor_n_descs_buf, 0, descs_size),
        };

        wgpu::BindGroupDescriptor bind_group_desc;
        bind_group_desc.layout     = ctx->set_tensor_n_pipeline.pipeline.GetBindGroupLayout(0);
        bind_group_desc.entryCount = entries.size();
        bind_group_desc.entries    = entries.data();
        bind_group_desc.label      = ctx->set_tensor_n_pipeline.name.c_str();
        wgpu::BindGroup bind_group = ctx->device.CreateBindGroup(&bind_group_desc);

        uint32_t wg_x;
        uint32_t wg_y;
        uint32_t total_wg = n_dsts;
        compute_2d_workgroups(total_wg, max_wg_per_dim, wg_x, wg_y);

        wgpu::CommandEncoder     encoder = ctx->device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass    = encoder.BeginComputePass();
        pass.SetPipeline(ctx->set_tensor_n_pipeline.pipeline);
        pass.SetBindGroup(0, bind_group);
        pass.DispatchWorkgroups(wg_x, wg_y, 1);
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        ctx->queue.Submit(1, &commands);

        src.clear();
        descs.clear();
    };

    if (n_tensors > 0) {
        dst_buf = quant_tensor_webgpu_tensor_buf(tensors[0]);
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        wgpu::Buffer buf    = quant_tensor_webgpu_tensor_buf(tensors[i]);
        size_t       offset = quant_tensor_webgpu_tensor_offset(tensors[i]) + offsets[i];
        if (!descs.empty() && (dst_buf.Get() != buf.Get() || src.size() + 4 + sizes[i] > max_binding_size ||
                               (descs.size() + 4) * sizeof(uint32_t) > max_binding_size)) {
            flush_tensors();
        }
        dst_buf = buf;

        // Place the data at the same in-word byte lane as its destination
        size_t src_offset = ROUNDUP_POW2(src.size(), 4) + offset % 4;
        src.resize(src_offset + sizes[i]);
        memcpy(src.data() + src_offset, data[i], sizes[i]);
        descs.insert(descs.end(), { (uint32_t) offset, (uint32_t) (src_offset / 4), (uint32_t) sizes[i], 0 });
    }
    flush_tensors();

    WEBGPU_CPU_PROFILE_TOTAL_END(set_tensor_n, ctx);
}

static void quant_tensor_backend_webgpu_buffer_get_tensor(quant_tensor_backend_buffer_t buffer,
                                                  const quant_tensor_tensor *   tensor,
                                                  void *                data,
                                                  size_t                offset,
                                                  size_t                size) {
    WEBGPU_CPU_PROFILE_TOTAL_START(get_tensor);
    quant_tensor_backend_webgpu_buffer_context * buf_ctx = (quant_tensor_backend_webgpu_buffer_context *) buffer->context;
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_get_tensor(" << buf_ctx->label << ", " << tensor << ", " << data
                                                              << ", " << offset << ", " << size << ")");
    wgpu::Device device = buf_ctx->global_ctx->device;

    size_t total_offset = quant_tensor_webgpu_tensor_offset(tensor) + offset;

    size_t local_offset = total_offset % 4;
    if (local_offset != 0) {
        // If offset is not a multiple of 4, we need to round it down to the previous
        // multiple of 4
        total_offset -= local_offset;
    }

    size_t final_size = size + local_offset;
    if (final_size % 4 != 0) {
        // If size is not a multiple of 4, we need to round it up to the next
        // multiple of 4
        final_size += 4 - (final_size % 4);
    }

    std::lock_guard<std::recursive_mutex> lock(buf_ctx->global_ctx->mutex);

    if (buf_ctx->global_ctx->get_tensor_staging_buf == nullptr ||
        buf_ctx->global_ctx->get_tensor_staging_buf.GetSize() < final_size) {
        // Create a new staging buffer if it doesn't exist or is too small
        if (buf_ctx->global_ctx->get_tensor_staging_buf) {
            buf_ctx->global_ctx->get_tensor_staging_buf.Destroy();
        }
        quant_tensor_webgpu_create_buffer(device, buf_ctx->global_ctx->get_tensor_staging_buf, final_size,
                                  wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "get_tensor_staging_buf");
    }

    // Copy the data from the buffer to the staging buffer
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    encoder.CopyBufferToBuffer(buf_ctx->buffer, total_offset, buf_ctx->global_ctx->get_tensor_staging_buf, 0,
                               final_size);
    wgpu::CommandBuffer commands = encoder.Finish();

    // Submit the command buffer to the queue
    buf_ctx->global_ctx->queue.Submit(1, &commands);

    // Map the staging buffer to read the data
    quant_tensor_backend_webgpu_map_buffer(buf_ctx->global_ctx, buf_ctx->global_ctx->get_tensor_staging_buf,
                                   wgpu::MapMode::Read, 0, final_size);
    // Must specify size here since the staging buffer might be larger than the tensor size
    const void * mapped_range = buf_ctx->global_ctx->get_tensor_staging_buf.GetConstMappedRange(0, final_size);

    // Copy the data from the mapped range to the output buffer
    std::memcpy(data, (const void *) ((const char *) mapped_range + local_offset), size);
    buf_ctx->global_ctx->get_tensor_staging_buf.Unmap();
    WEBGPU_CPU_PROFILE_TOTAL_END(get_tensor, buf_ctx->global_ctx);
}

static void quant_tensor_backend_webgpu_buffer_get_tensor_n(quant_tensor_backend_buffer_t              buffer,
                                                    const struct quant_tensor_tensor * const * tensors,
                                                    void * const *                     data,
                                                    const size_t *                     offsets,
                                                    const size_t *                     sizes,
                                                    size_t                             n_tensors) {
    WEBGPU_CPU_PROFILE_TOTAL_START(get_tensor_n);
    quant_tensor_backend_webgpu_buffer_context * buf_ctx = (quant_tensor_backend_webgpu_buffer_context *) buffer->context;
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_get_tensor_n(" << buf_ctx->label << ", " << (const void *) tensors
                                                                << ", " << (const void *) data << ", " << offsets
                                                                << ", " << sizes << ", " << n_tensors << ")");
    webgpu_global_context global_ctx = buf_ctx->global_ctx;
    wgpu::Device          device     = global_ctx->device;

    typedef struct {
        size_t staging_size;
        size_t align_offset;
        size_t local_offset;
    } tensor_desc;

    std::vector<tensor_desc> t_descs;
    std::vector<std::pair<size_t, size_t>>
        staging_chunk_descs;  // pair (boundary id, sum of the tensor size to the bounary id)
    t_descs.reserve(n_tensors);

    size_t sum_tensor_size = 0;
    for (size_t i = 0; i < n_tensors; i++) {
        const quant_tensor_tensor * tensor = tensors[i];
        tensor_desc         td;

        td.align_offset = quant_tensor_webgpu_tensor_offset(tensor) + offsets[i];

        td.local_offset = td.align_offset % 4;
        if (td.local_offset != 0) {
            // If offset is not a multiple of 4, we need to round it down to the previous
            // multiple of 4
            td.align_offset -= td.local_offset;
        }

        td.staging_size = sizes[i] + td.local_offset;
        if (td.staging_size % 4 != 0) {
            // If size is not a multiple of 4, we need to round it up to the next
            // multiple of 4
            td.staging_size += 4 - (td.staging_size % 4);
        }

        t_descs.push_back(td);

        if (sum_tensor_size + td.staging_size > global_ctx->capabilities.limits.maxBufferSize) {
            if (i == 0) {
                QUANT_TENSOR_ABORT("it is not expected that one tensor size exceed the one wgpu::Buffer limit size.");
            }
            staging_chunk_descs.push_back({ i - 1, sum_tensor_size });
            sum_tensor_size = td.staging_size;
        } else {
            sum_tensor_size += td.staging_size;
        }
    }
    staging_chunk_descs.push_back({ n_tensors - 1, sum_tensor_size });

    std::lock_guard<std::recursive_mutex> lock(global_ctx->mutex);

    size_t tsi = 0;
    for (auto & [tei, sum_chunk_size] : staging_chunk_descs) {
        if (global_ctx->get_tensor_staging_buf == nullptr ||
            global_ctx->get_tensor_staging_buf.GetSize() < sum_chunk_size) {
            // Create a new staging buffer if it doesn't exist or is too small
            if (global_ctx->get_tensor_staging_buf) {
                global_ctx->get_tensor_staging_buf.Destroy();
            }
            quant_tensor_webgpu_create_buffer(device, global_ctx->get_tensor_staging_buf, sum_chunk_size,
                                      wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead,
                                      "get_tensor_staging_buf");
        }

        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();

        // Copy the data of the each tensor from the buffer to the staging buffer
        size_t i_offset = 0;
        for (size_t i = tsi; i <= tei; i++) {
            encoder.CopyBufferToBuffer(quant_tensor_webgpu_tensor_buf(tensors[i]), t_descs[i].align_offset,
                                       global_ctx->get_tensor_staging_buf, i_offset, t_descs[i].staging_size);
            i_offset += t_descs[i].staging_size;
        }

        wgpu::CommandBuffer commands = encoder.Finish();

        // Submit the command buffer to the queue
        global_ctx->queue.Submit(1, &commands);

        // Map the staging buffer to read the data
        quant_tensor_backend_webgpu_map_buffer(global_ctx, global_ctx->get_tensor_staging_buf, wgpu::MapMode::Read, 0,
                                       sum_chunk_size);
        // Must specify size here since the staging buffer might be larger than the tensor size
        const void * mapped_range = global_ctx->get_tensor_staging_buf.GetConstMappedRange(0, sum_chunk_size);

        i_offset = 0;
        for (size_t i = tsi; i <= tei; i++) {
            // Copy the data from the mapped range to the output buffer
            std::memcpy(data[i], (const void *) ((const char *) mapped_range + i_offset + t_descs[i].local_offset),
                        sizes[i]);
            i_offset += t_descs[i].staging_size;
        }

        tsi = tei + 1;
        global_ctx->get_tensor_staging_buf.Unmap();
    }

    WEBGPU_CPU_PROFILE_TOTAL_END(get_tensor_n, buf_ctx->global_ctx);
}

static void quant_tensor_backend_webgpu_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_clear(" << buffer << ", " << (uint32_t) value << ")");
    WEBGPU_CPU_PROFILE_TOTAL_START(clear);
    quant_tensor_backend_webgpu_buffer_context * buf_ctx = (quant_tensor_backend_webgpu_buffer_context *) buffer->context;

    // set all bytes of a u32 to the same 1 byte value
    uint32_t val32 = (uint32_t) value * 0x01010101;
    quant_tensor_backend_webgpu_buffer_memset(buf_ctx->global_ctx, buf_ctx->buffer, val32, 0, buffer->size);
    WEBGPU_CPU_PROFILE_TOTAL_END(clear, buf_ctx->global_ctx);
}

static quant_tensor_backend_buffer_i quant_tensor_backend_webgpu_buffer_interface = {
    /* .free_buffer     = */ quant_tensor_backend_webgpu_buffer_free_buffer,
    /* .get_base        = */ quant_tensor_backend_webgpu_buffer_get_base,
    /* .init_tensor     = */ NULL,  // QT-UNVERIFIED-GPU: optional, needed?
    /* .memset_tensor   = */ quant_tensor_backend_webgpu_buffer_memset_tensor,
    /* .set_tensor      = */ quant_tensor_backend_webgpu_buffer_set_tensor,
    /* .get_tensor      = */ quant_tensor_backend_webgpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,  // QT-UNVERIFIED-GPU: optional, implement this
    /* .clear           = */ quant_tensor_backend_webgpu_buffer_clear,
    /* .reset           = */ NULL,  // QT-UNVERIFIED-GPU: optional, think it coordinates with
    /* .set_tensor_n    = */ quant_tensor_backend_webgpu_buffer_set_tensor_n,
    /* .get_tensor_n    = */ quant_tensor_backend_webgpu_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ NULL,
};

/* End QUANT_TENSOR Backend Buffer Interface */

/* QUANT_TENSOR Backend Buffer Type Interface */

static const char * quant_tensor_backend_webgpu_buffer_type_get_name(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(buft->device->context);
    return ctx->device_name.c_str();
}

static quant_tensor_backend_buffer_t quant_tensor_backend_webgpu_buffer_type_alloc_buffer(quant_tensor_backend_buffer_type_t buft,
                                                                          size_t                     size) {
    static std::atomic<int> buffer_count;
    int                     buffer_id = buffer_count++;
    std::string             buf_name  = "tensor_buf" + std::to_string(buffer_id);
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_buffer_type_alloc_buffer_" << buffer_id << ": " << size << " bytes");

    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(buft->device->context);
    wgpu::Buffer                         buf;
    quant_tensor_webgpu_create_buffer(ctx->webgpu_global_ctx->device, buf, ROUNDUP_POW2(size, WEBGPU_STORAGE_BUF_BINDING_MULT),
                              wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst,
                              buf_name.c_str());

    quant_tensor_backend_webgpu_buffer_context * buf_ctx =
        new quant_tensor_backend_webgpu_buffer_context(buf, buf_name, ctx->webgpu_global_ctx);

    return quant_tensor_backend_buffer_init(buft, quant_tensor_backend_webgpu_buffer_interface, buf_ctx, size);
}

static size_t quant_tensor_backend_webgpu_buffer_type_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_webgpu_device_context * dev_ctx =
        static_cast<quant_tensor_backend_webgpu_device_context *>(buft->device->context);
    return dev_ctx->webgpu_global_ctx->capabilities.limits.minStorageBufferOffsetAlignment;
}

static size_t quant_tensor_backend_webgpu_buffer_type_get_max_size(quant_tensor_backend_buffer_type_t buft) {
    quant_tensor_backend_webgpu_device_context * dev_ctx =
        static_cast<quant_tensor_backend_webgpu_device_context *>(buft->device->context);
    return dev_ctx->webgpu_global_ctx->capabilities.limits.maxBufferSize;
}

static size_t quant_tensor_backend_webgpu_buffer_type_get_alloc_size(quant_tensor_backend_buffer_type_t buft,
                                                             const quant_tensor_tensor *        tensor) {
    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(buft->device->context);
    size_t                               res = quant_tensor_nbytes(tensor);
    switch (tensor->op) {
        case QUANT_TENSOR_OP_ARGSORT:
            res = ROUNDUP_POW2(res * 2 + ctx->webgpu_global_ctx->capabilities.limits.minStorageBufferOffsetAlignment,
                               WEBGPU_STORAGE_BUF_BINDING_MULT);
            break;
        case QUANT_TENSOR_OP_TOP_K:
            {
                const quant_tensor_tensor * src0 = tensor->src[0];
                if (src0) {
                    const size_t full = sizeof(int32_t) * quant_tensor_nelements(src0);
                    res               = ROUNDUP_POW2(
                        full * 2 + ctx->webgpu_global_ctx->capabilities.limits.minStorageBufferOffsetAlignment,
                        WEBGPU_STORAGE_BUF_BINDING_MULT);
                }
            }
            break;
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            {
                const quant_tensor_tensor * Q            = tensor->src[0];
                const quant_tensor_tensor * K            = tensor->src[1];
                const quant_tensor_tensor * V            = tensor->src[2];
                const quant_tensor_tensor * mask         = tensor->src[3];
                const auto &        capabilities = ctx->webgpu_global_ctx->capabilities;
                // the vec path scratch grows with the query rows, so a longer batch reserves the scratch of the
                // longest vec batch and the size stays monotonic in the batch length
                const int64_t       n_q = std::min<int64_t>(Q->ne[1], QUANT_TENSOR_WEBGPU_FLASH_ATTN_VEC_MAX_SEQ_LEN - 1);
                if (quant_tensor_webgpu_flash_attn_use_vec_path(ctx->webgpu_global_ctx, Q, K, V, n_q)) {
                    const uint32_t kv_tile = quant_tensor_webgpu_flash_attn_get_vec_kv_tile(
                        capabilities.limits.maxComputeWorkgroupStorageSize, (uint32_t) Q->ne[0], (uint32_t) V->ne[0],
                        mask != nullptr,
                        quant_tensor_webgpu_flash_attn_k_direct(Q, K, QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_KV_VEC_WIDTH),
                        quant_tensor_webgpu_flash_attn_v_direct(Q, V, QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_KV_VEC_WIDTH));

                    const uint32_t vec_nwg_cap = capabilities.min_subgroup_size;
                    uint32_t       nwg = quant_tensor_webgpu_flash_attn_vec_nwg(vec_nwg_cap, kv_tile, (uint32_t) K->ne[1]);

                    const size_t   align = capabilities.limits.minStorageBufferOffsetAlignment;
                    const uint64_t nrows = (uint64_t) n_q * Q->ne[2] * Q->ne[3];
                    if (nwg > 1u) {
                        const uint64_t tmp_data_elems  = nrows * (uint64_t) V->ne[0] * nwg;
                        const uint64_t tmp_stats_elems = nrows * 2u * nwg;
                        const size_t   tmp_size_bytes = ROUNDUP_POW2((tmp_data_elems + tmp_stats_elems) * sizeof(float),
                                                                     WEBGPU_STORAGE_BUF_BINDING_MULT);
                        res += tmp_size_bytes + align;
                    } else {
                        res += WEBGPU_STORAGE_BUF_BINDING_MULT + align;
                    }
                    if (mask != nullptr) {
                        const uint32_t blk_nblk0       = CEIL_DIV((uint32_t) K->ne[1], kv_tile);
                        const uint32_t blk_nblk1       = (uint32_t) n_q;
                        const uint32_t blk_batch_count = (uint32_t) Q->ne[3] * (uint32_t) mask->ne[2];
                        const uint64_t blk_elems       = (uint64_t) blk_nblk0 * blk_nblk1 * blk_batch_count;
                        const size_t   blk_size_bytes =
                            ROUNDUP_POW2(blk_elems * sizeof(uint32_t), WEBGPU_STORAGE_BUF_BINDING_MULT);
                        res += blk_size_bytes + align;
                    }
                    res = ROUNDUP_POW2(res, WEBGPU_STORAGE_BUF_BINDING_MULT);
                }
            }
            break;
        case QUANT_TENSOR_OP_MUL_MAT:
            {
                const quant_tensor_tensor * src0 = tensor->src[0];
                const quant_tensor_tensor * src1 = tensor->src[1];

                // the q8 copy of src1 grows with its rows, so a longer batch reserves the copy of the longest
                // mmvq batch and the size stays monotonic in the batch length
                const int64_t n_rows   = std::min<int64_t>(src1->ne[1], QUANT_TENSOR_WEBGPU_MUL_MAT_VEC_MAX_ROWS);
                const bool    use_mmvq = quant_tensor_webgpu_can_use_mmvq(
                    src0, src1, n_rows, ctx->webgpu_global_ctx->capabilities.supports_dot_product,
                    ctx->webgpu_global_ctx->vendor);
                if (use_mmvq) {
                    const size_t q8_src1_size = src1->ne[3] * src1->ne[2] * n_rows *
                                                (36 /* sizeof(q8_1) */ * (src1->ne[0] / /* block_size */ 32));
                    res = ROUNDUP_POW2(res + q8_src1_size +
                                           ctx->webgpu_global_ctx->capabilities.limits.minStorageBufferOffsetAlignment,
                                       WEBGPU_STORAGE_BUF_BINDING_MULT);
                }
            }
            break;
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            {
                const quant_tensor_tensor * src0 = tensor->src[0];
                const quant_tensor_tensor * src1 = tensor->src[1];
                if (src0 && src1) {
                    const size_t ids_cache_size = sizeof(uint32_t) * tensor->ne[1] * tensor->ne[2];
                    const size_t ids_tiles_size = quant_tensor_webgpu_mul_mat_id_tiles_nbytes(tensor);
                    res                         = ROUNDUP_POW2(
                        res + ids_cache_size + ids_tiles_size +
                            ctx->webgpu_global_ctx->capabilities.limits.minStorageBufferOffsetAlignment * 2,
                        WEBGPU_STORAGE_BUF_BINDING_MULT);
                }
            }
            break;
        default:
            break;
    }
    return res;
}

/* End QUANT_TENSOR Backend Buffer Type Interface */

/* QUANT_TENSOR Backend Device Interface */

static const char * quant_tensor_backend_webgpu_device_get_name(quant_tensor_backend_dev_t dev) {
    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(dev->context);
    return ctx->device_name.c_str();
}

static const char * quant_tensor_backend_webgpu_device_get_description(quant_tensor_backend_dev_t dev) {
    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(dev->context);
    return ctx->device_desc.c_str();
}

static void quant_tensor_backend_webgpu_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(dev->context);
    // QT-UNVERIFIED-GPU: for now, return maxBufferSize as both free and total memory
    // Track https://github.com/gpuweb/gpuweb/issues/5505 for updates.
    uint64_t                             max_buffer_size = ctx->webgpu_global_ctx->capabilities.limits.maxBufferSize;
    // If we're on a 32-bit system, clamp to UINTPTR_MAX
#if UINTPTR_MAX < UINT64_MAX
    uint64_t max_ptr_size = static_cast<uint64_t>(UINTPTR_MAX);
    if (max_buffer_size > max_ptr_size) {
        max_buffer_size = max_ptr_size;
    }
#endif
    *free  = static_cast<size_t>(max_buffer_size);
    *total = static_cast<size_t>(max_buffer_size);
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_webgpu_device_get_type(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_UNUSED(dev);
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_GPU;
}

static void quant_tensor_backend_webgpu_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_webgpu_device_get_name(dev);
    props->description = quant_tensor_backend_webgpu_device_get_description(dev);
    props->type        = quant_tensor_backend_webgpu_device_get_type(dev);
    quant_tensor_backend_webgpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_guid_t quant_tensor_backend_webgpu_guid(void) {
    static quant_tensor_guid guid = { 0x67, 0xc7, 0xa4, 0xb1, 0x78, 0x74, 0x4f, 0x51,
                              0x9d, 0x65, 0x44, 0x6d, 0xe4, 0x1b, 0x82, 0x9a };
    return &guid;
}

static void quant_tensor_webgpu_init_memset_pipeline(webgpu_global_context & ctx) {
    std::vector<wgpu::ConstantEntry> constants(1);
    constants[0].key     = "wg_size";
    constants[0].value   = ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    ctx->memset_pipeline = quant_tensor_webgpu_create_pipeline(ctx->device, wgsl_memset, "memset", constants);
}

static void quant_tensor_webgpu_init_scatter_write_pipeline(webgpu_global_context & ctx) {
    std::vector<wgpu::ConstantEntry> constants(1);
    constants[0].key           = "wg_size";
    constants[0].value         = ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
    ctx->set_tensor_n_pipeline = quant_tensor_webgpu_create_pipeline(ctx->device, wgsl_set_tensor_n, "set_tensor_n", constants);
}

static void quant_tensor_backend_webgpu_request_adapter(wgpu::Instance & instance, wgpu::Adapter & adapter) {
    wgpu::RequestAdapterOptions options = {};

#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
    // QT-UNVERIFIED-GPU: track need for these toggles: https://issues.chromium.org/issues/42251215
    const char * const          adapterEnabledToggles[] = { "vulkan_enable_f16_on_nvidia", "use_vulkan_memory_model" };
    wgpu::DawnTogglesDescriptor adapterTogglesDesc;
    adapterTogglesDesc.enabledToggles     = adapterEnabledToggles;
    adapterTogglesDesc.enabledToggleCount = 2;
    options.nextInChain                   = &adapterTogglesDesc;
#endif

    instance.WaitAny(
        instance.RequestAdapter(
            &options, wgpu::CallbackMode::AllowSpontaneous,
            [&adapter](wgpu::RequestAdapterStatus status, wgpu::Adapter _adapter, wgpu::StringView message) {
                if (status != wgpu::RequestAdapterStatus::Success) {
                    QUANT_TENSOR_LOG_ERROR("quant_tensor_webgpu: Failed to get an adapter: %s\n", std::string(message).c_str());
                    return;
                }
                adapter = std::move(_adapter);
            }),
        UINT64_MAX);
}

static void create_webgpu_device(quant_tensor_backend_webgpu_reg_context * ctx) {
    quant_tensor_backend_webgpu_request_adapter(ctx->webgpu_global_ctx->instance, ctx->webgpu_global_ctx->adapter);
    QUANT_TENSOR_ASSERT(ctx->webgpu_global_ctx->adapter != nullptr);

    ctx->webgpu_global_ctx->adapter.GetLimits(&ctx->webgpu_global_ctx->capabilities.limits);

    wgpu::AdapterInfo info{};
#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
    wgpu::AdapterPropertiesSubgroupMatrixConfigs subgroup_matrix_configs{};
    if (ctx->webgpu_global_ctx->adapter.HasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix)) {
        info.nextInChain = &subgroup_matrix_configs;
    }
#endif
    ctx->webgpu_global_ctx->adapter.GetInfo(&info);
    ctx->webgpu_global_ctx->command_submit_batch_size = quant_tensor_backend_webgpu_get_command_submit_batch_size();
    ctx->webgpu_global_ctx->max_inflight_batches      = quant_tensor_backend_webgpu_get_max_inflight_batches();
    ctx->webgpu_global_ctx->vendor                    = info.vendor;
    ctx->webgpu_global_ctx->capabilities.supports_subgroups =
        ctx->webgpu_global_ctx->adapter.HasFeature(wgpu::FeatureName::Subgroups);
    // for dot4I8packed
    ctx->webgpu_global_ctx->capabilities.supports_dot_product = ctx->webgpu_global_ctx->instance.HasWGSLLanguageFeature(
        wgpu::WGSLLanguageFeatureName::Packed4x8IntegerDotProduct);

    bool valid_subgroup_matrix_config = false;
#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
    // Accept f16 subgroup matrix configurations (square or non-square).
    // NVIDIA GPUs typically report square configs (e.g. 16x16x16),
    // while Intel Xe2 GPUs report non-square configs (e.g. 8x16x16).
    // The shaders are already parameterized to handle any M/N/K dimensions.
    if (ctx->webgpu_global_ctx->adapter.HasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix)) {
        for (size_t i = 0; i < subgroup_matrix_configs.configCount; i++) {
            const wgpu::SubgroupMatrixConfig config = subgroup_matrix_configs.configs[i];
            if (config.componentType == wgpu::SubgroupMatrixComponentType::F16 &&
                config.resultComponentType == wgpu::SubgroupMatrixComponentType::F16) {
                ctx->webgpu_global_ctx->capabilities.sg_mat_m = config.M;
                ctx->webgpu_global_ctx->capabilities.sg_mat_n = config.N;
                ctx->webgpu_global_ctx->capabilities.sg_mat_k = config.K;
                valid_subgroup_matrix_config                  = true;
                break;
            }
        }
    }
#endif
    ctx->webgpu_global_ctx->capabilities.supports_subgroup_matrix = valid_subgroup_matrix_config;

    // Runtime subgroup size can be any supported size in this range. Shaders
    // that allocate per-lane register arrays must size them for the minimum.
    ctx->webgpu_global_ctx->capabilities.min_subgroup_size = info.subgroupMinSize;
    ctx->webgpu_global_ctx->capabilities.max_subgroup_size = info.subgroupMaxSize;
    // Initialize device
    std::vector<wgpu::FeatureName> required_features       = { wgpu::FeatureName::ShaderF16 };

#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
    required_features.push_back(wgpu::FeatureName::ImplicitDeviceSynchronization);
    if (ctx->webgpu_global_ctx->capabilities.supports_subgroup_matrix) {
        required_features.push_back(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix);
    }
#endif

    if (ctx->webgpu_global_ctx->capabilities.supports_subgroups) {
        required_features.push_back(wgpu::FeatureName::Subgroups);
    }

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    required_features.push_back(wgpu::FeatureName::TimestampQuery);
#endif

    wgpu::DeviceDescriptor dev_desc;
    dev_desc.requiredLimits       = &ctx->webgpu_global_ctx->capabilities.limits;
    dev_desc.requiredFeatures     = required_features.data();
    dev_desc.requiredFeatureCount = required_features.size();
    dev_desc.SetDeviceLostCallback(
        wgpu::CallbackMode::AllowSpontaneous,
        [](const wgpu::Device & device, wgpu::DeviceLostReason reason, wgpu::StringView message) {
            if (reason == wgpu::DeviceLostReason::Destroyed) {
                return;
            }
            QUANT_TENSOR_UNUSED(device);
            QUANT_TENSOR_LOG_ERROR("quant_tensor_webgpu: Device lost! Reason: %d, Message: %s\n", static_cast<int>(reason),
                           std::string(message).c_str());
        });
    dev_desc.SetUncapturedErrorCallback(
        [](const wgpu::Device & device, wgpu::ErrorType reason, wgpu::StringView message) {
            QUANT_TENSOR_UNUSED(device);
            QUANT_TENSOR_ABORT("quant_tensor_webgpu: Device error! Reason: %d, Message: %s\n", static_cast<int>(reason),
                       std::string(message).c_str());
        });

#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
    // Enable Dawn-specific toggles to increase native performance
    // QT-UNVERIFIED-GPU: Maybe WebGPU needs a "fast" mode where you can request compilers skip adding checks like these,
    //       only for native performance?
    const char * const          deviceEnabledToggles[]  = { "disable_robustness", "disable_workgroup_init",
                                                            "disable_polyfills_on_integer_div_and_mod" };
    const char * const          deviceDisabledToggles[] = { "timestamp_quantization" };
    wgpu::DawnTogglesDescriptor deviceTogglesDesc;
    deviceTogglesDesc.enabledToggles      = deviceEnabledToggles;
    deviceTogglesDesc.enabledToggleCount  = 3;
    deviceTogglesDesc.disabledToggles     = deviceDisabledToggles;
    deviceTogglesDesc.disabledToggleCount = 1;

    dev_desc.nextInChain = &deviceTogglesDesc;
#endif

    ctx->webgpu_global_ctx->instance.WaitAny(
        ctx->webgpu_global_ctx->adapter.RequestDevice(
            &dev_desc, wgpu::CallbackMode::AllowSpontaneous,
            [ctx](wgpu::RequestDeviceStatus status, wgpu::Device device, wgpu::StringView message) {
                if (status != wgpu::RequestDeviceStatus::Success) {
                    QUANT_TENSOR_LOG_ERROR("quant_tensor_webgpu: Failed to get a device: %s\n", std::string(message).c_str());
                    return;
                }
                ctx->webgpu_global_ctx->device = std::move(device);
            }),
        UINT64_MAX);
    QUANT_TENSOR_ASSERT(ctx->webgpu_global_ctx->device != nullptr);

    quant_tensor_webgpu_init_memset_pipeline(ctx->webgpu_global_ctx);
    quant_tensor_webgpu_init_scatter_write_pipeline(ctx->webgpu_global_ctx);
    quant_tensor_webgpu_create_buffer(ctx->webgpu_global_ctx->device, ctx->webgpu_global_ctx->memset_params_buf,
                              WEBGPU_PARAMS_BUF_SIZE_BYTES, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform,
                              "memset_params_buf");
    ctx->webgpu_global_ctx->queue = ctx->webgpu_global_ctx->device.GetQueue();

    QUANT_TENSOR_LOG_INFO(
        "quant_tensor_webgpu: adapter_info: vendor_id: %u | vendor: %s | architecture: %s | device_id: %u | name: %s | "
        "device_desc: %s\n",
        info.vendorID, std::string(info.vendor).c_str(), std::string(info.architecture).c_str(), info.deviceID,
        std::string(info.device).c_str(), std::string(info.description).c_str());
}

static webgpu_context initialize_webgpu_context(quant_tensor_backend_dev_t dev) {
    quant_tensor_backend_webgpu_device_context * dev_ctx    = (quant_tensor_backend_webgpu_device_context *) dev->context;
    webgpu_context                       webgpu_ctx = std::make_shared<webgpu_context_struct>();
    webgpu_ctx->global_ctx                          = dev_ctx->webgpu_global_ctx;
    webgpu_ctx->shader_lib = std::make_unique<quant_tensor_webgpu_shader_lib>(dev_ctx->webgpu_global_ctx->device);
    webgpu_ctx->param_arena.init(
        webgpu_ctx->global_ctx->device, WEBGPU_PARAMS_BUF_SIZE_BYTES,
        webgpu_ctx->global_ctx->command_submit_batch_size + WEBGPU_NUM_PARAM_SLOT_SAFETY_MARGIN,
        webgpu_ctx->global_ctx->capabilities.limits.minUniformBufferOffsetAlignment);
    quant_tensor_webgpu_create_buffer(webgpu_ctx->global_ctx->device, webgpu_ctx->set_rows_dev_error_buf,
                              WEBGPU_SET_ROWS_ERROR_BUF_SIZE_BYTES,
                              wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc, "set_rows_dev_error_buf");
    quant_tensor_webgpu_create_buffer(webgpu_ctx->global_ctx->device, webgpu_ctx->set_rows_host_error_buf,
                              WEBGPU_SET_ROWS_ERROR_BUF_SIZE_BYTES,
                              wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "set_rows_host_error_buf");

#ifdef QUANT_TENSOR_WEBGPU_GPU_PROFILE
    webgpu_ctx->batch_compute_passes = false;
    quant_tensor_webgpu_create_buffer(
        webgpu_ctx->global_ctx->device, webgpu_ctx->profile_timestamp_dev_buf, WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
        wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc, "profile_timestamp_dev_buf");
    quant_tensor_webgpu_create_buffer(webgpu_ctx->global_ctx->device, webgpu_ctx->profile_timestamp_host_buf,
                              WEBGPU_TIMESTAMP_QUERY_BUF_SIZE_BYTES,
                              wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "profile_timestamp_host_buf");
    wgpu::QuerySetDescriptor query_set_desc = {};
    query_set_desc.type                     = wgpu::QueryType::Timestamp;
    query_set_desc.count                    = WEBGPU_MAX_PROFILE_QUERY_COUNT;
    webgpu_ctx->profile_timestamp_query_set = webgpu_ctx->global_ctx->device.CreateQuerySet(&query_set_desc);
#endif

#ifdef QUANT_TENSOR_WEBGPU_DEBUG
    // Initialize debug buffers
    quant_tensor_webgpu_create_buffer(webgpu_ctx->global_ctx->device, webgpu_ctx->global_ctx->debug_host_buf,
                              WEBGPU_DEBUG_BUF_ELEMS * sizeof(uint32_t),
                              wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "debug_host_buf");
    quant_tensor_webgpu_create_buffer(webgpu_ctx->global_ctx->device, webgpu_ctx->global_ctx->debug_dev_buf,
                              WEBGPU_DEBUG_BUF_ELEMS * sizeof(uint32_t),
                              wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc, "debug_dev_buf");
#endif
    return webgpu_ctx;
}

static quant_tensor_backend_t quant_tensor_backend_webgpu_backend_init(quant_tensor_backend_dev_t dev, const char * params) {
    QUANT_TENSOR_UNUSED(params);

    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_backend_init()");

    quant_tensor_backend_webgpu_device_context * dev_ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(dev->context);

    auto * backend_ctx      = new quant_tensor_backend_webgpu_context();
    backend_ctx->name       = QUANT_TENSOR_WEBGPU_NAME + std::string(": ") + dev_ctx->device_name;
    backend_ctx->webgpu_ctx = initialize_webgpu_context(dev);

    // See QUANT_TENSOR Backend Interface section
    auto * backend = new quant_tensor_backend();
    *backend       = {
        /* .guid      = */ quant_tensor_backend_webgpu_guid(),
        /* .interface = */ quant_tensor_backend_webgpu_i,
        /* .device    = */ dev,
        /* .context   = */ backend_ctx,
    };
    return backend;
}

static quant_tensor_backend_buffer_type_t quant_tensor_backend_webgpu_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    // See QUANT_TENSOR Backend Buffer Type Interface section

    static struct quant_tensor_backend_buffer_type quant_tensor_backend_webgpu_buffer_type = {
        /* .iface = */ {
                        /* .get_name            = */ quant_tensor_backend_webgpu_buffer_type_get_name,
                        /* .alloc_buffer        = */ quant_tensor_backend_webgpu_buffer_type_alloc_buffer,
                        /* .alloc_buffer_n      = */ NULL,
                        /* .get_alignment       = */ quant_tensor_backend_webgpu_buffer_type_get_alignment,
                        /* .get_max_size        = */ quant_tensor_backend_webgpu_buffer_type_get_max_size,
                        /* .get_alloc_size      = */ quant_tensor_backend_webgpu_buffer_type_get_alloc_size,
                        /* .get_alloc_size_n    = */ NULL,
                        /* .is_host             = */ NULL,  // defaults to false
        },
        /* .device  = */
        dev,
        /* .context = */ NULL
    };

    return &quant_tensor_backend_webgpu_buffer_type;
}

static bool quant_tensor_backend_webgpu_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(dev);
    return buft->iface.get_name == quant_tensor_backend_webgpu_buffer_type_get_name;
}

static bool quant_tensor_webgpu_supported_qtype(quant_tensor_type type) {
    switch (type) {
        case QUANT_TENSOR_TYPE_Q1_0:
        case QUANT_TENSOR_TYPE_Q2_0:
        case QUANT_TENSOR_TYPE_Q4_0:
        case QUANT_TENSOR_TYPE_Q4_1:
        case QUANT_TENSOR_TYPE_Q5_0:
        case QUANT_TENSOR_TYPE_Q5_1:
        case QUANT_TENSOR_TYPE_Q8_0:
        case QUANT_TENSOR_TYPE_Q2_K:
        case QUANT_TENSOR_TYPE_Q3_K:
        case QUANT_TENSOR_TYPE_Q4_K:
        case QUANT_TENSOR_TYPE_Q5_K:
        case QUANT_TENSOR_TYPE_Q6_K:
        case QUANT_TENSOR_TYPE_IQ2_XXS:
        case QUANT_TENSOR_TYPE_IQ2_XS:
        case QUANT_TENSOR_TYPE_IQ2_S:
        case QUANT_TENSOR_TYPE_IQ3_XXS:
        case QUANT_TENSOR_TYPE_IQ3_S:
        case QUANT_TENSOR_TYPE_IQ1_S:
        case QUANT_TENSOR_TYPE_IQ1_M:
        case QUANT_TENSOR_TYPE_IQ4_NL:
        case QUANT_TENSOR_TYPE_IQ4_XS:
        case QUANT_TENSOR_TYPE_MXFP4:
        case QUANT_TENSOR_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

static bool quant_tensor_backend_webgpu_device_supports_op(quant_tensor_backend_dev_t dev, const quant_tensor_tensor * op) {
    quant_tensor_backend_webgpu_device_context * ctx = static_cast<quant_tensor_backend_webgpu_device_context *>(dev->context);

    quant_tensor_tensor * src0 = op->src[0];
    quant_tensor_tensor * src1 = op->src[1];
    quant_tensor_tensor * src2 = op->src[2];

    // on smaller devices (or CI), tensors may be larger than the max storage buffer size
    if (quant_tensor_nbytes(op) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize ||
        (src0 != nullptr &&
         quant_tensor_nbytes(src0) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize) ||
        (src1 != nullptr &&
         quant_tensor_nbytes(src1) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize)) {
        return false;
    }

    bool supports_op = false;
    switch (op->op) {
        case QUANT_TENSOR_OP_NONE:
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_PERMUTE:
        case QUANT_TENSOR_OP_TRANSPOSE:
        case QUANT_TENSOR_OP_RESHAPE:
            supports_op = true;
            break;
        case QUANT_TENSOR_OP_ADD:
        case QUANT_TENSOR_OP_SUB:
        case QUANT_TENSOR_OP_MUL:
        case QUANT_TENSOR_OP_DIV:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type) &&
                          (src1->type == op->type);
            break;
        case QUANT_TENSOR_OP_ADD_ID:
            supports_op = src0->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_CONCAT:
            supports_op = (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_I32);
            break;
        case QUANT_TENSOR_OP_REPEAT:
            supports_op = (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16 || src0->type == QUANT_TENSOR_TYPE_I32 ||
                           src0->type == QUANT_TENSOR_TYPE_I16);
            break;
        case QUANT_TENSOR_OP_DUP:
        case QUANT_TENSOR_OP_CPY:
        case QUANT_TENSOR_OP_CONT:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F16 || op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_I32) &&
                          (src0->type == QUANT_TENSOR_TYPE_F16 || src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_I32);
            break;
        case QUANT_TENSOR_OP_SET:
            supports_op = src0->type == src1->type && src0->type == op->type &&
                          (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_I32);
            break;
        case QUANT_TENSOR_OP_SET_ROWS:
            supports_op = ((op->type == QUANT_TENSOR_TYPE_F16 || op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_Q8_0 ||
                            op->type == QUANT_TENSOR_TYPE_Q4_0) &&
                           (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) &&
                           (src1->type == QUANT_TENSOR_TYPE_I64 || src1->type == QUANT_TENSOR_TYPE_I32));
            break;
        case QUANT_TENSOR_OP_GET_ROWS:
            if (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16 || src0->type == QUANT_TENSOR_TYPE_BF16 ||
                quant_tensor_webgpu_supported_qtype(src0->type)) {
                supports_op = (op->type == QUANT_TENSOR_TYPE_F32);
            } else if (src0->type == QUANT_TENSOR_TYPE_I32) {
                supports_op = op->type == QUANT_TENSOR_TYPE_I32;
            }
            break;
        case QUANT_TENSOR_OP_MUL_MAT:
            {
                switch (src1->type) {
                    case QUANT_TENSOR_TYPE_F16:
                        supports_op |= (src0->type == QUANT_TENSOR_TYPE_F16);
                        break;
                    case QUANT_TENSOR_TYPE_F32:
                        switch (src0->type) {
                            case QUANT_TENSOR_TYPE_F32:
                            case QUANT_TENSOR_TYPE_F16:
                            case QUANT_TENSOR_TYPE_BF16:
                            case QUANT_TENSOR_TYPE_Q1_0:
                            case QUANT_TENSOR_TYPE_Q2_0:
                            case QUANT_TENSOR_TYPE_Q4_0:
                            case QUANT_TENSOR_TYPE_Q4_1:
                            case QUANT_TENSOR_TYPE_Q5_0:
                            case QUANT_TENSOR_TYPE_Q5_1:
                            case QUANT_TENSOR_TYPE_Q8_0:
                            case QUANT_TENSOR_TYPE_Q2_K:
                            case QUANT_TENSOR_TYPE_Q3_K:
                            case QUANT_TENSOR_TYPE_Q4_K:
                            case QUANT_TENSOR_TYPE_Q5_K:
                            case QUANT_TENSOR_TYPE_Q6_K:
                            case QUANT_TENSOR_TYPE_IQ2_XXS:
                            case QUANT_TENSOR_TYPE_IQ2_XS:
                            case QUANT_TENSOR_TYPE_IQ2_S:
                            case QUANT_TENSOR_TYPE_IQ3_XXS:
                            case QUANT_TENSOR_TYPE_IQ3_S:
                            case QUANT_TENSOR_TYPE_IQ1_S:
                            case QUANT_TENSOR_TYPE_IQ1_M:
                            case QUANT_TENSOR_TYPE_IQ4_NL:
                            case QUANT_TENSOR_TYPE_IQ4_XS:
                            case QUANT_TENSOR_TYPE_MXFP4:
                            case QUANT_TENSOR_TYPE_NVFP4:
                                supports_op = true;
                                break;
                            default:
                                break;
                        }
                    default:
                        break;
                }
                if (quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 || quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32) {
                    supports_op = false;
                }
                break;
            }
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            switch (src1->type) {
                case QUANT_TENSOR_TYPE_F16:
                    supports_op |= (src0->type == QUANT_TENSOR_TYPE_F16);
                    break;
                case QUANT_TENSOR_TYPE_F32:
                    switch (src0->type) {
                        case QUANT_TENSOR_TYPE_F32:
                        case QUANT_TENSOR_TYPE_F16:
                        case QUANT_TENSOR_TYPE_BF16:
                        case QUANT_TENSOR_TYPE_Q1_0:
                        case QUANT_TENSOR_TYPE_Q4_0:
                        case QUANT_TENSOR_TYPE_Q4_1:
                        case QUANT_TENSOR_TYPE_Q5_0:
                        case QUANT_TENSOR_TYPE_Q5_1:
                        case QUANT_TENSOR_TYPE_Q8_0:
                        case QUANT_TENSOR_TYPE_Q2_K:
                        case QUANT_TENSOR_TYPE_Q3_K:
                        case QUANT_TENSOR_TYPE_Q4_K:
                        case QUANT_TENSOR_TYPE_Q5_K:
                        case QUANT_TENSOR_TYPE_Q6_K:
                        case QUANT_TENSOR_TYPE_IQ1_S:
                        case QUANT_TENSOR_TYPE_IQ1_M:
                        case QUANT_TENSOR_TYPE_IQ2_XXS:
                        case QUANT_TENSOR_TYPE_IQ2_XS:
                        case QUANT_TENSOR_TYPE_IQ2_S:
                        case QUANT_TENSOR_TYPE_IQ3_XXS:
                        case QUANT_TENSOR_TYPE_IQ3_S:
                        case QUANT_TENSOR_TYPE_IQ4_NL:
                        case QUANT_TENSOR_TYPE_IQ4_XS:
                        case QUANT_TENSOR_TYPE_MXFP4:
                        case QUANT_TENSOR_TYPE_NVFP4:
                            supports_op = true;
                            break;
                        default:
                            break;
                    }
                    break;
                default:
                    break;
            }
            if (quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_BF16 || quant_tensor_prec_get_src(op, 1) == QUANT_TENSOR_PREC_F32) {
                supports_op = false;
            }
            break;
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            {
                // conservative support checks for whether the more resource-intensive shader paths
                // can be used, to avoid cases where flash_attn is assigned to the CPU later on
                // K/V row lists and bias are not supported
                supports_op = op->src[5] == nullptr && !quant_tensor_flash_attn_ext_has_bias(op) &&
                              src0->type == QUANT_TENSOR_TYPE_F32 &&
                              (src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_F16 ||
                               src1->type == QUANT_TENSOR_TYPE_Q4_0 || src1->type == QUANT_TENSOR_TYPE_Q8_0) &&
                              (src2->type == QUANT_TENSOR_TYPE_F32 || src2->type == QUANT_TENSOR_TYPE_F16 ||
                               src2->type == QUANT_TENSOR_TYPE_Q4_0 || src2->type == QUANT_TENSOR_TYPE_Q8_0) &&
                              op->type == QUANT_TENSOR_TYPE_F32;
                if (!supports_op) {
                    break;
                }
                if (quant_tensor_webgpu_tensor_binding_overlap(ctx->webgpu_global_ctx, src1, src2) &&
                    src1->type != src2->type && !(quant_tensor_is_quantized(src1->type) && quant_tensor_is_quantized(src2->type))) {
                    supports_op = false;
                    break;
                }
                const auto & capabilities             = ctx->webgpu_global_ctx->capabilities;
                const size_t storage_offset_alignment = capabilities.limits.minStorageBufferOffsetAlignment;

                // subgroup matrix path requirements
                const bool use_subgroup_matrix = quant_tensor_webgpu_flash_attn_can_use_subgroup_matrix_path(
                    capabilities.supports_subgroup_matrix, capabilities.sg_mat_k, capabilities.sg_mat_n, src0, src2);

                // tile path requirements
                const bool float_vec4_aligned =
                    ((src1->type != QUANT_TENSOR_TYPE_F16 && src1->type != QUANT_TENSOR_TYPE_F32) ||
                     quant_tensor_webgpu_flash_attn_float_vec4_aligned(src1, storage_offset_alignment)) &&
                    ((src2->type != QUANT_TENSOR_TYPE_F16 && src2->type != QUANT_TENSOR_TYPE_F32) ||
                     quant_tensor_webgpu_flash_attn_float_vec4_aligned(src2, storage_offset_alignment));
                const uint32_t k_tile_head_align = (src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_F16) ?
                                                       QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_KV_VEC_WIDTH :
                                                       (uint32_t) quant_tensor_blck_size(src1->type);
                const uint32_t v_tile_head_align = (src2->type == QUANT_TENSOR_TYPE_F32 || src2->type == QUANT_TENSOR_TYPE_F16) ?
                                                       QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_KV_VEC_WIDTH :
                                                       (uint32_t) quant_tensor_blck_size(src2->type);
                const bool     tile_kv_head_dims_aligned =
                    src0->ne[0] % k_tile_head_align == 0 && src2->ne[0] % v_tile_head_align == 0;
                const bool tile_can_dispatch_all_q_rows =
                    capabilities.limits.maxComputeInvocationsPerWorkgroup >=
                    QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_Q_TILE * capabilities.max_subgroup_size;
                const bool use_tile = !use_subgroup_matrix && capabilities.supports_subgroups && float_vec4_aligned &&
                                      tile_kv_head_dims_aligned && tile_can_dispatch_all_q_rows;

                if (!use_subgroup_matrix && !use_tile) {
                    supports_op = false;
                    break;
                }
                const uint32_t q_tile =
                    use_subgroup_matrix ? capabilities.sg_mat_m : QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_Q_TILE;
                const uint32_t kv_granularity = use_subgroup_matrix ? capabilities.sg_mat_n : 1u;
                // same direct read rule as get_flash_attn_pipeline: F16 only, on the subgroup matrix path
                const bool     kv_direct      = use_subgroup_matrix && src1->type == QUANT_TENSOR_TYPE_F16 &&
                                                src2->type == QUANT_TENSOR_TYPE_F16 &&
                                                quant_tensor_webgpu_flash_attn_k_direct(src0, src1, capabilities.sg_mat_k) &&
                                                quant_tensor_webgpu_flash_attn_v_direct(src0, src2, capabilities.sg_mat_k);
                const uint32_t max_kv_tile    = quant_tensor_webgpu_flash_attn_max_kv_tile(
                    capabilities.limits.maxComputeWorkgroupStorageSize, q_tile, kv_granularity, (uint32_t) src0->ne[0],
                    (uint32_t) src2->ne[0], op->src[3] != nullptr, kv_direct);
                // get_flash_attn_pipeline falls back to the register tile path when the subgroup matrix tile does not fit
                const uint32_t fallback_kv_tile =
                    use_subgroup_matrix ?
                        quant_tensor_webgpu_flash_attn_max_kv_tile(
                            capabilities.limits.maxComputeWorkgroupStorageSize, QUANT_TENSOR_WEBGPU_FLASH_ATTN_TILE_Q_TILE, 1u,
                            (uint32_t) src0->ne[0], (uint32_t) src2->ne[0], op->src[3] != nullptr, false) :
                        0u;
                supports_op = max_kv_tile > 0 || fallback_kv_tile > 0;
                break;
            }
        case QUANT_TENSOR_OP_GROUP_NORM:
            {
                bool           valid_type     = (src0->type == QUANT_TENSOR_TYPE_F32 && op->type == QUANT_TENSOR_TYPE_F32) ||
                                                (src0->type == QUANT_TENSOR_TYPE_F16 && op->type == QUANT_TENSOR_TYPE_F16);
                // One workgroup per normalization group within each batch item.
                const uint64_t num_workgroups = uint64_t(quant_tensor_get_op_params_i32(op, 0)) * uint64_t(src0->ne[3]);
                const uint64_t max_per_dim =
                    ctx->webgpu_global_ctx->capabilities.limits.maxComputeWorkgroupsPerDimension;
                const bool dispatch_fits = num_workgroups <= max_per_dim * max_per_dim;
                supports_op              = valid_type && dispatch_fits;
                break;
            }
        case QUANT_TENSOR_OP_RMS_NORM:
        case QUANT_TENSOR_OP_NORM:
        case QUANT_TENSOR_OP_L2_NORM:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32) && quant_tensor_is_contiguous_rows(src0);
            break;
        case QUANT_TENSOR_OP_ROPE:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16;
            break;
        case QUANT_TENSOR_OP_GLU:
            switch (quant_tensor_get_glu_op(op)) {
                case QUANT_TENSOR_GLU_OP_REGLU:
                case QUANT_TENSOR_GLU_OP_GEGLU:
                case QUANT_TENSOR_GLU_OP_SWIGLU:
                case QUANT_TENSOR_GLU_OP_GEGLU_ERF:
                case QUANT_TENSOR_GLU_OP_GEGLU_QUICK:
                case QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP:
                    supports_op = op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16;
                    break;
                case QUANT_TENSOR_GLU_OP_SWIGLU_OAI:
                    supports_op = op->type == QUANT_TENSOR_TYPE_F32;
                    break;
                default:
                    break;
            }
            break;
        case QUANT_TENSOR_OP_SCALE:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_SOFT_MAX:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_UNARY:
            {
                const quant_tensor_unary_op UNARY_OP = quant_tensor_get_unary_op(op);

                switch (UNARY_OP) {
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
                    case QUANT_TENSOR_UNARY_OP_GELU_ERF:
                    case QUANT_TENSOR_UNARY_OP_SOFTPLUS:
                    case QUANT_TENSOR_UNARY_OP_EXPM1:
                    case QUANT_TENSOR_UNARY_OP_FLOOR:
                    case QUANT_TENSOR_UNARY_OP_CEIL:
                    case QUANT_TENSOR_UNARY_OP_ROUND:
                    case QUANT_TENSOR_UNARY_OP_TRUNC:
                    case QUANT_TENSOR_UNARY_OP_XIELU:
                        supports_op =
                            (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
                        break;
                    default:
                        break;
                }
            }
            break;
        case QUANT_TENSOR_OP_TRI:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_DIAG:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_SOLVE_TRI:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32 && src1->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_CONV_2D:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) &&
                          (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) &&
                          (src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_F16);
            break;
        case QUANT_TENSOR_OP_CONV_2D_DW:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) &&
                          (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) &&
                          (src1->type == QUANT_TENSOR_TYPE_F32 || src1->type == QUANT_TENSOR_TYPE_F16) &&
                          (quant_tensor_is_contiguous(src1) || quant_tensor_is_contiguous_channels(src1));
            break;
        case QUANT_TENSOR_OP_IM2COL:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) &&
                          (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16);
            break;
        case QUANT_TENSOR_OP_SSM_CONV:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_SSM_SCAN:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 &&
                          src0->ne[0] <= ctx->webgpu_global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup;
            break;
        case QUANT_TENSOR_OP_GATED_DELTA_NET:
            {
                const uint32_t s_v = (uint32_t) src2->ne[0];
                supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32 && src1->type == QUANT_TENSOR_TYPE_F32 &&
                              src2->type == QUANT_TENSOR_TYPE_F32 && op->src[3]->type == QUANT_TENSOR_TYPE_F32 &&
                              op->src[4]->type == QUANT_TENSOR_TYPE_F32 && op->src[5]->type == QUANT_TENSOR_TYPE_F32 &&
                              s_v <= ctx->webgpu_global_ctx->capabilities.limits.maxComputeInvocationsPerWorkgroup &&
                              quant_tensor_are_same_stride(src0, src1);
            }
            break;
        case QUANT_TENSOR_OP_CLAMP:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_FILL:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_LOG:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_SQR:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_SQRT:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_SIN:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_COS:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) && (src0->type == op->type);
            break;
        case QUANT_TENSOR_OP_ARANGE:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(op);
            break;
        case QUANT_TENSOR_OP_POOL_1D:
        case QUANT_TENSOR_OP_POOL_2D:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(src0);
            break;
        case QUANT_TENSOR_OP_PAD_REFLECT_1D:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_ROLL:
        case QUANT_TENSOR_OP_PAD:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_ARGMAX:
            supports_op = op->type == QUANT_TENSOR_TYPE_I32 && src0->type == QUANT_TENSOR_TYPE_F32;
            break;
        case QUANT_TENSOR_OP_ARGSORT:
            supports_op = op->type == QUANT_TENSOR_TYPE_I32 && src0->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous_rows(src0);
            break;
        case QUANT_TENSOR_OP_TOP_K:
            supports_op = op->type == QUANT_TENSOR_TYPE_I32 && src0->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous_rows(src0);
            break;
        case QUANT_TENSOR_OP_CUMSUM:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == op->type && quant_tensor_is_contiguous_rows(src0);
            break;
        case QUANT_TENSOR_OP_TIMESTEP_EMBEDDING:
            supports_op = src0->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(src0);
            break;
        case QUANT_TENSOR_OP_SUM:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == op->type && quant_tensor_is_contiguously_allocated(src0);
            break;
        case QUANT_TENSOR_OP_COUNT_EQUAL:
            supports_op = src0->type == QUANT_TENSOR_TYPE_I32 && src1->type == QUANT_TENSOR_TYPE_I32 && quant_tensor_is_contiguous(src0) &&
                          quant_tensor_is_contiguous(src1);
            break;
        case QUANT_TENSOR_OP_CONV_TRANSPOSE_1D:
            supports_op = (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16) && src1->type == QUANT_TENSOR_TYPE_F32 &&
                          op->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(src0) && quant_tensor_is_contiguous(src1) &&
                          quant_tensor_get_op_params_i32(op, 0) > 0;
            break;
        case QUANT_TENSOR_OP_COL2IM_1D:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == QUANT_TENSOR_TYPE_F32 && quant_tensor_is_contiguous(src0) &&
                          quant_tensor_is_contiguous(op);
            break;
        case QUANT_TENSOR_OP_SUM_ROWS:
        case QUANT_TENSOR_OP_MEAN:
            supports_op = op->type == QUANT_TENSOR_TYPE_F32 && src0->type == op->type && quant_tensor_is_contiguous_rows(src0);
            break;
        case QUANT_TENSOR_OP_UPSCALE:
            supports_op = (op->type == QUANT_TENSOR_TYPE_F32 || op->type == QUANT_TENSOR_TYPE_F16) &&
                          (src0->type == QUANT_TENSOR_TYPE_F32 || src0->type == QUANT_TENSOR_TYPE_F16);
            break;
        default:
            break;
    }
    if (quant_tensor_nbytes(op) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize ||
        (src0 != nullptr &&
         quant_tensor_nbytes(src0) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize) ||
        (src1 != nullptr &&
         quant_tensor_nbytes(src1) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize) ||
        (src2 != nullptr &&
         quant_tensor_nbytes(src2) > ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize)) {
        supports_op = false;
        WEBGPU_LOG_DEBUG("quant_tensor_webgpu op not supported due to size: ");
    }

    if (!supports_op) {
        WEBGPU_LOG_DEBUG("quant_tensor_webgpu op not supported: "
                         << quant_tensor_op_name(op->op) << " with types dst: " << quant_tensor_type_name(op->type)
                         << ", src0: " << (op->src[0] ? quant_tensor_type_name(op->src[0]->type) : "null")
                         << ", src1: " << (op->src[1] ? quant_tensor_type_name(op->src[1]->type) : "null"));
    } else {
        WEBGPU_LOG_DEBUG("quant_tensor_webgpu op supported: "
                         << quant_tensor_op_name(op->op) << " with types dst: " << quant_tensor_type_name(op->type)
                         << ", src0: " << (op->src[0] ? quant_tensor_type_name(op->src[0]->type) : "null")
                         << ", src1: " << (op->src[1] ? quant_tensor_type_name(op->src[1]->type) : "null"));
    }
    return supports_op;
}

static struct quant_tensor_backend_device_i quant_tensor_backend_webgpu_device_i = {
    /* .get_name             = */ quant_tensor_backend_webgpu_device_get_name,
    /* .get_description      = */ quant_tensor_backend_webgpu_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_webgpu_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_webgpu_device_get_type,
    /* .get_props            = */ quant_tensor_backend_webgpu_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_webgpu_backend_init,
    /* .get_buffer_type      = */ quant_tensor_backend_webgpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ quant_tensor_backend_webgpu_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_webgpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ quant_tensor_backend_webgpu_device_event_new,
    /* .event_free           = */ quant_tensor_backend_webgpu_device_event_free,
    /* .event_synchronize    = */ quant_tensor_backend_webgpu_device_event_synchronize,
};

/* End QUANT_TENSOR Backend Device Interface */

/* QUANT_TENSOR Backend Registration Interface */

static const char * quant_tensor_backend_webgpu_reg_get_name(quant_tensor_backend_reg_t reg) {
    quant_tensor_backend_webgpu_reg_context * ctx = static_cast<quant_tensor_backend_webgpu_reg_context *>(reg->context);
    return ctx->name;
}

static size_t quant_tensor_backend_webgpu_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    quant_tensor_backend_webgpu_reg_context * ctx = static_cast<quant_tensor_backend_webgpu_reg_context *>(reg->context);
    return ctx->device_count;
}

// Only one device is supported for now
static quant_tensor_backend_dev_t quant_tensor_backend_webgpu_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0);
    WEBGPU_LOG_DEBUG("quant_tensor_backend_reg_get_device()");

    WEBGPU_CPU_PROFILE_TOTAL_START(reg_get_device);

    quant_tensor_backend_webgpu_reg_context * reg_ctx = static_cast<quant_tensor_backend_webgpu_reg_context *>(reg->context);

    create_webgpu_device(reg_ctx);

    static quant_tensor_backend_webgpu_device_context device_ctx;
    device_ctx.device_name            = QUANT_TENSOR_WEBGPU_NAME;
    device_ctx.device_desc            = QUANT_TENSOR_WEBGPU_NAME;
    device_ctx.webgpu_global_ctx      = reg_ctx->webgpu_global_ctx;
    // See QUANT_TENSOR Backend Device Interface section
    static quant_tensor_backend_device device = {
        /* .iface   = */ quant_tensor_backend_webgpu_device_i,
        /* .reg     = */ reg,
        /* .context = */ &device_ctx,
    };

    WEBGPU_CPU_PROFILE_TOTAL_END(reg_get_device, reg_ctx->webgpu_global_ctx);
    return &device;
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_webgpu_reg_i = {
    /* .get_name         = */ quant_tensor_backend_webgpu_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_webgpu_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_webgpu_reg_get_device,
    /* .get_proc_address = */ NULL,
};

/* End QUANT_TENSOR Backend Registration Interface */

quant_tensor_backend_reg_t quant_tensor_backend_webgpu_reg() {
    WEBGPU_LOG_DEBUG("quant_tensor_backend_webgpu_reg()");

    // Intentionally leak the global registry context to avoid crashing inside
    // Dawn/Vulkan static teardown during process exit.
    static quant_tensor_backend_webgpu_reg_context * ctx = new quant_tensor_backend_webgpu_reg_context();

    static quant_tensor_backend_reg reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_webgpu_reg_i,
        /* .context     = */ ctx,
    };

    ctx->name         = QUANT_TENSOR_WEBGPU_NAME;
    ctx->device_count = 0;

    // Keep one Dawn/WebGPU instance alive for the lifetime of the static backend
    // registry. Recreating it on repeated registry lookups can invalidate
    // adapter/device references that are still held by the backend/device layer.
    if (ctx->webgpu_global_ctx != nullptr && ctx->webgpu_global_ctx->instance != nullptr) {
        return &reg;
    }

    wgpu::InstanceDescriptor               instance_descriptor{};
    std::vector<wgpu::InstanceFeatureName> instance_features = { wgpu::InstanceFeatureName::TimedWaitAny };
    instance_descriptor.requiredFeatures                     = instance_features.data();
    instance_descriptor.requiredFeatureCount                 = instance_features.size();

#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
    const char * const          instanceEnabledToggles[] = { "allow_unsafe_apis" };
    wgpu::DawnTogglesDescriptor instanceTogglesDesc;
    instanceTogglesDesc.enabledToggles     = instanceEnabledToggles;
    instanceTogglesDesc.enabledToggleCount = 1;
    instance_descriptor.nextInChain        = &instanceTogglesDesc;
#endif

    wgpu::Instance inst              = wgpu::CreateInstance(&instance_descriptor);
    ctx->webgpu_global_ctx           = webgpu_global_context(new webgpu_global_context_struct());
    ctx->webgpu_global_ctx->instance = std::move(inst);

    // Probe for adapter support
    wgpu::Adapter adapter;
    if (ctx->webgpu_global_ctx->instance != nullptr) {
        quant_tensor_backend_webgpu_request_adapter(ctx->webgpu_global_ctx->instance, adapter);
    }

    // WebGPU backend requires f16 support and, on native, implicit device synchronization.
    if (adapter != nullptr && adapter.HasFeature(wgpu::FeatureName::ShaderF16)
#if !defined(__EMSCRIPTEN__) && !defined(__wasi__)
        && adapter.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)
#endif
    ) {
        ctx->device_count = 1;
    }

    return &reg;
}

quant_tensor_backend_t quant_tensor_backend_webgpu_init(void) {
    quant_tensor_backend_reg_t reg = quant_tensor_backend_webgpu_reg();
    if (quant_tensor_backend_reg_dev_count(reg) == 0) {
        return nullptr;
    }
    quant_tensor_backend_dev_t dev = quant_tensor_backend_reg_dev_get(reg, 0);
    return quant_tensor_backend_webgpu_backend_init(dev, nullptr);
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_webgpu_reg)
