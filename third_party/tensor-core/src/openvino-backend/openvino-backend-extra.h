#pragma once

#include "quant_tensor.h"
#include "openvino/runtime/core.hpp"

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <map>
#include <memory>
#include <openvino/core/node.hpp>
#include <openvino/runtime/remote_context.hpp>
#include <openvino/runtime/tensor.hpp>
#include <optional>
#include <string>

// ExtraQuantType enum - defines requantization target formats
// Q4_1_64: u4, group 64, *true* asymmetric (per-group scale and zero point). Note that
// Q4_0_128/Q4_0_C are symmetric despite taking the unsigned branch of quantize_q4_0 -- that branch
// pins zp to 8 with d = max/-8, which is algebraically symmetric.
enum class ExtraQuantType { F16, Q4_0_C, Q8_1_C, Q4_0_128, Q4_0_64, Q8_0_C, Q8_0_32, Q4_1_64 };

ov::Core & ov_singleton_core();

// Get the remote context for the device (returns empty optional for CPU)
std::optional<ov::RemoteContext> quant_tensor_openvino_get_remote_context(const std::string & device);

// Get the compile config for the current device
const ov::AnyMap & quant_tensor_openvino_get_compile_config();

// Get the OpenCL command queue of the device for GPU operations (returns nullptr for CPU/NPU)
cl_command_queue quant_tensor_openvino_get_cl_queue(const std::string & device);

// Intel USM extension function type
typedef cl_int(CL_API_CALL * clEnqueueMemFillINTEL_fn)(cl_command_queue queue,
                                                       void * dst_ptr,
                                                       const void * pattern,
                                                       size_t pattern_size,
                                                       size_t size,
                                                       cl_uint num_events_in_wait_list,
                                                       const cl_event * event_wait_list,
                                                       cl_event * event);

typedef cl_int(CL_API_CALL * clEnqueueMemcpyINTEL_fn)(cl_command_queue queue,
                                                      cl_bool blocking,
                                                      void * dst_ptr,
                                                      const void * src_ptr,
                                                      size_t size,
                                                      cl_uint num_events_in_wait_list,
                                                      const cl_event * event_wait_list,
                                                      cl_event * event);

// Get the clEnqueueMemFillINTEL function pointer (returns nullptr if not available)
clEnqueueMemFillINTEL_fn quant_tensor_openvino_get_clEnqueueMemFillINTEL();

// Get the clEnqueueMemcpyINTEL function pointer (returns nullptr if not available)
clEnqueueMemcpyINTEL_fn quant_tensor_openvino_get_clEnqueueMemcpyINTEL();

// =====================================================
// Global Device Configuration (singleton)
// =====================================================
// Initialized once during backend init from QUANT_TENSOR_OPENVINO_DEVICE env var

struct quant_tensor_openvino_gpu_context {
    ov::RemoteContext remote_context;
    cl_command_queue cl_queue = nullptr;
    size_t max_alloc_size = SIZE_MAX;
};

struct quant_tensor_openvino_device_config {
    std::string device_name = "CPU";
    std::vector<std::string> available_devices;
    std::vector<std::string> selected_devices;
    bool is_npu = false;
    bool initialized = false;
    std::map<std::string, quant_tensor_openvino_gpu_context> gpu_contexts;
    ov::AnyMap compile_config;
    std::unordered_map<std::string, std::string> environment_variables;
    clEnqueueMemFillINTEL_fn cl_mem_fill_fn = nullptr;
    clEnqueueMemcpyINTEL_fn cl_mem_cpy_fn = nullptr;

    void init();
    ~quant_tensor_openvino_device_config();
};

// Get the global device config singleton
quant_tensor_openvino_device_config & quant_tensor_openvino_get_device_config();

// Initialize device config (call during backend init)
void quant_tensor_openvino_init_device_config();

// Get the device name
const std::string & quant_tensor_openvino_get_device_name();

// Get all available physical OpenVINO devices
const std::vector<std::string> & quant_tensor_openvino_get_available_devices();

// Check if the device is in QUANT_TENSOR_OPENVINO_DEVICE
bool quant_tensor_openvino_is_selected_device(const std::string & device);

// Human-readable device name, e.g. "Intel(R) AI Boost (NPU 4000)"; the device id if unavailable
std::string quant_tensor_openvino_get_device_description(const std::string & device_name);

// Environment variable accessors. All QUANT_TENSOR_OPENVINO_* env vars are read once
// during backend init and cached on the device config; consumers must go
// through these helpers (never call ::getenv directly) so behavior stays
// consistent and centralized. A variable must be in the table in
// openvino-backend-extra.cpp, which gives its type: backend init stops on a value
// that does not fit the type (e.g. "1x" for a number, "on" for a toggle).
//
// Use quant_tensor_openvino_getenv_str() for string / path values
// (e.g. QUANT_TENSOR_OPENVINO_DEVICE, QUANT_TENSOR_OPENVINO_CACHE_DIR). The optional
// default_value is returned when the var is unset or empty.
//
// Use quant_tensor_openvino_getenv_int() for boolean toggles and integer settings.
// A toggle is cached as 1 (a positive value) or 0 (zero or a negative value),
// so `if (quant_tensor_openvino_getenv_int(name))` is true iff it is on.
const char * quant_tensor_openvino_getenv_str(const char * var, const char * default_value = nullptr);
// Returns default_value when the variable is unset or empty.
int quant_tensor_openvino_getenv_int(const char * var, int default_value = 0);

// Apply plugin properties given as "KEY=VALUE,KEY=VALUE" (QUANT_TENSOR_OPENVINO_NPU_CONFIG, QUANT_TENSOR_OPENVINO_GPU_CONFIG,
// QUANT_TENSOR_OPENVINO_CPU_CONFIG) to a compile config. They override what the config already holds.
void quant_tensor_openvino_apply_config_overrides(ov::AnyMap & config, const char * spec, const char * device);
// The plugin properties the environment sets for the selected device, as "QUANT_TENSOR_OPENVINO_GPU_CONFIG=..."; empty if none.
std::string quant_tensor_openvino_config_overrides_in_use();

// Memory optimization toggles. QUANT_TENSOR_OPENVINO_MEMORY_OPTIMIZE is an umbrella
// switch; the fine-grained env vars still override it when explicitly set.
bool quant_tensor_openvino_reduce_compile_mem_enabled();
bool quant_tensor_openvino_release_weights_enabled();

// Check if running on NPU
bool quant_tensor_openvino_is_npu();

// Static graphs: NPU, or any device with QUANT_TENSOR_OPENVINO_FORCE_STATIC
bool quant_tensor_openvino_is_static();

// KV-cache slicing: bind the KV cache, and size the KQ masks, at the attended length instead of the full context.
// One mechanism, two modes:
//   dynamic graphs (CPU/GPU): the KV input is a view over the cache; the graph is not recompiled.
//   static graphs (NPU, or any device with QUANT_TENSOR_OPENVINO_FORCE_STATIC): the prefill graph is compiled at a KV window of
//   base*2^k rows (clamped to ctx) covering the attended length and recompiled when it changes; decode keeps the
//   full context unless NPU decode KV windows are on (see quant_tensor_openvino_npu_decode_bucket).
// QUANT_TENSOR_OPENVINO_KV_SLICE: unset or 1 = on with window base 1024, N (a multiple of 256) = on with window base N,
// 0 = off. CPU/GPU dynamic graphs only use it as on/off.
bool quant_tensor_openvino_kv_slice_enabled();
// Static KV window base of QUANT_TENSOR_OPENVINO_KV_SLICE, 0 = off.
int quant_tensor_openvino_kv_slice_base();

// On by default: back NPU buffers with Level Zero host memory; QUANT_TENSOR_OPENVINO_NPU_L0_HOST_TENSORS=0 turns it off.
bool quant_tensor_openvino_npu_l0_host_tensors_enabled();

// On by default: build the static prefill mask directly in the input tensor; QUANT_TENSOR_OPENVINO_NPU_FAST_MASK=0 turns it off.
bool quant_tensor_openvino_npu_fast_mask_enabled();

// NPU-only opt-in performance toggles (all default off). Centralized here so each
// env-var name lives in one place; see docs/backend/OPENVINO.md for semantics.
bool quant_tensor_openvino_npu_hfa_prefill_enabled();
bool quant_tensor_openvino_npu_decode_unfold_enabled();
// Static path (NPU, or any device with QUANT_TENSOR_OPENVINO_FORCE_STATIC): prefill only the KV-writing part of the model
// and compute the logits with one decode step. Pays off for models whose tail layers share earlier layers' KV
// (Gemma 3n/4 E-series), where it skips those layers for prompt tokens. On by default (it only applies to graphs
// with KV-shared attention, at most one output token per batch, and no HFA prefill);
// QUANT_TENSOR_OPENVINO_KV_ONLY_PREFILL=0 turns it off.
bool quant_tensor_openvino_kv_only_prefill_enabled();
// Gather the rows of large embedding tables on the host and feed them to the static graph as an input, instead of
// binding the whole table to the NPU (NPUW lifts it to a function input, and gathering from an input that large
// costs about as much as streaming the table).
bool quant_tensor_openvino_npu_host_gather_enabled();

// QUANT_TENSOR_OPENVINO_NPU_BLOB_PREBUILD (default 1), with QUANT_TENSOR_OPENVINO_KV_SLICE on: static NPU decode also attends a KV
// window of base*2^k rows (clamped to ctx, base from QUANT_TENSOR_OPENVINO_KV_SLICE) instead of the whole ctx, with one
// decode model per window, all built/imported with the prefill/decode pair.
// The prefill windows are aligned to the decode windows, and with the weightless bank the prefill models of every
// window are exported too (and preloaded with head-major KV).
// Returns the window base, 0 = off (QUANT_TENSOR_OPENVINO_NPU_BLOB_PREBUILD=0 or QUANT_TENSOR_OPENVINO_KV_SLICE=0: decode attends
// the full ctx).
int quant_tensor_openvino_npu_decode_bucket();

// Smallest base*2^k covering rows, clamped to ctx.
int quant_tensor_openvino_static_kv_window(int rows, int ctx, int base);

// Rows the dynamic GPU graph attends for a batch of n_tokens tokens per sequence, clamped to ctx. The GPU plugin keeps
// memory for each attended length, so a long context should use a few lengths:
//   prompt batches (more than 16 tokens): the next power of two, as quant_tensor_openvino_static_kv_window(). The memory kept
//   per length grows with the batch size.
//   decode batches: the next multiple of 2^k / 4 (2^k <= rows < 2^(k+1)) and of 256, four lengths per power of two.
//   Decode reads every attended row, so it keeps the masked rows to at most 25% instead of up to 100%.
int quant_tensor_openvino_gpu_kv_window(int rows, int ctx, int n_tokens);

// On-demand NPU KV cache (QUANT_TENSOR_OPENVINO_NPU_KV_ON_DEMAND): the quant_tensor KV buffer stays non-resident and the
// NPU binds per-tensor L0 storage that grows (base*2^k rows, base = KV_SLICE window base or 1024) with the rows in use.
bool quant_tensor_openvino_npu_kv_on_demand_enabled();
// On-demand KV with BLOB_PREBUILD and KV_SLICE: K storage is [heads][rows][head_size] and V storage is
// [heads][head_size][rows] (head-major with heads * head_size channels); every static graph binds the whole storage
// as [1, heads, rows, head_size] / [1, heads, head_size, rows], and attention uses V^T.
bool quant_tensor_openvino_npu_kv_head_major_enabled();

// NPU with QUANT_TENSOR_OPENVINO_COMPILED_MODEL_CACHE_DIR: graphs with a KV cache are cached as weightless blobs plus one
// shared weights file. Valid blobs are imported; otherwise the models are compiled and exported. The raw GGUF
// weights are kept, and requantization is skipped on a warm hit.
bool quant_tensor_openvino_npu_weightless_cache_enabled();
// QUANT_TENSOR_OPENVINO_SELF_CONTAINED_MMAP=1 with the NPU weightless cache
bool quant_tensor_openvino_self_contained_mmap_enabled();
void quant_tensor_openvino_kv_storage_register(void * data, size_t row_bytes, size_t rows);
void quant_tensor_openvino_kv_storage_unregister(const void * base, size_t size);
// Storage address backing quant_tensor address `ptr` with at least `bytes` valid (grown if needed);
// nullptr if `ptr` is not inside an on-demand KV tensor.
void * quant_tensor_openvino_kv_storage(const void * ptr, size_t bytes);
// Grows the storage of the on-demand KV tensor at `data` to at least `rows` rows (head-major when heads > 0);
// true if existing storage moved.
bool quant_tensor_openvino_kv_storage_reserve(const void * data, size_t rows, size_t heads = 0);
// Rows currently backed by storage for the on-demand KV tensor at `data` (0 if none).
size_t quant_tensor_openvino_kv_storage_capacity(const void * data);
enum quant_tensor_openvino_kv_copy_op { QUANT_TENSOR_OPENVINO_KV_READ, QUANT_TENSOR_OPENVINO_KV_WRITE, QUANT_TENSOR_OPENVINO_KV_FILL };
// Host access by quant_tensor address in the quant_tensor row layout (FILL uses *host as the byte value); false if not on-demand KV.
bool quant_tensor_openvino_kv_storage_copy(const void * ptr, void * host, size_t size, quant_tensor_openvino_kv_copy_op op);
// Writes rows [dst_row, dst_row + n) of head-major storage of the KV tensor at `data` from `src`, laid out as
// [heads][src_stride] entries of (row_bytes / heads) bytes, starting at entry src_col of every head.
// False if `data` is not head-major on-demand KV.
bool quant_tensor_openvino_kv_storage_write_rows(const void * data, const void * src, size_t src_stride, size_t src_col,
                                         size_t dst_row, size_t n);
void quant_tensor_openvino_kv_storage_clear(const void * base, size_t size, uint8_t value);

// Check if running on a GPU (GPU, GPU.0, GPU.1, ...)
bool quant_tensor_openvino_is_gpu();

// Read n_seq_active and attention_size(_swa) from the KQ mask shape (off with QUANT_TENSOR_OPENVINO_DISABLE_SHAPE_FROM_MASK=1)
bool quant_tensor_openvino_shape_from_mask_enabled();

// Manual GQA attention instead of SDPA (QUANT_TENSOR_OPENVINO_MANUAL_GQA_ATTN, on GPU by default)
bool quant_tensor_openvino_manual_gqa_enabled();

// Bind the stateless GPU KV cache in the 4-D in-place layout (see Quant-tensorOvDecoder::is_kvcache_4d)
bool quant_tensor_openvino_kv_4d_enabled();

// GDN q pre-scale for eligible graphs on the NPU static path. On by default;
// QUANT_TENSOR_OPENVINO_GDN_Q_SCALE=0 (or a negative or non-numeric value) turns it off.
bool quant_tensor_openvino_gdn_prescale_enabled();

// GDN q pre-scale factor (NPU static path, keeps the tiny GDN output above the
// f16 subnormal range). Defaults to 64.0f and is clamped to a minimum of
// 64.0f. Only consulted when quant_tensor_openvino_gdn_prescale_enabled() is true.
float quant_tensor_openvino_gdn_q_scale();

// Keep the GDN state in the OV op layout [B, H_v, key_dim, value_dim], skipping two transposes per layer.
// Only the OpenVINO backend may then read the state. NPU only, enabled when QUANT_TENSOR_OPENVINO_GDN_NATIVE_STATE is a positive integer.
bool quant_tensor_openvino_gdn_native_state_enabled();

// True when the device is an NPU with DEVICE_ARCHITECTURE 4000 (Lunar Lake).
bool quant_tensor_openvino_npu_is_4000();

// Translate GATED_DELTA_NET into a MatMul decomposition instead of the GatedDeltaNet op: chunked for multi-token
// graphs (prefill), one step for single-token graphs (decode).
// The NPU4000 GDN prefill kernel drives the DPU from SHAVE, which the LNL firmware does not support. On Linux the
// decode kernel loses the device too (ZE_RESULT_ERROR_DEVICE_LOST).
// Default: on for NPU4000 only. QUANT_TENSOR_OPENVINO_GDN_DECOMPOSE=0 turns it off, a positive integer forces it on.
// Snapshot (MTP) graphs still use the op.
bool quant_tensor_openvino_gdn_decompose_enabled();

// Translate the MoE block of a model (router, experts, expert sum) into the batched form of the NPUW MoE support:
// every expert is computed (Tile + batched MatMul) and weighted by scattered router scores, and NPUW runs only the
// routed experts. The NPU has no GatherMatmul.
// On for the NPU, and with QUANT_TENSOR_OPENVINO_FORCE_STATIC on the CPU or the GPU, which then computes every expert: that
// mode reproduces the NPU path to check the translation.
bool quant_tensor_openvino_moe_tiled_enabled();

// Tokens per chunk of the decomposed GATED_DELTA_NET: QUANT_TENSOR_OPENVINO_GDN_DECOMPOSE_CHUNK,
// a power of 2 in [2, 128], default 16.
int quant_tensor_openvino_gdn_decompose_chunk();

// Largest single memory object the device can allocate, SIZE_MAX when there is no known limit
size_t quant_tensor_openvino_max_alloc_size(const std::string & device);

// Host weight-buffer release (QUANT_TENSOR_OPENVINO_RELEASE_WEIGHTS, GPU only).
// release: madvise(MADV_DONTNEED) the buffers whose weights all came from the model file, dropping their RSS.
// restore: write the released buffers again from the model file; false (logged) if the file cannot be read.
void quant_tensor_openvino_unregister_weight_buffer(const void * data);
void quant_tensor_openvino_release_weight_buffers();
bool quant_tensor_openvino_restore_weight_buffers();

// Get requantization type for a tensor type (returns nullopt if no requant needed)
std::optional<ExtraQuantType> quant_tensor_openvino_get_requant_type(const quant_tensor_tensor * tensor, bool no_requant = false);

// True if an asymmetric weight keeps an exact f16 zero point instead of a rounded integer one.
// Always true for MoE expert weights (llama.cpp's *_exps / *_chexps tensors). Other weights need
// QUANT_TENSOR_OPENVINO_EXACT_ZERO_POINT.
bool quant_tensor_openvino_use_exact_zero_point(const quant_tensor_tensor * tensor);

// =====================================================
// OpenVINO Tensor Extra Types
// =====================================================
// These types are stored in tensor->extra by the OpenVINO backend buffer.
// They allow:
// 1. Pre-built ov::Constant nodes for weights (avoiding memcpy during graph construction)
// 2. ov::Tensor wrappers for KV cache / compute tensors (for direct use with infer_request)

// Base class for OpenVINO tensor extra data
struct quant_tensor_openvino_extra_base {
    enum class Type { WEIGHT, QUANTIZED_WEIGHT, TENSOR };
    Type type;
    virtual ~quant_tensor_openvino_extra_base() = default;
protected:
    explicit quant_tensor_openvino_extra_base(Type t) : type(t) {}
};

// Extra data for F16/F32/BF16 weight tensors - stores the pre-built weight node
struct quant_tensor_openvino_weight_extra : public quant_tensor_openvino_extra_base {
    ov::Tensor weights;                     // The underlying weight data tensor
    std::shared_ptr<ov::Node> weight_node;  // Pre-built OpenVINO weight node

    quant_tensor_openvino_weight_extra(ov::Tensor w, std::shared_ptr<ov::Node> n) :
        quant_tensor_openvino_extra_base(Type::WEIGHT),
        weights(std::move(w)),
        weight_node(std::move(n)) {}
};

// Extra data for quantized weight tensors - stores extracted weights/scales/zp and weight node
struct quant_tensor_openvino_quantized_weight_extra : public quant_tensor_openvino_extra_base {
    ov::Tensor weights;                     // U4 or U8 extracted weights
    ov::Tensor scales;                      // F16 scales
    ov::Tensor zp;                          // U4 or U8 zero points (same type as weights)
    std::shared_ptr<ov::Node> weight_node;  // Pre-built OpenVINO weight subgraph

    quant_tensor_openvino_quantized_weight_extra(ov::Tensor w, ov::Tensor s, ov::Tensor z, std::shared_ptr<ov::Node> n) :
        quant_tensor_openvino_extra_base(Type::QUANTIZED_WEIGHT),
        weights(std::move(w)),
        scales(std::move(s)),
        zp(std::move(z)),
        weight_node(std::move(n)) {}
};

// Extra data for KV cache / compute tensors - stores ov::Tensor for infer_request
struct quant_tensor_openvino_tensor_extra : public quant_tensor_openvino_extra_base {
    std::shared_ptr<ov::Tensor> tensor;  // For direct use with infer_request
    const void * data;                   // tensor->data that `tensor` wraps

    quant_tensor_openvino_tensor_extra(std::shared_ptr<ov::Tensor> t, const void * data) :
        quant_tensor_openvino_extra_base(Type::TENSOR),
        tensor(std::move(t)),
        data(data) {}
};

// =====================================================
// Extracted Size Calculation for Quantized Tensors
// =====================================================
// For quantized tensors, we need extra space to store extracted weights, scales, and zero points.
// Returns the total size needed in the buffer for extracted data.

struct quant_tensor_openvino_extracted_layout {
    size_t total_size = 0;      // Total bytes needed
    size_t weights_offset = 0;  // Offset to weights in buffer
    size_t weights_size = 0;    // Size of weights in bytes
    size_t scales_offset = 0;   // Offset to scales in buffer
    size_t scales_size = 0;     // Size of scales in bytes
    size_t zp_offset = 0;       // Offset to zero points in buffer
    size_t zp_size = 0;         // Size of zero points in bytes (U4 or U8)
    bool is_u4;                 // true for U4 weights, false for U8
    int64_t weights_per_block;  // weights per scale/zp block
    bool is_symmetric;          // true for symmetric quantization

    // Requantization info
    bool is_requant = false;                     // true if this tensor needs requantization
    std::optional<ExtraQuantType> requant_type;  // target requant type if is_requant
};

// Calculate the buffer layout for extracted quantized data
quant_tensor_openvino_extracted_layout quant_tensor_openvino_get_extracted_layout(const quant_tensor_tensor * tensor, bool use_bias = false);

quant_tensor_openvino_tensor_extra * quant_tensor_openvino_create_tensor_extra(const quant_tensor_tensor * tensor,
                                                               bool is_remote,
                                                               const std::string & device);

// Check if a tensor's buffer uses remote (device) memory (e.g. GPU USM)
bool quant_tensor_openvino_buffer_is_remote(const quant_tensor_tensor * tensor);

// Register an extra with the tensor's OpenVINO buffer context for proper lifetime management.
// This sets tensor->extra and tracks the extra in the buffer context for cleanup.
void quant_tensor_openvino_buffer_register_extra(quant_tensor_tensor * tensor, quant_tensor_openvino_extra_base * extra);

// =====================================================
// OpenVINO Backend Context and Interface
// =====================================================
struct quant_tensor_backend_openvino_context {
    int device = 0;
    std::string name = "OpenVINO";
    std::string description = "OpenVINO Backend Context";

    std::shared_ptr<void> runtime_context = nullptr;

    quant_tensor_backend_openvino_context() = default;
};
