// TPU backend via PJRT (libtpu), dlopen-loaded at runtime.
//
// STATUS: implemented, UNVERIFIED on hardware. This backend has never run
// on a TPU: it was written against the vendored PJRT C API header
// (pjrt_c_api.h, OpenXLA, Apache-2.0) and the libtpu plugin conventions
// (dlopen libtpu.so, GetPjrtApi, PJRT_Plugin_Initialize, then
// PJRT_Client_Create), and compile-checked on Linux (syntax) and Windows
// (non-Linux stub path) only. First real compile/run must happen on a
// TPU host (Colab TPU runtime / GCP TPU VM) with libtpu present.
//
// Design (v1, deliberately small but real):
// - Runtime: libtpu.so is dlopen'ed (never linked); client + ALL
//   addressable devices are created once per process (singleton runtime).
// - Buffer type: one flat U8 PJRT buffer backs all tensors of a graph
//   allocation (the framework's linear allocator carves tensors out of
//   it). set/get stage through host copies of the flat buffer. This is
//   correct but slow; per-tensor typed buffers + caching are a later
//   optimization (see README.md "Roadmap").
// - graph_compute: the quant_tensor graph is partitioned into contiguous
//   segments (balanced by output elements) - one segment per addressable
//   device, cycling when segments outnumber devices - and each segment is
//   translated to an MHLO module (text), compiled with
//   PJRT_Client_Compile (format "mlir", cached process-wide by module
//   text), executed on its device, and every compute-op result copied
//   back through the flat staging buffer. Segments run sequentially in
//   graph order (activation copies between segments go through host
//   staging), so all chips are utilized across a run but a single graph
//   does not execute truly in parallel; SPMD sharding is future work
//   (see README.md). Supported subset (anything else fails loudly by op name,
//   before any execution): NONE leaves, VIEW/RESHAPE, CPY/CONT,
//   ADD/SUB/MUL/DIV, UNARY (SILU/NEG/ABS/RELU), SCALE, RMS_NORM,
//   SOFT_MAX, MUL_MAT (float types). Compute is done in F32 (inputs are
//   converted at the boundary), outputs converted back to dst type.
// - Non-Linux builds keep a loud-fail runtime (init returns NULL), so
//   requesting this backend anywhere without libtpu errors by name in
//   the executor instead of silently falling back to CPU.

#include "quant_tensor.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_tpu.h"
#include "quant_tensor_backend_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include "pjrt_c_api.h"
#define QUANT_TENSOR_TPU_HAVE_PJRT 1
#else
#define QUANT_TENSOR_TPU_HAVE_PJRT 0
#endif

namespace {

#if QUANT_TENSOR_TPU_HAVE_PJRT

struct tpu_runtime {
    void * dlhandle = nullptr;
    const PJRT_Api * api = nullptr;
    PJRT_Client * client = nullptr;
    PJRT_Device * device = nullptr; // devices[0]: staging buffer home
    std::vector<PJRT_Device *> devices; // all addressable devices (logical id = index)
    size_t num_devices = 0;
    // Compiled executables by module text; process-lifetime (never
    // destroyed) so per-token decode does not recompile every run.
    std::unordered_map<std::string, PJRT_LoadedExecutable *> exec_cache;
};

bool tpu_pjrt_ok(tpu_runtime * rt, PJRT_Error * err, const char * what) {
    if (err == nullptr) {
        return true;
    }
    std::string msg = "<no message available>";
    if (rt != nullptr && rt->api != nullptr && rt->api->PJRT_Error_Message != nullptr) {
        PJRT_Error_Message_Args args{};
        args.struct_size = sizeof(args);
        args.error = err;
        rt->api->PJRT_Error_Message(&args);
        if (args.message != nullptr && args.message_size > 0) {
            msg.assign(args.message, args.message_size);
        }
    }
    std::fprintf(stderr, "[quant-tensor-tpu] %s failed: %s\n", what, msg.c_str());
    if (rt != nullptr && rt->api != nullptr && rt->api->PJRT_Error_Destroy != nullptr) {
        PJRT_Error_Destroy_Args dargs{};
        dargs.struct_size = sizeof(dargs);
        dargs.error = err;
        rt->api->PJRT_Error_Destroy(&dargs);
    }
    return false;
}

bool tpu_await_event(tpu_runtime * rt, PJRT_Event * event, const char * what) {
    if (event == nullptr) {
        return true;
    }
    PJRT_Event_Await_Args args{};
    args.struct_size = sizeof(args);
    args.event = event;
    bool ok = tpu_pjrt_ok(rt, rt->api->PJRT_Event_Await(&args), what);
    PJRT_Event_Destroy_Args dargs{};
    dargs.struct_size = sizeof(dargs);
    dargs.event = event;
    rt->api->PJRT_Event_Destroy(&dargs);
    return ok;
}

// Create a typed PJRT buffer from a host copy. Awaits the transfer, so the
// host bytes may be freed on return.
PJRT_Buffer * tpu_buffer_from_host(tpu_runtime * rt, PJRT_Device * device, const void * data, size_t size,
                                   PJRT_Buffer_Type type, const int64_t * dims, size_t num_dims,
                                   const char * what) {
    PJRT_Client_BufferFromHostBuffer_Args args{};
    args.struct_size = sizeof(args);
    args.client = rt->client;
    args.data = data;
    args.type = type;
    args.dims = dims;
    args.num_dims = num_dims;
    args.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    args.device = device != nullptr ? device : rt->device;
    if (!tpu_pjrt_ok(rt, rt->api->PJRT_Client_BufferFromHostBuffer(&args), what)) {
        return nullptr;
    }
    if (!tpu_await_event(rt, args.done_with_host_buffer, what)) {
        PJRT_Buffer_Destroy_Args dargs{};
        dargs.struct_size = sizeof(dargs);
        dargs.buffer = args.buffer;
        rt->api->PJRT_Buffer_Destroy(&dargs);
        return nullptr;
    }
    return args.buffer;
}

void tpu_buffer_destroy(tpu_runtime * rt, PJRT_Buffer * buffer) {
    if (buffer == nullptr) {
        return;
    }
    PJRT_Buffer_Destroy_Args args{};
    args.struct_size = sizeof(args);
    args.buffer = buffer;
    rt->api->PJRT_Buffer_Destroy(&args);
}

// Copy a whole PJRT buffer to host. Returns false on any PJRT error.
bool tpu_buffer_to_host(tpu_runtime * rt, PJRT_Buffer * buffer, std::vector<uint8_t> & out, const char * what) {
    PJRT_Buffer_ToHostBuffer_Args args{};
    args.struct_size = sizeof(args);
    args.src = buffer;
    args.dst = nullptr;
    args.dst_size = 0;
    if (!tpu_pjrt_ok(rt, rt->api->PJRT_Buffer_ToHostBuffer(&args), what)) {
        return false;
    }
    // The size query itself enqueues a copy with an event we must retire.
    if (args.event != nullptr) {
        tpu_await_event(rt, args.event, what);
    }
    out.assign(args.dst_size, 0);
    args.dst = out.data();
    args.dst_size = out.size();
    args.event = nullptr;
    if (!tpu_pjrt_ok(rt, rt->api->PJRT_Buffer_ToHostBuffer(&args), what)) {
        return false;
    }
    return tpu_await_event(rt, args.event, what);
}

tpu_runtime * tpu_runtime_try_load() {
    static tpu_runtime * rt = []() -> tpu_runtime * {
        const char * env_lib = std::getenv("QUANT_TENSOR_TPU_LIB");
        const char * candidates[] = {
            env_lib != nullptr && env_lib[0] != '\0' ? env_lib : "libtpu.so",
            "libtpu.so",
            "/usr/lib/libtpu.so",
            "libtpu.so.0",
            "/usr/local/lib/libtpu.so",
        };
        void * handle = nullptr;
        for (const char * path : candidates) {
            handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (handle != nullptr) {
                break;
            }
        }
        if (handle == nullptr) {
            std::fprintf(stderr, "[quant-tensor-tpu] dlopen(libtpu) failed (tried QUANT_TENSOR_TPU_LIB env, libtpu.so, /usr/lib/libtpu.so): %s\n",
                         dlerror() != nullptr ? dlerror() : "<unknown>");
            return nullptr;
        }
        using get_pjrt_api_fn = const PJRT_Api * (*)();
        get_pjrt_api_fn get_api = reinterpret_cast<get_pjrt_api_fn>(dlsym(handle, "GetPjrtApi"));
        if (get_api == nullptr) {
            get_api = reinterpret_cast<get_pjrt_api_fn>(dlsym(handle, "PJRT_Api_GetPjrtApi"));
        }
        if (get_api == nullptr) {
            std::fprintf(stderr, "[quant-tensor-tpu] GetPjrtApi symbol not found in libtpu\n");
            dlclose(handle);
            return nullptr;
        }
        const PJRT_Api * api = get_api();
        if (api == nullptr) {
            std::fprintf(stderr, "[quant-tensor-tpu] GetPjrtApi returned NULL\n");
            dlclose(handle);
            return nullptr;
        }
        if (api->pjrt_api_version.major_version != PJRT_API_MAJOR) {
            std::fprintf(stderr, "[quant-tensor-tpu] PJRT API major mismatch: plugin %d, header %d\n",
                         api->pjrt_api_version.major_version, PJRT_API_MAJOR);
            dlclose(handle);
            return nullptr;
        }
        auto * runtime = new tpu_runtime();
        runtime->dlhandle = handle;
        runtime->api = api;
        {
            PJRT_Plugin_Initialize_Args args{};
            args.struct_size = sizeof(args);
            if (!tpu_pjrt_ok(runtime, api->PJRT_Plugin_Initialize(&args), "PJRT_Plugin_Initialize")) {
                delete runtime;
                return nullptr;
            }
        }
        {
            PJRT_Client_Create_Args args{};
            args.struct_size = sizeof(args);
            if (!tpu_pjrt_ok(runtime, api->PJRT_Client_Create(&args), "PJRT_Client_Create")) {
                delete runtime;
                return nullptr;
            }
            runtime->client = args.client;
        }
        {
            PJRT_Client_AddressableDevices_Args args{};
            args.struct_size = sizeof(args);
            args.client = runtime->client;
            if (!tpu_pjrt_ok(runtime, api->PJRT_Client_AddressableDevices(&args), "PJRT_Client_AddressableDevices")) {
                delete runtime;
                return nullptr;
            }
            runtime->num_devices = args.num_addressable_devices;
            if (runtime->num_devices == 0 || args.addressable_devices == nullptr) {
                std::fprintf(stderr, "[quant-tensor-tpu] PJRT client reports no addressable TPU devices\n");
                delete runtime;
                return nullptr;
            }
            runtime->device = args.addressable_devices[0];
            for (size_t di = 0; di < runtime->num_devices; ++di) {
                runtime->devices.push_back(args.addressable_devices[di]);
            }
        }
        return runtime;
    }();
    return rt;
}

#else // !QUANT_TENSOR_TPU_HAVE_PJRT

struct tpu_runtime {
    int unused = 0;
    size_t num_devices = 0; // always 0 here (no PJRT runtime off-Linux); keeps reg queries compiling
};

tpu_runtime * tpu_runtime_try_load() {
    return nullptr; // no PJRT runtime exists on this platform (see header comment)
}

#endif // QUANT_TENSOR_TPU_HAVE_PJRT

tpu_runtime * tpu_runtime_get() {
    return tpu_runtime_try_load();
}

// ---------------------------------------------------------------------------
// Buffer type: one flat U8 PJRT buffer per allocation. The framework's
// linear allocator carves tensors out of it and sets tensor->data to
// base_token + offset before calling init_tensor, which is where the
// offset is recorded. base_token is a real 256-aligned allocation that is
// never dereferenced (device data is never host-addressable); it exists so
// tensor->data is non-NULL and alignment assertions hold.
// ---------------------------------------------------------------------------

// 256-aligned token allocation (never dereferenced; exists so tensor->data
// pointers are non-NULL and 256-aligned for the framework allocator).
void * tpu_aligned_token_alloc() {
#if defined(_WIN32)
    return _aligned_malloc(256, 256);
#else
    return std::aligned_alloc(256, 256);
#endif
}

void tpu_aligned_token_free(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct tpu_buffer_ctx {
    tpu_runtime * rt = nullptr;
#if QUANT_TENSOR_TPU_HAVE_PJRT
    PJRT_Buffer * flat = nullptr;
#endif
    size_t size = 0;
    void * base_token = nullptr;
    std::unordered_map<const struct quant_tensor_tensor *, size_t> offsets;
};

#if QUANT_TENSOR_TPU_HAVE_PJRT
PJRT_Buffer * tpu_flat_from_host(tpu_runtime * rt, const uint8_t * data, size_t size) {
    const int64_t dims[1] = { static_cast<int64_t>(size) };
    return tpu_buffer_from_host(rt, rt->device, data, size, PJRT_Buffer_Type_U8, dims, 1, "TPU buffer alloc (host->device)");
}
#endif

const char * tpu_buft_get_name(quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(buft);
    return "TPU";
}

// Forward declaration: the buffer vtable is defined after the buffer
// functions below, but alloc_buffer already needs to pass it to
// quant_tensor_backend_buffer_init.
extern struct quant_tensor_backend_buffer_i tpu_buffer_i;

quant_tensor_backend_buffer_t tpu_buft_alloc_buffer(quant_tensor_backend_buffer_type_t buft, size_t size) {
    tpu_runtime * rt = tpu_runtime_get();
    if (rt == nullptr) {
        return nullptr;
    }
    auto * ctx = new tpu_buffer_ctx();
    ctx->rt = rt;
    ctx->size = std::max<size_t>(size, 1);
    ctx->base_token = tpu_aligned_token_alloc();
    if (ctx->base_token == nullptr) {
        delete ctx;
        return nullptr;
    }
#if QUANT_TENSOR_TPU_HAVE_PJRT
    {
        std::vector<uint8_t> zeros(ctx->size, 0);
        ctx->flat = tpu_flat_from_host(rt, zeros.data(), zeros.size());
        if (ctx->flat == nullptr) {
            tpu_aligned_token_free(ctx->base_token);
            delete ctx;
            return nullptr;
        }
    }
#endif
    return quant_tensor_backend_buffer_init(buft, tpu_buffer_i, ctx, ctx->size);
}

enum quant_tensor_status tpu_buffer_init_tensor(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
    if (tensor->data == nullptr || static_cast<char *>(tensor->data) < static_cast<char *>(ctx->base_token)) {
        return QUANT_TENSOR_STATUS_FAILED;
    }
    ctx->offsets[tensor] = static_cast<size_t>(static_cast<char *>(tensor->data) - static_cast<char *>(ctx->base_token));
    return QUANT_TENSOR_STATUS_SUCCESS;
}

size_t tpu_tensor_offset(tpu_buffer_ctx * ctx, const struct quant_tensor_tensor * tensor) {
    auto it = ctx->offsets.find(tensor);
    if (it != ctx->offsets.end()) {
        return it->second;
    }
    if (tensor->view_src != nullptr) {
        auto sit = ctx->offsets.find(tensor->view_src);
        if (sit != ctx->offsets.end()) {
            return sit->second + tensor->view_offs;
        }
    }
    std::fprintf(stderr, "[quant-tensor-tpu] tensor '%s' has no recorded offset in its TPU buffer\n", tensor->name);
    return SIZE_MAX;
}

#if QUANT_TENSOR_TPU_HAVE_PJRT
bool tpu_stage_read(tpu_buffer_ctx * ctx, std::vector<uint8_t> & out) {
    return tpu_buffer_to_host(ctx->rt, ctx->flat, out, "TPU buffer read (device->host)");
}

bool tpu_stage_write(tpu_buffer_ctx * ctx, const std::vector<uint8_t> & bytes) {
    PJRT_Buffer * fresh = tpu_flat_from_host(ctx->rt, bytes.data(), bytes.size());
    if (fresh == nullptr) {
        return false;
    }
    tpu_buffer_destroy(ctx->rt, ctx->flat);
    ctx->flat = fresh;
    return true;
}
#endif

void tpu_buffer_set_tensor(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor,
                           const void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
    const size_t base = tpu_tensor_offset(ctx, tensor);
    if (base == SIZE_MAX) {
        return;
    }
#if QUANT_TENSOR_TPU_HAVE_PJRT
    std::vector<uint8_t> stage;
    if (!tpu_stage_read(ctx, stage)) {
        return;
    }
    std::memcpy(stage.data() + base + offset, data, size);
    tpu_stage_write(ctx, stage);
#else
    QUANT_TENSOR_UNUSED(ctx);
    QUANT_TENSOR_UNUSED(data);
    QUANT_TENSOR_UNUSED(offset);
    QUANT_TENSOR_UNUSED(size);
#endif
}

void tpu_buffer_get_tensor(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * tensor,
                           void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
    const size_t base = tpu_tensor_offset(ctx, tensor);
    if (base == SIZE_MAX) {
        return;
    }
#if QUANT_TENSOR_TPU_HAVE_PJRT
    std::vector<uint8_t> stage;
    if (!tpu_stage_read(ctx, stage)) {
        return;
    }
    std::memcpy(data, stage.data() + base + offset, size);
#else
    QUANT_TENSOR_UNUSED(ctx);
    QUANT_TENSOR_UNUSED(data);
    QUANT_TENSOR_UNUSED(offset);
    QUANT_TENSOR_UNUSED(size);
#endif
}

void tpu_buffer_memset_tensor(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor,
                              uint8_t value, size_t offset, size_t size) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
    const size_t base = tpu_tensor_offset(ctx, tensor);
    if (base == SIZE_MAX) {
        return;
    }
#if QUANT_TENSOR_TPU_HAVE_PJRT
    std::vector<uint8_t> stage;
    if (!tpu_stage_read(ctx, stage)) {
        return;
    }
    std::memset(stage.data() + base + offset, value, size);
    tpu_stage_write(ctx, stage);
#else
    QUANT_TENSOR_UNUSED(ctx);
    QUANT_TENSOR_UNUSED(value);
    QUANT_TENSOR_UNUSED(offset);
    QUANT_TENSOR_UNUSED(size);
#endif
}

bool tpu_buffer_cpy_tensor(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * src,
                           struct quant_tensor_tensor * dst) {
    if (quant_tensor_nbytes(src) != quant_tensor_nbytes(dst)) {
        return false;
    }
    std::vector<uint8_t> tmp(quant_tensor_nbytes(src));
    quant_tensor_backend_tensor_get(src, tmp.data(), 0, tmp.size());
    quant_tensor_backend_tensor_set(dst, tmp.data(), 0, tmp.size());
    QUANT_TENSOR_UNUSED(buffer);
    return true;
}

void tpu_buffer_clear(quant_tensor_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
#if QUANT_TENSOR_TPU_HAVE_PJRT
    std::vector<uint8_t> stage(ctx->size, value);
    tpu_stage_write(ctx, stage);
#else
    QUANT_TENSOR_UNUSED(ctx);
    QUANT_TENSOR_UNUSED(value);
#endif
}

void tpu_buffer_free(quant_tensor_backend_buffer_t buffer) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
#if QUANT_TENSOR_TPU_HAVE_PJRT
    tpu_buffer_destroy(ctx->rt, ctx->flat);
#endif
    tpu_aligned_token_free(ctx->base_token);
    delete ctx;
}

void * tpu_buffer_get_base(quant_tensor_backend_buffer_t buffer) {
    auto * ctx = static_cast<tpu_buffer_ctx *>(buffer->context);
    return ctx->base_token;
}

size_t tpu_buft_get_alignment(quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(buft);
    return 256;
}

struct quant_tensor_backend_buffer_i tpu_buffer_i = { // defined here, forward-declared above
    /* .free_buffer    = */ tpu_buffer_free,
    /* .get_base       = */ tpu_buffer_get_base,
    /* .init_tensor    = */ tpu_buffer_init_tensor,
    /* .memset_tensor  = */ tpu_buffer_memset_tensor,
    /* .set_tensor     = */ tpu_buffer_set_tensor,
    /* .get_tensor     = */ tpu_buffer_get_tensor,
    /* .set_tensor_2d  = */ NULL,
    /* .get_tensor_2d  = */ NULL,
    /* .cpy_tensor     = */ tpu_buffer_cpy_tensor,
    /* .clear          = */ tpu_buffer_clear,
    /* .reset          = */ NULL,
    /* .set_tensor_n   = */ NULL,
    /* .get_tensor_n   = */ NULL,
    /* .cpy_tensor_n   = */ NULL,
};

// ---------------------------------------------------------------------------
// MHLO translation (pure string building; compiled on every platform).
// ---------------------------------------------------------------------------

struct tpu_val {
    std::string ssa;
    int64_t dims[QUANT_TENSOR_MAX_DIMS] = { 1, 1, 1, 1 }; // ggml order (ne0 fastest)
    int rank = 1;
    enum quant_tensor_type type = QUANT_TENSOR_TYPE_F32;
};

int tpu_trimmed_rank(const int64_t g[QUANT_TENSOR_MAX_DIMS]) {
    for (int i = QUANT_TENSOR_MAX_DIMS - 1; i >= 1; --i) {
        if (g[i] != 1) {
            return i + 1;
        }
    }
    return 1;
}

const char * tpu_elem_str(enum quant_tensor_type type) {
    switch (type) {
        case QUANT_TENSOR_TYPE_F32: return "f32";
        case QUANT_TENSOR_TYPE_F16: return "f16";
        case QUANT_TENSOR_TYPE_BF16: return "bf16";
        case QUANT_TENSOR_TYPE_F64: return "f64";
        case QUANT_TENSOR_TYPE_I32: return "si32";
        case QUANT_TENSOR_TYPE_I64: return "si64";
        case QUANT_TENSOR_TYPE_I8:  return "si8";
        case QUANT_TENSOR_TYPE_I16: return "si16";
        default: return nullptr;
    }
}

bool tpu_type_supported(enum quant_tensor_type type) {
    return tpu_elem_str(type) != nullptr;
}

std::string tpu_mhlo_shape(const int64_t g[QUANT_TENSOR_MAX_DIMS], int rank, const char * elem) {
    std::string out = "tensor<";
    for (int i = rank - 1; i >= 0; --i) {
        out += std::to_string(g[i]);
        out += (i > 0) ? "x" : "";
    }
    out += elem;
    out += ">";
    return out;
}

std::string tpu_shape_of(const tpu_val & v) {
    return tpu_mhlo_shape(v.dims, v.rank, tpu_elem_str(v.type));
}

struct tpu_translator {
    std::string body;
    int counter = 0;
    std::string error;
    std::unordered_map<const struct quant_tensor_tensor *, tpu_val> values;
    std::vector<const struct quant_tensor_tensor *> params;
    std::vector<const struct quant_tensor_tensor *> outputs;

    std::string fresh() {
        return "%v" + std::to_string(counter++);
    }

    bool fail(const std::string & msg) {
        if (error.empty()) {
            error = msg;
        }
        return false;
    }

    void emit(const std::string & line) {
        body += line;
        body += "\n";
    }

    tpu_val broadcast(const tpu_val & v, const int64_t to_g[QUANT_TENSOR_MAX_DIMS], enum quant_tensor_type to_type) {
        tpu_val out = v;
        out.type = to_type;
        bool same = (v.type == to_type);
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            if (v.dims[i] != to_g[i]) {
                same = false;
            }
        }
        const int rr = tpu_trimmed_rank(to_g);
        out.rank = rr;
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            out.dims[i] = to_g[i];
        }
        if (same) {
            return out;
        }
        // Convert element type first if needed (separate convert keeps the
        // broadcast rank logic single-purpose).
        tpu_val cur = v;
        if (v.type != to_type) {
            const std::string dst = fresh();
            emit(dst + " = mhlo.convert " + v.ssa + " : " + tpu_shape_of(v) + " -> " + tpu_mhlo_shape(v.dims, v.rank, tpu_elem_str(to_type)));
            cur = v;
            cur.ssa = dst;
            cur.type = to_type;
        }
        const int ro = cur.rank;
        bool identity = true;
        for (int i = 0; i < rr; ++i) {
            const int64_t od = (i < ro) ? cur.dims[i] : 1;
            if (od != to_g[i]) {
                identity = false;
            }
        }
        // Collect in MHLO operand order (left to right = ggml high to low):
        // include ggml dim i iff the operand carries it (i < ro) and it is
        // not broadcast (operand dim equals result dim).
        std::vector<int> bcast_dims;
        for (int i = ro - 1; i >= 0; --i) {
            if (cur.dims[i] == to_g[i] && i < rr) {
                bcast_dims.push_back(rr - 1 - i);
            }
        }
        if (identity && cur.type == to_type && ro == rr) {
            tpu_val res = cur;
            res.rank = rr;
            for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                res.dims[i] = to_g[i];
            }
            return res;
        }
        const std::string dst = fresh();
        std::string dims_list;
        for (size_t i = 0; i < bcast_dims.size(); ++i) {
            dims_list += (i == 0 ? "" : ", ") + std::to_string(bcast_dims[i]);
        }
        emit(dst + " = mhlo.broadcast_in_dim " + cur.ssa + ", {broadcast_dimensions = dense<[" + dims_list + "]>} : " +
             tpu_shape_of(cur) + " -> " + tpu_mhlo_shape(to_g, rr, tpu_elem_str(to_type)));
        out.ssa = dst;
        return out;
    }

    tpu_val const_scalar(float value, const int64_t to_g[QUANT_TENSOR_MAX_DIMS]) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.9e", static_cast<double>(value));
        const std::string c = fresh();
        emit(c + " = mhlo.constant dense<" + buf + "> : tensor<f32>");
        tpu_val scalar;
        scalar.ssa = c;
        scalar.dims[0] = scalar.dims[1] = scalar.dims[2] = scalar.dims[3] = 1;
        scalar.rank = 1;
        scalar.type = QUANT_TENSOR_TYPE_F32;
        return broadcast(scalar, to_g, QUANT_TENSOR_TYPE_F32);
    }

    tpu_val to_f32(const tpu_val & v) {
        if (v.type == QUANT_TENSOR_TYPE_F32) {
            return v;
        }
        int64_t dims[QUANT_TENSOR_MAX_DIMS];
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            dims[i] = v.dims[i];
        }
        return broadcast(v, dims, QUANT_TENSOR_TYPE_F32);
    }

    bool register_param(const struct quant_tensor_tensor * t, tpu_val & out) {
        auto it = values.find(t);
        if (it != values.end()) {
            out = it->second;
            return true;
        }
        if (t->view_src != nullptr) {
            tpu_val base;
            if (!register_param(t->view_src, base)) {
                return false;
            }
            bool same_dims = true;
            for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                if (t->ne[i] != t->view_src->ne[i]) {
                    same_dims = false;
                }
            }
            if (!same_dims || t->type != t->view_src->type) {
                return fail(std::string("view tensor '") + t->name + "' changes shape/type (permute/view translation unsupported in TPU v1)");
            }
            values[t] = base;
            out = base;
            return true;
        }
        if (!tpu_type_supported(t->type)) {
            return fail(std::string("tensor '") + t->name + "' has unsupported element type for TPU (quantized tensors must be dequantized by the caller)");
        }
        if (!quant_tensor_is_contiguous(t)) {
            return fail(std::string("tensor '") + t->name + "' is not contiguous (TPU v1 supports contiguous tensors only)");
        }
        tpu_val v;
        v.ssa = "%a" + std::to_string(params.size());
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            v.dims[i] = t->ne[i];
        }
        v.rank = tpu_trimmed_rank(v.dims);
        v.type = t->type;
        params.push_back(t);
        values[t] = v;
        out = v;
        return true;
    }

    bool emit_reduce(const tpu_val & in, bool is_max, tpu_val & out) {
        // Reduce over the last MHLO dim (= ggml ne0). Result rank drops by 1.
        // MHLO mhlo.reduce takes only the operand (no init operand; the
        // region defines the accumulation).
        const std::string res = fresh();
        const std::string body_arg0 = fresh();
        const std::string body_arg1 = fresh();
        const std::string body_val = fresh();
        int64_t out_g[QUANT_TENSOR_MAX_DIMS] = { 1, 1, 1, 1 };
        for (int i = 1; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            out_g[i] = in.dims[i];
        }
        const int out_rank = std::max(1, in.rank - 1);
        emit(res + " = mhlo.reduce(" + in.ssa + ") ({\n  ^bb0(" + body_arg0 + ": tensor<f32>, " + body_arg1 +
             ": tensor<f32>):\n    " + body_val + " = " + (is_max ? "mhlo.maximum(" : "mhlo.add(") + body_arg0 + ", " + body_arg1 +
             ") : tensor<f32>\n    mhlo.return " + body_val + " : tensor<f32>\n}) {dimensions = dense<" +
             std::to_string(in.rank - 1) + ">} : (" + tpu_shape_of(in) + ") -> " + tpu_mhlo_shape(out_g, out_rank, "f32"));
        out.ssa = res;
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            out.dims[i] = out_g[i];
        }
        out.rank = out_rank;
        out.type = QUANT_TENSOR_TYPE_F32;
        return true;
    }

    bool store_result(const struct quant_tensor_tensor * dst, const tpu_val & v) {
        tpu_val fin = v;
        if (v.type != dst->type) {
            int64_t dims[QUANT_TENSOR_MAX_DIMS];
            for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                dims[i] = dst->ne[i];
            }
            fin = broadcast(v, dims, dst->type);
        }
        values[dst] = fin;
        for (const struct quant_tensor_tensor * o : outputs) {
            if (o == dst) {
                return true;
            }
        }
        outputs.push_back(dst);
        return true;
    }
};

float tpu_op_param_f32(const struct quant_tensor_tensor * node, int idx) {
    float f = 0.0f;
    std::memcpy(&f, &node->op_params[idx], sizeof(float));
    return f;
}

bool tpu_translate(const std::vector<struct quant_tensor_tensor *> & nodes, tpu_translator & tr, std::string & module_out) {
    for (struct quant_tensor_tensor * node : nodes) {
        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const std::string opname = quant_tensor_op_name(node->op);
        auto unsupported = [&]() {
            return tr.fail("unsupported op " + opname + " (" + quant_tensor_op_desc(node) + ") on TPU backend v1; supported: ADD/SUB/MUL/DIV, UNARY(SILU/NEG/ABS/RELU), SCALE, RMS_NORM, SOFT_MAX, MUL_MAT, CPY, VIEW/RESHAPE, CONT");
        };
        switch (node->op) {
            case QUANT_TENSOR_OP_NONE: {
                break;
            }
            case QUANT_TENSOR_OP_VIEW:
            case QUANT_TENSOR_OP_RESHAPE: {
                tpu_val src;
                if (!tr.register_param(node->src[0], src)) {
                    return false;
                }
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                bool same_shape = true;
                unsigned long long src_numel = 1;
                unsigned long long dst_numel = 1;
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    if (src.dims[i] != dims[i]) {
                        same_shape = false;
                    }
                    src_numel *= static_cast<unsigned long long>(src.dims[i]);
                    dst_numel *= static_cast<unsigned long long>(dims[i]);
                }
                if (same_shape && src.type == node->type) {
                    tr.store_result(node, src);
                } else if (same_shape) {
                    // Type-changing view with identical shape: convert only.
                    tr.store_result(node, tr.broadcast(src, dims, node->type));
                } else if (src_numel == dst_numel && src.type == node->type) {
                    const std::string dst = tr.fresh();
                    tr.emit(dst + " = mhlo.reshape " + src.ssa + " : " + tpu_shape_of(src) + " -> " +
                            tpu_mhlo_shape(dims, tpu_trimmed_rank(dims), tpu_elem_str(node->type)));
                    tpu_val rv = src;
                    rv.ssa = dst;
                    rv.type = node->type;
                    for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                        rv.dims[i] = dims[i];
                    }
                    rv.rank = tpu_trimmed_rank(dims);
                    tr.store_result(node, rv);
                } else {
                    return tr.fail(std::string("VIEW/RESHAPE changes element count or type in a way TPU v1 cannot express (tensor '") + node->name + "')");
                }
                break;
            }
            case QUANT_TENSOR_OP_CPY:
            case QUANT_TENSOR_OP_CONT: {
                tpu_val src;
                if (!tr.register_param(node->src[0], src)) {
                    return false;
                }
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                tr.store_result(node, tr.broadcast(src, dims, node->type));
                break;
            }
            case QUANT_TENSOR_OP_ADD:
            case QUANT_TENSOR_OP_SUB:
            case QUANT_TENSOR_OP_MUL:
            case QUANT_TENSOR_OP_DIV: {
                tpu_val a, b;
                if (!tr.register_param(node->src[0], a) || !tr.register_param(node->src[1], b)) {
                    return false;
                }
                if (!tpu_type_supported(node->type)) {
                    return unsupported();
                }
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                tpu_val av = tr.broadcast(a, dims, node->type);
                tpu_val bv = tr.broadcast(b, dims, node->type);
                const char * mn = node->op == QUANT_TENSOR_OP_ADD ? "mhlo.add" :
                                  node->op == QUANT_TENSOR_OP_SUB ? "mhlo.subtract" :
                                  node->op == QUANT_TENSOR_OP_MUL ? "mhlo.multiply" : "mhlo.divide";
                const std::string dst = tr.fresh();
                tr.emit(dst + " = " + mn + " " + av.ssa + ", " + bv.ssa + " : " + tpu_shape_of(av));
                tpu_val rv = av;
                rv.ssa = dst;
                tr.store_result(node, rv);
                break;
            }
            case QUANT_TENSOR_OP_UNARY: {
                tpu_val a;
                if (!tr.register_param(node->src[0], a)) {
                    return false;
                }
                const int unary = node->op_params[0];
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                tpu_val x = tr.to_f32(tr.broadcast(a, dims, QUANT_TENSOR_TYPE_F32));
                tpu_val y;
                const std::string dst = tr.fresh();
                if (unary == QUANT_TENSOR_UNARY_OP_SILU) {
                    // silu(x) = x / (1 + exp(-x)), from classic MHLO ops only.
                    tpu_val neg = tr.const_scalar(-1.0f, dims);
                    const std::string e = tr.fresh();
                    tr.emit(e + " = mhlo.exponential " + neg.ssa + " : " + tpu_shape_of(x));
                    tpu_val one = tr.const_scalar(1.0f, dims);
                    const std::string den = tr.fresh();
                    tr.emit(den + " = mhlo.add " + e + ", " + one.ssa + " : " + tpu_shape_of(x));
                    const std::string sig = tr.fresh();
                    tr.emit(sig + " = mhlo.divide " + one.ssa + ", " + den + " : " + tpu_shape_of(x));
                    tr.emit(dst + " = mhlo.multiply " + x.ssa + ", " + sig + " : " + tpu_shape_of(x));
                    y = x;
                    y.ssa = dst;
                } else if (unary == QUANT_TENSOR_UNARY_OP_NEG) {
                    tpu_val neg = tr.const_scalar(-1.0f, dims);
                    tr.emit(dst + " = mhlo.multiply " + x.ssa + ", " + neg.ssa + " : " + tpu_shape_of(x));
                    y = x;
                    y.ssa = dst;
                } else if (unary == QUANT_TENSOR_UNARY_OP_ABS) {
                    tr.emit(dst + " = mhlo.abs " + x.ssa + " : " + tpu_shape_of(x));
                    y = x;
                    y.ssa = dst;
                } else if (unary == QUANT_TENSOR_UNARY_OP_RELU) {
                    tpu_val zero = tr.const_scalar(0.0f, dims);
                    tr.emit(dst + " = mhlo.maximum " + x.ssa + ", " + zero.ssa + " : " + tpu_shape_of(x));
                    y = x;
                    y.ssa = dst;
                } else {
                    return unsupported();
                }
                tr.store_result(node, y);
                break;
            }
            case QUANT_TENSOR_OP_SCALE: {
                tpu_val a;
                if (!tr.register_param(node->src[0], a)) {
                    return false;
                }
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                tpu_val x = tr.to_f32(tr.broadcast(a, dims, QUANT_TENSOR_TYPE_F32));
                tpu_val s = tr.const_scalar(tpu_op_param_f32(node, 0), dims);
                tpu_val b = tr.const_scalar(tpu_op_param_f32(node, 1), dims);
                const std::string m = tr.fresh();
                const std::string dst = tr.fresh();
                tr.emit(m + " = mhlo.multiply " + x.ssa + ", " + s.ssa + " : " + tpu_shape_of(x));
                tr.emit(dst + " = mhlo.add " + m + ", " + b.ssa + " : " + tpu_shape_of(x));
                tpu_val y = x;
                y.ssa = dst;
                tr.store_result(node, y);
                break;
            }
            case QUANT_TENSOR_OP_RMS_NORM: {
                tpu_val a;
                if (!tr.register_param(node->src[0], a)) {
                    return false;
                }
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                tpu_val x = tr.to_f32(tr.broadcast(a, dims, QUANT_TENSOR_TYPE_F32));
                const std::string sq = tr.fresh();
                tr.emit(sq + " = mhlo.multiply " + x.ssa + ", " + x.ssa + " : " + tpu_shape_of(x));
                tpu_val sqv = x;
                sqv.ssa = sq;
                tpu_val ss;
                tr.emit_reduce(sqv, false, ss);
                const float inv_n = 1.0f / static_cast<float>(dims[0]);
                tpu_val mean_c = tr.const_scalar(inv_n, ss.dims);
                const std::string mean = tr.fresh();
                tr.emit(mean + " = mhlo.multiply " + ss.ssa + ", " + mean_c.ssa + " : " + tpu_shape_of(ss));
                tpu_val eps_c = tr.const_scalar(tpu_op_param_f32(node, 0), ss.dims);
                const std::string v = tr.fresh();
                tr.emit(v + " = mhlo.add " + mean + ", " + eps_c.ssa + " : " + tpu_shape_of(ss));
                const std::string r = tr.fresh();
                tr.emit(r + " = mhlo.rsqrt " + v + " : " + tpu_shape_of(ss));
                tpu_val rv = ss;
                rv.ssa = r;
                tpu_val rb = tr.broadcast(rv, dims, QUANT_TENSOR_TYPE_F32);
                const std::string dst = tr.fresh();
                tr.emit(dst + " = mhlo.multiply " + x.ssa + ", " + rb.ssa + " : " + tpu_shape_of(x));
                tpu_val y = x;
                y.ssa = dst;
                tr.store_result(node, y);
                break;
            }
            case QUANT_TENSOR_OP_SOFT_MAX: {
                tpu_val a;
                if (!tr.register_param(node->src[0], a)) {
                    return false;
                }
                int64_t dims[QUANT_TENSOR_MAX_DIMS];
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    dims[i] = node->ne[i];
                }
                tpu_val x = tr.to_f32(tr.broadcast(a, dims, QUANT_TENSOR_TYPE_F32));
                tpu_val mx;
                tr.emit_reduce(x, true, mx);
                tpu_val mb = tr.broadcast(mx, dims, QUANT_TENSOR_TYPE_F32);
                const std::string d = tr.fresh();
                tr.emit(d + " = mhlo.subtract " + x.ssa + ", " + mb.ssa + " : " + tpu_shape_of(x));
                const std::string e = tr.fresh();
                tr.emit(e + " = mhlo.exponential " + d + " : " + tpu_shape_of(x));
                tpu_val ev = x;
                ev.ssa = e;
                tpu_val ss;
                tr.emit_reduce(ev, false, ss);
                tpu_val sb = tr.broadcast(ss, dims, QUANT_TENSOR_TYPE_F32);
                const std::string dst = tr.fresh();
                tr.emit(dst + " = mhlo.divide " + e + ", " + sb.ssa + " : " + tpu_shape_of(x));
                tpu_val y = x;
                y.ssa = dst;
                tr.store_result(node, y);
                break;
            }
            case QUANT_TENSOR_OP_MUL_MAT: {
                tpu_val w, x;
                if (!tr.register_param(node->src[0], w) || !tr.register_param(node->src[1], x)) {
                    return false;
                }
                if (node->src[0]->type == QUANT_TENSOR_TYPE_F32 || node->src[0]->type == QUANT_TENSOR_TYPE_F16 ||
                    node->src[0]->type == QUANT_TENSOR_TYPE_BF16) {
                    // float path below (converted to F32)
                } else {
                    return tr.fail(std::string("MUL_MAT with non-float weight type on TPU backend v1 (tensor '") + node->src[0]->name + "')");
                }
                const int64_t K = node->src[0]->ne[0];
                int64_t wg[QUANT_TENSOR_MAX_DIMS] = { K, node->src[0]->ne[1], node->ne[2], node->ne[3] };
                int64_t xg[QUANT_TENSOR_MAX_DIMS] = { K, node->src[1]->ne[1], node->ne[2], node->ne[3] };
                tpu_val lhs = tr.to_f32(tr.broadcast(w, wg, QUANT_TENSOR_TYPE_F32));
                tpu_val rhs = tr.to_f32(tr.broadcast(x, xg, QUANT_TENSOR_TYPE_F32));
                const int rl = lhs.rank;
                const int rr2 = rhs.rank;
                std::string attrs = "{lhs_contracting_dimensions = dense<[" + std::to_string(rl - 1) + "]>, rhs_contracting_dimensions = dense<[" +
                                    std::to_string(rr2 - 1) + "]";
                if (rl > 2) {
                    std::string bl, br;
                    for (int i = 0; i < rl - 2; ++i) {
                        bl += (i == 0 ? "" : ", ") + std::to_string(i);
                        br += (i == 0 ? "" : ", ") + std::to_string(i);
                    }
                    attrs += ", lhs_batching_dimensions = dense<[" + bl + "]>, rhs_batching_dimensions = dense<[" + br + "]";
                }
                attrs += "}";
                const std::string dst = tr.fresh();
                tr.emit(dst + " = mhlo.dot_general " + lhs.ssa + ", " + rhs.ssa + " " + attrs + " : (" + tpu_shape_of(lhs) + ", " +
                        tpu_shape_of(rhs) + ") -> " + tpu_mhlo_shape(node->ne, tpu_trimmed_rank(node->ne), "f32"));
                tpu_val y = lhs;
                y.ssa = dst;
                for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
                    y.dims[i] = node->ne[i];
                }
                y.rank = tpu_trimmed_rank(node->ne);
                y.type = QUANT_TENSOR_TYPE_F32;
                tr.store_result(node, y);
                break;
            }
            default: {
                return unsupported();
            }
        }
    }

    // Assemble the MHLO module: params in registration order, outputs in
    // graph order. Every compute-op result is an output so the executor
    // can read intermediates (KV captures, state write-backs).
    std::string module = "module {\n  func.func @main(";
    for (size_t i = 0; i < tr.params.size(); ++i) {
        const struct quant_tensor_tensor * t = tr.params[i];
        int64_t dims[QUANT_TENSOR_MAX_DIMS];
        for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; ++d) {
            dims[d] = t->ne[d];
        }
        module += (i == 0 ? "" : ", ") + std::string("%a") + std::to_string(i) + ": " +
                  tpu_mhlo_shape(dims, tpu_trimmed_rank(dims), tpu_elem_str(t->type));
    }
    module += ") -> (";
    for (size_t i = 0; i < tr.outputs.size(); ++i) {
        const struct quant_tensor_tensor * t = tr.outputs[i];
        int64_t dims[QUANT_TENSOR_MAX_DIMS];
        for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; ++d) {
            dims[d] = t->ne[d];
        }
        module += (i == 0 ? "" : ", ") + tpu_mhlo_shape(dims, tpu_trimmed_rank(dims), tpu_elem_str(t->type));
    }
    module += ") {\n";
    // Indent body lines by two spaces (they were emitted unindented).
    const std::string & b = tr.body;
    for (size_t pos = 0; pos < b.size();) {
        const size_t nl = b.find('\n', pos);
        const std::string line = b.substr(pos, (nl == std::string::npos ? b.size() : nl) - pos);
        if (!line.empty()) {
            module += "  " + line + "\n";
        }
        if (nl == std::string::npos) {
            break;
        }
        pos = nl + 1;
    }
    module += "  func.return ";
    for (size_t i = 0; i < tr.outputs.size(); ++i) {
        module += (i == 0 ? "" : ", ") + tr.values[tr.outputs[i]].ssa;
    }
    module += "\n  }\n}\n";
    module_out = module;
    return true;
}

} // namespace

struct quant_tensor_backend_tpu_context {
    tpu_runtime * rt = nullptr;
};

static const char * quant_tensor_backend_tpu_get_name(quant_tensor_backend_t backend) {
    QUANT_TENSOR_UNUSED(backend);
    return "TPU";
}

static void quant_tensor_backend_tpu_free(quant_tensor_backend_t backend) {
    auto * ctx = static_cast<quant_tensor_backend_tpu_context *>(backend->context);
    delete ctx; // runtime is a process-lifetime singleton (see README)
    delete backend;
}

#if QUANT_TENSOR_TPU_HAVE_PJRT
static enum quant_tensor_status tpu_execute_nodes(tpu_runtime * rt, const std::vector<struct quant_tensor_tensor *> & nodes,
                                                  PJRT_Device * device) {
    tpu_translator tr;
    std::string module_text;
    if (!tpu_translate(nodes, tr, module_text)) {
        std::fprintf(stderr, "[quant-tensor-tpu] graph translation failed: %s\n", tr.error.c_str());
        return QUANT_TENSOR_STATUS_FAILED;
    }
    std::vector<PJRT_Buffer *> param_buffers;
    auto cleanup_params = [&]() {
        for (PJRT_Buffer * b : param_buffers) {
            tpu_buffer_destroy(rt, b);
        }
        param_buffers.clear();
    };
    for (const struct quant_tensor_tensor * t : tr.params) {
        std::vector<uint8_t> host(quant_tensor_nbytes(t));
        quant_tensor_backend_tensor_get(t, host.data(), 0, host.size());
        int64_t dims[QUANT_TENSOR_MAX_DIMS];
        for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; ++d) {
            dims[d] = t->ne[d];
        }
        const int rank = tpu_trimmed_rank(dims);
        int64_t mhlo_dims[QUANT_TENSOR_MAX_DIMS];
        for (int d = 0; d < rank; ++d) {
            mhlo_dims[d] = dims[rank - 1 - d];
        }
        PJRT_Buffer_Type ptype;
        switch (t->type) {
            case QUANT_TENSOR_TYPE_F32: ptype = PJRT_Buffer_Type_F32; break;
            case QUANT_TENSOR_TYPE_F16: ptype = PJRT_Buffer_Type_F16; break;
            case QUANT_TENSOR_TYPE_BF16: ptype = PJRT_Buffer_Type_BF16; break;
            case QUANT_TENSOR_TYPE_F64: ptype = PJRT_Buffer_Type_F64; break;
            case QUANT_TENSOR_TYPE_I32: ptype = PJRT_Buffer_Type_S32; break;
            case QUANT_TENSOR_TYPE_I64: ptype = PJRT_Buffer_Type_S64; break;
            case QUANT_TENSOR_TYPE_I8: ptype = PJRT_Buffer_Type_S8; break;
            case QUANT_TENSOR_TYPE_I16: ptype = PJRT_Buffer_Type_S16; break;
            default: ptype = PJRT_Buffer_Type_F32; break; // unreachable: translator rejects
        }
        PJRT_Buffer * buf = tpu_buffer_from_host(rt, device, host.data(), host.size(), ptype, mhlo_dims, static_cast<size_t>(rank),
                                                 "TPU graph param upload");
        if (buf == nullptr) {
            cleanup_params();
            return QUANT_TENSOR_STATUS_FAILED;
        }
        param_buffers.push_back(buf);
    }
    PJRT_LoadedExecutable * executable = nullptr;
    auto cache_it = rt->exec_cache.find(module_text);
    if (cache_it != rt->exec_cache.end()) {
        executable = cache_it->second;
    } else {
        PJRT_Program program{};
        program.struct_size = sizeof(program);
        program.code = const_cast<char *>(module_text.data());
        program.code_size = module_text.size();
        program.format = "mlir";
        program.format_size = 4;
        PJRT_Client_Compile_Args args{};
        args.struct_size = sizeof(args);
        args.client = rt->client;
        args.program = &program;
        if (!tpu_pjrt_ok(rt, rt->api->PJRT_Client_Compile(&args), "PJRT_Client_Compile (MHLO -> TPU executable)")) {
            std::fprintf(stderr, "[quant-tensor-tpu] MHLO module (first 1000 chars):\n%.1000s\n", module_text.c_str());
            cleanup_params();
            return QUANT_TENSOR_STATUS_FAILED;
        }
        executable = args.executable;
        // Process-lifetime compile cache: re-running the same graph (the
        // per-token decode case) must not recompile every token.
        rt->exec_cache.emplace(module_text, executable);
    }
    std::vector<PJRT_Buffer *> results(tr.outputs.size(), nullptr);
    bool ok = true;
    {
        PJRT_Buffer ** arg_list = param_buffers.empty() ? nullptr : param_buffers.data();
        PJRT_Buffer *** arg_lists = &arg_list;
        PJRT_Buffer ** out_list = results.empty() ? nullptr : results.data();
        PJRT_Buffer *** out_lists = &out_list;
        PJRT_ExecuteOptions options{};
        options.struct_size = sizeof(options);
        PJRT_LoadedExecutable_Execute_Args args{};
        args.struct_size = sizeof(args);
        args.executable = executable;
        args.options = &options;
        args.argument_lists = arg_lists;
        args.num_devices = 1;
        args.num_args = param_buffers.size();
        args.output_lists = out_lists;
        args.execute_device = device;
        ok = tpu_pjrt_ok(rt, rt->api->PJRT_LoadedExecutable_Execute(&args), "PJRT_LoadedExecutable_Execute");
    }
    if (ok) {
        for (size_t i = 0; i < tr.outputs.size(); ++i) {
            if (results[i] == nullptr) {
                std::fprintf(stderr, "[quant-tensor-tpu] execute returned no buffer for output %zu (tensor '%s')\n",
                             i, tr.outputs[i]->name);
                ok = false;
                break;
            }
            std::vector<uint8_t> host;
            if (!tpu_buffer_to_host(rt, results[i], host, "TPU graph result download")) {
                ok = false;
                break;
            }
            quant_tensor_backend_tensor_set(const_cast<struct quant_tensor_tensor *>(tr.outputs[i]), host.data(), 0, host.size());
        }
    }
    for (PJRT_Buffer * b : results) {
        tpu_buffer_destroy(rt, b);
    }
    // Executable intentionally not destroyed: it lives in the
    // process-lifetime compile cache (rt->exec_cache) for reuse.
    cleanup_params();
    return ok ? QUANT_TENSOR_STATUS_SUCCESS : QUANT_TENSOR_STATUS_FAILED;
}

static enum quant_tensor_status quant_tensor_backend_tpu_graph_compute_pjrt(quant_tensor_backend_t backend,
                                                                               struct quant_tensor_cgraph * cgraph) {
    auto * bctx = static_cast<quant_tensor_backend_tpu_context *>(backend->context);
    tpu_runtime * rt = bctx->rt;
    if (rt == nullptr) {
        std::fprintf(stderr, "[quant-tensor-tpu] graph_compute called without a PJRT runtime\n");
        return QUANT_TENSOR_STATUS_FAILED;
    }
    std::vector<struct quant_tensor_tensor *> all_nodes;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];
        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) != 0) {
            all_nodes.push_back(node);
        }
    }
    if (all_nodes.empty()) {
        return QUANT_TENSOR_STATUS_SUCCESS;
    }
    const size_t ndev = rt->devices.empty() ? 1 : rt->devices.size();
    std::vector<std::vector<struct quant_tensor_tensor *>> segments;
    if (ndev <= 1 || all_nodes.size() <= 1) {
        segments.push_back(all_nodes);
    } else {
        // Contiguous segments balanced by output elements (proxy cost),
        // one per device; segments run in graph order on successive
        // devices, staging activations through host memory between them.
        // All chips are utilized across a run; a single graph does not
        // execute truly in parallel (SPMD sharding is future work).
        std::vector<unsigned long long> costs;
        unsigned long long total = 0;
        for (struct quant_tensor_tensor * node : all_nodes) {
            unsigned long long cost = 1;
            for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; ++d) {
                const unsigned long long dim = static_cast<unsigned long long>(std::max<int64_t>(node->ne[d], 1));
                if (cost <= (1ull << 62) / dim) {
                    cost *= dim;
                }
            }
            costs.push_back(cost);
            total += cost;
        }
        const size_t want = std::min(ndev, all_nodes.size());
        const unsigned long long target = total / want + 1;
        std::vector<struct quant_tensor_tensor *> cur;
        unsigned long long acc = 0;
        for (size_t i = 0; i < all_nodes.size(); ++i) {
            cur.push_back(all_nodes[i]);
            acc += costs[i];
            if (acc >= target && segments.size() + 1 < want && i + 1 < all_nodes.size()) {
                segments.push_back(cur);
                cur.clear();
                acc = 0;
            }
        }
        if (!cur.empty()) {
            segments.push_back(cur);
        }
    }
    for (size_t s = 0; s < segments.size(); ++s) {
        PJRT_Device * dev = rt->devices.empty() ? rt->device : rt->devices[s % rt->devices.size()];
        if (tpu_execute_nodes(rt, segments[s], dev) != QUANT_TENSOR_STATUS_SUCCESS) {
            std::fprintf(stderr, "[quant-tensor-tpu] segment %zu/%zu (device %zu) failed\n", s + 1, segments.size(),
                         rt->devices.empty() ? size_t(0) : s % rt->devices.size());
            return QUANT_TENSOR_STATUS_FAILED;
        }
    }
    return QUANT_TENSOR_STATUS_SUCCESS;
}
#endif

static enum quant_tensor_status quant_tensor_backend_tpu_graph_compute(quant_tensor_backend_t backend,
                                                                         struct quant_tensor_cgraph * cgraph) {
#if QUANT_TENSOR_TPU_HAVE_PJRT
    return quant_tensor_backend_tpu_graph_compute_pjrt(backend, cgraph);
#else
    QUANT_TENSOR_UNUSED(backend);
    QUANT_TENSOR_UNUSED(cgraph);
    std::fprintf(stderr, "[quant-tensor-tpu] PJRT execution requires a Linux host with libtpu; failing loudly\n");
    return QUANT_TENSOR_STATUS_FAILED;
#endif
}

static void quant_tensor_backend_tpu_set_tensor_async(quant_tensor_backend_t backend, struct quant_tensor_tensor * tensor,
                                                      const void * data, size_t offset, size_t size) {
    QUANT_TENSOR_UNUSED(backend);
    auto * buf = tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
    if (buf != nullptr) {
        buf->iface.set_tensor(buf, tensor, data, offset, size);
    }
}

static void quant_tensor_backend_tpu_get_tensor_async(quant_tensor_backend_t backend, const struct quant_tensor_tensor * tensor,
                                                      void * data, size_t offset, size_t size) {
    QUANT_TENSOR_UNUSED(backend);
    auto * buf = tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
    if (buf != nullptr) {
        buf->iface.get_tensor(buf, tensor, data, offset, size);
    }
}

static bool quant_tensor_backend_tpu_cpy_tensor_async(quant_tensor_backend_t backend_src, quant_tensor_backend_t backend_dst,
                                                      const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst) {
    QUANT_TENSOR_UNUSED(backend_src);
    QUANT_TENSOR_UNUSED(backend_dst);
    auto * buf = dst->view_src != nullptr ? dst->view_src->buffer : dst->buffer;
    if (buf == nullptr || buf->iface.cpy_tensor == nullptr) {
        return false;
    }
    return buf->iface.cpy_tensor(buf, src, dst);
}

static void quant_tensor_backend_tpu_synchronize(quant_tensor_backend_t backend) {
    // Every PJRT operation in this backend awaits its event before
    // returning, so there is never outstanding work to wait for here.
    QUANT_TENSOR_UNUSED(backend);
}

static struct quant_tensor_backend_i tpu_backend_i = {
    /* .get_name         = */ quant_tensor_backend_tpu_get_name,
    /* .free             = */ quant_tensor_backend_tpu_free,
    /* .set_tensor_async = */ quant_tensor_backend_tpu_set_tensor_async,
    /* .get_tensor_async = */ quant_tensor_backend_tpu_get_tensor_async,
    /* .set_tensor_2d_async   = */ NULL,
    /* .get_tensor_2d_async   = */ NULL,
    /* .cpy_tensor_async = */ quant_tensor_backend_tpu_cpy_tensor_async,
    /* .synchronize      = */ quant_tensor_backend_tpu_synchronize,
    /* .graph_plan_create     = */ NULL,
    /* .graph_plan_free       = */ NULL,
    /* .graph_plan_update     = */ NULL,
    /* .graph_plan_compute    = */ NULL,
    /* .graph_compute    = */ quant_tensor_backend_tpu_graph_compute,
    /* .event_record     = */ NULL,
    /* .event_wait       = */ NULL,
    /* .graph_optimize   = */ NULL,
};

static quant_tensor_guid_t quant_tensor_backend_tpu_guid(void) {
    static quant_tensor_guid guid = { 0x52, 0x1f, 0x45, 0xfb, 0x69, 0x0e, 0x94, 0xfa, 0x65, 0xeb, 0x1c, 0x7d, 0xfc, 0x24, 0x4e, 0x16 };
    return &guid;
}

quant_tensor_backend_t quant_tensor_backend_tpu_init(void) {
    tpu_runtime * rt = tpu_runtime_get();
    if (rt == nullptr) {
        return nullptr; // executor reports "no TPU device" by name
    }
    auto * ctx = new quant_tensor_backend_tpu_context();
    ctx->rt = rt;
    auto * backend = new quant_tensor_backend {
        /* .guid    = */ quant_tensor_backend_tpu_guid(),
        /* .iface   = */ tpu_backend_i,
        /* .device  = */ quant_tensor_backend_reg_dev_get(quant_tensor_backend_tpu_reg(), 0),
        /* .context = */ ctx,
    };
    return backend;
}

bool quant_tensor_backend_is_tpu(quant_tensor_backend_t backend) {
    return backend != NULL && quant_tensor_guid_matches(backend->guid, quant_tensor_backend_tpu_guid());
}

// device interface

static const char * quant_tensor_backend_tpu_device_get_name(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_UNUSED(dev);
    return "TPU";
}

static const char * quant_tensor_backend_tpu_device_get_description(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_UNUSED(dev);
    return "Google TPU via PJRT/libtpu (MHLO subset backend; unverified on hardware)";
}

static void quant_tensor_backend_tpu_device_get_memory(quant_tensor_backend_dev_t dev, size_t * free, size_t * total) {
    QUANT_TENSOR_UNUSED(dev);
    *free = 0;
    *total = 0;
#if QUANT_TENSOR_TPU_HAVE_PJRT
    tpu_runtime * rt = tpu_runtime_get();
    if (rt != nullptr) {
        // Aggregate across all addressable devices (e.g. all 8 v5e chips).
        for (PJRT_Device * dev_i : rt->devices) {
            PJRT_Device_MemoryStats_Args args{};
            args.struct_size = sizeof(args);
            args.device = dev_i;
            if (rt->api->PJRT_Device_MemoryStats(&args) == nullptr && args.bytes_limit_is_set && args.bytes_limit > 0) {
                *total += static_cast<size_t>(args.bytes_limit);
                const int64_t used = std::max<int64_t>(args.bytes_in_use, 0);
                *free += static_cast<size_t>(std::max<int64_t>(args.bytes_limit - used, 0));
            }
        }
    }
#endif
}

static enum quant_tensor_backend_dev_type quant_tensor_backend_tpu_device_get_type(quant_tensor_backend_dev_t dev) {
    // ACCEL (not GPU) on purpose: a TPU must never be selected by
    // quant_tensor_backend_init_best(), which probes GPU/IGPU/CPU only.
    // The executor selects this backend explicitly by name.
    QUANT_TENSOR_UNUSED(dev);
    return QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL;
}

static void quant_tensor_backend_tpu_device_get_props(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props) {
    props->name        = quant_tensor_backend_tpu_device_get_name(dev);
    props->description = quant_tensor_backend_tpu_device_get_description(dev);
    props->type        = quant_tensor_backend_tpu_device_get_type(dev);
    quant_tensor_backend_tpu_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static quant_tensor_backend_t quant_tensor_backend_tpu_device_init_backend(quant_tensor_backend_dev_t dev, const char * params) {
    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(params);
    return quant_tensor_backend_tpu_init();
}

// The TPU buffer type object (device back-pointer filled by the
// registration device below).
static struct quant_tensor_backend_device quant_tensor_backend_tpu_device_obj;

static struct quant_tensor_backend_buffer_type quant_tensor_backend_tpu_buft = {
    /* .iface   = */ {
        /* .get_name        = */ tpu_buft_get_name,
        /* .alloc_buffer    = */ tpu_buft_alloc_buffer,
        /* .alloc_buffer_n  = */ NULL,
        /* .get_alignment   = */ tpu_buft_get_alignment,
        /* .get_max_size    = */ NULL,
        /* .get_alloc_size  = */ NULL,
        /* .get_alloc_size_n = */ NULL,
        /* .is_host         = */ NULL,
    },
    /* .device  = */ &quant_tensor_backend_tpu_device_obj,
    /* .context = */ NULL,
};

static quant_tensor_backend_buffer_type_t quant_tensor_backend_tpu_device_get_buffer_type(quant_tensor_backend_dev_t dev) {
    QUANT_TENSOR_UNUSED(dev);
    return &quant_tensor_backend_tpu_buft;
}

static quant_tensor_backend_buffer_t quant_tensor_backend_tpu_device_buffer_from_host_ptr(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    // Host-pointer buffers stay on the CPU buffer type (weights handed to
    // the scheduler as host tensors); TPU-resident tensors use the flat
    // PJRT buffer type above.
    QUANT_TENSOR_UNUSED(dev);
    QUANT_TENSOR_UNUSED(max_tensor_size);
    return quant_tensor_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool quant_tensor_backend_tpu_device_supports_op(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op) {
    QUANT_TENSOR_UNUSED(dev);
    switch (op->op) {
        case QUANT_TENSOR_OP_NONE:
        case QUANT_TENSOR_OP_RESHAPE:
        case QUANT_TENSOR_OP_VIEW:
        case QUANT_TENSOR_OP_CPY:
        case QUANT_TENSOR_OP_CONT:
        case QUANT_TENSOR_OP_ADD:
        case QUANT_TENSOR_OP_SUB:
        case QUANT_TENSOR_OP_MUL:
        case QUANT_TENSOR_OP_DIV:
        case QUANT_TENSOR_OP_SCALE:
        case QUANT_TENSOR_OP_RMS_NORM:
        case QUANT_TENSOR_OP_SOFT_MAX:
        case QUANT_TENSOR_OP_MUL_MAT:
            break;
        case QUANT_TENSOR_OP_UNARY: {
            const int unary = op->op_params[0];
            if (unary != QUANT_TENSOR_UNARY_OP_SILU && unary != QUANT_TENSOR_UNARY_OP_NEG &&
                unary != QUANT_TENSOR_UNARY_OP_ABS && unary != QUANT_TENSOR_UNARY_OP_RELU) {
                return false;
            }
            break;
        }
        default:
            return false;
    }
    if (!tpu_type_supported(op->type)) {
        return false;
    }
    for (int i = 0; i < QUANT_TENSOR_MAX_SRC; ++i) {
        const struct quant_tensor_tensor * s = op->src[i];
        if (s != nullptr && s != op && !tpu_type_supported(s->type)) {
            return false;
        }
    }
    return true;
}

static bool quant_tensor_backend_tpu_device_supports_buft(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft) {
    QUANT_TENSOR_UNUSED(dev);
    return buft == &quant_tensor_backend_tpu_buft || quant_tensor_backend_buft_is_host(buft);
}

static const struct quant_tensor_backend_device_i quant_tensor_backend_tpu_device_i = {
    /* .get_name             = */ quant_tensor_backend_tpu_device_get_name,
    /* .get_description      = */ quant_tensor_backend_tpu_device_get_description,
    /* .get_memory           = */ quant_tensor_backend_tpu_device_get_memory,
    /* .get_type             = */ quant_tensor_backend_tpu_device_get_type,
    /* .get_props            = */ quant_tensor_backend_tpu_device_get_props,
    /* .init_backend         = */ quant_tensor_backend_tpu_device_init_backend,
    /* .get_buffer_type      = */ quant_tensor_backend_tpu_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ quant_tensor_backend_tpu_device_buffer_from_host_ptr,
    /* .supports_op          = */ quant_tensor_backend_tpu_device_supports_op,
    /* .supports_buft        = */ quant_tensor_backend_tpu_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend features: the trait surface other code can query. inference=true
// means an execution path exists; verified=false until it has actually run
// on TPU hardware.
static quant_tensor_backend_feature g_quant_tensor_backend_tpu_features[] = {
    { "training", "false" },
    { "inference", "true" },
    { "verified", "false" },
    { "stub", "false" },
    { NULL, NULL },
};

static quant_tensor_backend_feature * quant_tensor_backend_tpu_get_features(quant_tensor_backend_reg_t reg) {
    QUANT_TENSOR_UNUSED(reg);
    return g_quant_tensor_backend_tpu_features;
}

// backend reg interface

static const char * quant_tensor_backend_tpu_reg_get_name(quant_tensor_backend_reg_t reg) {
    QUANT_TENSOR_UNUSED(reg);
    return "TPU";
}

static size_t quant_tensor_backend_tpu_reg_get_device_count(quant_tensor_backend_reg_t reg) {
    QUANT_TENSOR_UNUSED(reg);
    tpu_runtime * rt = tpu_runtime_get();
    return rt != nullptr ? rt->num_devices : 0;
}

static quant_tensor_backend_dev_t quant_tensor_backend_tpu_reg_get_device(quant_tensor_backend_reg_t reg, size_t index) {
    QUANT_TENSOR_ASSERT(index == 0 || tpu_runtime_get() == nullptr || index < tpu_runtime_get()->num_devices);
    quant_tensor_backend_tpu_device_obj.iface = quant_tensor_backend_tpu_device_i;
    quant_tensor_backend_tpu_device_obj.reg = reg;
    quant_tensor_backend_tpu_device_obj.context = nullptr;
    return &quant_tensor_backend_tpu_device_obj;
}

static void * quant_tensor_backend_tpu_get_proc_address(quant_tensor_backend_reg_t reg, const char * name) {
    QUANT_TENSOR_UNUSED(reg);
    if (std::strcmp(name, "quant_tensor_backend_get_features") == 0) {
        return (void *) quant_tensor_backend_tpu_get_features;
    }
    return NULL;
}

static const struct quant_tensor_backend_reg_i quant_tensor_backend_tpu_reg_i = {
    /* .get_name         = */ quant_tensor_backend_tpu_reg_get_name,
    /* .get_device_count = */ quant_tensor_backend_tpu_reg_get_device_count,
    /* .get_device       = */ quant_tensor_backend_tpu_reg_get_device,
    /* .get_proc_address = */ quant_tensor_backend_tpu_get_proc_address,
};

quant_tensor_backend_reg_t quant_tensor_backend_tpu_reg(void) {
    static struct quant_tensor_backend_reg quant_tensor_backend_tpu_reg = {
        /* .api_version = */ QUANT_TENSOR_BACKEND_API_VERSION,
        /* .iface       = */ quant_tensor_backend_tpu_reg_i,
        /* .context     = */ NULL,
    };

    return &quant_tensor_backend_tpu_reg;
}

QUANT_TENSOR_BACKEND_DL_IMPL(quant_tensor_backend_tpu_reg)
