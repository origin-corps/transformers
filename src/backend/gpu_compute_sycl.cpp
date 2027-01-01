#include "quant/gpu_compute_sycl.h"

#include "quant/safe_load.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__SYCL__)
// Real DPC++ SYCL kernels live below under this guard. Builds without a
// SYCL compiler (plain clang/gcc local dev) keep the fail-loud REAL-ONLY
// behavior: the PI plumbing still reports device presence, but no compute
// op pretends to run on the device.
#    include <memory>
#    include <sycl/sycl.hpp>
#endif

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    define NOMINMAX
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

namespace quant {
namespace gpu {

#if defined(__SYCL__)
// Device scalar type. QUANT_SYCL_FP16 (CMake option; the linux SYCL FP16
// release asset) stores half in device buffers and accumulates in float;
// otherwise kernels run in float. Public API tensors stay float on the
// host; upload/download convert at the device boundary.
#    if defined(QUANT_SYCL_FP16)
using SyclScalar = sycl::half;
#    else
using SyclScalar = float;
#    endif
inline SyclScalar sycl_scalar_from(float v) {
    return SyclScalar(v);
}
inline float sycl_scalar_to(SyclScalar v) {
    return static_cast<float>(v);
}
constexpr size_t kSyclScalarBytes = sizeof(SyclScalar);
#endif

// Real oneAPI Level Zero / SYCL runtime PI (Plugin Interface) symbols.
// These are the actual exported symbols from the SYCL runtime (libsycl.so / sycl7.dll).
// The PI layer provides a C-API abstraction over Level Zero, OpenCL, and CUDA backends.
typedef void * pi_platform;
typedef void * pi_device;
typedef void * pi_context;
typedef void * pi_queue;
typedef void * pi_mem;
typedef void * pi_program;
typedef void * pi_kernel;
typedef int32_t pi_result;

// PI device type enum
constexpr uint64_t PI_DEVICE_TYPE_GPU = 4;

// PI mem flags
constexpr uint64_t PI_MEM_FLAGS_ACCESS_RW = 1;

// PI USM type
constexpr int PI_USM_TYPE_DEVICE = 2;

// Real PI function signatures from SYCL runtime
typedef pi_result (*PFN_piPlatformsGet)(uint32_t, pi_platform *, uint32_t *);
typedef pi_result (*PFN_piDevicesGet)(pi_platform, uint64_t, uint32_t, pi_device *, uint32_t *);
typedef pi_result (*PFN_piContextCreate)(const void *,
                                         uint32_t,
                                         const pi_device *,
                                         void (*)(const char *, const void *, size_t, void *),
                                         void *,
                                         pi_context *);
typedef pi_result (*PFN_piQueueCreate)(pi_context, pi_device, uint64_t, pi_queue *);
typedef pi_result (*PFN_piQueueFinish)(pi_queue);
typedef pi_result (*PFN_piQueueRelease)(pi_queue);
typedef pi_result (*PFN_piContextRelease)(pi_context);
typedef pi_result (*PFN_piextUSMDeviceAlloc)(void **, pi_context, pi_device, const void *, size_t, uint32_t);
typedef pi_result (*PFN_piextUSMFree)(pi_context, void *);
typedef pi_result (*PFN_piextUSMEnqueueMemcpy)(
    pi_queue, int, void *, const void *, size_t, uint32_t, const void *, void *);
typedef pi_result (*PFN_piDeviceGetInfo)(pi_device, uint32_t, size_t, void *, size_t *);

// PI device info queries
constexpr uint32_t PI_DEVICE_INFO_GLOBAL_MEM_SIZE = 0x101F;
constexpr uint32_t PI_DEVICE_INFO_GLOBAL_MEM_FREE = 0x1044;

struct SYCLAPI {
    PFN_piPlatformsGet piPlatformsGet = nullptr;
    PFN_piDevicesGet piDevicesGet = nullptr;
    PFN_piContextCreate piContextCreate = nullptr;
    PFN_piQueueCreate piQueueCreate = nullptr;
    PFN_piQueueFinish piQueueFinish = nullptr;
    PFN_piQueueRelease piQueueRelease = nullptr;
    PFN_piContextRelease piContextRelease = nullptr;
    PFN_piextUSMDeviceAlloc piextUSMDeviceAlloc = nullptr;
    PFN_piextUSMFree piextUSMFree = nullptr;
    PFN_piextUSMEnqueueMemcpy piextUSMEnqueueMemcpy = nullptr;
    PFN_piDeviceGetInfo piDeviceGetInfo = nullptr;
    void * handle = nullptr;
    bool runtime_usable = false;
};

// ========================================================================
// CPU fallback implementations (used when SYCL runtime is unavailable or
// for operations that require the SYCL compiler for GPU dispatch)
// ========================================================================

static void
cpu_gemm(float alpha, const float * A, const float * B, float beta, float * C, int64_t M, int64_t N, int64_t K) {
    constexpr int64_t TILE = 64;
    for (int64_t m0 = 0; m0 < M; m0 += TILE) {
        int64_t m1 = std::min(m0 + TILE, M);
        for (int64_t n0 = 0; n0 < N; n0 += TILE) {
            int64_t n1 = std::min(n0 + TILE, N);
            for (int64_t k0 = 0; k0 < K; k0 += TILE) {
                int64_t k1 = std::min(k0 + TILE, K);
                for (int64_t m = m0; m < m1; m++) {
                    for (int64_t n = n0; n < n1; n++) {
                        float s = (k0 == 0) ? 0.0f : C[m * N + n];
                        for (int64_t k = k0; k < k1; k++)
                            s += A[m * K + k] * B[k * N + n];
                        if (k0 == 0)
                            C[m * N + n] = alpha * s + beta * C[m * N + n];
                        else
                            C[m * N + n] += alpha * s;
                    }
                }
            }
        }
    }
}

static void cpu_gemv(float alpha, const float * A, const float * x, float beta, float * y, int64_t M, int64_t N) {
    for (int64_t m = 0; m < M; m++) {
        float s = 0;
        for (int64_t n = 0; n < N; n++)
            s += A[m * N + n] * x[n];
        y[m] = alpha * s + beta * y[m];
    }
}

static void cpu_relu(const float * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        y[i] = x[i] > 0 ? x[i] : 0;
}

static void cpu_gelu(const float * x, float * y, int64_t n) {
    const float c = 0.7978845608028654f;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
    }
}

static void cpu_silu(const float * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        float v = x[i];
        y[i] = v / (1.0f + std::exp(-v));
    }
}

static void cpu_softmax(const float * x, float * y, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; r++) {
        float mx = x[r * cols];
        for (int64_t c = 1; c < cols; c++)
            mx = std::max(mx, x[r * cols + c]);
        float sum = 0;
        for (int64_t c = 0; c < cols; c++) {
            y[r * cols + c] = std::exp(x[r * cols + c] - mx);
            sum += y[r * cols + c];
        }
        float inv = 1.0f / (sum + 1e-10f);
        for (int64_t c = 0; c < cols; c++)
            y[r * cols + c] *= inv;
    }
}

static void cpu_rms_norm(const float * x, const float * weight, float * y, int64_t rows, int64_t cols, float eps) {
    for (int64_t i = 0; i < rows; i++) {
        float ss = 0;
        for (int64_t j = 0; j < cols; j++)
            ss += x[i * cols + j] * x[i * cols + j];
        float rs = 1.0f / std::sqrt(ss / cols + eps);
        for (int64_t j = 0; j < cols; j++)
            y[i * cols + j] = x[i * cols + j] * rs * weight[j];
    }
}

static void cpu_layer_norm(
    const float * x, const float * gamma, const float * beta, float * y, int64_t rows, int64_t cols, float eps) {
    for (int64_t i = 0; i < rows; i++) {
        float mn = 0;
        for (int64_t j = 0; j < cols; j++)
            mn += x[i * cols + j];
        mn /= cols;
        float vr = 0;
        for (int64_t j = 0; j < cols; j++) {
            float df = x[i * cols + j] - mn;
            vr += df * df;
        }
        vr /= cols;
        float iv = 1.0f / std::sqrt(vr + eps);
        for (int64_t j = 0; j < cols; j++)
            y[i * cols + j] = (x[i * cols + j] - mn) * iv * gamma[j] + beta[j];
    }
}

static void cpu_add(const float * a, const float * b, float * c, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        c[i] = a[i] + b[i];
}

static void cpu_mul(const float * a, const float * b, float * c, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        c[i] = a[i] * b[i];
}

static void cpu_scale(float s, const float * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        y[i] = s * x[i];
}

static void cpu_fill(float val, float * x, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        x[i] = val;
}

// ========================================================================
// GPUComputeSycl::Impl
// ========================================================================

struct GPUComputeSycl::Impl {
    SYCLAPI api;
    bool initialized = false;
    bool gpu_ok = false;
    pi_platform platform = nullptr;
    pi_device device = nullptr;
    pi_context context = nullptr;
    pi_queue queue = nullptr;
#if defined(__SYCL__)
    std::unique_ptr<sycl::queue> sycl_queue;
#endif

    bool load_sycl() {
        if (api.handle)
            return true;
#if defined(_WIN32)
        api.handle = quant::safe_load::load_library("sycl7.dll");
        if (!api.handle)
            api.handle = quant::safe_load::load_library("sycl6.dll");
        if (!api.handle)
            api.handle = quant::safe_load::load_library("sycl.dll");
        if (!api.handle)
            return false;
#    define LOAD_PI(name) api.name = (PFN_##name) GetProcAddress((HMODULE) api.handle, #name)
#else
        api.handle = quant::safe_load::load_library("libsycl.so.7");
        if (!api.handle)
            api.handle = quant::safe_load::load_library("libsycl.so.6");
        if (!api.handle)
            api.handle = quant::safe_load::load_library("libsycl.so");
        if (!api.handle)
            return false;
#    define LOAD_PI(name) api.name = (PFN_##name) dlsym(api.handle, #name)
#endif
        LOAD_PI(piPlatformsGet);
        LOAD_PI(piDevicesGet);
        LOAD_PI(piContextCreate);
        LOAD_PI(piQueueCreate);
        LOAD_PI(piQueueFinish);
        LOAD_PI(piQueueRelease);
        LOAD_PI(piContextRelease);
        LOAD_PI(piextUSMDeviceAlloc);
        LOAD_PI(piextUSMFree);
        LOAD_PI(piextUSMEnqueueMemcpy);
        LOAD_PI(piDeviceGetInfo);
#undef LOAD_PI

        api.runtime_usable = (api.piPlatformsGet && api.piDevicesGet && api.piContextCreate && api.piQueueCreate);
        return true;
    }

    bool init_gpu(int64_t device_id) {
        if (!api.runtime_usable)
            return false;

        uint32_t num_platforms = 0;
        if (api.piPlatformsGet(0, nullptr, &num_platforms) != 0 || num_platforms == 0)
            return false;

        std::vector<pi_platform> platforms(num_platforms);
        if (api.piPlatformsGet(num_platforms, platforms.data(), nullptr) != 0)
            return false;

        for (uint32_t p = 0; p < num_platforms; p++) {
            uint32_t num_devices = 0;
            if (api.piDevicesGet(platforms[p], PI_DEVICE_TYPE_GPU, 0, nullptr, &num_devices) != 0)
                continue;
            if (num_devices == 0)
                continue;

            std::vector<pi_device> devices(num_devices);
            if (api.piDevicesGet(platforms[p], PI_DEVICE_TYPE_GPU, num_devices, devices.data(), nullptr) != 0)
                continue;

            uint32_t idx = (device_id >= 0 && (uint32_t) device_id < num_devices) ? (uint32_t) device_id : 0;
            device = devices[idx];
            platform = platforms[p];

            if (api.piContextCreate(nullptr, 1, &device, nullptr, nullptr, &context) != 0)
                continue;

            if (api.piQueueCreate(context, device, 0, &queue) != 0) {
                if (api.piContextRelease)
                    api.piContextRelease(context);
                context = nullptr;
                continue;
            }

            return true;
        }
        return false;
    }
};

GPUComputeSycl::GPUComputeSycl() : impl_(new Impl()) {}
GPUComputeSycl::~GPUComputeSycl() {
    shutdown();
    delete impl_;
}

bool GPUComputeSycl::init(int64_t device_id) {
    if (impl_->initialized)
        return impl_->gpu_ok;

    impl_->load_sycl();

    if (impl_->init_gpu(device_id)) {
        impl_->gpu_ok = true;
#if defined(__SYCL__)
        // Real device kernels dispatch on a SYCL queue. The PI device above
        // gates availability; the queue targets the default SYCL GPU (the
        // first GPU PI enumerates on single-GPU hosts — the normal target
        // for the release assets).
        try {
            impl_->sycl_queue = std::make_unique<sycl::queue>(sycl::gpu_selector_v);
        } catch (...) {
            try {
                impl_->sycl_queue = std::make_unique<sycl::queue>(sycl::default_selector_v);
            } catch (...) {
                impl_->sycl_queue.reset();
            }
        }
#endif
    }

    impl_->initialized = true;
    // REAL ONLY: report the DEVICE, not "library touched". Previous code
    // returned true (and is_initialized() likewise) even with no SYCL GPU,
    // letting the backend claim availability while every kernel ran on CPU.
    return impl_->gpu_ok;
}

// REAL ONLY: true ONLY when a real SYCL GPU context+queue exists.
bool GPUComputeSycl::is_initialized() const {
    return impl_->initialized && impl_->gpu_ok;
}

bool GPUComputeSycl::has_device_kernels() const {
#if defined(__SYCL__)
    return impl_->initialized && impl_->gpu_ok && impl_->sycl_queue != nullptr;
#else
    return false;
#endif
}

void GPUComputeSycl::shutdown() {
    if (!impl_->initialized)
        return;
    if (impl_->gpu_ok) {
#if defined(__SYCL__)
        if (impl_->sycl_queue) {
            impl_->sycl_queue->wait();
            impl_->sycl_queue.reset();
        }
#endif
        if (impl_->queue && impl_->api.piQueueFinish)
            impl_->api.piQueueFinish(impl_->queue);
        if (impl_->queue && impl_->api.piQueueRelease)
            impl_->api.piQueueRelease(impl_->queue);
        if (impl_->context && impl_->api.piContextRelease)
            impl_->api.piContextRelease(impl_->context);
        impl_->queue = nullptr;
        impl_->context = nullptr;
        impl_->gpu_ok = false;
    }
    impl_->initialized = false;
}

void * GPUComputeSycl::alloc(int64_t bytes) {
    if (!impl_->initialized)
        return nullptr;
    if (impl_->gpu_ok && impl_->api.piextUSMDeviceAlloc) {
        size_t dev_bytes = (size_t) bytes;
#if defined(__SYCL__) && defined(QUANT_SYCL_FP16)
        // Callers size buffers in float elements; device storage is half.
        dev_bytes = dev_bytes / 2;
#endif
        void * ptr = nullptr;
        if (impl_->api.piextUSMDeviceAlloc(&ptr, impl_->context, impl_->device, nullptr, dev_bytes, 0) == 0)
            return ptr;
        // Device alloc failed: fall through to a full-size host buffer.
        // Upload/download key their byte counts off gpu_ok storage kind
        // only on the device path below; a host buffer reached from here
        // after a failed device alloc is used with float sizes, so keep
        // the malloc at the caller-requested (float) size. NOTE: mixing a
        // host fallback buffer with later device-kernel use is not
        // supported — kernels throw unless the queue exists, and the
        // wrapper allocs again per op.
        return std::malloc((size_t) bytes);
    }
    return std::malloc((size_t) bytes);
}

void GPUComputeSycl::free_buf(void * ptr) {
    if (!impl_->initialized || !ptr)
        return;
    if (impl_->gpu_ok && impl_->api.piextUSMFree) {
        impl_->api.piextUSMFree(impl_->context, ptr);
        return;
    }
    std::free(ptr);
}

void GPUComputeSycl::upload(const Tensor & src, void * dst) {
    if (!impl_->initialized || !src.data() || !dst)
        return;
    const float * host = src.data<float>();
    const size_t numel = (size_t) src.numel();
#if defined(__SYCL__) && defined(QUANT_SYCL_FP16)
    if (impl_->gpu_ok) {
        // Device buffer holds halves (see alloc): convert at the boundary.
        std::vector<SyclScalar> tmp(numel);
        for (size_t i = 0; i < numel; ++i)
            tmp[i] = sycl_scalar_from(host[i]);
        const size_t sz = numel * kSyclScalarBytes;
        if (impl_->api.piextUSMEnqueueMemcpy) {
            impl_->api.piextUSMEnqueueMemcpy(impl_->queue, 1, dst, tmp.data(), sz, 0, nullptr, nullptr);
            if (impl_->api.piQueueFinish)
                impl_->api.piQueueFinish(impl_->queue);
        } else {
            std::memcpy(dst, tmp.data(), sz);  // USM is host-accessible
        }
        return;
    }
#endif
    const size_t sz = numel * sizeof(float);
    if (impl_->gpu_ok && impl_->api.piextUSMEnqueueMemcpy) {
        impl_->api.piextUSMEnqueueMemcpy(impl_->queue, 1, dst, host, sz, 0, nullptr, nullptr);
        if (impl_->api.piQueueFinish)
            impl_->api.piQueueFinish(impl_->queue);
        return;
    }
    std::memcpy(dst, host, sz);
}

void GPUComputeSycl::download(void * src, Tensor & dst) {
    if (!impl_->initialized || !dst.data() || !src)
        return;
    float * host = dst.data<float>();
    const size_t numel = (size_t) dst.numel();
#if defined(__SYCL__) && defined(QUANT_SYCL_FP16)
    if (impl_->gpu_ok) {
        std::vector<SyclScalar> tmp(numel);
        const size_t sz = numel * kSyclScalarBytes;
        if (impl_->api.piextUSMEnqueueMemcpy) {
            impl_->api.piextUSMEnqueueMemcpy(impl_->queue, 1, tmp.data(), src, sz, 0, nullptr, nullptr);
            if (impl_->api.piQueueFinish)
                impl_->api.piQueueFinish(impl_->queue);
        } else {
            std::memcpy(tmp.data(), src, sz);  // USM is host-accessible
        }
        for (size_t i = 0; i < numel; ++i)
            host[i] = sycl_scalar_to(tmp[i]);
        return;
    }
#endif
    const size_t sz = numel * sizeof(float);
    if (impl_->gpu_ok && impl_->api.piextUSMEnqueueMemcpy) {
        impl_->api.piextUSMEnqueueMemcpy(impl_->queue, 1, host, src, sz, 0, nullptr, nullptr);
        if (impl_->api.piQueueFinish)
            impl_->api.piQueueFinish(impl_->queue);
        return;
    }
    std::memcpy(host, src, sz);
}

// ========================================================================
// Compute operations — REAL device kernels (DPC++ builds only).
// When this TU is compiled by a SYCL compiler (__SYCL__), every op below
// dispatches a real device kernel on impl_->sycl_queue over the USM buffers
// from alloc(). Semantics match the cpu_* host reference kernels above
// (same formulas, float accumulation). In FP16 builds (QUANT_SYCL_FP16)
// buffers hold half; values convert at kernel boundaries and accumulate in
// float. Without a SYCL compiler there are NO device kernels and every
// entry fails loud — the cpu_* references are never substituted as SYCL
// work, and has_device_kernels() reports false to the backend wrapper.
// ========================================================================

#if defined(__SYCL__)
struct SyclKernelGemm {};
struct SyclKernelGemv {};
struct SyclKernelRelu {};
struct SyclKernelGelu {};
struct SyclKernelSilu {};
struct SyclKernelSoftmax {};
struct SyclKernelRmsNorm {};
struct SyclKernelLayerNorm {};
struct SyclKernelAdd {};
struct SyclKernelMul {};
struct SyclKernelScale {};
struct SyclKernelFill {};
#endif

namespace {
[[noreturn]] void throw_no_sycl_kernel(const char * op) {
    std::string msg = std::string("[REAL-ONLY] GPUComputeSycl::") + op +
                      " has no SYCL device kernel (DPC++ compiler required); host reference not substituted";
    std::fprintf(stderr, "%s\n", msg.c_str());
    throw std::runtime_error(msg);
}
}  // namespace

void GPUComputeSycl::gemm(
    float alpha, const void * A, const void * B, float beta, void * C, int64_t M, int64_t N, int64_t K) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("gemm (no SYCL queue)");
    if (M <= 0 || N <= 0 || K <= 0)
        return;
    const auto * Ap = static_cast<const SyclScalar *>(A);
    const auto * Bp = static_cast<const SyclScalar *>(B);
    auto * Cp = static_cast<SyclScalar *>(C);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelGemm>(sycl::range<1>((size_t) M * (size_t) N), [=](sycl::id<1> idx) {
            const int64_t m = (int64_t) idx[0] / N;
            const int64_t n = (int64_t) idx[0] % N;
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc += sycl_scalar_to(Ap[m * K + k]) * sycl_scalar_to(Bp[k * N + n]);
            Cp[m * N + n] = sycl_scalar_from(alpha * acc + beta * sycl_scalar_to(Cp[m * N + n]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("gemm");
#endif
}

void GPUComputeSycl::gemv(float alpha, const void * A, const void * x, float beta, void * y, int64_t M, int64_t N) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("gemv (no SYCL queue)");
    if (M <= 0 || N <= 0)
        return;
    const auto * Ap = static_cast<const SyclScalar *>(A);
    const auto * Xp = static_cast<const SyclScalar *>(x);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelGemv>(sycl::range<1>((size_t) M), [=](sycl::id<1> idx) {
            const int64_t m = (int64_t) idx[0];
            float acc = 0.0f;
            for (int64_t n = 0; n < N; ++n)
                acc += sycl_scalar_to(Ap[m * N + n]) * sycl_scalar_to(Xp[n]);
            Yp[m] = sycl_scalar_from(alpha * acc + beta * sycl_scalar_to(Yp[m]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("gemv");
#endif
}

void GPUComputeSycl::relu(const void * x, void * y, int64_t n) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("relu (no SYCL queue)");
    if (n <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelRelu>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
            const float v = sycl_scalar_to(Xp[idx[0]]);
            Yp[idx[0]] = sycl_scalar_from(v > 0.0f ? v : 0.0f);
        });
    });
    return;
#else
    throw_no_sycl_kernel("relu");
#endif
}

void GPUComputeSycl::gelu(const void * x, void * y, int64_t n) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("gelu (no SYCL queue)");
    if (n <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelGelu>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
            const float v = sycl_scalar_to(Xp[idx[0]]);
            const float c = 0.7978845608028654f;
            const float out = 0.5f * v * (1.0f + sycl::tanh(c * (v + 0.044715f * v * v * v)));
            Yp[idx[0]] = sycl_scalar_from(out);
        });
    });
    return;
#else
    throw_no_sycl_kernel("gelu");
#endif
}

void GPUComputeSycl::silu(const void * x, void * y, int64_t n) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("silu (no SYCL queue)");
    if (n <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelSilu>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
            const float v = sycl_scalar_to(Xp[idx[0]]);
            Yp[idx[0]] = sycl_scalar_from(v / (1.0f + sycl::exp(-v)));
        });
    });
    return;
#else
    throw_no_sycl_kernel("silu");
#endif
}

void GPUComputeSycl::softmax(const void * x, void * y, int64_t rows, int64_t cols) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("softmax (no SYCL queue)");
    if (rows <= 0 || cols <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelSoftmax>(sycl::range<1>((size_t) rows), [=](sycl::id<1> idx) {
            const int64_t r = (int64_t) idx[0];
            float mx = sycl_scalar_to(Xp[r * cols]);
            for (int64_t c = 1; c < cols; ++c)
                mx = sycl::fmax(mx, sycl_scalar_to(Xp[r * cols + c]));
            float sum = 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                const float e = sycl::exp(sycl_scalar_to(Xp[r * cols + c]) - mx);
                Yp[r * cols + c] = sycl_scalar_from(e);
                sum += e;
            }
            const float inv = 1.0f / (sum + 1e-10f);
            for (int64_t c = 0; c < cols; ++c)
                Yp[r * cols + c] = sycl_scalar_from(sycl_scalar_to(Yp[r * cols + c]) * inv);
        });
    });
    return;
#else
    throw_no_sycl_kernel("softmax");
#endif
}

void GPUComputeSycl::rms_norm(const void * x, const void * weight, void * y, int64_t rows, int64_t cols, float eps) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("rms_norm (no SYCL queue)");
    if (rows <= 0 || cols <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    const auto * Wp = static_cast<const SyclScalar *>(weight);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelRmsNorm>(sycl::range<1>((size_t) rows), [=](sycl::id<1> idx) {
            const int64_t r = (int64_t) idx[0];
            float ss = 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                const float v = sycl_scalar_to(Xp[r * cols + c]);
                ss += v * v;
            }
            const float rs = 1.0f / sycl::sqrt(ss / (float) cols + eps);
            for (int64_t c = 0; c < cols; ++c)
                Yp[r * cols + c] = sycl_scalar_from(sycl_scalar_to(Xp[r * cols + c]) * rs * sycl_scalar_to(Wp[c]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("rms_norm");
#endif
}

void GPUComputeSycl::layer_norm(
    const void * x, const void * gamma, const void * beta, void * y, int64_t rows, int64_t cols, float eps) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("layer_norm (no SYCL queue)");
    if (rows <= 0 || cols <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    const auto * Gp = static_cast<const SyclScalar *>(gamma);
    const auto * Bp = static_cast<const SyclScalar *>(beta);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelLayerNorm>(sycl::range<1>((size_t) rows), [=](sycl::id<1> idx) {
            const int64_t r = (int64_t) idx[0];
            float mn = 0.0f;
            for (int64_t c = 0; c < cols; ++c)
                mn += sycl_scalar_to(Xp[r * cols + c]);
            mn /= (float) cols;
            float vr = 0.0f;
            for (int64_t c = 0; c < cols; ++c) {
                const float df = sycl_scalar_to(Xp[r * cols + c]) - mn;
                vr += df * df;
            }
            vr /= (float) cols;
            const float iv = 1.0f / sycl::sqrt(vr + eps);
            for (int64_t c = 0; c < cols; ++c)
                Yp[r * cols + c] = sycl_scalar_from(
                    (sycl_scalar_to(Xp[r * cols + c]) - mn) * iv * sycl_scalar_to(Gp[c]) + sycl_scalar_to(Bp[c]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("layer_norm");
#endif
}

void GPUComputeSycl::add(const void * a, const void * b, void * c, int64_t n) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("add (no SYCL queue)");
    if (n <= 0)
        return;
    const auto * Ap = static_cast<const SyclScalar *>(a);
    const auto * Bp = static_cast<const SyclScalar *>(b);
    auto * Cp = static_cast<SyclScalar *>(c);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelAdd>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
            Cp[idx[0]] = sycl_scalar_from(sycl_scalar_to(Ap[idx[0]]) + sycl_scalar_to(Bp[idx[0]]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("add");
#endif
}

void GPUComputeSycl::mul(const void * a, const void * b, void * c, int64_t n) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("mul (no SYCL queue)");
    if (n <= 0)
        return;
    const auto * Ap = static_cast<const SyclScalar *>(a);
    const auto * Bp = static_cast<const SyclScalar *>(b);
    auto * Cp = static_cast<SyclScalar *>(c);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelMul>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
            Cp[idx[0]] = sycl_scalar_from(sycl_scalar_to(Ap[idx[0]]) * sycl_scalar_to(Bp[idx[0]]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("mul");
#endif
}

void GPUComputeSycl::scale(float s, const void * x, void * y, int64_t n) {
    if (!impl_->initialized || !impl_->gpu_ok)
        throw_no_sycl_kernel("uninitialized");
#if defined(__SYCL__)
    if (!impl_->sycl_queue)
        throw_no_sycl_kernel("scale (no SYCL queue)");
    if (n <= 0)
        return;
    const auto * Xp = static_cast<const SyclScalar *>(x);
    auto * Yp = static_cast<SyclScalar *>(y);
    impl_->sycl_queue->submit([&](sycl::handler & h) {
        h.parallel_for<SyclKernelScale>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
            Yp[idx[0]] = sycl_scalar_from(s * sycl_scalar_to(Xp[idx[0]]));
        });
    });
    return;
#else
    throw_no_sycl_kernel("scale");
#endif
}

void GPUComputeSycl::fill(float val, void * x, int64_t n) {
    if (!impl_->initialized || !x || n <= 0)
        return;
#if defined(__SYCL__)
    if (impl_->sycl_queue) {
        auto * Xp = static_cast<SyclScalar *>(x);
        const SyclScalar v = sycl_scalar_from(val);
        impl_->sycl_queue->submit([&](sycl::handler & h) {
            h.parallel_for<SyclKernelFill>(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) { Xp[idx[0]] = v; });
        });
        return;
    }
#    if defined(QUANT_SYCL_FP16)
    if (impl_->gpu_ok) {
        // No queue to dispatch on, but the buffer is device USM holding
        // halves and USM is host-accessible: write halves directly.
        auto * Xp = static_cast<SyclScalar *>(x);
        const SyclScalar v = sycl_scalar_from(val);
        for (int64_t i = 0; i < n; ++i)
            Xp[i] = v;
        return;
    }
#    endif
#endif
    cpu_fill(val, (float *) x, n);
}

void GPUComputeSycl::copy_buf(const void * src, void * dst, int64_t n) {
    if (!impl_->initialized || !src || !dst)
        return;
    size_t sz = (size_t) n * sizeof(float);
#if defined(__SYCL__) && defined(QUANT_SYCL_FP16)
    if (impl_->gpu_ok)
        sz = (size_t) n * kSyclScalarBytes;
#endif
    if (impl_->gpu_ok && impl_->api.piextUSMEnqueueMemcpy) {
        impl_->api.piextUSMEnqueueMemcpy(impl_->queue, 1, dst, src, sz, 0, nullptr, nullptr);
        if (impl_->api.piQueueFinish)
            impl_->api.piQueueFinish(impl_->queue);
        return;
    }
    std::memcpy(dst, src, sz);
}

void GPUComputeSycl::synchronize() {
#if defined(__SYCL__)
    if (impl_->sycl_queue)
        impl_->sycl_queue->wait();
#endif
    if (impl_->gpu_ok && impl_->api.piQueueFinish && impl_->queue)
        impl_->api.piQueueFinish(impl_->queue);
}

int64_t GPUComputeSycl::memory_free() const {
    if (!impl_->gpu_ok || !impl_->api.piDeviceGetInfo)
        return 0;
    uint64_t free_mem = 0;
    size_t ret_size = 0;
    if (impl_->api.piDeviceGetInfo(impl_->device, PI_DEVICE_INFO_GLOBAL_MEM_FREE, sizeof(free_mem), &free_mem,
                                   &ret_size) == 0)
        return (int64_t) free_mem;
    return 0;
}

int64_t GPUComputeSycl::memory_total() const {
    if (!impl_->gpu_ok || !impl_->api.piDeviceGetInfo)
        return 0;
    uint64_t total_mem = 0;
    size_t ret_size = 0;
    if (impl_->api.piDeviceGetInfo(impl_->device, PI_DEVICE_INFO_GLOBAL_MEM_SIZE, sizeof(total_mem), &total_mem,
                                   &ret_size) == 0)
        return (int64_t) total_mem;
    return 0;
}

static GPUComputeSycl g_sycl_compute;
GPUComputeSycl & get_sycl_compute() {
    return g_sycl_compute;
}

}  // namespace gpu
}  // namespace quant
