#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "quant_tensor_version.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_impl.h"
#include "quant_tensor_threading.h"
#include "quant_tensor_cpu.h"
#include "quant_tensor.h"

// quant_tensor_quants.h must be included in this TU: the quantization
// functions defined below call the quantize/dequantize row functions it
// declares.
#include "quant_tensor_quants.h"

#ifdef QUANT_TENSOR_USE_CPU_HBM
#include <hbwmalloc.h>
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>
#endif

#define UNUSED QUANT_TENSOR_UNUSED

static_assert(QUANT_TENSOR_VERSION_MAJOR == 1, "major version update requires attending to all [TAG_QUANT_TENSOR_VERSION_MAJOR_UPDATE] tags");

uint64_t quant_tensor_graph_next_uid(void) {
#ifdef _MSC_VER
#if defined(_WIN32)
    static volatile LONG counter = 1;
    return (uint64_t) InterlockedIncrement(&counter) - 1;
#else
    static volatile long long counter = 1;
    return (uint64_t) _InterlockedIncrement64(&counter) - 1;
#endif
#else
    static uint64_t counter = 1;
    return __atomic_fetch_add(&counter, 1, __ATOMIC_RELAXED);
#endif
}

// Needed for quant_tensor_fp32_to_bf16_row()
#if defined(__AVX512BF16__)
#if defined(_MSC_VER) && !defined(__clang__)
#define m512i(p) p
#else
#include <immintrin.h>
#define m512i(p) (__m512i)(p)
#endif // defined(_MSC_VER) && !defined(__clang__)
#endif // defined(__AVX512BF16__)

#if defined(__linux__) || \
    defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || \
    (defined(__APPLE__) && !TARGET_OS_TV && !TARGET_OS_WATCH)

#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif

#if defined(__ANDROID__)
#include <unwind.h>
#include <dlfcn.h>
#include <stdio.h>

struct backtrace_state {
    void ** current;
    void ** end;
};

static _Unwind_Reason_Code unwind_callback(struct _Unwind_Context* context, void* arg) {
    struct backtrace_state * state = (struct backtrace_state *)arg;
    uintptr_t pc = _Unwind_GetIP(context);
    if (pc) {
        if (state->current == state->end) {
            return _URC_END_OF_STACK;
        } else {
            *state->current++ = (void*)pc;
        }
    }
    return _URC_NO_REASON;
}

static void quant_tensor_print_backtrace_symbols(void) {
    const int max = 100;
    void* buffer[max];

    struct backtrace_state state = {buffer, buffer + max};
    _Unwind_Backtrace(unwind_callback, &state);

    int count = state.current - buffer;

    for (int idx = 0; idx < count; ++idx) {
        const void * addr = buffer[idx];
        const char * symbol = "";

        Dl_info info;
        if (dladdr(addr, &info) && info.dli_sname) {
            symbol = info.dli_sname;
        }

        fprintf(stderr, "%d: %p %s\n", idx, addr, symbol);
    }
}
#elif defined(__linux__) && defined(__GLIBC__)
#include <execinfo.h>
static void quant_tensor_print_backtrace_symbols(void) {
    void * trace[100];
    int nptrs = backtrace(trace, sizeof(trace)/sizeof(trace[0]));
    backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}
#elif defined(__APPLE__)
#include <execinfo.h>
static void quant_tensor_print_backtrace_symbols(void) {
    void * trace[100];
    int nptrs = backtrace(trace, sizeof(trace)/sizeof(trace[0]));
    backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}
#else
static void quant_tensor_print_backtrace_symbols(void) {
    // platform not supported
}
#endif

void quant_tensor_print_backtrace(void) {
    const char * QUANT_TENSOR_NO_BACKTRACE = getenv("QUANT_TENSOR_NO_BACKTRACE");
    if (QUANT_TENSOR_NO_BACKTRACE) {
        return;
    }
#if defined(__APPLE__)
    // On macOS, fork+debugger attachment is problematic due to:
    // 1. libdispatch "poisons" forked child processes
    // 2. lldb has issues attaching to parent from forked child
    // Use simple backtrace() instead to avoid Terminal.app crashes
    const char * QUANT_TENSOR_BACKTRACE_LLDB = getenv("QUANT_TENSOR_BACKTRACE_LLDB");
    if (!QUANT_TENSOR_BACKTRACE_LLDB) {
        fprintf(stderr, "WARNING: Using native backtrace. Set QUANT_TENSOR_BACKTRACE_LLDB for more info.\n");
        fprintf(stderr, "WARNING: QUANT_TENSOR_BACKTRACE_LLDB may cause native MacOS Terminal.app to crash.\n");
        fprintf(stderr, "See: https://github.com/quant-tensor-org/llama.cpp/pull/17869\n");
        quant_tensor_print_backtrace_symbols();
        return;
    }
#endif
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    size_t size = 0;
    char * line = NULL;
    ssize_t length = 0;
    while ((length = getline(&line, &size, f)) > 0) {
        if (!strncmp(line, "TracerPid:", sizeof("TracerPid:") - 1) &&
            (length != sizeof("TracerPid:\t0\n") - 1 || line[length - 2] != '0')) {
            // Already being debugged, and the breakpoint is the later abort()
            free(line);
            fclose(f);
            return;
        }
    }
    free(line);
    fclose(f);
    int lock[2] = { -1, -1 };
    (void) !pipe(lock); // Don't start gdb until after PR_SET_PTRACER
#endif
    const int parent_pid = getpid();
    const int child_pid = fork();
    if (child_pid < 0) { // error
#if defined(__linux__)
        close(lock[1]);
        close(lock[0]);
#endif
        return;
    } else if (child_pid == 0) { // child
        char attach[32];
        snprintf(attach, sizeof(attach), "attach %d", parent_pid);
#if defined(__linux__)
        close(lock[1]);
        (void) !read(lock[0], lock, 1);
        close(lock[0]);
#endif
        // try gdb
        execlp("gdb", "gdb", "--batch",
            "-ex", "set style enabled on",
            "-ex", attach,
            "-ex", "bt -frame-info source-and-location",
            "-ex", "detach",
            "-ex", "quit",
            (char *) NULL);
        // try lldb
        execlp("lldb", "lldb", "--batch",
            "-o", "bt",
            "-o", "quit",
            "-p", &attach[sizeof("attach ") - 1],
            (char *) NULL);
        // gdb failed, fallback to backtrace_symbols
        quant_tensor_print_backtrace_symbols();
        _Exit(0);
    } else { // parent
#if defined(__linux__)
        prctl(PR_SET_PTRACER, child_pid);
        close(lock[1]);
        close(lock[0]);
#endif
        waitpid(child_pid, NULL, 0);
    }
}
#else
void quant_tensor_print_backtrace(void) {
    // platform not supported
}
#endif

static quant_tensor_abort_callback_t g_abort_callback = NULL;

// Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
QUANT_TENSOR_API quant_tensor_abort_callback_t quant_tensor_set_abort_callback(quant_tensor_abort_callback_t callback) {
    quant_tensor_abort_callback_t ret_val = g_abort_callback;
    g_abort_callback = callback;
    return ret_val;
}

void quant_tensor_abort(const char * file, int line, const char * fmt, ...) {
    fflush(stdout);

    char message[2048];
    int offset = snprintf(message, sizeof(message), "%s:%d: ", file, line);

    va_list args;
    va_start(args, fmt);
    vsnprintf(message + offset, sizeof(message) - offset, fmt, args);
    va_end(args);

    if (g_abort_callback) {
        g_abort_callback(message);
    } else {
        // default: print error and backtrace to stderr
        fprintf(stderr, "%s\n", message);
        quant_tensor_print_backtrace();
    }

    abort();
}

// quant_tensor_print_backtrace is registered with std::set_terminate by quant_tensor.cpp

//
// logging
//

struct quant_tensor_logger_state {
    quant_tensor_log_callback log_callback;
    void * log_callback_user_data;
};
static struct quant_tensor_logger_state g_logger_state = {quant_tensor_log_callback_default, NULL};

static void quant_tensor_log_internal_v(enum quant_tensor_log_level level, const char * format, va_list args) {
    if (format == NULL) {
        return;
    }
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_logger_state.log_callback(level, buffer, g_logger_state.log_callback_user_data);
    } else {
        char * buffer2 = (char *) calloc(len + 1, sizeof(char));
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        g_logger_state.log_callback(level, buffer2, g_logger_state.log_callback_user_data);
        free(buffer2);
    }
    va_end(args_copy);
}

void quant_tensor_log_internal(enum quant_tensor_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    quant_tensor_log_internal_v(level, format, args);
    va_end(args);
}

void quant_tensor_log_callback_default(enum quant_tensor_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

//
// end of logging block
//

#ifdef QUANT_TENSOR_USE_ACCELERATE
// uncomment to use vDSP for soft max computation
// note: not sure if it is actually faster
//#define QUANT_TENSOR_SOFT_MAX_ACCELERATE
#endif


// the thread sanitizer does not intercept vm_allocate and vm_deallocate, so it produces false positives
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define QUANT_TENSOR_TSAN_ENABLED 1
#endif
#else
#if defined(__SANITIZE_THREAD__)
#define QUANT_TENSOR_TSAN_ENABLED 1
#endif
#endif

void * quant_tensor_aligned_malloc(size_t size) {
#if defined(__s390x__)
    const int alignment = 256;
#else
    const int alignment = 64;
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
    return _aligned_malloc(size, alignment);
#else
    if (size == 0) {
        QUANT_TENSOR_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for quant_tensor_aligned_malloc!\n");
        return NULL;
    }
    void * aligned_memory = NULL;
  #ifdef QUANT_TENSOR_USE_CPU_HBM
    int result = hbw_posix_memalign(&aligned_memory, alignment, size);
  #elif defined(__APPLE__) && !defined(QUANT_TENSOR_TSAN_ENABLED)
    // libmalloc can keep freed pages in the process footprint, vm_deallocate returns them at once
    QUANT_TENSOR_UNUSED(alignment);
    kern_return_t alloc_status = vm_allocate((vm_map_t) mach_task_self(), (vm_address_t *) &aligned_memory, size, VM_FLAGS_ANYWHERE);
    int result = EFAULT;
    switch (alloc_status) {
        case KERN_SUCCESS:
            result = 0;
            break;
        case KERN_INVALID_ADDRESS:
            result = EINVAL;
            break;
        case KERN_NO_SPACE:
            result = ENOMEM;
            break;
        default:
            result = EFAULT;
            break;
    }
  #else
    int result = posix_memalign(&aligned_memory, alignment, size);
  #endif
    if (result != 0) {
        // Handle allocation failure
        const char *error_desc = "unknown allocation error";
        switch (result) {
            case EINVAL:
                error_desc = "invalid alignment value";
                break;
            case ENOMEM:
                error_desc = "insufficient memory";
                break;
        }
        QUANT_TENSOR_LOG_ERROR("%s: %s (attempted to allocate %6.2f MB)\n", __func__, error_desc, size/(1024.0*1024.0));
        return NULL;
    }
    return aligned_memory;
#endif
}

void quant_tensor_aligned_free(void * ptr, size_t size) {
    QUANT_TENSOR_UNUSED(size);
#if defined(_MSC_VER) || defined(__MINGW32__)
    _aligned_free(ptr);
#elif QUANT_TENSOR_USE_CPU_HBM
    if (ptr != NULL) {
        hbw_free(ptr);
    }
#elif defined(__APPLE__) && !defined(QUANT_TENSOR_TSAN_ENABLED)
    if (ptr != NULL) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)ptr, size);
    }
#else
    free(ptr);
#endif
}


inline static void * quant_tensor_malloc(size_t size) {
    if (size == 0) {
        QUANT_TENSOR_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for quant_tensor_malloc!\n");
        return NULL;
    }
    void * result = malloc(size);
    if (result == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: failed to allocate %6.2f MB\n", __func__, size/(1024.0*1024.0));
        QUANT_TENSOR_ABORT("fatal error");
    }
    return result;
}

// calloc
inline static void * quant_tensor_calloc(size_t num, size_t size) {
    if (num == 0 || size == 0) {
        QUANT_TENSOR_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for quant_tensor_calloc!\n");
        return NULL;
    }
    void * result = calloc(num, size);
    if (result == NULL) {
        QUANT_TENSOR_LOG_ERROR("%s: failed to allocate %6.2f MB\n", __func__, size/(1024.0*1024.0));
        QUANT_TENSOR_ABORT("fatal error");
    }
    return result;
}

#define QUANT_TENSOR_MALLOC(size)      quant_tensor_malloc(size)
#define QUANT_TENSOR_CALLOC(num, size) quant_tensor_calloc(num, size)

#define QUANT_TENSOR_FREE(ptr) free(ptr)

const char * quant_tensor_status_to_string(enum quant_tensor_status status) {
    switch (status) {
        case QUANT_TENSOR_STATUS_ALLOC_FAILED: return "QUANT_TENSOR status: error (failed to allocate memory)";
        case QUANT_TENSOR_STATUS_FAILED:       return "QUANT_TENSOR status: error (operation failed)";
        case QUANT_TENSOR_STATUS_SUCCESS:      return "QUANT_TENSOR status: success";
        case QUANT_TENSOR_STATUS_ABORTED:      return "QUANT_TENSOR status: warning (operation aborted)";
    }

    return "QUANT_TENSOR status: unknown";
}

float quant_tensor_fp16_to_fp32(quant_tensor_fp16_t x) {
#define quant_tensor_fp16_to_fp32 do_not_use__quant_tensor_fp16_to_fp32__in_quant_tensor
    return QUANT_TENSOR_FP16_TO_FP32(x);
}

quant_tensor_fp16_t quant_tensor_fp32_to_fp16(float x) {
#define quant_tensor_fp32_to_fp16 do_not_use__quant_tensor_fp32_to_fp16__in_quant_tensor
    return QUANT_TENSOR_FP32_TO_FP16(x);
}

float quant_tensor_bf16_to_fp32(quant_tensor_bf16_t x) {
#define quant_tensor_bf16_to_fp32 do_not_use__quant_tensor_bf16_to_fp32__in_quant_tensor
    return QUANT_TENSOR_BF16_TO_FP32(x);  // it just left shifts
}

quant_tensor_bf16_t quant_tensor_fp32_to_bf16(float x) {
#define quant_tensor_fp32_to_bf16 do_not_use__quant_tensor_fp32_to_bf16__in_quant_tensor
    return QUANT_TENSOR_FP32_TO_BF16(x);
}

void quant_tensor_fp16_to_fp32_row(const quant_tensor_fp16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = QUANT_TENSOR_FP16_TO_FP32(x[i]);
    }
}

void quant_tensor_fp32_to_fp16_row(const float * x, quant_tensor_fp16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = QUANT_TENSOR_FP32_TO_FP16(x[i]);
    }
}

void quant_tensor_bf16_to_fp32_row(const quant_tensor_bf16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = QUANT_TENSOR_BF16_TO_FP32(x[i]);
    }
}

void quant_tensor_fp32_to_bf16_row_ref(const float * x, quant_tensor_bf16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = quant_tensor_compute_fp32_to_bf16(x[i]);
    }
}

void quant_tensor_fp32_to_bf16_row(const float * x, quant_tensor_bf16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512BF16__)
  // subnormals are flushed to zero on this platform
  for (; i + 32 <= n; i += 32) {
        _mm512_storeu_si512(
            (__m512i *)(y + i),
            m512i(_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16),
                                _mm512_loadu_ps(x + i))));
  }
#endif
    for (; i < n; i++) {
        y[i] = QUANT_TENSOR_FP32_TO_BF16(x[i]);
    }
}

bool quant_tensor_guid_matches(quant_tensor_guid_t guid_a, quant_tensor_guid_t guid_b) {
    return memcmp(guid_a, guid_b, sizeof(quant_tensor_guid)) == 0;
}

const char * quant_tensor_version(void) {
    return QUANT_TENSOR_VERSION;
}

const char * quant_tensor_commit(void) {
    return QUANT_TENSOR_COMMIT;
}

//
// timing
//

#if defined(_MSC_VER) || defined(__MINGW32__)
static int64_t timer_freq, timer_start;
static BOOL CALLBACK quant_tensor_time_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    UNUSED(once);
    UNUSED(param);
    UNUSED(ctx);

    LARGE_INTEGER t;
    QueryPerformanceFrequency(&t);
    timer_freq = t.QuadPart;

    QueryPerformanceCounter(&t);
    timer_start = t.QuadPart;

    return TRUE;
}
void quant_tensor_time_init(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(&once, quant_tensor_time_init_once, NULL, NULL);
}
int64_t quant_tensor_time_ms(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (int64_t) (((double) (t.QuadPart - timer_start) / timer_freq) * 1000);
}
int64_t quant_tensor_time_us(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (int64_t) (((double) (t.QuadPart - timer_start) / timer_freq) * 1000000);
}
#else
void quant_tensor_time_init(void) {}
int64_t quant_tensor_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec*1000 + (int64_t)ts.tv_nsec/1000000;
}

int64_t quant_tensor_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec*1000000 + (int64_t)ts.tv_nsec/1000;
}
#endif

int64_t quant_tensor_cycles(void) {
    return clock();
}

int64_t quant_tensor_cycles_per_ms(void) {
    return CLOCKS_PER_SEC/1000;
}

//
// cross-platform UTF-8 file paths
//

#ifdef _WIN32
static wchar_t * quant_tensor_mbstowcs(const char * mbs) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, mbs, -1, NULL, 0);
    if (!wlen) {
        errno = EINVAL;
        return NULL;
    }

    wchar_t * wbuf = QUANT_TENSOR_MALLOC(wlen * sizeof(wchar_t));
    wlen = MultiByteToWideChar(CP_UTF8, 0, mbs, -1, wbuf, wlen);
    if (!wlen) {
        QUANT_TENSOR_FREE(wbuf);
        errno = EINVAL;
        return NULL;
    }

    return wbuf;
}
#endif

FILE * quant_tensor_fopen(const char * fname, const char * mode) {
#ifdef _WIN32
    FILE * file = NULL;

    // convert fname (UTF-8)
    wchar_t * wfname = quant_tensor_mbstowcs(fname);
    if (wfname) {
        // convert mode (UTF-8)
        wchar_t * wmode = quant_tensor_mbstowcs(mode);
        if (wmode) {
            // open file
            file = _wfopen(wfname, wmode);
            QUANT_TENSOR_FREE(wmode);
        }

        QUANT_TENSOR_FREE(wfname);
    }

    return file;
#else
    return fopen(fname, mode);
#endif

}

static const struct quant_tensor_type_traits type_traits[QUANT_TENSOR_TYPE_COUNT] = {
    [QUANT_TENSOR_TYPE_I8] = {
        .type_name                = "i8",
        .blck_size                = 1,
        .type_size                = sizeof(int8_t),
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_I16] = {
        .type_name                = "i16",
        .blck_size                = 1,
        .type_size                = sizeof(int16_t),
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_I32] = {
        .type_name                = "i32",
        .blck_size                = 1,
        .type_size                = sizeof(int32_t),
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_I64] = {
        .type_name                = "i64",
        .blck_size                = 1,
        .type_size                = sizeof(int64_t),
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_F64] = {
        .type_name                = "f64",
        .blck_size                = 1,
        .type_size                = sizeof(double),
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_F32] = {
        .type_name                = "f32",
        .blck_size                = 1,
        .type_size                = sizeof(float),
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_F16] = {
        .type_name                = "f16",
        .blck_size                = 1,
        .type_size                = sizeof(quant_tensor_fp16_t),
        .is_quantized             = false,
        .to_float                 = (quant_tensor_to_float_t) quant_tensor_fp16_to_fp32_row,
        .from_float_ref           = (quant_tensor_from_float_t) quant_tensor_fp32_to_fp16_row,
    },
    [QUANT_TENSOR_TYPE_Q1_0] = {
        .type_name                = "q1_0",
        .blck_size                = QK1_0,
        .type_size                = sizeof(block_q1_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q1_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q1_0_ref,
    },
    [QUANT_TENSOR_TYPE_Q2_0] = {
        .type_name                = "q2_0",
        .blck_size                = QK2_0,
        .type_size                = sizeof(block_q2_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q2_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q2_0_ref,
    },
    [QUANT_TENSOR_TYPE_Q4_0] = {
        .type_name                = "q4_0",
        .blck_size                = QK4_0,
        .type_size                = sizeof(block_q4_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q4_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q4_0_ref,
    },
    [QUANT_TENSOR_TYPE_Q4_1] = {
        .type_name                = "q4_1",
        .blck_size                = QK4_1,
        .type_size                = sizeof(block_q4_1),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q4_1,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q4_1_ref,
    },
    [4] = { // QUANT_TENSOR_TYPE_Q4_2
        .type_name                = "REMOVED",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [5] = { // QUANT_TENSOR_TYPE_Q4_3
        .type_name                = "REMOVED",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_Q5_0] = {
        .type_name                = "q5_0",
        .blck_size                = QK5_0,
        .type_size                = sizeof(block_q5_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q5_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q5_0_ref,
    },
    [QUANT_TENSOR_TYPE_Q5_1] = {
        .type_name                = "q5_1",
        .blck_size                = QK5_1,
        .type_size                = sizeof(block_q5_1),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q5_1,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q5_1_ref,
    },
    [QUANT_TENSOR_TYPE_Q8_0] = {
        .type_name                = "q8_0",
        .blck_size                = QK8_0,
        .type_size                = sizeof(block_q8_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q8_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q8_0_ref,
    },
    [QUANT_TENSOR_TYPE_Q8_1] = {
        .type_name                = "q8_1",
        .blck_size                = QK8_1,
        .type_size                = sizeof(block_q8_1),
        .is_quantized             = true,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q8_1_ref,
    },
    [QUANT_TENSOR_TYPE_MXFP4] = {
        .type_name                = "mxfp4",
        .blck_size                = QK_MXFP4,
        .type_size                = sizeof(block_mxfp4),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_mxfp4,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_mxfp4_ref,
    },
    [QUANT_TENSOR_TYPE_NVFP4] = {
        .type_name                = "nvfp4",
        .blck_size                = QK_NVFP4,
        .type_size                = sizeof(block_nvfp4),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_nvfp4,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_nvfp4_ref,
    },
    [QUANT_TENSOR_TYPE_F8_E4M3] = {
        .type_name                = "f8_e4m3",
        .blck_size                = 1,
        .type_size                = sizeof(quant_tensor_fp8_e4m3_t),
        .is_quantized             = false,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_f8_e4m3,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_f8_e4m3_ref,
    },
    [QUANT_TENSOR_TYPE_Q2_K] = {
        .type_name                = "q2_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q2_K),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q2_K,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q2_K_ref,
    },
    [QUANT_TENSOR_TYPE_Q3_K] = {
        .type_name                = "q3_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q3_K),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q3_K,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q3_K_ref,
    },
    [QUANT_TENSOR_TYPE_Q4_K] = {
        .type_name                = "q4_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q4_K),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q4_K,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q4_K_ref,
    },
    [QUANT_TENSOR_TYPE_Q5_K] = {
        .type_name                = "q5_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q5_K),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q5_K,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q5_K_ref,
    },
    [QUANT_TENSOR_TYPE_Q6_K] = {
        .type_name                = "q6_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q6_K),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_q6_K,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_q6_K_ref,
    },
    [QUANT_TENSOR_TYPE_IQ2_XXS] = {
        .type_name                = "iq2_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xxs),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq2_xxs,
        .from_float_ref           = NULL,
    },
    [QUANT_TENSOR_TYPE_IQ2_XS] = {
        .type_name                = "iq2_xs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xs),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq2_xs,
        .from_float_ref           = NULL,
    },
    [QUANT_TENSOR_TYPE_IQ3_XXS] = {
        .type_name                = "iq3_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq3_xxs),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq3_xxs,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_iq3_xxs_ref,
    },
    [QUANT_TENSOR_TYPE_IQ3_S] = {
        .type_name                = "iq3_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq3_s),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq3_s,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_iq3_s_ref,
    },
    [QUANT_TENSOR_TYPE_IQ2_S] = {
        .type_name                = "iq2_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_s),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq2_s,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_iq2_s_ref,
    },
    [QUANT_TENSOR_TYPE_IQ1_S] = {
        .type_name                = "iq1_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq1_s),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq1_s,
        .from_float_ref           = NULL,
    },
    [QUANT_TENSOR_TYPE_IQ1_M] = {
        .type_name                = "iq1_m",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq1_m),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq1_m,
        .from_float_ref           = NULL,
    },
    [QUANT_TENSOR_TYPE_IQ4_NL] = {
        .type_name                = "iq4_nl",
        .blck_size                = QK4_NL,
        .type_size                = sizeof(block_iq4_nl),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq4_nl,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_iq4_nl_ref,
    },
    [QUANT_TENSOR_TYPE_IQ4_XS] = {
        .type_name                = "iq4_xs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq4_xs),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_iq4_xs,
        .from_float_ref           = (quant_tensor_from_float_t)quantize_row_iq4_xs_ref,
    },
    [QUANT_TENSOR_TYPE_Q8_K] = {
        .type_name                = "q8_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q8_K),
        .is_quantized             = true,
    },
    [QUANT_TENSOR_TYPE_BF16] = {
        .type_name                = "bf16",
        .blck_size                = 1,
        .type_size                = sizeof(quant_tensor_bf16_t),
        .is_quantized             = false,
        .to_float                 = (quant_tensor_to_float_t) quant_tensor_bf16_to_fp32_row,
        .from_float_ref           = (quant_tensor_from_float_t) quant_tensor_fp32_to_bf16_row_ref,
    },
    [31] = { // QUANT_TENSOR_TYPE_Q4_0_4_4
        .type_name                = "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [32] = { // QUANT_TENSOR_TYPE_Q4_0_4_8
        .type_name                = "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [33] = { // QUANT_TENSOR_TYPE_Q4_0_8_8
        .type_name                = "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [QUANT_TENSOR_TYPE_TQ1_0] = {
        .type_name                = "tq1_0",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_tq1_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_tq1_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_tq1_0_ref,
    },
    [QUANT_TENSOR_TYPE_TQ2_0] = {
        .type_name                = "tq2_0",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_tq2_0),
        .is_quantized             = true,
        .to_float                 = (quant_tensor_to_float_t) dequantize_row_tq2_0,
        .from_float_ref           = (quant_tensor_from_float_t) quantize_row_tq2_0_ref,
    },
    [36] = { // QUANT_TENSOR_TYPE_IQ4_NL_4_4
        .type_name                = "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [37] = { // QUANT_TENSOR_TYPE_IQ4_NL_4_8
        .type_name                = "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [38] = { // QUANT_TENSOR_TYPE_IQ4_NL_8_8
        .type_name                = "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
};

const struct quant_tensor_type_traits * quant_tensor_get_type_traits(enum quant_tensor_type type) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    return &type_traits[type];
}

//
// quant_tensor object
//

struct quant_tensor_object {
    size_t offs;
    size_t size;

    struct quant_tensor_object * next;

    enum quant_tensor_object_type type;

    char padding[4];
};

static const size_t QUANT_TENSOR_OBJECT_SIZE = sizeof(struct quant_tensor_object);

//
// quant_tensor context
//

struct quant_tensor_context {
    size_t mem_size;
    void * mem_buffer;
    bool   mem_buffer_owned;
    bool   no_alloc;

    int    n_objects;

    struct quant_tensor_object * objects_begin;
    struct quant_tensor_object * objects_end;
};

//
// data types
//

static const char * QUANT_TENSOR_OP_NAME[QUANT_TENSOR_OP_COUNT] = {
    "NONE",

    "DUP",
    "ADD",
    "ADD_ID",
    "ACC",
    "SUB",
    "MUL",
    "DIV",
    "SQR",
    "SQRT",
    "LOG",
    "SIN",
    "COS",
    "SUM",
    "SUM_ROWS",
    "CUMSUM",
    "MEAN",
    "ARGMAX",
    "COUNT_EQUAL",
    "REPEAT",
    "REPEAT_BACK",
    "CONCAT",
    "SILU_BACK",
    "NORM",
    "RMS_NORM",
    "RMS_NORM_BACK",
    "GROUP_NORM",
    "L2_NORM",

    "MUL_MAT",
    "MUL_MAT_ID",
    "OUT_PROD",

    "SCALE",
    "SET",
    "CPY",
    "CONT",
    "RESHAPE",
    "VIEW",
    "PERMUTE",
    "TRANSPOSE",
    "GET_ROWS",
    "GET_ROWS_BACK",
    "SET_ROWS",
    "DIAG",
    "SOFT_MAX",
    "SOFT_MAX_BACK",
    "ROPE",
    "ROPE_BACK",
    "CLAMP",
    "CONV_TRANSPOSE_1D",
    "IM2COL",
    "IM2COL_BACK",
    "IM2COL_3D",
    "COL2IM_1D",
    "CONV_2D",
    "CONV_3D",
    "CONV_2D_DW",
    "CONV_TRANSPOSE_2D",
    "POOL_1D",
    "POOL_2D",
    "POOL_2D_BACK",
    "UPSCALE",
    "PAD",
    "PAD_REFLECT_1D",
    "ROLL",
    "ARANGE",
    "TIMESTEP_EMBEDDING",
    "ARGSORT",
    "TOP_K",
    "LEAKY_RELU",
    "TRI",
    "FILL",

    "FLASH_ATTN_EXT",
    "FLASH_ATTN_BACK",
    "SSM_CONV",
    "SSM_SCAN",
    "WIN_PART",
    "WIN_UNPART",
    "GET_REL_POS",
    "ADD_REL_POS",
    "RWKV_WKV6",
    "GATED_LINEAR_ATTN",
    "RWKV_WKV7",
    "SOLVE_TRI",
    "GATED_DELTA_NET",
    "LIGHTNING_INDEXER",
    "DSV4_HC_COMB",
    "DSV4_HC_PRE",
    "DSV4_HC_POST",
    "TOP_K_MASK",

    "UNARY",

    "MAP_CUSTOM1",
    "MAP_CUSTOM2",
    "MAP_CUSTOM3",

    "CUSTOM",

    "CROSS_ENTROPY_LOSS",
    "CROSS_ENTROPY_LOSS_BACK",
    "OPT_STEP_ADAMW",
    "OPT_STEP_SGD",

    "GLU",

    "SLEEP",

    "SIGMOID_BACK",
};

static_assert(QUANT_TENSOR_OP_COUNT == 101, "QUANT_TENSOR_OP_COUNT != 101");

static const char * QUANT_TENSOR_OP_SYMBOL[QUANT_TENSOR_OP_COUNT] = {
    "none",

    "x",
    "x+y",
    "x[i]+y",
    "view(x,nb,offset)+=y->x",
    "x-y",
    "x*y",
    "x/y",
    "x^2",
    "√x",
    "log(x)",
    "sin(x)",
    "cos(x)",
    "Σx",
    "Σx_k",
    "cumsum(x)",
    "Σx/n",
    "argmax(x)",
    "count_equal(x)",
    "repeat(x)",
    "repeat_back(x)",
    "concat(x, y)",
    "silu_back(x)",
    "norm(x)",
    "rms_norm(x)",
    "rms_norm_back(x)",
    "group_norm(x)",
    "l2_norm(x)",

    "X*Y",
    "X[i]*Y",
    "X*Y",

    "x*v",
    "y-\\>view(x)",
    "x-\\>y",
    "cont(x)",
    "reshape(x)",
    "view(x)",
    "permute(x)",
    "transpose(x)",
    "get_rows(x)",
    "get_rows_back(x)",
    "set_rows(x)",
    "diag(x)",
    "soft_max(x)",
    "soft_max_back(x)",
    "rope(x)",
    "rope_back(x)",
    "clamp(x)",
    "conv_transpose_1d(x)",
    "im2col(x)",
    "im2col_back(x)",
    "im2col_3d(x)",
    "col2im_1d(x)",
    "conv_2d(x)",
    "conv_3d(x)",
    "conv_2d_dw(x)",
    "conv_transpose_2d(x)",
    "pool_1d(x)",
    "pool_2d(x)",
    "pool_2d_back(x)",
    "upscale(x)",
    "pad(x)",
    "pad_reflect_1d(x)",
    "roll(x)",
    "arange(start, stop, step)",
    "timestep_embedding(timesteps, dim, max_period)",
    "argsort(x)",
    "top_k(x)",
    "leaky_relu(x)",
    "tri(x)",
    "fill(x, c)",

    "flash_attn_ext(x)",
    "flash_attn_back(x)",
    "ssm_conv(x)",
    "ssm_scan(x)",
    "win_part(x)",
    "win_unpart(x)",
    "get_rel_pos(x)",
    "add_rel_pos(x)",
    "rwkv_wkv6(k, v, r, tf, td, s)",
    "gated_linear_attn(k, v, q, gate, s)",
    "rwkv_wkv7(r, w, k, v, a, b, s)",
    "A X = B, A triangular, solve X",
    "gated_delta_net(q, k, v, g, beta, s)",
    "lightning_indexer(q, k, weights, mask)",
    "dsv4_hc_comb(mixes, scale, base)",
    "dsv4_hc_pre(x, weights)",
    "dsv4_hc_post(x, residual, post, comb)",
    "top_k_mask(mask, top_k, score, blocks, extra)",

    "unary(x)",

    "map_custom(x)",
    "map_custom(x,y)",
    "map_custom(x,y,z)",

    "custom(x)",

    "cross_entropy_loss(x,y)",
    "cross_entropy_loss_back(x,y)",
    "adamw(x)",
    "sgd(x)",

    "glu(x)",

    "sleep(x)",

    "sigmoid_back(x)",
};

static_assert(QUANT_TENSOR_OP_COUNT == 101, "QUANT_TENSOR_OP_COUNT != 101");

static_assert(QUANT_TENSOR_OP_POOL_COUNT == 2, "QUANT_TENSOR_OP_POOL_COUNT != 2");

static const char * QUANT_TENSOR_UNARY_OP_NAME[QUANT_TENSOR_UNARY_OP_COUNT] = {
    "ABS",
    "SGN",
    "NEG",
    "STEP",
    "TANH",
    "ELU",
    "RELU",
    "SIGMOID",
    "GELU",
    "GELU_QUICK",
    "SILU",
    "HARDSWISH",
    "HARDSIGMOID",
    "EXP",
    "EXPM1",
    "SOFTPLUS",
    "GELU_ERF",
    "XIELU",
    "FLOOR",
    "CEIL",
    "ROUND",
    "TRUNC",
};

static_assert(QUANT_TENSOR_UNARY_OP_COUNT == 22, "QUANT_TENSOR_UNARY_OP_COUNT != 22");

static const char * QUANT_TENSOR_GLU_OP_NAME[QUANT_TENSOR_GLU_OP_COUNT] = {
    "REGLU",
    "GEGLU",
    "SWIGLU",
    "SWIGLU_OAI",
    "GEGLU_ERF",
    "GEGLU_QUICK",
    "SWIGLU_CLAMP",
};

static_assert(QUANT_TENSOR_GLU_OP_COUNT == 7, "QUANT_TENSOR_GLU_OP_COUNT != 7");

static_assert(sizeof(struct quant_tensor_object)%QUANT_TENSOR_MEM_ALIGN == 0, "quant_tensor_object size must be a multiple of QUANT_TENSOR_MEM_ALIGN");
static_assert(sizeof(struct quant_tensor_tensor)%QUANT_TENSOR_MEM_ALIGN == 0, "quant_tensor_tensor size must be a multiple of QUANT_TENSOR_MEM_ALIGN");


////////////////////////////////////////////////////////////////////////////////

void quant_tensor_print_object(const struct quant_tensor_object * obj) {
    QUANT_TENSOR_LOG_INFO(" - quant_tensor_object: type = %d, offset = %zu, size = %zu, next = %p\n",
            obj->type, obj->offs, obj->size, (const void *) obj->next);
}

void quant_tensor_print_objects(const struct quant_tensor_context * ctx) {
    struct quant_tensor_object * obj = ctx->objects_begin;

    QUANT_TENSOR_LOG_INFO("%s: objects in context %p:\n", __func__, (const void *) ctx);

    while (obj != NULL) {
        quant_tensor_print_object(obj);
        obj = obj->next;
    }

    QUANT_TENSOR_LOG_INFO("%s: --- end ---\n", __func__);
}

int64_t quant_tensor_nelements(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return tensor->ne[0]*tensor->ne[1]*tensor->ne[2]*tensor->ne[3];
}

int64_t quant_tensor_nrows(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return tensor->ne[1]*tensor->ne[2]*tensor->ne[3];
}

size_t quant_tensor_nbytes(const struct quant_tensor_tensor * tensor) {
    for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }

    size_t nbytes;
    const size_t blck_size = quant_tensor_blck_size(tensor->type);
    if (blck_size == 1) {
        nbytes = quant_tensor_type_size(tensor->type);
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }
    else {
        nbytes = tensor->ne[0]*tensor->nb[0]/blck_size;
        for (int i = 1; i < QUANT_TENSOR_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }

    return nbytes;
}

size_t quant_tensor_nbytes_pad(const struct quant_tensor_tensor * tensor) {
    return QUANT_TENSOR_PAD(quant_tensor_nbytes(tensor), QUANT_TENSOR_MEM_ALIGN);
}

int64_t quant_tensor_blck_size(enum quant_tensor_type type) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    return type_traits[type].blck_size;
}

size_t quant_tensor_type_size(enum quant_tensor_type type) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    return type_traits[type].type_size;
}

size_t quant_tensor_row_size(enum quant_tensor_type type, int64_t ne) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    assert(ne % quant_tensor_blck_size(type) == 0);
    return quant_tensor_type_size(type)*ne/quant_tensor_blck_size(type);
}

const char * quant_tensor_type_name(enum quant_tensor_type type) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    return type_traits[type].type_name;
}

bool quant_tensor_is_quantized(enum quant_tensor_type type) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    return type_traits[type].is_quantized;
}

bool quant_tensor_needs_scale(enum quant_tensor_type type) {
    assert(type >= 0);
    assert(type < QUANT_TENSOR_TYPE_COUNT);
    switch (type) {
        case QUANT_TENSOR_TYPE_NVFP4:
        case QUANT_TENSOR_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

const char * quant_tensor_op_name(enum quant_tensor_op op) {
    return QUANT_TENSOR_OP_NAME[op];
}

const char * quant_tensor_op_symbol(enum quant_tensor_op op) {
    return QUANT_TENSOR_OP_SYMBOL[op];
}

const char * quant_tensor_unary_op_name(enum quant_tensor_unary_op op) {
    return QUANT_TENSOR_UNARY_OP_NAME[op];
}

const char * quant_tensor_glu_op_name(enum quant_tensor_glu_op op) {
    return QUANT_TENSOR_GLU_OP_NAME[op];
}

const char * quant_tensor_op_desc(const struct quant_tensor_tensor * t) {
    if (t->op == QUANT_TENSOR_OP_UNARY) {
        enum quant_tensor_unary_op uop = quant_tensor_get_unary_op(t);
        return quant_tensor_unary_op_name(uop);
    }
    if (t->op == QUANT_TENSOR_OP_GLU) {
        enum quant_tensor_glu_op gop = quant_tensor_get_glu_op(t);
        return quant_tensor_glu_op_name(gop);
    }
    const char * id = quant_tensor_internal_op_id(t);
    if (id != NULL) {
        return id;
    }
    return quant_tensor_op_name(t->op);
}

size_t quant_tensor_element_size(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_type_size(tensor->type);
}

bool quant_tensor_is_scalar(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return tensor->ne[0] == 1 && tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool quant_tensor_is_vector(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool quant_tensor_is_matrix(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool quant_tensor_is_3d(const struct quant_tensor_tensor * tensor) {
    return tensor->ne[3] == 1;
}

int quant_tensor_n_dims(const struct quant_tensor_tensor * tensor) {
    for (int i = QUANT_TENSOR_MAX_DIMS - 1; i >= 1; --i) {
        if (tensor->ne[i] > 1) {
            return i + 1;
        }
    }
    return 1;
}

enum quant_tensor_type quant_tensor_ftype_to_quant_tensor_type(enum quant_tensor_ftype ftype) {
    enum quant_tensor_type wtype = QUANT_TENSOR_TYPE_COUNT;

    switch (ftype) {
        case QUANT_TENSOR_FTYPE_ALL_F32:              wtype = QUANT_TENSOR_TYPE_F32;   break;
        case QUANT_TENSOR_FTYPE_MOSTLY_F16:           wtype = QUANT_TENSOR_TYPE_F16;   break;
        case QUANT_TENSOR_FTYPE_MOSTLY_BF16:          wtype = QUANT_TENSOR_TYPE_BF16;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q4_0:          wtype = QUANT_TENSOR_TYPE_Q4_0;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q4_1:          wtype = QUANT_TENSOR_TYPE_Q4_1;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q1_0:          wtype = QUANT_TENSOR_TYPE_Q1_0;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q2_0:          wtype = QUANT_TENSOR_TYPE_Q2_0;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q5_0:          wtype = QUANT_TENSOR_TYPE_Q5_0;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q5_1:          wtype = QUANT_TENSOR_TYPE_Q5_1;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q8_0:          wtype = QUANT_TENSOR_TYPE_Q8_0;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_MXFP4:         wtype = QUANT_TENSOR_TYPE_MXFP4; break;
        case QUANT_TENSOR_FTYPE_MOSTLY_NVFP4:         wtype = QUANT_TENSOR_TYPE_NVFP4; break;
        case QUANT_TENSOR_FTYPE_MOSTLY_F8_E4M3:       wtype = QUANT_TENSOR_TYPE_F8_E4M3; break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q2_K:          wtype = QUANT_TENSOR_TYPE_Q2_K;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q3_K:          wtype = QUANT_TENSOR_TYPE_Q3_K;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q4_K:          wtype = QUANT_TENSOR_TYPE_Q4_K;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q5_K:          wtype = QUANT_TENSOR_TYPE_Q5_K;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q6_K:          wtype = QUANT_TENSOR_TYPE_Q6_K;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ2_XXS:       wtype = QUANT_TENSOR_TYPE_IQ2_XXS;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ2_XS:        wtype = QUANT_TENSOR_TYPE_IQ2_XS;   break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ3_XXS:       wtype = QUANT_TENSOR_TYPE_IQ3_XXS;  break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ1_S:         wtype = QUANT_TENSOR_TYPE_IQ1_S;    break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ1_M:         wtype = QUANT_TENSOR_TYPE_IQ1_M;    break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ4_NL:        wtype = QUANT_TENSOR_TYPE_IQ4_NL;   break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ4_XS:        wtype = QUANT_TENSOR_TYPE_IQ4_XS;   break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ3_S:         wtype = QUANT_TENSOR_TYPE_IQ3_S;    break;
        case QUANT_TENSOR_FTYPE_MOSTLY_IQ2_S:         wtype = QUANT_TENSOR_TYPE_IQ2_S;    break;
        case QUANT_TENSOR_FTYPE_UNKNOWN:              wtype = QUANT_TENSOR_TYPE_COUNT; break;
        case QUANT_TENSOR_FTYPE_MOSTLY_Q4_1_SOME_F16: wtype = QUANT_TENSOR_TYPE_COUNT; break;
    }

    QUANT_TENSOR_ASSERT(wtype != QUANT_TENSOR_TYPE_COUNT);

    return wtype;
}

size_t quant_tensor_tensor_overhead(void) {
    return QUANT_TENSOR_OBJECT_SIZE + QUANT_TENSOR_TENSOR_SIZE;
}

bool quant_tensor_is_transposed(const struct quant_tensor_tensor * tensor) {
    return tensor->nb[0] > tensor->nb[1];
}

static bool quant_tensor_is_contiguous_m_n(const struct quant_tensor_tensor * tensor, int m, int n) {
    size_t next_nb = quant_tensor_type_size(tensor->type);
    if (tensor->ne[0] != quant_tensor_blck_size(tensor->type) && tensor->nb[0] != next_nb) {
        return false;
    }
    next_nb *= tensor->ne[0]/quant_tensor_blck_size(tensor->type);
    for (int i = 1; i < n; i++) {
        if (i > m) {
            if (tensor->ne[i] != 1 && tensor->nb[i] != next_nb) {
                return false;
            }
            next_nb *= tensor->ne[i];
        } else {
            // this dimension does not need to be contiguous
            next_nb = tensor->ne[i]*tensor->nb[i];
        }
    }
    return true;
}

bool quant_tensor_is_contiguous(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_0(tensor);
}

bool quant_tensor_is_contiguous_0(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_m_n(tensor, 0, QUANT_TENSOR_MAX_DIMS);
}

bool quant_tensor_is_contiguous_1(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_m_n(tensor, 1, QUANT_TENSOR_MAX_DIMS);
}

bool quant_tensor_is_contiguous_2(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_m_n(tensor, 2, QUANT_TENSOR_MAX_DIMS);
}

bool quant_tensor_is_contiguous_to_1(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_m_n(tensor, 0, 1);
}

bool quant_tensor_is_contiguous_to_2(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_m_n(tensor, 0, 2);
}

bool quant_tensor_is_contiguous_to_3(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_is_contiguous_m_n(tensor, 0, 3);
}

bool quant_tensor_is_contiguously_allocated(const struct quant_tensor_tensor * tensor) {
    return quant_tensor_nbytes(tensor) == quant_tensor_nelements(tensor) * quant_tensor_type_size(tensor->type)/quant_tensor_blck_size(tensor->type);
}

bool quant_tensor_is_permuted(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return tensor->nb[0] > tensor->nb[1] || tensor->nb[1] > tensor->nb[2] || tensor->nb[2] > tensor->nb[3];
}

bool quant_tensor_is_contiguous_channels(const struct quant_tensor_tensor * tensor) {
    return
        tensor->nb[0] > tensor->nb[2] &&
        tensor->nb[1] > tensor->nb[0] &&
        tensor->nb[2] == quant_tensor_type_size(tensor->type);
}

bool quant_tensor_is_contiguous_rows(const struct quant_tensor_tensor * tensor) {
    return
        tensor->ne[0] == quant_tensor_blck_size(tensor->type) ||
        tensor->nb[0] == quant_tensor_type_size(tensor->type);
}

static inline bool quant_tensor_is_padded_1d(const struct quant_tensor_tensor * tensor) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return
        tensor->nb[0] == quant_tensor_type_size(tensor->type) &&
        tensor->nb[2] == tensor->nb[1]*tensor->ne[1] &&
        tensor->nb[3] == tensor->nb[2]*tensor->ne[2];
}

bool quant_tensor_is_empty(const struct quant_tensor_tensor * tensor) {
    for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; ++i) {
        if (tensor->ne[i] == 0) {
            // empty if any dimension has no elements
            return true;
        }
    }
    return false;
}

bool quant_tensor_are_same_shape(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return
        (t0->ne[0] == t1->ne[0]) &&
        (t0->ne[1] == t1->ne[1]) &&
        (t0->ne[2] == t1->ne[2]) &&
        (t0->ne[3] == t1->ne[3]);
}

bool quant_tensor_are_same_stride(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return
        (t0->nb[0] == t1->nb[0]) &&
        (t0->nb[1] == t1->nb[1]) &&
        (t0->nb[2] == t1->nb[2]) &&
        (t0->nb[3] == t1->nb[3]);
}

bool quant_tensor_is_view(const struct quant_tensor_tensor * t) {
    return quant_tensor_impl_is_view(t);
}

// check if t1 can be represented as a repetition of t0
bool quant_tensor_can_repeat(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return quant_tensor_is_empty(t0) ? quant_tensor_is_empty(t1) :
        (t1->ne[0]%t0->ne[0] == 0) &&
        (t1->ne[1]%t0->ne[1] == 0) &&
        (t1->ne[2]%t0->ne[2] == 0) &&
        (t1->ne[3]%t0->ne[3] == 0);
}

static inline bool quant_tensor_can_repeat_rows(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return (t0->ne[0] == t1->ne[0]) && quant_tensor_can_repeat(t0, t1);
}

// assert that pointer is aligned to QUANT_TENSOR_MEM_ALIGN
#define QUANT_TENSOR_ASSERT_ALIGNED(ptr) \
    QUANT_TENSOR_ASSERT(((uintptr_t) (ptr))%QUANT_TENSOR_MEM_ALIGN == 0)

////////////////////////////////////////////////////////////////////////////////

struct quant_tensor_context * quant_tensor_init(struct quant_tensor_init_params params) {
    static bool is_first_call = true;

    quant_tensor_critical_section_start();

    if (is_first_call) {
        // initialize time system (required on Windows)
        quant_tensor_time_init();

        is_first_call = false;
    }

    quant_tensor_critical_section_end();

    struct quant_tensor_context * ctx = QUANT_TENSOR_MALLOC(sizeof(struct quant_tensor_context));

    // allow to call quant_tensor_init with 0 size
    if (params.mem_size == 0) {
        params.mem_size = QUANT_TENSOR_MEM_ALIGN;
    }

    const size_t mem_size = params.mem_buffer ? params.mem_size : QUANT_TENSOR_PAD(params.mem_size, QUANT_TENSOR_MEM_ALIGN);

    *ctx = (struct quant_tensor_context) {
        /*.mem_size           =*/ mem_size,
        /*.mem_buffer         =*/ params.mem_buffer ? params.mem_buffer : quant_tensor_aligned_malloc(mem_size),
        /*.mem_buffer_owned   =*/ params.mem_buffer ? false : true,
        /*.no_alloc           =*/ params.no_alloc,
        /*.n_objects          =*/ 0,
        /*.objects_begin      =*/ NULL,
        /*.objects_end        =*/ NULL,
    };

    QUANT_TENSOR_ASSERT(ctx->mem_buffer != NULL);

    QUANT_TENSOR_ASSERT_ALIGNED(ctx->mem_buffer);

    QUANT_TENSOR_PRINT_DEBUG("%s: context initialized\n", __func__);

    return ctx;
}

void quant_tensor_reset(struct quant_tensor_context * ctx) {
    if (ctx == NULL) {
        return;
    }

    ctx->n_objects     = 0;
    ctx->objects_begin = NULL;
    ctx->objects_end   = NULL;
}

void quant_tensor_free(struct quant_tensor_context * ctx) {
    if (ctx == NULL) {
        return;
    }

    if (ctx->mem_buffer_owned) {
        quant_tensor_aligned_free(ctx->mem_buffer, ctx->mem_size);
    }

    QUANT_TENSOR_FREE(ctx);
}

size_t quant_tensor_used_mem(const struct quant_tensor_context * ctx) {
    return ctx->objects_end == NULL ? 0 : ctx->objects_end->offs + ctx->objects_end->size;
}

bool quant_tensor_get_no_alloc(struct quant_tensor_context * ctx) {
    return ctx->no_alloc;
}

void quant_tensor_set_no_alloc(struct quant_tensor_context * ctx, bool no_alloc) {
    ctx->no_alloc = no_alloc;
}

void * quant_tensor_get_mem_buffer(const struct quant_tensor_context * ctx) {
    return ctx->mem_buffer;
}

size_t quant_tensor_get_mem_size(const struct quant_tensor_context * ctx) {
    return ctx->mem_size;
}

size_t quant_tensor_get_max_tensor_size(const struct quant_tensor_context * ctx) {
    size_t max_size = 0;

    for (struct quant_tensor_tensor * tensor = quant_tensor_get_first_tensor(ctx); tensor != NULL; tensor = quant_tensor_get_next_tensor(ctx, tensor)) {
        size_t bytes = quant_tensor_nbytes(tensor);
        max_size = MAX(max_size, bytes);
    }

    return max_size;
}

////////////////////////////////////////////////////////////////////////////////

static struct quant_tensor_object * quant_tensor_new_object(struct quant_tensor_context * ctx, enum quant_tensor_object_type type, size_t size) {
    // always insert objects at the end of the context's memory pool
    struct quant_tensor_object * obj_cur = ctx->objects_end;

    const size_t cur_offs = obj_cur == NULL ? 0 : obj_cur->offs;
    const size_t cur_size = obj_cur == NULL ? 0 : obj_cur->size;
    const size_t cur_end  = cur_offs + cur_size;

    // align to QUANT_TENSOR_MEM_ALIGN
    QUANT_TENSOR_ASSERT(size <= SIZE_MAX - (QUANT_TENSOR_MEM_ALIGN - 1));
    size_t size_needed = QUANT_TENSOR_PAD(size, QUANT_TENSOR_MEM_ALIGN);

    char * const mem_buffer = ctx->mem_buffer;
    struct quant_tensor_object * const obj_new = (struct quant_tensor_object *)(mem_buffer + cur_end);

    // integer overflow checks
    if (cur_end > SIZE_MAX - size_needed) {
        QUANT_TENSOR_LOG_WARN("%s: overflow detected in cur_end (%zu) + size_needed (%zu)\n", __func__, cur_end, size_needed);
        return NULL;
    }
    if (cur_end + size_needed > SIZE_MAX - QUANT_TENSOR_OBJECT_SIZE) {
        QUANT_TENSOR_LOG_WARN("%s: overflow detected in cur_end (%zu) + size_needed (%zu) + QUANT_TENSOR_OBJECT_SIZE (%zu)\n", __func__,
                cur_end, size_needed, (size_t) QUANT_TENSOR_OBJECT_SIZE);
        return NULL;
    }

    if (cur_end + size_needed + QUANT_TENSOR_OBJECT_SIZE > ctx->mem_size) {
        QUANT_TENSOR_LOG_WARN("%s: not enough space in the context's memory pool (needed %zu, available %zu)\n",
                __func__, cur_end + size_needed + QUANT_TENSOR_OBJECT_SIZE, ctx->mem_size);
#ifndef NDEBUG
        QUANT_TENSOR_ABORT("not enough space in the context's memory pool");
#endif
        return NULL;
    }

    *obj_new = (struct quant_tensor_object) {
        .offs = cur_end + QUANT_TENSOR_OBJECT_SIZE,
        .size = size_needed,
        .next = NULL,
        .type = type,
    };

    QUANT_TENSOR_ASSERT_ALIGNED(mem_buffer + obj_new->offs);

    if (obj_cur != NULL) {
        obj_cur->next = obj_new;
    } else {
        // this is the first object in this context
        ctx->objects_begin = obj_new;
    }

    ctx->objects_end = obj_new;

    //printf("%s: inserted new object at %zu, size = %zu\n", __func__, cur_end, obj_new->size);

    return obj_new;
}

static struct quant_tensor_tensor * quant_tensor_new_tensor_impl(
        struct quant_tensor_context * ctx,
        enum   quant_tensor_type      type,
        int                   n_dims,
        const int64_t       * ne,
        const size_t        * nb,
        struct quant_tensor_tensor  * view_src,
        size_t                view_offs) {

    QUANT_TENSOR_ASSERT(type >= 0 && type < QUANT_TENSOR_TYPE_COUNT);
    QUANT_TENSOR_ASSERT(n_dims >= 1 && n_dims <= QUANT_TENSOR_MAX_DIMS);

    // find the base tensor and absolute offset
    if (view_src != NULL && view_src->view_src != NULL) {
        view_offs += view_src->view_offs;
        view_src   = view_src->view_src;
    }

    // validate number of elements to fit in int64_t
    int64_t current_nelements = ne[0];
    for (int i = 1; i < n_dims; i++) {
        if (ne[i] > 1) {
            QUANT_TENSOR_ASSERT(INT64_MAX / ne[i] > current_nelements);
            current_nelements *= ne[i];
        }
    }

    size_t data_size = quant_tensor_row_size(type, ne[0]);
    for (int i = 1; i < n_dims; i++) {
        data_size *= ne[i];
    }

    void * data = view_src != NULL ? view_src->data : NULL;
    if (data != NULL) {
        data = (char *) data + view_offs;
    }

    size_t obj_alloc_size = 0;

    if (view_src == NULL && !ctx->no_alloc) {
        // allocate tensor data in the context's memory pool
        obj_alloc_size = data_size;
    }

    QUANT_TENSOR_ASSERT(QUANT_TENSOR_TENSOR_SIZE <= SIZE_MAX - obj_alloc_size);

    struct quant_tensor_object * const obj_new = quant_tensor_new_object(ctx, QUANT_TENSOR_OBJECT_TYPE_TENSOR, QUANT_TENSOR_TENSOR_SIZE + obj_alloc_size);
    QUANT_TENSOR_ASSERT(obj_new);

    struct quant_tensor_tensor * const result = (struct quant_tensor_tensor *)((char *)ctx->mem_buffer + obj_new->offs);

    *result = (struct quant_tensor_tensor) {
        /*.type         =*/ type,
        /*.buffer       =*/ NULL,
        /*.ne           =*/ { 1, 1, 1, 1 },
        /*.nb           =*/ { 0, 0, 0, 0 },
        /*.op           =*/ QUANT_TENSOR_OP_NONE,
        /*.op_params    =*/ { 0 },
        /*.flags        =*/ 0,
        /*.src          =*/ { NULL },
        /*.view_src     =*/ view_src,
        /*.view_offs    =*/ view_offs,
        /*.data         =*/ obj_alloc_size > 0 ? (void *)(result + 1) : data,
        /*.name         =*/ { 0 },
        /*.extra        =*/ NULL,
        /*.padding      =*/ { 0 },
    };

    // QT-TRACKED: this should not be needed as long as we don't rely on aligned SIMD loads
    //QUANT_TENSOR_ASSERT_ALIGNED(result->data);

    for (int i = 0; i < n_dims; i++) {
        result->ne[i] = ne[i];
    }

    // a view built with strides takes them from the caller, any other tensor is contiguous
    if (nb != NULL) {
        for (int i = 0; i < QUANT_TENSOR_MAX_DIMS; i++) {
            result->nb[i] = nb[i];
        }
    } else {
        result->nb[0] = quant_tensor_type_size(type);
        result->nb[1] = result->nb[0]*(result->ne[0]/quant_tensor_blck_size(type));
        for (int i = 2; i < QUANT_TENSOR_MAX_DIMS; i++) {
            result->nb[i] = result->nb[i - 1]*result->ne[i - 1];
        }
    }

    // a view stays inside its source, over the bytes its strides actually reach
    const size_t view_size = quant_tensor_nbytes(result);
    QUANT_TENSOR_ASSERT(view_src == NULL || view_size == 0 || view_size + view_offs <= quant_tensor_nbytes(view_src));

    ctx->n_objects++;

    return result;
}

struct quant_tensor_tensor * quant_tensor_new_tensor(
        struct quant_tensor_context * ctx,
        enum   quant_tensor_type      type,
        int                   n_dims,
        const int64_t       * ne) {
    return quant_tensor_new_tensor_impl(ctx, type, n_dims, ne, NULL, NULL, 0);
}

struct quant_tensor_tensor * quant_tensor_new_tensor_1d(
        struct quant_tensor_context * ctx,
        enum   quant_tensor_type      type,
        int64_t ne0) {
    return quant_tensor_new_tensor(ctx, type, 1, &ne0);
}

struct quant_tensor_tensor * quant_tensor_new_tensor_2d(
        struct quant_tensor_context * ctx,
        enum   quant_tensor_type      type,
        int64_t ne0,
        int64_t ne1) {
    const int64_t ne[2] = { ne0, ne1 };
    return quant_tensor_new_tensor(ctx, type, 2, ne);
}

struct quant_tensor_tensor * quant_tensor_new_tensor_3d(
        struct quant_tensor_context * ctx,
        enum   quant_tensor_type      type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    return quant_tensor_new_tensor(ctx, type, 3, ne);
}

struct quant_tensor_tensor * quant_tensor_new_tensor_4d(
        struct quant_tensor_context * ctx,
        enum   quant_tensor_type type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    return quant_tensor_new_tensor(ctx, type, 4, ne);
}

void * quant_tensor_new_buffer(struct quant_tensor_context * ctx, size_t nbytes) {
    struct quant_tensor_object * obj = quant_tensor_new_object(ctx, QUANT_TENSOR_OBJECT_TYPE_WORK_BUFFER, nbytes);

    return (uint8_t *)ctx->mem_buffer + obj->offs;
}

struct quant_tensor_tensor * quant_tensor_dup_tensor(struct quant_tensor_context * ctx, const struct quant_tensor_tensor * src) {
    return quant_tensor_new_tensor(ctx, src->type, QUANT_TENSOR_MAX_DIMS, src->ne);
}

void quant_tensor_unravel_index(const struct quant_tensor_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3) {
    const int64_t ne2 = tensor->ne[2];
    const int64_t ne1 = tensor->ne[1];
    const int64_t ne0 = tensor->ne[0];

    const int64_t i3_ = (i/(ne2*ne1*ne0));
    const int64_t i2_ = (i - i3_*ne2*ne1*ne0)/(ne1*ne0);
    const int64_t i1_ = (i - i3_*ne2*ne1*ne0 - i2_*ne1*ne0)/ne0;
    const int64_t i0_ = (i - i3_*ne2*ne1*ne0 - i2_*ne1*ne0 - i1_*ne0);

    if (i0) {
        * i0 = i0_;
    }
    if (i1) {
        * i1 = i1_;
    }
    if (i2) {
        * i2 = i2_;
    }
    if (i3) {
        * i3 = i3_;
    }
}

void * quant_tensor_get_data(const struct quant_tensor_tensor * tensor) {
    return tensor->data;
}

float * quant_tensor_get_data_f32(const struct quant_tensor_tensor * tensor) {
    assert(tensor->type == QUANT_TENSOR_TYPE_F32);
    return (float *)(tensor->data);
}

enum quant_tensor_unary_op quant_tensor_get_unary_op(const struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(tensor->op == QUANT_TENSOR_OP_UNARY);
    return (enum quant_tensor_unary_op) quant_tensor_get_op_params_i32(tensor, 0);
}

enum quant_tensor_glu_op quant_tensor_get_glu_op(const struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(tensor->op == QUANT_TENSOR_OP_GLU);
    return (enum quant_tensor_glu_op) quant_tensor_get_op_params_i32(tensor, 0);
}

const char * quant_tensor_get_name(const struct quant_tensor_tensor * tensor) {
    return tensor->name;
}

struct quant_tensor_tensor * quant_tensor_set_name(struct quant_tensor_tensor * tensor, const char * name) {
    size_t i;
    for (i = 0; i < sizeof(tensor->name) - 1 && name[i] != '\0'; i++) {
        tensor->name[i] = name[i];
    }
    tensor->name[i] = '\0';
    return tensor;
}

struct quant_tensor_tensor * quant_tensor_format_name(struct quant_tensor_tensor * tensor, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(tensor->name, sizeof(tensor->name), fmt, args);
    va_end(args);
    return tensor;
}

struct quant_tensor_tensor * quant_tensor_view_tensor(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * src) {
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, src->type, QUANT_TENSOR_MAX_DIMS, src->ne, src->nb, src, 0);
    quant_tensor_format_name(result, "%s (view)", src->name);

    return result;
}

struct quant_tensor_tensor * quant_tensor_get_first_tensor(const struct quant_tensor_context * ctx) {
    struct quant_tensor_object * obj = ctx->objects_begin;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == QUANT_TENSOR_OBJECT_TYPE_TENSOR) {
            return (struct quant_tensor_tensor *)(mem_buffer + obj->offs);
        }

        obj = obj->next;
    }

    return NULL;
}

struct quant_tensor_tensor * quant_tensor_get_next_tensor(const struct quant_tensor_context * ctx, struct quant_tensor_tensor * tensor) {
    struct quant_tensor_object * obj = (struct quant_tensor_object *) ((char *)tensor - QUANT_TENSOR_OBJECT_SIZE);
    obj = obj->next;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == QUANT_TENSOR_OBJECT_TYPE_TENSOR) {
            return (struct quant_tensor_tensor *)(mem_buffer + obj->offs);
        }

        obj = obj->next;
    }

    return NULL;
}

struct quant_tensor_tensor * quant_tensor_get_tensor(struct quant_tensor_context * ctx, const char * name) {
    struct quant_tensor_object * obj = ctx->objects_begin;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == QUANT_TENSOR_OBJECT_TYPE_TENSOR) {
            struct quant_tensor_tensor * cur = (struct quant_tensor_tensor *)(mem_buffer + obj->offs);
            if (strcmp(cur->name, name) == 0) {
                return cur;
            }
        }

        obj = obj->next;
    }

    return NULL;
}

////////////////////////////////////////////////////////////////////////////////

// quant_tensor_dup

static struct quant_tensor_tensor * quant_tensor_dup_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_DUP;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_dup(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_dup_impl(ctx, a, false);
}

struct quant_tensor_tensor * quant_tensor_dup_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_dup_impl(ctx, a, true);
}

// quant_tensor_add

static struct quant_tensor_tensor * quant_tensor_add_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(b, a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_ADD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_add(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_add_impl(ctx, a, b, false);
}

struct quant_tensor_tensor * quant_tensor_add_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_add_impl(ctx, a, b, true);
}

// quant_tensor_add_cast

static struct quant_tensor_tensor * quant_tensor_add_cast_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        enum   quant_tensor_type      type) {
    // Less-strict constraint: b may repeat along every dimension,
    // including dim 0 (binary kernels broadcast dim 0 by modulo).
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(b, a));

    // currently only supported for quantized input and f16
    QUANT_TENSOR_ASSERT(quant_tensor_is_quantized(a->type) ||
                a->type == QUANT_TENSOR_TYPE_F16 ||
                a->type == QUANT_TENSOR_TYPE_BF16);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, type, QUANT_TENSOR_MAX_DIMS, a->ne);

    result->op     = QUANT_TENSOR_OP_ADD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_add_cast(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        enum   quant_tensor_type      type) {
    return quant_tensor_add_cast_impl(ctx, a, b, type);
}

struct quant_tensor_tensor * quant_tensor_add_id(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            struct quant_tensor_tensor  * b,
            struct quant_tensor_tensor  * ids) {

    QUANT_TENSOR_ASSERT(a->ne[0] == b->ne[0]);
    QUANT_TENSOR_ASSERT(a->ne[1] == ids->ne[0]);
    QUANT_TENSOR_ASSERT(a->ne[2] == ids->ne[1]);
    QUANT_TENSOR_ASSERT(ids->type == QUANT_TENSOR_TYPE_I32);

    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_ADD_ID;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = ids;

    return result;
}

// quant_tensor_acc

static struct quant_tensor_tensor * quant_tensor_acc_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(b) <= quant_tensor_nelements(a));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(b->type == QUANT_TENSOR_TYPE_F32);

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    QUANT_TENSOR_ASSERT(offset < (size_t)(1 << 30));
    int32_t params[] = { nb1, nb2, nb3, offset, inplace ? 1 : 0 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_ACC;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_acc(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return quant_tensor_acc_impl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

struct quant_tensor_tensor * quant_tensor_acc_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return quant_tensor_acc_impl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

// quant_tensor_sub

static struct quant_tensor_tensor * quant_tensor_sub_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(b, a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SUB;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_sub(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_sub_impl(ctx, a, b, false);
}

struct quant_tensor_tensor * quant_tensor_sub_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_sub_impl(ctx, a, b, true);
}

// quant_tensor_mul

static struct quant_tensor_tensor * quant_tensor_mul_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(b, a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_MUL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_mul(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_mul_impl(ctx, a, b, false);
}

struct quant_tensor_tensor * quant_tensor_mul_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_mul_impl(ctx, a, b, true);
}

// quant_tensor_div

static struct quant_tensor_tensor * quant_tensor_div_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(b, a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_DIV;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_div(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_div_impl(ctx, a, b, false);
}

struct quant_tensor_tensor * quant_tensor_div_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_div_impl(ctx, a, b, true);
}

// quant_tensor_sqr

static struct quant_tensor_tensor * quant_tensor_sqr_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SQR;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_sqr(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_sqr_impl(ctx, a, false);
}

struct quant_tensor_tensor * quant_tensor_sqr_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_sqr_impl(ctx, a, true);
}

// quant_tensor_sqrt

static struct quant_tensor_tensor * quant_tensor_sqrt_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SQRT;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_sqrt(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_sqrt_impl(ctx, a, false);
}

struct quant_tensor_tensor * quant_tensor_sqrt_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_sqrt_impl(ctx, a, true);
}

// quant_tensor_log

static struct quant_tensor_tensor * quant_tensor_log_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_LOG;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_log(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_log_impl(ctx, a, false);
}

struct quant_tensor_tensor * quant_tensor_log_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_log_impl(ctx, a, true);
}

struct quant_tensor_tensor * quant_tensor_expm1(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_EXPM1);
}

struct quant_tensor_tensor * quant_tensor_expm1_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_EXPM1);
}

struct quant_tensor_tensor * quant_tensor_softplus(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_SOFTPLUS);
}

struct quant_tensor_tensor * quant_tensor_softplus_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_SOFTPLUS);
}

// quant_tensor_sin

static struct quant_tensor_tensor * quant_tensor_sin_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SIN;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_sin(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_sin_impl(ctx, a, false);
}

struct quant_tensor_tensor * quant_tensor_sin_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_sin_impl(ctx, a, true);
}

// quant_tensor_cos

static struct quant_tensor_tensor * quant_tensor_cos_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_COS;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_cos(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_cos_impl(ctx, a, false);
}

struct quant_tensor_tensor * quant_tensor_cos_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_cos_impl(ctx, a, true);
}

// quant_tensor_sum

struct quant_tensor_tensor * quant_tensor_sum(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, a->type, 1);

    result->op     = QUANT_TENSOR_OP_SUM;
    result->src[0] = a;

    return result;
}

// quant_tensor_sum_rows

struct quant_tensor_tensor * quant_tensor_sum_rows(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    int64_t ne[QUANT_TENSOR_MAX_DIMS] = { 1 };
    for (int i = 1; i < QUANT_TENSOR_MAX_DIMS; ++i) {
        ne[i] = a->ne[i];
    }

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, a->type, QUANT_TENSOR_MAX_DIMS, ne);

    result->op     = QUANT_TENSOR_OP_SUM_ROWS;
    result->src[0] = a;

    return result;
}

// quant_tensor_cumsum

struct quant_tensor_tensor * quant_tensor_cumsum(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32);

    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_CUMSUM;
    result->src[0] = a;

    return result;
}

// quant_tensor_mean

struct quant_tensor_tensor * quant_tensor_mean(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    int64_t ne[4] = { 1, a->ne[1], a->ne[2], a->ne[3] };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op     = QUANT_TENSOR_OP_MEAN;
    result->src[0] = a;

    return result;
}

// quant_tensor_argmax

struct quant_tensor_tensor * quant_tensor_argmax(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(a));
    QUANT_TENSOR_ASSERT(a->ne[0] <= INT32_MAX);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_I32, a->ne[1]);

    result->op     = QUANT_TENSOR_OP_ARGMAX;
    result->src[0] = a;

    return result;
}

// quant_tensor_count_equal

struct quant_tensor_tensor * quant_tensor_count_equal(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, b));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_I64, 1);

    result->op     = QUANT_TENSOR_OP_COUNT_EQUAL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_repeat

struct quant_tensor_tensor * quant_tensor_repeat(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(a, b));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, a->type, QUANT_TENSOR_MAX_DIMS, b->ne);

    result->op     = QUANT_TENSOR_OP_REPEAT;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_repeat_4d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor * a,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    const bool can_repeat = quant_tensor_is_empty(a) || (
        (ne0 % a->ne[0] == 0) &&
        (ne1 % a->ne[1] == 0) &&
        (ne2 % a->ne[2] == 0) &&
        (ne3 % a->ne[3] == 0)
    );
    QUANT_TENSOR_ASSERT(can_repeat);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);

    result->op     = QUANT_TENSOR_OP_REPEAT;
    result->src[0] = a;

    return result;
}

// quant_tensor_repeat_back

struct quant_tensor_tensor * quant_tensor_repeat_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_repeat(b, a));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, a->type, QUANT_TENSOR_MAX_DIMS, b->ne);

    result->op     = QUANT_TENSOR_OP_REPEAT_BACK;
    result->src[0] = a;

    return result;
}

// quant_tensor_concat

struct quant_tensor_tensor * quant_tensor_concat(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    struct quant_tensor_tensor  * b,
    int                   dim) {
    QUANT_TENSOR_ASSERT(dim >= 0 && dim < QUANT_TENSOR_MAX_DIMS);
    QUANT_TENSOR_ASSERT(a->type == b->type);

    int64_t ne[QUANT_TENSOR_MAX_DIMS];
    for (int d = 0; d < QUANT_TENSOR_MAX_DIMS; ++d) {
        if (d == dim) {
            ne[d] = a->ne[d] + b->ne[d];
            continue;
        }
        QUANT_TENSOR_ASSERT(a->ne[d] == b->ne[d]);
        ne[d] = a->ne[d];
    }

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, a->type, QUANT_TENSOR_MAX_DIMS, ne);

    quant_tensor_set_op_params_i32(result, 0, dim);

    result->op     = QUANT_TENSOR_OP_CONCAT;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_abs

struct quant_tensor_tensor * quant_tensor_abs(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_ABS);
}

struct quant_tensor_tensor * quant_tensor_abs_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_ABS);
}

// quant_tensor_sgn

struct quant_tensor_tensor * quant_tensor_sgn(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_SGN);
}

struct quant_tensor_tensor * quant_tensor_sgn_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_SGN);
}

// quant_tensor_neg

struct quant_tensor_tensor * quant_tensor_neg(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_NEG);
}

struct quant_tensor_tensor * quant_tensor_neg_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_NEG);
}

// quant_tensor_step

struct quant_tensor_tensor * quant_tensor_step(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_STEP);
}

struct quant_tensor_tensor * quant_tensor_step_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_STEP);
}

// quant_tensor_tanh

struct quant_tensor_tensor * quant_tensor_tanh(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_TANH);
}

struct quant_tensor_tensor * quant_tensor_tanh_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_TANH);
}

// quant_tensor_elu

struct quant_tensor_tensor * quant_tensor_elu(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_ELU);
}

struct quant_tensor_tensor * quant_tensor_elu_inplace(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_ELU);
}

// quant_tensor_relu

struct quant_tensor_tensor * quant_tensor_relu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_RELU);
}

struct quant_tensor_tensor * quant_tensor_relu_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_RELU);
}

// quant_tensor_leaky_relu

struct quant_tensor_tensor * quant_tensor_leaky_relu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 negative_slope,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params(result, &negative_slope, sizeof(negative_slope));

    result->op     = QUANT_TENSOR_OP_LEAKY_RELU;
    result->src[0] = a;

    return result;
}

// quant_tensor_sigmoid

struct quant_tensor_tensor * quant_tensor_sigmoid(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_SIGMOID);
}

struct quant_tensor_tensor * quant_tensor_sigmoid_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_SIGMOID);
}

// quant_tensor_gelu

struct quant_tensor_tensor * quant_tensor_gelu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_GELU);
}

struct quant_tensor_tensor * quant_tensor_gelu_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_GELU);
}

// quant_tensor_gelu_erf

struct quant_tensor_tensor * quant_tensor_gelu_erf(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_GELU_ERF);
}

struct quant_tensor_tensor * quant_tensor_gelu_erf_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_GELU_ERF);
}

// quant_tensor_gelu_quick

struct quant_tensor_tensor * quant_tensor_gelu_quick(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_GELU_QUICK);
}

struct quant_tensor_tensor * quant_tensor_gelu_quick_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_GELU_QUICK);
}

// quant_tensor_silu

struct quant_tensor_tensor * quant_tensor_silu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_SILU);
}

struct quant_tensor_tensor * quant_tensor_silu_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_SILU);
}

// quant_tensor_xielu

struct quant_tensor_tensor * quant_tensor_xielu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float alpha_n,
        float alpha_p,
        float beta,
        float eps) {
    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_i32(result, 0, (int32_t) QUANT_TENSOR_UNARY_OP_XIELU);
    quant_tensor_set_op_params_f32(result, 1, beta + quant_tensor_compute_softplus_f32(alpha_n));
    quant_tensor_set_op_params_f32(result, 2, quant_tensor_compute_softplus_f32(alpha_p));
    quant_tensor_set_op_params_f32(result, 3, beta);
    quant_tensor_set_op_params_f32(result, 4, eps);

    result->op     = QUANT_TENSOR_OP_UNARY;
    result->src[0] = a;

    return result;
}

// quant_tensor_silu_back

struct quant_tensor_tensor * quant_tensor_silu_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SILU_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_sigmoid_back

struct quant_tensor_tensor * quant_tensor_sigmoid_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SIGMOID_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor hardswish

struct quant_tensor_tensor * quant_tensor_hardswish(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_HARDSWISH);
}

// quant_tensor hardsigmoid

struct quant_tensor_tensor * quant_tensor_hardsigmoid(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_HARDSIGMOID);
}

// quant_tensor exp

struct quant_tensor_tensor * quant_tensor_exp(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_EXP);
}

struct quant_tensor_tensor * quant_tensor_exp_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_EXP);
}

// quant_tensor_glu

static struct quant_tensor_tensor * quant_tensor_glu_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        enum quant_tensor_glu_op      op,
        bool                  swapped) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(a));

    if (b) {
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_1(b));
        QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, b));
        QUANT_TENSOR_ASSERT(a->type == b->type);
    }

    int64_t ne[QUANT_TENSOR_MAX_DIMS] = { a->ne[0] / 2 }; for (int i = 1; i < QUANT_TENSOR_MAX_DIMS; i++) ne[i] = a->ne[i];
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, QUANT_TENSOR_MAX_DIMS, b ? a->ne : ne, NULL, NULL, 0);

    quant_tensor_set_op_params_i32(result, 0, (int32_t) op);
    quant_tensor_set_op_params_i32(result, 1, (int32_t) swapped);

    result->op     = QUANT_TENSOR_OP_GLU;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_floor

struct quant_tensor_tensor * quant_tensor_floor(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_FLOOR);
}

struct quant_tensor_tensor * quant_tensor_floor_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_FLOOR);
}

// quant_tensor_ceil

struct quant_tensor_tensor * quant_tensor_ceil(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_CEIL);
}

struct quant_tensor_tensor * quant_tensor_ceil_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_CEIL);
}

//quant_tensor_round

struct quant_tensor_tensor * quant_tensor_round(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_ROUND);
}

struct quant_tensor_tensor * quant_tensor_round_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_ROUND);
}

//quant_tensor_trunc

struct quant_tensor_tensor * quant_tensor_trunc(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary(ctx, a, QUANT_TENSOR_UNARY_OP_TRUNC);
}

struct quant_tensor_tensor * quant_tensor_trunc_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_unary_inplace(ctx, a, QUANT_TENSOR_UNARY_OP_TRUNC);
}

struct quant_tensor_tensor * quant_tensor_glu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum quant_tensor_glu_op      op,
        bool                  swapped) {
    return quant_tensor_glu_impl(ctx, a, NULL, op, swapped);
}

struct quant_tensor_tensor * quant_tensor_glu_split(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        enum quant_tensor_glu_op      op) {
    return quant_tensor_glu_impl(ctx, a, b, op, false);
}

// quant_tensor_reglu

struct quant_tensor_tensor * quant_tensor_reglu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_REGLU, false);
}

struct quant_tensor_tensor * quant_tensor_reglu_swapped(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_REGLU, true);
}

struct quant_tensor_tensor * quant_tensor_reglu_split(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_REGLU, false);
}

// quant_tensor_geglu

struct quant_tensor_tensor * quant_tensor_geglu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_GEGLU, false);
}

struct quant_tensor_tensor * quant_tensor_geglu_swapped(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_GEGLU, true);
}

struct quant_tensor_tensor * quant_tensor_geglu_split(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_GEGLU, false);
}

// quant_tensor_swiglu

struct quant_tensor_tensor * quant_tensor_swiglu(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_SWIGLU, false);
}

struct quant_tensor_tensor * quant_tensor_swiglu_swapped(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_SWIGLU, true);
}

struct quant_tensor_tensor * quant_tensor_swiglu_split(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_SWIGLU, false);
}

// quant_tensor_geglu_erf

struct quant_tensor_tensor * quant_tensor_geglu_erf(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_GEGLU_ERF, false);
}

struct quant_tensor_tensor * quant_tensor_geglu_erf_swapped(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_GEGLU_ERF, true);
}

struct quant_tensor_tensor * quant_tensor_geglu_erf_split(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_GEGLU_ERF, false);
}

// quant_tensor_geglu_quick

struct quant_tensor_tensor * quant_tensor_geglu_quick(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_GEGLU_QUICK, false);
}

struct quant_tensor_tensor * quant_tensor_geglu_quick_swapped(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_glu_impl(ctx, a, NULL, QUANT_TENSOR_GLU_OP_GEGLU_QUICK, true);
}

struct quant_tensor_tensor * quant_tensor_geglu_quick_split(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_GEGLU_QUICK, false);
}

struct quant_tensor_tensor * quant_tensor_swiglu_oai(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        float                 alpha,
        float                 limit) {
    struct quant_tensor_tensor * result = quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_SWIGLU_OAI, false);
    quant_tensor_set_op_params_f32(result, 2, alpha);
    quant_tensor_set_op_params_f32(result, 3, limit);

    return result;
}

struct quant_tensor_tensor * quant_tensor_swiglu_clamp(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        float                 limit) {
    struct quant_tensor_tensor * result = quant_tensor_glu_impl(ctx, a, b, QUANT_TENSOR_GLU_OP_SWIGLU_CLAMP, false);
    quant_tensor_set_op_params_f32(result, 3, limit);

    return result;
}

// quant_tensor_norm

static struct quant_tensor_tensor * quant_tensor_norm_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params(result, &eps, sizeof(eps));

    result->op     = QUANT_TENSOR_OP_NORM;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_norm(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps) {
    return quant_tensor_norm_impl(ctx, a, eps, false);
}

struct quant_tensor_tensor * quant_tensor_norm_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps) {
    return quant_tensor_norm_impl(ctx, a, eps, true);
}

// quant_tensor_rms_norm

static struct quant_tensor_tensor * quant_tensor_rms_norm_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params(result, &eps, sizeof(eps));

    result->op     = QUANT_TENSOR_OP_RMS_NORM;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_rms_norm(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps) {
    return quant_tensor_rms_norm_impl(ctx, a, eps, false);
}

struct quant_tensor_tensor * quant_tensor_rms_norm_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps) {
    return quant_tensor_rms_norm_impl(ctx, a, eps, true);
}

// quant_tensor_rms_norm_back

struct quant_tensor_tensor * quant_tensor_rms_norm_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        float                 eps) {
    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params(result, &eps, sizeof(eps));

    result->op     = QUANT_TENSOR_OP_RMS_NORM_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_group_norm

static struct quant_tensor_tensor * quant_tensor_group_norm_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   n_groups,
        float                 eps,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_i32(result, 0, n_groups);
    quant_tensor_set_op_params_f32(result, 1, eps);

    result->op     = QUANT_TENSOR_OP_GROUP_NORM;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_group_norm(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   n_groups,
        float                 eps) {
    return quant_tensor_group_norm_impl(ctx, a, n_groups, eps, false);
}

struct quant_tensor_tensor * quant_tensor_group_norm_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   n_groups,
        float                 eps) {
    return quant_tensor_group_norm_impl(ctx, a, n_groups, eps, true);
}

// quant_tensor_l2_norm

static struct quant_tensor_tensor * quant_tensor_l2_norm_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_f32(result, 0, eps);

    result->op     = QUANT_TENSOR_OP_L2_NORM;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_l2_norm(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps) {
    return quant_tensor_l2_norm_impl(ctx, a, eps, false);
}

struct quant_tensor_tensor * quant_tensor_l2_norm_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 eps) {
    return quant_tensor_l2_norm_impl(ctx, a, eps, true);
}

// quant_tensor_prec

bool quant_tensor_prec_set_acc(
        struct quant_tensor_tensor * a,
        enum quant_tensor_prec       prec) {
    switch (a->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            {
                const int32_t prec_i32 = (int32_t) prec;
                quant_tensor_set_op_params_i32(a, 0, prec_i32);
            }
            break;
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            {
                const int32_t prec_i32 = (int32_t) prec;
                quant_tensor_set_op_params_i32(a, 3, prec_i32);
            }
            break;
        default:
            return false;
    };

    return true;
}

bool quant_tensor_prec_set_src(
        struct quant_tensor_tensor * a,
        enum quant_tensor_prec       prec,
        int                  idx) {
    QUANT_TENSOR_ASSERT(idx >= 0 && idx < QUANT_TENSOR_MAX_SRC);

    switch (a->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            {
                if (idx != 1) {
                    return false;
                }

                const int32_t prec_i32 = (int32_t) prec;
                quant_tensor_set_op_params_i32(a, 2 + idx, prec_i32);
            }
            break;
        default:
            return false;
    };

    return true;
}

enum quant_tensor_prec quant_tensor_prec_get_acc(
        const struct quant_tensor_tensor * a) {
    switch (a->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            return (enum quant_tensor_prec) quant_tensor_get_op_params_i32(a, 0);
        case QUANT_TENSOR_OP_FLASH_ATTN_EXT:
            return (enum quant_tensor_prec) quant_tensor_get_op_params_i32(a, 3);
        default:
            return QUANT_TENSOR_PREC_UNDEFINED;
    };
}

enum quant_tensor_prec quant_tensor_prec_get_src(
        const struct quant_tensor_tensor * a,
        int                        idx) {
    QUANT_TENSOR_ASSERT(idx >= 0 && idx < QUANT_TENSOR_MAX_SRC);

    switch (a->op) {
        case QUANT_TENSOR_OP_MUL_MAT:
        case QUANT_TENSOR_OP_MUL_MAT_ID:
            if (idx != 1) {
                return QUANT_TENSOR_PREC_UNDEFINED;
            }
            return (enum quant_tensor_prec) quant_tensor_get_op_params_i32(a, 2 + idx);
        default:
            return QUANT_TENSOR_PREC_UNDEFINED;
    };
}

// quant_tensor_mul_mat

static inline bool quant_tensor_can_mul_mat(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return (t0->ne[0]           == t1->ne[0])  &&
           (t1->ne[2]%t0->ne[2] == 0)          && // verify t0 is broadcastable
           (t1->ne[3]%t0->ne[3] == 0);
}

struct quant_tensor_tensor * quant_tensor_mul_mat(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    if (quant_tensor_needs_scale(a->type)) {
        QUANT_TENSOR_LOG_ERROR("%s: tensor type %s requires a scale for a; use quant_tensor_mul_mat_ext instead\n",
                __func__, quant_tensor_type_name(a->type));
        QUANT_TENSOR_ABORT("fatal error");
    }

    return quant_tensor_mul_mat_ext(ctx, a, b, NULL, NULL);
}

struct quant_tensor_tensor * quant_tensor_mul_mat_ext(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * scale_a,
        struct quant_tensor_tensor  * scale_b) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_mul_mat(a, b));
    QUANT_TENSOR_ASSERT(!quant_tensor_is_transposed(a));
    QUANT_TENSOR_ASSERT(!quant_tensor_needs_scale(a->type) || scale_a != NULL);
    if (quant_tensor_needs_scale(b->type)) {
        QUANT_TENSOR_LOG_ERROR("%s: tensor type %s is currently not supported as operand b\n",
                __func__, quant_tensor_type_name(b->type));
        QUANT_TENSOR_ABORT("fatal error");
    }
    QUANT_TENSOR_ASSERT(scale_a == NULL || scale_a->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(scale_b == NULL || scale_b->type == QUANT_TENSOR_TYPE_F32);

    const int64_t ne[4] = { a->ne[1], b->ne[1], b->ne[2], b->ne[3] };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op     = QUANT_TENSOR_OP_MUL_MAT;
    result->src[0] = a;
    result->src[1] = b;

    if (scale_a) {
        QUANT_TENSOR_ASSERT(quant_tensor_is_scalar(scale_a) || (quant_tensor_is_vector(scale_a) && scale_a->ne[0] == a->ne[1]));
        result->src[2] = scale_a;
    }

    if (scale_b) {
        QUANT_TENSOR_ASSERT(quant_tensor_is_scalar(scale_b));
        result->src[3] = scale_b;
    }

    return result;
}

void quant_tensor_mul_mat_set_hint(
        struct quant_tensor_tensor * a,
        enum quant_tensor_op_hint    hint) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_MUL_MAT);

    const int32_t hint_i32 = (int32_t) hint;

    quant_tensor_set_op_params_i32(a, 1, hint_i32);
}

// quant_tensor_mul_mat_id

/*
    c = quant_tensor_mul_mat_id(ctx, as, b, ids);

    as  -> [cols, rows, n_expert]
    b   -> [cols, n_expert_used, n_tokens]
    ids -> [n_expert_used, n_tokens] (i32)
    c   -> [rows, n_expert_used, n_tokens]

    in b, n_expert_used can be broadcasted to match the n_expert_used of ids

    c ~= as[:,:,i] @ b[:,i%r,t], i = ids[e,t] for all e,t in ids

    an id of -1 skips the slot: no matrix is selected, c[:,e,t] is set to zero
*/
struct quant_tensor_tensor * quant_tensor_mul_mat_id(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * as,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * ids) {
    if (quant_tensor_needs_scale(as->type)) {
        QUANT_TENSOR_LOG_ERROR("%s: tensor type %s requires a scale for as; use quant_tensor_mul_mat_id_ext instead\n",
                __func__, quant_tensor_type_name(as->type));
        QUANT_TENSOR_ABORT("fatal error");
    }

    return quant_tensor_mul_mat_id_ext(ctx, as, b, ids, NULL, NULL);
}

struct quant_tensor_tensor * quant_tensor_mul_mat_id_ext(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * as,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * ids,
        struct quant_tensor_tensor  * scale_as,
        struct quant_tensor_tensor  * scale_b) {
    QUANT_TENSOR_ASSERT(!quant_tensor_is_transposed(as));
    QUANT_TENSOR_ASSERT(ids->type == QUANT_TENSOR_TYPE_I32);
    if (quant_tensor_needs_scale(b->type)) {
        QUANT_TENSOR_LOG_ERROR("%s: tensor type %s is currently not supported as operand b\n",
                __func__, quant_tensor_type_name(b->type));
        QUANT_TENSOR_ABORT("fatal error");
    }
    QUANT_TENSOR_ASSERT(!quant_tensor_needs_scale(as->type) || scale_as != NULL);
    QUANT_TENSOR_ASSERT(scale_as == NULL || scale_as->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(scale_b == NULL || scale_b->type == QUANT_TENSOR_TYPE_F32);

    QUANT_TENSOR_ASSERT(as->ne[3] == 1); // as is 3d (one matrix per expert)
    QUANT_TENSOR_ASSERT(b->ne[3] == 1); // b is 3d
    QUANT_TENSOR_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1); // ids is 2d
    QUANT_TENSOR_ASSERT(ids->ne[1] == b->ne[2]); // must have an expert list per b row
    QUANT_TENSOR_ASSERT(as->ne[0] == b->ne[0]); // can_mul_mat
    QUANT_TENSOR_ASSERT(ids->ne[0] % b->ne[1] == 0); // can broadcast

    const int64_t ne[4] = { as->ne[1], ids->ne[0], b->ne[2], 1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op     = QUANT_TENSOR_OP_MUL_MAT_ID;
    result->src[0] = as;
    result->src[1] = b;
    result->src[2] = ids;

    if (scale_as) {
        struct quant_tensor_tensor * s = scale_as;
        const bool per_tensor = quant_tensor_is_scalar(s);
        const bool per_expert = quant_tensor_is_vector(s) && s->ne[0] == as->ne[2];
        const bool per_ch_exp = s->ne[0] == as->ne[1] && s->ne[1] == as->ne[2] && s->ne[2] == 1 && s->ne[3] == 1;
        QUANT_TENSOR_ASSERT(per_tensor || per_expert || per_ch_exp);
        result->src[3] = s;
    }

    if (scale_b) {
        struct quant_tensor_tensor * s = scale_b;
        const bool per_tensor = quant_tensor_is_scalar(s);
        const bool per_expert = quant_tensor_is_vector(s) && s->ne[0] == as->ne[2];
        QUANT_TENSOR_ASSERT(per_tensor || per_expert);
        result->src[4] = s;
    }

    return result;
}

// quant_tensor_out_prod

static inline bool quant_tensor_can_out_prod(const struct quant_tensor_tensor * t0, const struct quant_tensor_tensor * t1) {
    static_assert(QUANT_TENSOR_MAX_DIMS == 4, "QUANT_TENSOR_MAX_DIMS is not 4 - update this function");

    return (t0->ne[1] == t1->ne[1])   &&
           (t1->ne[2]%t0->ne[2] == 0) && // verify t0 is broadcastable
           (t1->ne[3]%t0->ne[3] == 0);
}

struct quant_tensor_tensor * quant_tensor_out_prod(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_out_prod(a, b));
    QUANT_TENSOR_ASSERT(!quant_tensor_is_transposed(a));

    // a is broadcastable to b for ne[2] and ne[3] -> use b->ne[2] and b->ne[3]
    const int64_t ne[4] = { a->ne[0], b->ne[0], b->ne[2], b->ne[3] };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op     = QUANT_TENSOR_OP_OUT_PROD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_scale

static struct quant_tensor_tensor * quant_tensor_scale_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s,
        float                 b,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    float params[2] = { s, b };
    quant_tensor_set_op_params(result, &params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_SCALE;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_scale(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s) {
    return quant_tensor_scale_impl(ctx, a, s, 0.0, false);
}

struct quant_tensor_tensor * quant_tensor_scale_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s) {
    return quant_tensor_scale_impl(ctx, a, s, 0.0, true);
}

struct quant_tensor_tensor * quant_tensor_scale_bias(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s,
        float                 b) {
    return quant_tensor_scale_impl(ctx, a, s, b, false);
}

struct quant_tensor_tensor * quant_tensor_scale_bias_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 s,
        float                 b) {
    return quant_tensor_scale_impl(ctx, a, s, b, true);
}

// quant_tensor_set

static struct quant_tensor_tensor * quant_tensor_set_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) >= quant_tensor_nelements(b));

    // make a view of the destination
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    QUANT_TENSOR_ASSERT(offset < (size_t)(1 << 30));
    int32_t params[] = { nb1, nb2, nb3, offset, inplace ? 1 : 0 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_SET;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_set(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return quant_tensor_set_impl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

struct quant_tensor_tensor * quant_tensor_set_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return quant_tensor_set_impl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

struct quant_tensor_tensor * quant_tensor_set_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                offset) {
    return quant_tensor_set_impl(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], offset, false);
}

struct quant_tensor_tensor * quant_tensor_set_1d_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                offset) {
    return quant_tensor_set_impl(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], offset, true);
}

struct quant_tensor_tensor * quant_tensor_set_2d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                offset) {
    return quant_tensor_set_impl(ctx, a, b, nb1, a->nb[2], a->nb[3], offset, false);
}

struct quant_tensor_tensor * quant_tensor_set_2d_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        size_t                nb1,
        size_t                offset) {
    return quant_tensor_set_impl(ctx, a, b, nb1, a->nb[2], a->nb[3], offset, true);
}

// quant_tensor_cpy

static struct quant_tensor_tensor * quant_tensor_cpy_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == quant_tensor_nelements(b));

    // make a view of the destination
    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, b);
    if (strlen(b->name) > 0) {
        quant_tensor_format_name(result, "%s (copy of %s)", b->name, a->name);
    } else {
        quant_tensor_format_name(result, "%s (copy)", a->name);
    }

    result->op     = QUANT_TENSOR_OP_CPY;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_cpy(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * b) {
    return quant_tensor_cpy_impl(ctx, a, b);
}

struct quant_tensor_tensor * quant_tensor_cast(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum   quant_tensor_type      type) {
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, type, QUANT_TENSOR_MAX_DIMS, a->ne);
    quant_tensor_format_name(result, "%s (copy)", a->name);

    result->op     = QUANT_TENSOR_OP_CPY;
    result->src[0] = a;
    result->src[1] = result; // note: this self-reference might seem redundant, but it's actually needed by some
                             //       backends for consistency with quant_tensor_cpy_impl() above

    return result;
}

// quant_tensor_cont

static struct quant_tensor_tensor * quant_tensor_cont_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);
    quant_tensor_format_name(result, "%s (cont)", a->name);

    result->op     = QUANT_TENSOR_OP_CONT;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_cont(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor * a) {
    return quant_tensor_cont_impl(ctx, a);
}

// make contiguous, with new shape
QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0) {
    return quant_tensor_cont_4d(ctx, a, ne0, 1, 1, 1);
}

QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_2d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1) {
    return quant_tensor_cont_4d(ctx, a, ne0, ne1, 1, 1);
}

QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_cont_3d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2) {
    return quant_tensor_cont_4d(ctx, a, ne0, ne1, ne2, 1);
}

struct quant_tensor_tensor * quant_tensor_cont_4d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3) {
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == (ne0*ne1*ne2*ne3));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);
    quant_tensor_format_name(result, "%s (cont)", a->name);

    result->op     = QUANT_TENSOR_OP_CONT;
    result->src[0] = a;

    return result;
}

// quant_tensor_reshape

struct quant_tensor_tensor * quant_tensor_reshape(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    // as only the shape of b is relevant, and not its memory layout, b is allowed to be non contiguous.
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == quant_tensor_nelements(b));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, QUANT_TENSOR_MAX_DIMS, b->ne, NULL, a, 0);
    quant_tensor_format_name(result, "%s (reshaped)", a->name);

    result->op     = QUANT_TENSOR_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_reshape_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == ne0);

    const int64_t ne[1] = { ne0 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, 1, ne, NULL, a, 0);
    quant_tensor_format_name(result, "%s (reshaped)", a->name);

    result->op     = QUANT_TENSOR_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_reshape_2d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == ne0*ne1);

    const int64_t ne[2] = { ne0, ne1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, 2, ne, NULL, a, 0);
    quant_tensor_format_name(result, "%s (reshaped)", a->name);

    result->op     = QUANT_TENSOR_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_reshape_3d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == ne0*ne1*ne2);

    const int64_t ne[3] = { ne0, ne1, ne2 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, 3, ne, NULL, a, 0);
    quant_tensor_format_name(result, "%s (reshaped)", a->name);

    result->op     = QUANT_TENSOR_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_reshape_4d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(a) == ne0*ne1*ne2*ne3);

    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, 4, ne, NULL, a, 0);
    quant_tensor_format_name(result, "%s (reshaped)", a->name);

    result->op     = QUANT_TENSOR_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

static struct quant_tensor_tensor * quant_tensor_view_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   n_dims,
        const int64_t       * ne,
        const size_t        * nb,
        size_t                offset) {
    // a strided view counts its strides from elements that are contiguous along dim 0 of its source
    QUANT_TENSOR_ASSERT(nb == NULL || a->nb[0] == quant_tensor_type_size(a->type));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_impl(ctx, a->type, n_dims, ne, nb, a, offset);
    quant_tensor_format_name(result, "%s (view)", a->name);

    quant_tensor_set_op_params(result, &offset, sizeof(offset));

    result->op     = QUANT_TENSOR_OP_VIEW;
    result->src[0] = a;

    return result;
}

// quant_tensor_view_1d

struct quant_tensor_tensor * quant_tensor_view_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        size_t                offset) {
    struct quant_tensor_tensor * result = quant_tensor_view_impl(ctx, a, 1, &ne0, NULL, offset);

    return result;
}

// quant_tensor_view_2d

struct quant_tensor_tensor * quant_tensor_view_2d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        size_t                nb1,
        size_t                offset) {
    const int64_t ne[2] = { ne0, ne1 };
    const size_t  nb[4] = { quant_tensor_type_size(a->type), nb1, nb1*ne1, nb1*ne1 };

    struct quant_tensor_tensor * result = quant_tensor_view_impl(ctx, a, 2, ne, nb, offset);

    return result;
}

// quant_tensor_view_3d

struct quant_tensor_tensor * quant_tensor_view_3d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        size_t                nb1,
        size_t                nb2,
        size_t                offset) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    const size_t  nb[4] = { quant_tensor_type_size(a->type), nb1, nb2, nb2*ne2 };

    struct quant_tensor_tensor * result = quant_tensor_view_impl(ctx, a, 3, ne, nb, offset);

    return result;
}

// quant_tensor_view_4d

struct quant_tensor_tensor * quant_tensor_view_4d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    const size_t  nb[4] = { quant_tensor_type_size(a->type), nb1, nb2, nb3 };

    struct quant_tensor_tensor * result = quant_tensor_view_impl(ctx, a, 4, ne, nb, offset);

    return result;
}

// quant_tensor_permute

struct quant_tensor_tensor * quant_tensor_permute(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   axis0,
        int                   axis1,
        int                   axis2,
        int                   axis3) {
    QUANT_TENSOR_ASSERT(axis0 >= 0 && axis0 < QUANT_TENSOR_MAX_DIMS);
    QUANT_TENSOR_ASSERT(axis1 >= 0 && axis1 < QUANT_TENSOR_MAX_DIMS);
    QUANT_TENSOR_ASSERT(axis2 >= 0 && axis2 < QUANT_TENSOR_MAX_DIMS);
    QUANT_TENSOR_ASSERT(axis3 >= 0 && axis3 < QUANT_TENSOR_MAX_DIMS);

    QUANT_TENSOR_ASSERT(axis0 != axis1);
    QUANT_TENSOR_ASSERT(axis0 != axis2);
    QUANT_TENSOR_ASSERT(axis0 != axis3);
    QUANT_TENSOR_ASSERT(axis1 != axis2);
    QUANT_TENSOR_ASSERT(axis1 != axis3);
    QUANT_TENSOR_ASSERT(axis2 != axis3);

    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);
    quant_tensor_format_name(result, "%s (permuted)", a->name);

    int64_t ne[QUANT_TENSOR_MAX_DIMS];
    size_t nb[QUANT_TENSOR_MAX_DIMS];

    ne[axis0] = a->ne[0];
    ne[axis1] = a->ne[1];
    ne[axis2] = a->ne[2];
    ne[axis3] = a->ne[3];

    nb[axis0] = a->nb[0];
    nb[axis1] = a->nb[1];
    nb[axis2] = a->nb[2];
    nb[axis3] = a->nb[3];

    result->ne[0] = ne[0];
    result->ne[1] = ne[1];
    result->ne[2] = ne[2];
    result->ne[3] = ne[3];

    result->nb[0] = nb[0];
    result->nb[1] = nb[1];
    result->nb[2] = nb[2];
    result->nb[3] = nb[3];

    result->op     = QUANT_TENSOR_OP_PERMUTE;
    result->src[0] = a;

    int32_t params[] = { axis0, axis1, axis2, axis3 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    return result;
}

// quant_tensor_transpose

struct quant_tensor_tensor * quant_tensor_transpose(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);
    quant_tensor_format_name(result, "%s (transposed)", a->name);

    result->ne[0] = a->ne[1];
    result->ne[1] = a->ne[0];

    result->nb[0] = a->nb[1];
    result->nb[1] = a->nb[0];

    result->op     = QUANT_TENSOR_OP_TRANSPOSE;
    result->src[0] = a;

    return result;
}

// quant_tensor_get_rows

struct quant_tensor_tensor * quant_tensor_get_rows(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[1]);
    QUANT_TENSOR_ASSERT(a->ne[3] == b->ne[2]);
    QUANT_TENSOR_ASSERT(b->ne[3] == 1);
    QUANT_TENSOR_ASSERT(b->type == QUANT_TENSOR_TYPE_I32);

    // Non-F32 returns for plain (non-quantized) sources: rows are copied
    // in the source type. Quantized sources still return F32 (dequantized).
    enum quant_tensor_type type = QUANT_TENSOR_TYPE_F32;
    if (a->type == QUANT_TENSOR_TYPE_I32 || a->type == QUANT_TENSOR_TYPE_F32 ||
        a->type == QUANT_TENSOR_TYPE_F16 || a->type == QUANT_TENSOR_TYPE_BF16) {
        type = a->type;
    }
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, type, a->ne[0], b->ne[0], b->ne[1], b->ne[2]);

    result->op     = QUANT_TENSOR_OP_GET_ROWS;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_get_rows_back

struct quant_tensor_tensor * quant_tensor_get_rows_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(a) && quant_tensor_is_vector(b) && b->type == QUANT_TENSOR_TYPE_I32);
    QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(c) && (a->ne[0] == c->ne[0]));

    // Non-F32 return for F32/F16 gradients (accumulation in gradient type);
    // other gradient types keep the F32 accumulation buffer.
    enum quant_tensor_type type = QUANT_TENSOR_TYPE_F32;
    if (a->type == QUANT_TENSOR_TYPE_F32 || a->type == QUANT_TENSOR_TYPE_F16) {
        type = a->type;
    }
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_2d(ctx, type, c->ne[0], c->ne[1]);

    result->op     = QUANT_TENSOR_OP_GET_ROWS_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_set_rows

struct quant_tensor_tensor * quant_tensor_set_rows(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c) {
    QUANT_TENSOR_ASSERT(a->ne[0] == b->ne[0]);
    QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[2]);
    QUANT_TENSOR_ASSERT(a->ne[3] == b->ne[3]);
    QUANT_TENSOR_ASSERT(b->ne[1] == c->ne[0]);
    QUANT_TENSOR_ASSERT(b->ne[2] % c->ne[1] == 0);
    QUANT_TENSOR_ASSERT(b->ne[3] % c->ne[2] == 0);
    QUANT_TENSOR_ASSERT(c->ne[3] == 1);
    QUANT_TENSOR_ASSERT(b->type == QUANT_TENSOR_TYPE_F32 || b->type == QUANT_TENSOR_TYPE_F16 || b->type == QUANT_TENSOR_TYPE_BF16);
    QUANT_TENSOR_ASSERT(c->type == QUANT_TENSOR_TYPE_I64 || c->type == QUANT_TENSOR_TYPE_I32);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(a));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(b));

    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SET_ROWS;
    result->src[0] = b;
    result->src[1] = c;
    result->src[2] = a; // note: order is weird due to legacy reasons (https://github.com/quant-tensor-org/llama.cpp/pull/16063#discussion_r2385795931)

    return result;
}

// quant_tensor_diag

struct quant_tensor_tensor * quant_tensor_diag(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    QUANT_TENSOR_ASSERT(a->ne[1] == 1);

    const int64_t ne[4] = { a->ne[0], a->ne[0], a->ne[2], a->ne[3] };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, a->type, 4, ne);

    result->op     = QUANT_TENSOR_OP_DIAG;
    result->src[0] = a;

    return result;
}

// quant_tensor_clamp

static struct quant_tensor_tensor * quant_tensor_clamp_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        float                 min,
        float                 max,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    float params[] = { min, max };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_CLAMP;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_clamp(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    float                 min,
    float                 max) {
    return quant_tensor_clamp_impl(ctx, a, min, max, false);
}

struct quant_tensor_tensor * quant_tensor_clamp_inplace(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    float                 min,
    float                 max) {
    return quant_tensor_clamp_impl(ctx, a, min, max, true);
}

// quant_tensor_soft_max

static struct quant_tensor_tensor * quant_tensor_soft_max_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * mask,
        float                 scale,
        float                 max_bias,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));

    if (mask) {
        QUANT_TENSOR_ASSERT(mask->type == QUANT_TENSOR_TYPE_F16 || mask->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(mask));
        QUANT_TENSOR_ASSERT(mask->ne[0] == a->ne[0]);
        QUANT_TENSOR_ASSERT(mask->ne[1] >= a->ne[1]);
        QUANT_TENSOR_ASSERT(a->ne[2]%mask->ne[2] == 0);
        QUANT_TENSOR_ASSERT(a->ne[3]%mask->ne[3] == 0);
    }

    if (max_bias > 0.0f) {
        QUANT_TENSOR_ASSERT(mask);
    }

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    float params[] = { scale, max_bias };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_SOFT_MAX;
    result->src[0] = a;
    result->src[1] = mask;

    return result;
}

struct quant_tensor_tensor * quant_tensor_soft_max(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_soft_max_impl(ctx, a, NULL, 1.0f, 0.0f, false);
}

struct quant_tensor_tensor * quant_tensor_soft_max_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a) {
    return quant_tensor_soft_max_impl(ctx, a, NULL, 1.0f, 0.0f, true);
}

struct quant_tensor_tensor * quant_tensor_soft_max_ext(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * mask,
        float                 scale,
        float                 max_bias) {
    return quant_tensor_soft_max_impl(ctx, a, mask, scale, max_bias, false);
}

struct quant_tensor_tensor * quant_tensor_soft_max_ext_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * mask,
        float                 scale,
        float                 max_bias) {
    return quant_tensor_soft_max_impl(ctx, a, mask, scale, max_bias, true);
}

void quant_tensor_soft_max_add_sinks(
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * sinks) {
    if (!sinks) {
        a->src[2] = NULL;
        return;
    }

    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_SOFT_MAX);
    QUANT_TENSOR_ASSERT(a->src[2] == NULL);
    QUANT_TENSOR_ASSERT(a->src[0]->ne[2] == sinks->ne[0]);
    QUANT_TENSOR_ASSERT(sinks->type == QUANT_TENSOR_TYPE_F32);

    a->src[2] = sinks;
}

// quant_tensor_soft_max_ext_back

static struct quant_tensor_tensor * quant_tensor_soft_max_ext_back_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        float                 scale,
        float                 max_bias,
        bool                  inplace) {
    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_SOFT_MAX_BACK;
    result->src[0] = a;
    result->src[1] = b;

    memcpy((float *) result->op_params + 0, &scale,    sizeof(float));
    memcpy((float *) result->op_params + 1, &max_bias, sizeof(float));

    return result;
}

struct quant_tensor_tensor * quant_tensor_soft_max_ext_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        float                 scale,
        float                 max_bias) {
    return quant_tensor_soft_max_ext_back_impl(ctx, a, b, scale, max_bias, false);
}

struct quant_tensor_tensor * quant_tensor_soft_max_ext_back_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        float                 scale,
        float                 max_bias) {
    return quant_tensor_soft_max_ext_back_impl(ctx, a, b, scale, max_bias, true);
}

// quant_tensor_rope

static struct quant_tensor_tensor * quant_tensor_rope_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   sections[QUANT_TENSOR_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT((mode & 1) == 0 && "mode & 1 == 1 is no longer supported");

    QUANT_TENSOR_ASSERT(quant_tensor_is_vector(b));
    QUANT_TENSOR_ASSERT(b->type == QUANT_TENSOR_TYPE_I32);

    bool mrope_used = mode & QUANT_TENSOR_ROPE_TYPE_MROPE;
    if (mrope_used) {
        QUANT_TENSOR_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope expecting 4 position ids per token
    } else {
        QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[0]);
    }

    if (c) {
        QUANT_TENSOR_ASSERT(c->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(c->ne[0] >= n_dims / 2);
    }

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    int32_t params[16] = { /*n_past*/ 0, n_dims, mode, /*no_trunc*/ 0, n_ctx_orig };
    memcpy(params +  5, &freq_base,    sizeof(float));
    memcpy(params +  6, &freq_scale,   sizeof(float));
    memcpy(params +  7, &ext_factor,   sizeof(float));
    memcpy(params +  8, &attn_factor,  sizeof(float));
    memcpy(params +  9, &beta_fast,    sizeof(float));
    memcpy(params + 10, &beta_slow,    sizeof(float));
    if (mrope_used && sections) {
        memcpy(params + 11, sections,  sizeof(int32_t) * QUANT_TENSOR_MROPE_SECTIONS);
    } else {
        memset(params + 11, 0,         sizeof(int32_t) * QUANT_TENSOR_MROPE_SECTIONS);
    }
    params[15] = 0; // n_offs, set via quant_tensor_rope_set_offset()

    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_ROPE;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct quant_tensor_tensor * quant_tensor_rope(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   n_dims,
        int                   mode) {
    return quant_tensor_rope_impl(
        ctx, a, b, NULL, n_dims, NULL, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, false
    );
}

struct quant_tensor_tensor * quant_tensor_rope_multi(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   sections[QUANT_TENSOR_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return quant_tensor_rope_impl(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, false
    );
}

struct quant_tensor_tensor * quant_tensor_rope_multi_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   sections[QUANT_TENSOR_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return quant_tensor_rope_impl(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, true
    );
}

struct quant_tensor_tensor * quant_tensor_rope_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   n_dims,
        int                   mode) {
    return quant_tensor_rope_impl(
        ctx, a, b, NULL, n_dims, NULL, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, true
    );
}

struct quant_tensor_tensor * quant_tensor_rope_ext(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return quant_tensor_rope_impl(
        ctx, a, b, c, n_dims, NULL, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, false
    );
}

struct quant_tensor_tensor * quant_tensor_rope_ext_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return quant_tensor_rope_impl(
        ctx, a, b, c, n_dims, NULL, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, true
    );
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_dim(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float quant_tensor_rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base));
}

void quant_tensor_rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, bool truncate, float dims[2]
) {
    // start and end correction dims
    float start = quant_tensor_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end   = quant_tensor_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = floorf(start);
        end   = ceilf(end);
    }
    dims[0] = MAX(0, start);
    dims[1] = MIN(n_dims - 1, end);
}

// quant_tensor_rope_back

struct quant_tensor_tensor * quant_tensor_rope_ext_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    struct quant_tensor_tensor * result = quant_tensor_rope_ext(
        ctx, a, b, c, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result->op = QUANT_TENSOR_OP_ROPE_BACK;
    return result;
}

struct quant_tensor_tensor * quant_tensor_rope_multi_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c,
        int                   n_dims,
        int                   sections[4],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    struct quant_tensor_tensor * result = quant_tensor_rope_multi(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result->op = QUANT_TENSOR_OP_ROPE_BACK;
    return result;
}

struct quant_tensor_tensor * quant_tensor_rope_set_offset(
        struct quant_tensor_tensor  * a,
        int                   n_offs) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_ROPE || a->op == QUANT_TENSOR_OP_ROPE_BACK);
    QUANT_TENSOR_ASSERT(n_offs >= 0);

    const int32_t mode = quant_tensor_get_op_params_i32(a, 2);
    QUANT_TENSOR_ASSERT(mode != QUANT_TENSOR_ROPE_TYPE_VISION);

    quant_tensor_set_op_params_i32(a, 15, n_offs);
    return a;
}

struct quant_tensor_tensor * quant_tensor_rope_set_truncate(
        struct quant_tensor_tensor * a,
        bool                 truncate) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_ROPE || a->op == QUANT_TENSOR_OP_ROPE_BACK);
    quant_tensor_set_op_params_i32(a, 3, !truncate);
    return a;
}

bool quant_tensor_rope_get_truncate(const struct quant_tensor_tensor * a) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_ROPE || a->op == QUANT_TENSOR_OP_ROPE_BACK);
    return quant_tensor_get_op_params_i32(a, 3) == 0;
}

static int64_t quant_tensor_calc_conv_output_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
}

// im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
// a: [OC，IC, KH, KW]
// b: [N, IC, IH, IW]
// result: [N, OH, OW, IC*KH*KW]
struct quant_tensor_tensor * quant_tensor_im2col(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1,
        bool                  is_2D,
        enum quant_tensor_type        dst_type) {
    if (is_2D) {
        QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[2]);
    } else {
        //QUANT_TENSOR_ASSERT(b->ne[1] % a->ne[1] == 0);
        QUANT_TENSOR_ASSERT(b->ne[1] == a->ne[1]);
        QUANT_TENSOR_ASSERT(b->ne[3] == 1);
    }

    const int64_t OH = is_2D ? quant_tensor_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1) : 0;
    const int64_t OW =         quant_tensor_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);

    QUANT_TENSOR_ASSERT((!is_2D || OH > 0) && "b too small compared to a");
    QUANT_TENSOR_ASSERT((OW > 0)           && "b too small compared to a");

    const int64_t ne[4] = {
        is_2D ? (a->ne[2] * a->ne[1] * a->ne[0]) : a->ne[1] * a->ne[0],
        OW,
        is_2D ? OH : b->ne[2],
        is_2D ?      b->ne[3] : 1,
    };

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, dst_type, 4, ne);
    int32_t params[] = { s0, s1, p0, p1, d0, d1, (is_2D ? 1 : 0) };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_IM2COL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_im2col_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int64_t             * ne,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1,
        bool                  is_2D) {
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);
    int32_t params[] = { s0, s1, p0, p1, d0, d1, (is_2D ? 1 : 0) };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_IM2COL_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_conv_1d

struct quant_tensor_tensor * quant_tensor_conv_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    struct quant_tensor_tensor * im2col = quant_tensor_im2col(ctx, a, b, s0, 0, p0, 0, d0, 0, false, a->type == QUANT_TENSOR_TYPE_BF16 ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16); // [N, OL, IC * K]

    struct quant_tensor_tensor * result =
        quant_tensor_mul_mat(ctx,
                quant_tensor_reshape_2d(ctx, im2col, im2col->ne[0], (im2col->ne[2] * im2col->ne[1])), // [N, OL, IC * K] => [N*OL, IC * K]
                quant_tensor_reshape_2d(ctx, a, (a->ne[0] * a->ne[1]), a->ne[2]));                    // [OC，IC, K] => [OC, IC * K]

    result = quant_tensor_reshape_3d(ctx, result, im2col->ne[1], im2col->ne[2], a->ne[2]); // [OC, N, OL]
    result = quant_tensor_cont(ctx, quant_tensor_permute(ctx, result, 0, 2, 1, 3));                // [N, OC, OL]

    return result;
}

// quant_tensor_conv_1d_ph

struct quant_tensor_tensor* quant_tensor_conv_1d_ph(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s,
        int                   d) {
    return quant_tensor_conv_1d(ctx, a, b, s, a->ne[0] / 2, d);
}

// quant_tensor_conv_1d_dw

struct quant_tensor_tensor * quant_tensor_conv_1d_dw(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    struct quant_tensor_tensor * new_b = quant_tensor_reshape_4d(ctx, b, b->ne[0], 1, b->ne[1], b->ne[2]);

    struct quant_tensor_tensor * im2col = quant_tensor_im2col(ctx, a, new_b, s0, 0, p0, 0, d0, 0, false, a->type == QUANT_TENSOR_TYPE_BF16 ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16);

    struct quant_tensor_tensor * result = quant_tensor_mul_mat(ctx, im2col, a);

    result = quant_tensor_reshape_3d(ctx, result, result->ne[0], result->ne[2], 1);

    return result;
}

// quant_tensor_conv_1d_dw_ph

struct quant_tensor_tensor * quant_tensor_conv_1d_dw_ph(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   d0) {
    return quant_tensor_conv_1d_dw(ctx, a, b, s0, a->ne[0] / 2, d0);
}

// quant_tensor_col2im_1d

struct quant_tensor_tensor * quant_tensor_col2im_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   s0,
        int                   oc,
        int                   p0) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(a));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32 || a->type == QUANT_TENSOR_TYPE_F16 || a->type == QUANT_TENSOR_TYPE_BF16);
    QUANT_TENSOR_ASSERT(s0 > 0);
    QUANT_TENSOR_ASSERT(oc > 0);
    QUANT_TENSOR_ASSERT(p0 >= 0);

    const int64_t K_OC = a->ne[0];
    const int64_t T_in = a->ne[1];
    const int64_t K = K_OC / oc;
    const int64_t T_out = (T_in - 1) * s0 + K - 2 * p0;

    QUANT_TENSOR_ASSERT(K_OC == K * oc);  // a->ne[0] must be a whole number of oc blocks
    QUANT_TENSOR_ASSERT(K > 0 && T_out > 0);

    const int64_t ne[4] = { T_out, oc, 1, 1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, a->type, 2, ne);

    int32_t params[] = { s0, (int32_t)oc, (int32_t)p0 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_COL2IM_1D;
    result->src[0] = a;

    return result;
}

// quant_tensor_conv_transpose_1d

static int64_t quant_tensor_calc_conv_transpose_1d_output_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins - 1) * s - 2 * p + d * (ks - 1) + 1;
}

QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_conv_transpose_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(b));
    QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[1]);
    QUANT_TENSOR_ASSERT(a->ne[3] == 1);

    QUANT_TENSOR_ASSERT(p0 == 0);
    QUANT_TENSOR_ASSERT(d0 == 1);

    const int64_t ne[4] = {
        quant_tensor_calc_conv_transpose_1d_output_size(b->ne[0], a->ne[0], s0, 0 /*p0*/, 1 /*d0*/),
        a->ne[1], b->ne[2], 1,
    };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    int32_t params[] = { s0, p0, d0 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_CONV_TRANSPOSE_1D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_conv_2d

// a: [OC，IC, KH, KW]
// b: [N, IC, IH, IW]
// result: [N, OC, OH, OW]
struct quant_tensor_tensor * quant_tensor_conv_2d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1) {
    struct quant_tensor_tensor * im2col = quant_tensor_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true, a->type == QUANT_TENSOR_TYPE_BF16 ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16); // [N, OH, OW, IC * KH * KW]

    struct quant_tensor_tensor * result =
        quant_tensor_mul_mat(ctx,
                quant_tensor_reshape_2d(ctx, im2col, im2col->ne[0],  im2col->ne[3] * im2col->ne[2] * im2col->ne[1]), // [N, OH, OW, IC * KH * KW] => [N*OH*OW, IC * KH * KW]
                quant_tensor_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2]),  a->ne[3]));                       // [OC，IC, KH, KW] => [OC, IC * KH * KW]

    result = quant_tensor_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], im2col->ne[3], a->ne[3]); // [OC, N, OH, OW]
    result = quant_tensor_cont(ctx, quant_tensor_permute(ctx, result, 0, 1, 3, 2)); // [N, OC, OH, OW]


    return result;
}

// a: [OC*IC, KD, KH, KW]
// b: [N*IC, ID, IH, IW]
// result: [N*OD, OH, OW, IC * KD * KH * KW]
struct quant_tensor_tensor * quant_tensor_im2col_3d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int64_t               IC,
        int                   s0, // stride width
        int                   s1, // stride height
        int                   s2, // stride depth
        int                   p0, // padding width
        int                   p1, // padding height
        int                   p2, // padding depth
        int                   d0, // dilation width
        int                   d1, // dilation height
        int                   d2, // dilation depth
        enum quant_tensor_type        dst_type) {
    const int64_t N = b->ne[3] / IC;
    const int64_t ID = b->ne[2];
    const int64_t IH = b->ne[1];
    const int64_t IW = b->ne[0];

    const int64_t OC = a->ne[3] / IC;
    UNUSED(OC);
    const int64_t KD = a->ne[2];
    const int64_t KH = a->ne[1];
    const int64_t KW = a->ne[0];
    const int64_t OD = quant_tensor_calc_conv_output_size(ID, KD, s2, p2, d2);
    const int64_t OH = quant_tensor_calc_conv_output_size(IH, KH, s1, p1, d1);
    const int64_t OW = quant_tensor_calc_conv_output_size(IW, KW, s0, p0, d0);

    QUANT_TENSOR_ASSERT((OD > 0)  && "b too small compared to a");
    QUANT_TENSOR_ASSERT((OH > 0)  && "b too small compared to a");
    QUANT_TENSOR_ASSERT((OW > 0)  && "b too small compared to a");


    const int64_t ne[4] = {KW*KH*KD*IC, OW, OH, OD*N};

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, dst_type, 4, ne);
    int32_t params[] = { s0, s1, s2, p0, p1, p2, d0, d1, d2, (int32_t)IC};
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_IM2COL_3D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// a: [OC*IC, KD, KH, KW]
// b: [N*IC, ID, IH, IW]
// result: [N*OC, OD, OH, OW]
struct quant_tensor_tensor * quant_tensor_conv_3d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int64_t               IC,
        int                   s0, // stride width
        int                   s1, // stride height
        int                   s2, // stride depth
        int                   p0, // padding width
        int                   p1, // padding height
        int                   p2, // padding depth
        int                   d0, // dilation width
        int                   d1, // dilation height
        int                   d2  // dilation depth
        ) {
    struct quant_tensor_tensor * im2col = quant_tensor_im2col_3d(ctx, a, b, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, a->type == QUANT_TENSOR_TYPE_BF16 ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16); // [N*OD, OH, OW, IC * KD * KH * KW]

    int64_t OC = a->ne[3] / IC;
    int64_t N = b->ne[3] / IC;
    struct quant_tensor_tensor * result =
        quant_tensor_mul_mat(ctx,
                quant_tensor_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]), // [N*OD, OH, OW, IC * KD * KH * KW] => [N*OD*OH*OW, IC * KD * KH * KW]
                quant_tensor_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2] * IC), OC));                          // [OC*IC, KD, KH, KW] => [OC, IC * KD * KH * KW]

    int64_t OD = im2col->ne[3] / N;
    result = quant_tensor_reshape_4d(ctx, result, im2col->ne[1]*im2col->ne[2], OD, N, OC); // [OC, N*OD*OH*OW] => [OC, N, OD, OH*OW]
    result = quant_tensor_cont(ctx, quant_tensor_permute(ctx, result, 0, 1, 3, 2)); // [N, OC, OD, OH*OW]
    result = quant_tensor_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], OD, OC * N); // [N*OC, OD, OH, OW]

    return result;
}

// quant_tensor_conv_2d_sk_p0

struct quant_tensor_tensor * quant_tensor_conv_2d_sk_p0(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_conv_2d(ctx, a, b, a->ne[0], a->ne[1], 0, 0, 1, 1);
}

// quant_tensor_conv_2d_s1_ph

struct quant_tensor_tensor * quant_tensor_conv_2d_s1_ph(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    return quant_tensor_conv_2d(ctx, a, b, 1, 1, a->ne[0] / 2, a->ne[1] / 2, 1, 1);
}

// quant_tensor_conv_2d_dw

struct quant_tensor_tensor * quant_tensor_conv_2d_dw(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1) {
    struct quant_tensor_tensor * new_a = quant_tensor_reshape_4d(ctx, a, a->ne[0], a->ne[1], 1, a->ne[2] * a->ne[3]);
    struct quant_tensor_tensor * im2col = quant_tensor_im2col(ctx, new_a,
                                        quant_tensor_reshape_4d(ctx, b, b->ne[0], b->ne[1], 1, b->ne[2] * b->ne[3]),
                                        s0, s1, p0, p1, d0, d1, true, a->type == QUANT_TENSOR_TYPE_BF16 ? QUANT_TENSOR_TYPE_F32 : QUANT_TENSOR_TYPE_F16); // [N * IC, OH, OW, KH * KW]
    struct quant_tensor_tensor * new_b = quant_tensor_reshape_4d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1], b->ne[2], b->ne[3]); // [N * IC, OH, OW, KH * KW] => [N, IC, OH * OW, KH * KW]

    new_a = quant_tensor_reshape_4d(ctx, new_a, (new_a->ne[0] * new_a->ne[1]), new_a->ne[2],  new_a->ne[3], 1);                       // [OC，1, KH, KW] => [1, OC, 1, KH * KW]
    struct quant_tensor_tensor * result = quant_tensor_mul_mat(ctx, new_a, new_b);
    result = quant_tensor_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], b->ne[2], b->ne[3]); // [N, OC, OH, OW]

    return result;
}

// quant_tensor_conv_2d_dw_direct

struct quant_tensor_tensor * quant_tensor_conv_2d_dw_direct(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   stride0,
        int                   stride1,
        int                   pad0,
        int                   pad1,
        int                   dilation0,
        int                   dilation1) {
    QUANT_TENSOR_ASSERT(a->ne[2] == 1);
    QUANT_TENSOR_ASSERT(a->ne[3] == b->ne[2]);
    int64_t ne[4];
    ne[0] = quant_tensor_calc_conv_output_size(b->ne[0], a->ne[0], stride0, pad0, dilation0);
    ne[1] = quant_tensor_calc_conv_output_size(b->ne[1], a->ne[1], stride1, pad1, dilation1);
    ne[2] = b->ne[2];
    ne[3] = b->ne[3];

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, b->type, 4, ne);

    if (quant_tensor_is_contiguous_channels(b)) {
        // Result will be permuted the same way as input (CWHN order)
        const int64_t type_size = quant_tensor_type_size(result->type);
        QUANT_TENSOR_ASSERT(quant_tensor_blck_size(result->type) == 1);
        result->nb[0] = result->ne[2] * type_size;
        result->nb[1] = result->ne[0] * result->nb[0];
        result->nb[2] = type_size;
    }

    int32_t params[] = { stride0, stride1, pad0, pad1, dilation0, dilation1 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_CONV_2D_DW;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}

// quant_tensor_conv_2d_direct

struct quant_tensor_tensor * quant_tensor_conv_2d_direct(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
        struct quant_tensor_tensor  * b,   // input data [W, H, C, N]
        int                   s0,  // stride dimension 0
        int                   s1,  // stride dimension 1
        int                   p0,  // padding dimension 0
        int                   p1,  // padding dimension 1
        int                   d0,  // dilation dimension 0
        int                   d1) {// dilation dimension 1

    QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[2]);
    //QUANT_TENSOR_ASSERT(a->type == b->type);

    int64_t ne[4];
    ne[0] = quant_tensor_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);
    ne[1] = quant_tensor_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1);
    ne[2] = a->ne[3];
    ne[3] = b->ne[3];

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, b->type, 4, ne);

    quant_tensor_set_op_params_i32(result, 0, s0);
    quant_tensor_set_op_params_i32(result, 1, s1);
    quant_tensor_set_op_params_i32(result, 2, p0);
    quant_tensor_set_op_params_i32(result, 3, p1);
    quant_tensor_set_op_params_i32(result, 4, d0);
    quant_tensor_set_op_params_i32(result, 5, d1);

    result->op = QUANT_TENSOR_OP_CONV_2D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_conv_3d_direct

struct quant_tensor_tensor * quant_tensor_conv_3d_direct(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   s0,
        int                   s1,
        int                   s2,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   d0,
        int                   d1,
        int                   d2,
        int                   c,
        int                   n,
        int                   oc) {

    QUANT_TENSOR_ASSERT(a->ne[3] == (int64_t) c * oc);
    QUANT_TENSOR_ASSERT(b->ne[3] == (int64_t) c * n);

    int64_t ne[4];
    ne[0] = quant_tensor_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);
    ne[1] = quant_tensor_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1);
    ne[2] = quant_tensor_calc_conv_output_size(b->ne[2], a->ne[2], s2, p2, d2);
    ne[3] = (int64_t) oc * n;

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    quant_tensor_set_op_params_i32(result, 0,  s0);
    quant_tensor_set_op_params_i32(result, 1,  s1);
    quant_tensor_set_op_params_i32(result, 2,  s2);
    quant_tensor_set_op_params_i32(result, 3,  p0);
    quant_tensor_set_op_params_i32(result, 4,  p1);
    quant_tensor_set_op_params_i32(result, 5,  p2);
    quant_tensor_set_op_params_i32(result, 6,  d0);
    quant_tensor_set_op_params_i32(result, 7,  d1);
    quant_tensor_set_op_params_i32(result, 8,  d2);
    quant_tensor_set_op_params_i32(result, 9,  c);
    quant_tensor_set_op_params_i32(result, 10, n);
    quant_tensor_set_op_params_i32(result, 11, oc);

    result->op = QUANT_TENSOR_OP_CONV_3D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_conv_transpose_2d_p0

static int64_t quant_tensor_calc_conv_transpose_output_size(int64_t ins, int64_t ks, int s, int p) {
    return (ins - 1) * s - 2 * p + ks;
}

struct quant_tensor_tensor * quant_tensor_conv_transpose_2d_p0(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        int                   stride) {
    QUANT_TENSOR_ASSERT(a->ne[3] == b->ne[2]);

    const int64_t ne[4] = {
        quant_tensor_calc_conv_transpose_output_size(b->ne[0], a->ne[0], stride, 0 /*p0*/),
        quant_tensor_calc_conv_transpose_output_size(b->ne[1], a->ne[1], stride, 0 /*p1*/),
        a->ne[2], b->ne[3],
    };

    struct quant_tensor_tensor* result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    quant_tensor_set_op_params_i32(result, 0, stride);

    result->op     = QUANT_TENSOR_OP_CONV_TRANSPOSE_2D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_pool_*

static int64_t quant_tensor_calc_pool_output_size(int64_t ins, int ks, int s, float p) {
    return (ins + 2 * p - ks) / s + 1;
}

// quant_tensor_pool_1d

struct quant_tensor_tensor * quant_tensor_pool_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum quant_tensor_op_pool     op,
        int                   k0,
        int                   s0,
        int                   p0) {
    const int64_t ne[4] = {
        quant_tensor_calc_pool_output_size(a->ne[0], k0, s0, p0),
        a->ne[1],
        a->ne[2],
        a->ne[3],
    };
    QUANT_TENSOR_ASSERT(ne[0] > 0);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    int32_t params[] = { op, k0, s0, p0 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_POOL_1D;
    result->src[0] = a;

    return result;
}

// quant_tensor_pool_2d

struct quant_tensor_tensor * quant_tensor_pool_2d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum quant_tensor_op_pool     op,
        int                   k0,
        int                   k1,
        int                   s0,
        int                   s1,
        float                 p0,
        float                 p1) {
    struct quant_tensor_tensor * result;
    const int64_t ne[4] = {
        quant_tensor_calc_pool_output_size(a->ne[0], k0, s0, p0),
        quant_tensor_calc_pool_output_size(a->ne[1], k1, s1, p1),
        a->ne[2],
        a->ne[3],
    };
    QUANT_TENSOR_ASSERT(ne[0] > 0);
    QUANT_TENSOR_ASSERT(ne[1] > 0);

    result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    int32_t params[] = { op, k0, k1, s0, s1, p0, p1 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_POOL_2D;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_pool_2d_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * af,
        enum quant_tensor_op_pool     op,
        int                   k0,
        int                   k1,
        int                   s0,
        int                   s1,
        float                 p0,
        float                 p1) {
    struct quant_tensor_tensor * result;
    result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, af->ne);

    int32_t params[] = { op, k0, k1, s0, s1, p0, p1 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_POOL_2D_BACK;
    result->src[0] = a;
    result->src[1] = af;

    return result;
}

// quant_tensor_upscale / quant_tensor_interpolate

static struct quant_tensor_tensor * quant_tensor_interpolate_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        uint32_t              mode) {
    QUANT_TENSOR_ASSERT((mode & 0xFF) < QUANT_TENSOR_SCALE_MODE_COUNT);
    // Antialias is implemented for bilinear and bicubic on the CPU backend;
    // nearest has no antialias filter (PyTorch semantics) and stays rejected.
    QUANT_TENSOR_ASSERT(!(mode & QUANT_TENSOR_SCALE_FLAG_ANTIALIAS) || (mode & 0xFF) != QUANT_TENSOR_SCALE_MODE_NEAREST);
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);

    quant_tensor_set_op_params_i32(result, 0, (int32_t)mode);

    result->op     = QUANT_TENSOR_OP_UPSCALE;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_upscale(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   scale_factor,
        enum quant_tensor_scale_mode  mode) {
    QUANT_TENSOR_ASSERT(scale_factor > 1);
    return quant_tensor_interpolate_impl(ctx, a, a->ne[0] * scale_factor, a->ne[1] * scale_factor, a->ne[2], a->ne[3], mode);
}

struct quant_tensor_tensor * quant_tensor_interpolate(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        uint32_t              mode) {
    return quant_tensor_interpolate_impl(ctx, a, ne0, ne1, ne2, ne3, mode);
}

// quant_tensor_pad

struct quant_tensor_tensor * quant_tensor_pad(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   p3) {
    return quant_tensor_pad_ext(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

// quant_tensor_pad_circular

struct quant_tensor_tensor * quant_tensor_pad_circular(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   p3) {
    return quant_tensor_pad_ext_circular(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

struct quant_tensor_tensor * quant_tensor_pad_ext(
            struct quant_tensor_context * ctx,
            struct quant_tensor_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            ) {
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, a->type,
            a->ne[0] + lp0 + rp0,
            a->ne[1] + lp1 + rp1,
            a->ne[2] + lp2 + rp2,
            a->ne[3] + lp3 + rp3);

    quant_tensor_set_op_params_i32(result, 0, lp0);
    quant_tensor_set_op_params_i32(result, 1, rp0);
    quant_tensor_set_op_params_i32(result, 2, lp1);
    quant_tensor_set_op_params_i32(result, 3, rp1);
    quant_tensor_set_op_params_i32(result, 4, lp2);
    quant_tensor_set_op_params_i32(result, 5, rp2);
    quant_tensor_set_op_params_i32(result, 6, lp3);
    quant_tensor_set_op_params_i32(result, 7, rp3);
    quant_tensor_set_op_params_i32(result, 8, 0); // not circular by default


    result->op     = QUANT_TENSOR_OP_PAD;
    result->src[0] = a;

    return result;
}

// quant_tensor_pad_ext_circular

struct quant_tensor_tensor * quant_tensor_pad_ext_circular(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                  lp0,
        int                  rp0,
        int                  lp1,
        int                  rp1,
        int                  lp2,
        int                  rp2,
        int                  lp3,
        int                  rp3
        ) {
    struct quant_tensor_tensor * result = quant_tensor_pad_ext(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
    quant_tensor_set_op_params_i32(result, 8, 1); // circular
    return result;
}

// quant_tensor_pad_reflect_1d

struct quant_tensor_tensor * quant_tensor_pad_reflect_1d(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   p0,
        int                   p1) {
    QUANT_TENSOR_ASSERT(p0 >= 0);
    QUANT_TENSOR_ASSERT(p1 >= 0);

    QUANT_TENSOR_ASSERT(p0 < a->ne[0]); // padding length on each size must be less than the
    QUANT_TENSOR_ASSERT(p1 < a->ne[0]); // existing length of the dimension being padded

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, a->type,
            a->ne[0] + p0 + p1,
            a->ne[1],
            a->ne[2],
            a->ne[3]);

    int32_t params[] = { p0, p1 };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_PAD_REFLECT_1D;
    result->src[0] = a;

    return result;
}

// quant_tensor_roll

struct quant_tensor_tensor * quant_tensor_roll(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   shift0,
        int                   shift1,
        int                   shift2,
        int                   shift3) {
    QUANT_TENSOR_ASSERT(a->nb[0] == quant_tensor_type_size(a->type));
    QUANT_TENSOR_ASSERT(shift0 > -a->ne[0] && shift0 < a->ne[0]);
    QUANT_TENSOR_ASSERT(shift1 > -a->ne[1] && shift1 < a->ne[1]);
    QUANT_TENSOR_ASSERT(shift2 > -a->ne[2] && shift2 < a->ne[2]);
    QUANT_TENSOR_ASSERT(shift3 > -a->ne[3] && shift3 < a->ne[3]);

    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_i32(result, 0, shift0);
    quant_tensor_set_op_params_i32(result, 1, shift1);
    quant_tensor_set_op_params_i32(result, 2, shift2);
    quant_tensor_set_op_params_i32(result, 3, shift3);

    result->op     = QUANT_TENSOR_OP_ROLL;
    result->src[0] = a;

    return result;
}

// quant_tensor_timestep_embedding

struct quant_tensor_tensor * quant_tensor_timestep_embedding(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * timesteps,
        int                   dim,
        int                   max_period) {

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, dim, timesteps->ne[0]);

    quant_tensor_set_op_params_i32(result, 0, dim);
    quant_tensor_set_op_params_i32(result, 1, max_period);

    result->op     = QUANT_TENSOR_OP_TIMESTEP_EMBEDDING;
    result->src[0] = timesteps;

    return result;
}

// quant_tensor_tri

struct quant_tensor_tensor * quant_tensor_tri(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    enum quant_tensor_tri_type    type) {
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32 || a->type == QUANT_TENSOR_TYPE_F16 || a->type == QUANT_TENSOR_TYPE_BF16);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(a->ne[0] == a->ne[1]);

    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_i32(result, 0, type);

    result->op = QUANT_TENSOR_OP_TRI;
    result->src[0] = a;

    return result;
}

// quant_tensor_fill

static struct quant_tensor_tensor * quant_tensor_fill_impl(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    float                 c,
    bool                  inplace) {
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32 || a->type == QUANT_TENSOR_TYPE_F16);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_f32(result, 0, c);

    result->op = QUANT_TENSOR_OP_FILL;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_fill(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    float                 c) {
    return quant_tensor_fill_impl(ctx, a, c, false);
}

struct quant_tensor_tensor * quant_tensor_fill_inplace(
    struct quant_tensor_context * ctx,
    struct quant_tensor_tensor  * a,
    float                 c) {
    return quant_tensor_fill_impl(ctx, a, c, true);
}

// quant_tensor_argsort

struct quant_tensor_tensor * quant_tensor_argsort(
        struct quant_tensor_context  * ctx,
        struct quant_tensor_tensor   * a,
        enum quant_tensor_sort_order   order) {
    QUANT_TENSOR_ASSERT(a->ne[0] <= INT32_MAX);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_I32, QUANT_TENSOR_MAX_DIMS, a->ne);

    quant_tensor_set_op_params_i32(result, 0, (int32_t) order);

    result->op     = QUANT_TENSOR_OP_ARGSORT;
    result->src[0] = a;

    return result;
}

// quant_tensor_argsort_top_k

struct quant_tensor_tensor * quant_tensor_argsort_top_k(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   k) {
    QUANT_TENSOR_ASSERT(a->ne[0] >= k);

    struct quant_tensor_tensor * result = quant_tensor_argsort(ctx, a, QUANT_TENSOR_SORT_ORDER_DESC);

    result = quant_tensor_view_4d(ctx, result,
                k, result->ne[1], result->ne[2], result->ne[3],
                   result->nb[1], result->nb[2], result->nb[3],
                0);

    return result;
}

// quant_tensor_top_k

struct quant_tensor_tensor * quant_tensor_top_k(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   k) {
    QUANT_TENSOR_ASSERT(a->ne[0] >= k);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, QUANT_TENSOR_TYPE_I32, k, a->ne[1], a->ne[2], a->ne[3]);

    result->op     = QUANT_TENSOR_OP_TOP_K;
    result->src[0] = a;

    return result;
}

// quant_tensor_arange

struct quant_tensor_tensor * quant_tensor_arange(
        struct quant_tensor_context * ctx,
        float                 start,
        float                 stop,
        float                 step) {
    QUANT_TENSOR_ASSERT(stop > start);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, steps);

    quant_tensor_set_op_params_f32(result, 0, start);
    quant_tensor_set_op_params_f32(result, 1, stop);
    quant_tensor_set_op_params_f32(result, 2, step);

    result->op = QUANT_TENSOR_OP_ARANGE;

    return result;
}

// quant_tensor_flash_attn_ext

static struct quant_tensor_tensor * quant_tensor_flash_attn_ext_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * mask,
        struct quant_tensor_tensor  * kv_rows,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    QUANT_TENSOR_ASSERT(quant_tensor_can_mul_mat(k, q));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(q));
    QUANT_TENSOR_ASSERT(q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0);
    // QT-TRACKED: check if vT can be multiplied by (k*qT)

    if (kv_rows) {
        // k and v are shared by all q slices, kv_rows picks the rows of each slice
        QUANT_TENSOR_ASSERT(mask && mask->ne[0] == kv_rows->ne[0]);
        QUANT_TENSOR_ASSERT(kv_rows->type == QUANT_TENSOR_TYPE_I32 && quant_tensor_is_contiguous(kv_rows));
        QUANT_TENSOR_ASSERT(kv_rows->ne[1] == q->ne[3] && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1);
        QUANT_TENSOR_ASSERT(k->ne[3] == 1);
        QUANT_TENSOR_ASSERT(v->ne[3] == 1);
    } else {
        QUANT_TENSOR_ASSERT(q->ne[3] == k->ne[3]);
        QUANT_TENSOR_ASSERT(q->ne[3] == v->ne[3]);
    }

    if (mask) {
        QUANT_TENSOR_ASSERT(mask->type == QUANT_TENSOR_TYPE_F16);
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(mask));
        //QUANT_TENSOR_ASSERT(quant_tensor_can_repeat_rows(mask, qk));

        QUANT_TENSOR_ASSERT(q->ne[2] % mask->ne[2] == 0);
        QUANT_TENSOR_ASSERT(q->ne[3] % mask->ne[3] == 0);
    }

    if (max_bias > 0.0f) {
        QUANT_TENSOR_ASSERT(mask);
    }

    // permute(0, 2, 1, 3)
    int64_t ne[4] = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    float params[] = { scale, max_bias, logit_softcap };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_FLASH_ATTN_EXT;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = mask;
    result->src[5] = kv_rows;

    return result;
}

struct quant_tensor_tensor * quant_tensor_flash_attn_ext(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * mask,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    return quant_tensor_flash_attn_ext_impl(ctx, q, k, v, mask, NULL, scale, max_bias, logit_softcap);
}

struct quant_tensor_tensor * quant_tensor_flash_attn_ext_rows(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * mask,
        struct quant_tensor_tensor  * kv_rows,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    return quant_tensor_flash_attn_ext_impl(ctx, q, k, v, mask, kv_rows, scale, max_bias, logit_softcap);
}


enum quant_tensor_prec quant_tensor_flash_attn_ext_get_prec(
        const struct quant_tensor_tensor * a) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    const int32_t prec_i32 = quant_tensor_get_op_params_i32(a, 3);

    return (enum quant_tensor_prec) prec_i32;
}

void quant_tensor_flash_attn_ext_set_n_kv_max(
        struct quant_tensor_tensor * a,
        int32_t              n_kv_max) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    QUANT_TENSOR_ASSERT(n_kv_max >= 0);

    quant_tensor_set_op_params_i32(a, 4, n_kv_max);
}

void quant_tensor_flash_attn_ext_set_sinks(
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * sinks) {
    if (!sinks) {
        a->src[4] = NULL;
        return;
    }

    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    QUANT_TENSOR_ASSERT(a->src[0]->ne[2] == sinks->ne[0]);
    QUANT_TENSOR_ASSERT(sinks->type == QUANT_TENSOR_TYPE_F32);

    a->src[4] = sinks;
}

// deprecated
void quant_tensor_flash_attn_ext_add_sinks(
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * sinks) {
    quant_tensor_flash_attn_ext_set_sinks(a, sinks);
}

// deprecated
bool quant_tensor_flash_attn_ext_has_indexed_bias(const struct quant_tensor_tensor * a) {
    return quant_tensor_flash_attn_ext_bias_is_indexed(a);
}

static bool quant_tensor_flash_attn_ext_set_bias_validate(const struct quant_tensor_tensor * a) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);

    if (!quant_tensor_flash_attn_ext_has_bias(a)) {
        return a->src[7] == NULL;
    }

    const struct quant_tensor_tensor * q         = a->src[0];
    const struct quant_tensor_tensor * k         = a->src[1];
    const struct quant_tensor_tensor * mask      = a->src[3];
    const struct quant_tensor_tensor * rows      = a->src[5];
    const struct quant_tensor_tensor * bias      = a->src[6];
    const struct quant_tensor_tensor * bias_idxs = a->src[7];

    if (!q || !k || !a->src[2] || !mask) {
        return false;
    }
    if (mask->type != QUANT_TENSOR_TYPE_F16 || !quant_tensor_is_contiguous(mask)) {
        return false;
    }
    if (mask->ne[0] != (rows ? rows->ne[0] : k->ne[1]) || mask->ne[1] != q->ne[1]) {
        return false;
    }
    if (mask->ne[2] != 1 || mask->ne[3] != q->ne[3]) {
        return false;
    }
    if (rows && (rows->type != QUANT_TENSOR_TYPE_I32 || !quant_tensor_is_contiguous(rows) ||
                !quant_tensor_is_matrix(rows) || rows->ne[1] != q->ne[3])) {
        return false;
    }
    if (bias->type != QUANT_TENSOR_TYPE_F32 || !quant_tensor_is_contiguous(bias)) {
        return false;
    }

    if (bias->ne[0] == 0 || bias->ne[1] != q->ne[2] || bias->ne[3] != 1) {
        return false;
    }
    if (q->ne[1] != 0 && q->ne[3] > INT64_MAX/q->ne[1]) {
        return false;
    }
    if (bias->ne[2] != q->ne[1]*q->ne[3]) {
        return false;
    }
    if (!bias_idxs) {
        // Dense bias: one bin per KV position (identity bins in kernels);
        // bins live in ne[0], ne[2] is the flattened q dim checked above.
        return bias->ne[0] == mask->ne[0];
    }
    if (bias_idxs->type != QUANT_TENSOR_TYPE_I32 || !quant_tensor_is_contiguous(bias_idxs) || !quant_tensor_is_matrix(bias_idxs)) {
        return false;
    }
    if (bias_idxs->ne[0] != mask->ne[0] || bias_idxs->ne[1] != bias->ne[2]) {
        return false;
    }
    return true;
}

void quant_tensor_flash_attn_ext_set_bias(
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * bias,
        struct quant_tensor_tensor * bias_idxs) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    a->src[6] = bias;
    a->src[7] = bias_idxs;
    QUANT_TENSOR_ASSERT(quant_tensor_flash_attn_ext_set_bias_validate(a));
}

// deprecated
void quant_tensor_flash_attn_ext_add_indexed_bias(
        struct quant_tensor_tensor * a,
        struct quant_tensor_tensor * bias,
        struct quant_tensor_tensor * bias_idxs) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_FLASH_ATTN_EXT);
    QUANT_TENSOR_ASSERT((bias == NULL) == (bias_idxs == NULL));
    quant_tensor_flash_attn_ext_set_bias(a, bias, bias_idxs);
}

// quant_tensor_flash_attn_back

struct quant_tensor_tensor * quant_tensor_flash_attn_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * d,
        bool                  masked) {
    QUANT_TENSOR_ABORT("quant_tensor_flash_attn_back is QT-UNSUPPORTED-VARIANT: use quant_tensor_flash_attn_ext() instead");

    QUANT_TENSOR_ASSERT(quant_tensor_can_mul_mat(k, q));
    // QT-TRACKED: check if vT can be multiplied by (k*qT)

    // d shape [D,N,ne2,ne3]
    // q shape [D,N,ne2,ne3]
    // k shape [D,M,kvne2,ne3]
    // v shape [M,D,kvne2,ne3]

    const int64_t     D = q->ne[0];
    const int64_t     N = q->ne[1];
    const int64_t     M = k->ne[1];
    const int64_t   ne2 = q->ne[2];
    const int64_t   ne3 = q->ne[3];
    const int64_t kvne2 = k->ne[2];

    QUANT_TENSOR_ASSERT(k->ne[0] == D);
    QUANT_TENSOR_ASSERT(v->ne[0] == M);
    QUANT_TENSOR_ASSERT(v->ne[1] == D);
    QUANT_TENSOR_ASSERT(d->ne[0] == D);
    QUANT_TENSOR_ASSERT(d->ne[1] == N);
    QUANT_TENSOR_ASSERT(k->ne[2] == kvne2);
    QUANT_TENSOR_ASSERT(k->ne[3] == ne3);
    QUANT_TENSOR_ASSERT(v->ne[2] == kvne2);
    QUANT_TENSOR_ASSERT(v->ne[3] == ne3);
    QUANT_TENSOR_ASSERT(d->ne[2] == ne2);
    QUANT_TENSOR_ASSERT(d->ne[3] == ne3);

    QUANT_TENSOR_ASSERT(ne2 % kvne2 == 0);

    // store gradients of q, k and v as continuous tensors concatenated in result.
    // note: v and gradv are actually transposed, i.e. v->ne[0] != D.
    const int64_t elem_q = quant_tensor_nelements(q);
    const int64_t elem_k = quant_tensor_nelements(k);
    const int64_t elem_v = quant_tensor_nelements(v);

    enum quant_tensor_type result_type = QUANT_TENSOR_TYPE_F32;
    QUANT_TENSOR_ASSERT(quant_tensor_blck_size(result_type) == 1);
    const size_t tsize = quant_tensor_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + QUANT_TENSOR_PAD(elem_q * tsize, QUANT_TENSOR_MEM_ALIGN);
    const size_t offs_v = offs_k + QUANT_TENSOR_PAD(elem_k * tsize, QUANT_TENSOR_MEM_ALIGN);
    const size_t end    = offs_v + QUANT_TENSOR_PAD(elem_v * tsize, QUANT_TENSOR_MEM_ALIGN);

    const size_t nelements = (end + tsize - 1)/tsize;

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, nelements);

    int32_t masked_i = masked ? 1 : 0;
    quant_tensor_set_op_params(result, &masked_i, sizeof(masked_i));

    result->op     = QUANT_TENSOR_OP_FLASH_ATTN_BACK;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = d;

    return result;
}

// quant_tensor_ssm_conv

struct quant_tensor_tensor * quant_tensor_ssm_conv(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * sx,
        struct quant_tensor_tensor  * c) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_3d(sx));
    QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(c));

    const int64_t d_conv  = c->ne[0];
    const int64_t d_inner = c->ne[1];
    const int64_t n_t     = sx->ne[0] - d_conv + 1; // tokens per sequence
    const int64_t n_s     = sx->ne[2];

    QUANT_TENSOR_ASSERT(sx->ne[0] == d_conv - 1 + n_t);
    QUANT_TENSOR_ASSERT(sx->ne[1] == d_inner);
    QUANT_TENSOR_ASSERT(n_t >= 0);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_3d(ctx, QUANT_TENSOR_TYPE_F32, d_inner, n_t, n_s);

    // Dilation defaults to 1 when unset (stride-1 behaviour); set via
    // quant_tensor_ssm_conv_set_dilation() for dilated taps.
    quant_tensor_set_op_params_i32(result, 0, 1);

    result->op     = QUANT_TENSOR_OP_SSM_CONV;
    result->src[0] = sx;
    result->src[1] = c;

    return result;
}

void quant_tensor_ssm_conv_set_dilation(
        struct quant_tensor_tensor  * a,
        int32_t               dilation) {
    QUANT_TENSOR_ASSERT(a->op == QUANT_TENSOR_OP_SSM_CONV);
    QUANT_TENSOR_ASSERT(dilation >= 1);
    // The output was allocated by the builder assuming dilation 1; recompute
    // its token count for the dilated span so kernel/builder shapes agree.
    const struct quant_tensor_tensor * sx = a->src[0];
    const struct quant_tensor_tensor * c  = a->src[1];
    const int64_t n_t = sx->ne[0] - (c->ne[0] - 1) * dilation;
    QUANT_TENSOR_ASSERT(n_t >= 0);
    a->ne[1] = n_t;
    if (quant_tensor_is_contiguous(a)) {
        a->nb[1] = a->nb[0] * (uint64_t) a->ne[0];
        a->nb[2] = a->nb[1] * (uint64_t) a->ne[1];
        a->nb[3] = a->nb[2] * (uint64_t) a->ne[2];
    }
    quant_tensor_set_op_params_i32(a, 0, dilation);
}

// quant_tensor_ssm_scan

struct quant_tensor_tensor * quant_tensor_ssm_scan(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * s,
        struct quant_tensor_tensor  * x,
        struct quant_tensor_tensor  * dt,
        struct quant_tensor_tensor  * A,
        struct quant_tensor_tensor  * B,
        struct quant_tensor_tensor  * C,
        struct quant_tensor_tensor  * ids,
        int64_t               K) {
    QUANT_TENSOR_ASSERT(K >= 1);
    QUANT_TENSOR_ASSERT(K <= INT32_MAX);
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(s));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(dt));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(A));
    QUANT_TENSOR_ASSERT(x->nb[0] == quant_tensor_type_size(x->type));
    QUANT_TENSOR_ASSERT(B->nb[0] == quant_tensor_type_size(B->type));
    QUANT_TENSOR_ASSERT(C->nb[0] == quant_tensor_type_size(C->type));
    QUANT_TENSOR_ASSERT(x->nb[1] == x->ne[0]*x->nb[0]);
    QUANT_TENSOR_ASSERT(B->nb[1] == B->ne[0]*B->nb[0]);
    QUANT_TENSOR_ASSERT(C->nb[1] == C->ne[0]*C->nb[0]);
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(B, C));
    QUANT_TENSOR_ASSERT(ids->type == QUANT_TENSOR_TYPE_I32);

    {
        const int64_t d_state      = s->ne[0];
        const int64_t head_dim     = x->ne[0];
        const int64_t n_head       = x->ne[1];
        const int64_t n_seq_tokens = x->ne[2];
        const int64_t n_seqs       = x->ne[3];

        QUANT_TENSOR_ASSERT(dt->ne[0] == n_head);
        QUANT_TENSOR_ASSERT(dt->ne[1] == n_seq_tokens);
        QUANT_TENSOR_ASSERT(dt->ne[2] == n_seqs);
        QUANT_TENSOR_ASSERT(quant_tensor_is_3d(dt));
        QUANT_TENSOR_ASSERT(s->ne[1] == head_dim);
        QUANT_TENSOR_ASSERT(s->ne[2] == n_head);
        QUANT_TENSOR_ASSERT(B->ne[0] == d_state);
        QUANT_TENSOR_ASSERT(B->ne[2] == n_seq_tokens);
        QUANT_TENSOR_ASSERT(B->ne[3] == n_seqs);
        QUANT_TENSOR_ASSERT(ids->ne[0] == n_seqs);
        QUANT_TENSOR_ASSERT(quant_tensor_is_vector(ids));
        QUANT_TENSOR_ASSERT(A->ne[1] == n_head);
        QUANT_TENSOR_ASSERT(quant_tensor_is_matrix(A));

        if (A->ne[0] != 1) {
            // Mamba-1 has more granular decay factors
            QUANT_TENSOR_ASSERT(A->ne[0] == d_state);
            QUANT_TENSOR_ASSERT(K == 1);
        }
    }

    // concatenated y + ssm_states
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, quant_tensor_nelements(x) + K*s->ne[0]*s->ne[1]*s->ne[2]*ids->ne[0]);

    result->op   = QUANT_TENSOR_OP_SSM_SCAN;
    result->src[0] = s;
    result->src[1] = x;
    result->src[2] = dt;
    result->src[3] = A;
    result->src[4] = B;
    result->src[5] = C;
    result->src[6] = ids;

    quant_tensor_set_op_params_i32(result, 0, (int32_t) K);

    return result;
}

// quant_tensor_win_part

struct quant_tensor_tensor * quant_tensor_win_part(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   w) {
    QUANT_TENSOR_ASSERT(a->ne[3] == 1);
    QUANT_TENSOR_ASSERT(a->type  == QUANT_TENSOR_TYPE_F32);

    // padding
    const int px = (w - a->ne[1]%w)%w;
    const int py = (w - a->ne[2]%w)%w;

    const int npx = (px + a->ne[1])/w;
    const int npy = (py + a->ne[2])/w;
    const int np  = npx*npy;

    const int64_t ne[4] = { a->ne[0], w, w, np, };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    int32_t params[] = { npx, npy, w };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_WIN_PART;
    result->src[0] = a;

    return result;
}

// quant_tensor_win_unpart

struct quant_tensor_tensor * quant_tensor_win_unpart(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   w0,
        int                   h0,
        int                   w) {
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32);

    const int64_t ne[4] = { a->ne[0], w0, h0, 1, };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 3, ne);

    int32_t params[] = { w };
    quant_tensor_set_op_params(result, params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_WIN_UNPART;
    result->src[0] = a;

    return result;
}

// quant_tensor_get_rel_pos

struct quant_tensor_tensor * quant_tensor_get_rel_pos(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int                   qh,
        int                   kh) {
    QUANT_TENSOR_ASSERT(qh == kh);
    QUANT_TENSOR_ASSERT(2*MAX(qh, kh) - 1 == a->ne[1]);

    const int64_t ne[4] = { a->ne[0], kh, qh, 1, };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F16, 3, ne);

    result->op     = QUANT_TENSOR_OP_GET_REL_POS;
    result->src[0] = a;

    return result;
}

// quant_tensor_add_rel_pos

static struct quant_tensor_tensor * quant_tensor_add_rel_pos_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * pw,
        struct quant_tensor_tensor  * ph,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(pw, ph));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(pw));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(ph));
    QUANT_TENSOR_ASSERT(ph->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(pw->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(pw->ne[3] == a->ne[2]);
    QUANT_TENSOR_ASSERT(pw->ne[0]*pw->ne[0] == a->ne[0]);
    QUANT_TENSOR_ASSERT(pw->ne[1]*pw->ne[2] == a->ne[1]);

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);
    quant_tensor_set_op_params_i32(result, 0, inplace ? 1 : 0);

    result->op     = QUANT_TENSOR_OP_ADD_REL_POS;
    result->src[0] = a;
    result->src[1] = pw;
    result->src[2] = ph;

    return result;
}

struct quant_tensor_tensor * quant_tensor_add_rel_pos(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * pw,
        struct quant_tensor_tensor  * ph) {
    return quant_tensor_add_rel_pos_impl(ctx, a, pw, ph, false);
}

struct quant_tensor_tensor * quant_tensor_add_rel_pos_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * pw,
        struct quant_tensor_tensor  * ph) {
    return quant_tensor_add_rel_pos_impl(ctx, a, pw, ph, true);
}

// quant_tensor_rwkv_wkv6

struct quant_tensor_tensor * quant_tensor_rwkv_wkv6(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * r,
        struct quant_tensor_tensor  * tf,
        struct quant_tensor_tensor  * td,
        struct quant_tensor_tensor  * state) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(k));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(v));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(r));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(tf));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(td));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        QUANT_TENSOR_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(r->ne[0] == S && r->ne[1] == H && r->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(td->ne[0] == S && td->ne[1] == H && td->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(quant_tensor_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op     = QUANT_TENSOR_OP_RWKV_WKV6;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = r;
    result->src[3] = tf;
    result->src[4] = td;
    result->src[5] = state;

    return result;
}

// quant_tensor_gated_linear_attn

struct quant_tensor_tensor * quant_tensor_gated_linear_attn(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * g,
        struct quant_tensor_tensor  * state,
        float scale) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(k));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(v));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(q));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(g));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        QUANT_TENSOR_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(q->ne[0] == S && q->ne[1] == H && q->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(g->ne[0] == S && g->ne[1] == H && g->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(quant_tensor_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    quant_tensor_set_op_params_f32(result, 0, scale);

    result->op     = QUANT_TENSOR_OP_GATED_LINEAR_ATTN;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = q;
    result->src[3] = g;
    result->src[4] = state;

    return result;
}

// quant_tensor_rwkv_wkv7

struct quant_tensor_tensor * quant_tensor_rwkv_wkv7(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * r,
        struct quant_tensor_tensor  * w,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * state) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(r));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(w));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(k));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(v));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(b));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        QUANT_TENSOR_ASSERT(w->ne[0] == S && w->ne[1] == H && w->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(k->ne[0] == S && k->ne[1] == H && k->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(a->ne[0] == S && a->ne[1] == H && a->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(b->ne[0] == S && b->ne[1] == H && b->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(quant_tensor_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op     = QUANT_TENSOR_OP_RWKV_WKV7;
    result->src[0] = r;
    result->src[1] = w;
    result->src[2] = k;
    result->src[3] = v;
    result->src[4] = a;
    result->src[5] = b;
    result->src[6] = state;

    return result;
}

// quant_tensor_unary

static struct quant_tensor_tensor * quant_tensor_unary_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum quant_tensor_unary_op    op,
        bool                  inplace) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(a));

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    quant_tensor_set_op_params_i32(result, 0, (int32_t) op);

    result->op     = QUANT_TENSOR_OP_UNARY;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_unary(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum quant_tensor_unary_op    op) {
    return quant_tensor_unary_impl(ctx, a, op, false);
}

struct quant_tensor_tensor * quant_tensor_unary_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        enum quant_tensor_unary_op    op) {
    return quant_tensor_unary_impl(ctx, a, op, true);
}

// quant_tensor_map_custom1

static struct quant_tensor_tensor * quant_tensor_map_custom1_impl(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        const  quant_tensor_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    QUANT_TENSOR_ASSERT(n_tasks == QUANT_TENSOR_N_TASKS_MAX || n_tasks > 0);

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    struct quant_tensor_map_custom1_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    quant_tensor_set_op_params(result, &params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_MAP_CUSTOM1;
    result->src[0] = a;

    return result;
}

struct quant_tensor_tensor * quant_tensor_map_custom1(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        const  quant_tensor_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return quant_tensor_map_custom1_impl(ctx, a, fun, n_tasks, userdata, false);
}

struct quant_tensor_tensor * quant_tensor_map_custom1_inplace(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        const  quant_tensor_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return quant_tensor_map_custom1_impl(ctx, a, fun, n_tasks, userdata, true);
}

// quant_tensor_map_custom2

static struct quant_tensor_tensor * quant_tensor_map_custom2_impl(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        struct quant_tensor_tensor       * b,
        const  quant_tensor_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    QUANT_TENSOR_ASSERT(n_tasks == QUANT_TENSOR_N_TASKS_MAX || n_tasks > 0);

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    struct quant_tensor_map_custom2_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    quant_tensor_set_op_params(result, &params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_MAP_CUSTOM2;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct quant_tensor_tensor * quant_tensor_map_custom2(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        struct quant_tensor_tensor       * b,
        const  quant_tensor_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return quant_tensor_map_custom2_impl(ctx, a, b, fun, n_tasks, userdata, false);
}

struct quant_tensor_tensor * quant_tensor_map_custom2_inplace(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        struct quant_tensor_tensor       * b,
        const  quant_tensor_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return quant_tensor_map_custom2_impl(ctx, a, b, fun, n_tasks, userdata, true);
}

// quant_tensor_map_custom3

static struct quant_tensor_tensor * quant_tensor_map_custom3_impl(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        struct quant_tensor_tensor       * b,
        struct quant_tensor_tensor       * c,
        const  quant_tensor_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    QUANT_TENSOR_ASSERT(n_tasks == QUANT_TENSOR_N_TASKS_MAX || n_tasks > 0);

    struct quant_tensor_tensor * result = inplace ? quant_tensor_view_tensor(ctx, a) : quant_tensor_dup_tensor(ctx, a);

    struct quant_tensor_map_custom3_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    quant_tensor_set_op_params(result, &params, sizeof(params));

    result->op     = QUANT_TENSOR_OP_MAP_CUSTOM3;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct quant_tensor_tensor * quant_tensor_map_custom3(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        struct quant_tensor_tensor       * b,
        struct quant_tensor_tensor       * c,
        const  quant_tensor_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return quant_tensor_map_custom3_impl(ctx, a, b, c, fun, n_tasks, userdata, false);
}

struct quant_tensor_tensor * quant_tensor_map_custom3_inplace(
        struct quant_tensor_context      * ctx,
        struct quant_tensor_tensor       * a,
        struct quant_tensor_tensor       * b,
        struct quant_tensor_tensor       * c,
        const  quant_tensor_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return quant_tensor_map_custom3_impl(ctx, a, b, c, fun, n_tasks, userdata, true);
}

// the params of an internal op follow the custom op params
static_assert(sizeof(struct quant_tensor_custom_op_params) <= QUANT_TENSOR_INTERNAL_OP_PARAMS*sizeof(int32_t), "QUANT_TENSOR_INTERNAL_OP_PARAMS is too small");

struct quant_tensor_tensor * quant_tensor_custom_4d(
        struct quant_tensor_context * ctx,
        enum quant_tensor_type        type,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        struct quant_tensor_tensor ** args,
        int                   n_args,
        quant_tensor_custom_op_t      fun,
        int                   n_tasks,
        void                * userdata) {

    QUANT_TENSOR_ASSERT(n_args < QUANT_TENSOR_MAX_SRC);
    QUANT_TENSOR_ASSERT(fun != NULL || userdata != NULL); // an internal op needs its id

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);

    struct quant_tensor_custom_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    quant_tensor_set_op_params(result, &params, sizeof(params));

    result->op = QUANT_TENSOR_OP_CUSTOM;
    for (int i = 0; i < n_args; i++) {
        result->src[i] = args[i];
    }

    return result;
}

struct quant_tensor_tensor * quant_tensor_custom_inplace(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor ** args,
        int                   n_args,
        quant_tensor_custom_op_t      fun,
        int                   n_tasks,
        void                * userdata) {

    QUANT_TENSOR_ASSERT(n_args < QUANT_TENSOR_MAX_SRC - 1);
    QUANT_TENSOR_ASSERT(fun != NULL || userdata != NULL); // an internal op needs its id

    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);

    struct quant_tensor_custom_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    quant_tensor_set_op_params(result, &params, sizeof(params));

    result->op = QUANT_TENSOR_OP_CUSTOM;
    result->src[0] = a;
    for (int i = 0; i < n_args; i++) {
        result->src[i + 1] = args[i];
    }

    return result;
}

// quant_tensor_sleep

// the result aliases a, the op only delays and never touches the data
struct quant_tensor_tensor * quant_tensor_sleep(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        int32_t               us) {
    QUANT_TENSOR_ASSERT(us >= 0);

    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);
    quant_tensor_format_name(result, "%s (sleep)", a->name);

    quant_tensor_set_op_params_i32(result, 0, us);

    result->op     = QUANT_TENSOR_OP_SLEEP;
    result->src[0] = a;

    return result;
}

// quant_tensor_cross_entropy_loss

struct quant_tensor_tensor * quant_tensor_cross_entropy_loss(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b) {
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, b));

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_1d(ctx, a->type, 1);

    result->op     = QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_cross_entropy_loss_back

struct quant_tensor_tensor * quant_tensor_cross_entropy_loss_back(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        struct quant_tensor_tensor  * c) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_scalar(a));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(b, c));

    struct quant_tensor_tensor * result = quant_tensor_dup_tensor(ctx, b);

    result->op     = QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS_BACK;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

// opt_step_adamw

struct quant_tensor_tensor * quant_tensor_opt_step_adamw(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * grad,
        struct quant_tensor_tensor  * m,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * adamw_params) {
    QUANT_TENSOR_ASSERT(a->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM);
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, grad));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, m));
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, v));
    QUANT_TENSOR_ASSERT(adamw_params->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(adamw_params) == 7);

    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_OPT_STEP_ADAMW;
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = m;
    result->src[3] = v;
    result->src[4] = adamw_params;

    return result;
}

// opt_step_sgd

struct quant_tensor_tensor * quant_tensor_opt_step_sgd(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * grad,
        struct quant_tensor_tensor  * params) {
    QUANT_TENSOR_ASSERT(a->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM);
    QUANT_TENSOR_ASSERT(quant_tensor_are_same_shape(a, grad));
    QUANT_TENSOR_ASSERT(params->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(params) == 2);

    struct quant_tensor_tensor * result = quant_tensor_view_tensor(ctx, a);

    result->op     = QUANT_TENSOR_OP_OPT_STEP_SGD;
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = params;

    return result;
}

// solve_tri

struct quant_tensor_tensor * quant_tensor_solve_tri(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * a,
        struct quant_tensor_tensor  * b,
        bool                  left,
        bool                  lower,
        bool                  uni) {
    QUANT_TENSOR_ASSERT(a->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(b->type == QUANT_TENSOR_TYPE_F32);

    // A must be square and triangular
    QUANT_TENSOR_ASSERT(a->ne[0] == a->ne[1]);
    // B must have the A-facing dimension of A: rows for left (A X = B),
    // columns for right (X A = B).
    if (left) {
        QUANT_TENSOR_ASSERT(a->ne[1] == b->ne[1]);
    } else {
        QUANT_TENSOR_ASSERT(a->ne[0] == b->ne[0]);
    }

    // batch dimensions must be equal
    QUANT_TENSOR_ASSERT(a->ne[2] == b->ne[2]);
    QUANT_TENSOR_ASSERT(a->ne[3] == b->ne[3]);

    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(a));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(b));

    // Variant flags for the kernel: [0]=left, [1]=lower, [2]=uni.
    // CPU backend implements all combinations; other backends must
    // reject non-default (left/lower/non-uni) variants loudly.
    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, QUANT_TENSOR_TYPE_F32, b->ne[0], b->ne[1], b->ne[2], b->ne[3]);

    quant_tensor_set_op_params_i32(result, 0, left ? 1 : 0);
    quant_tensor_set_op_params_i32(result, 1, lower ? 1 : 0);
    quant_tensor_set_op_params_i32(result, 2, uni ? 1 : 0);

    result->op     = QUANT_TENSOR_OP_SOLVE_TRI;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// quant_tensor_gated_delta_net

static struct quant_tensor_tensor * quant_tensor_gated_delta_net_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * g,
        struct quant_tensor_tensor  * beta,
        struct quant_tensor_tensor  * state,
        struct quant_tensor_tensor  * pend_k,
        struct quant_tensor_tensor  * pend_v,
        struct quant_tensor_tensor  * pend_gb,
        struct quant_tensor_tensor  * n_rep,
        int64_t               K,
        bool                  keep) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(q));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(k));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous_rows(v));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(g));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(beta));
    QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(state));

    QUANT_TENSOR_ASSERT(q->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(k->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(v->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(g->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(beta->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(state->type == QUANT_TENSOR_TYPE_F32);

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // gate: scalar [1, H, T, B] or vector [S_v, H, T, B] (KDA)
    QUANT_TENSOR_ASSERT(g->ne[0] == 1 || g->ne[0] == S_v);
    QUANT_TENSOR_ASSERT(beta->ne[0] == 1);

    // state holds the initial state s0 only: [S_v, S_v, H, n_seqs]. K (snapshot slot count) is an op param.
    QUANT_TENSOR_ASSERT(state->ne[0] == S_v);
    QUANT_TENSOR_ASSERT(state->ne[1] == S_v);
    QUANT_TENSOR_ASSERT(state->ne[2] == H);
    QUANT_TENSOR_ASSERT(state->ne[3] == n_seqs);
    QUANT_TENSOR_ASSERT(K >= 1);
    const int64_t state_rows = K * S_v * n_seqs;
    const int64_t ne[4] = { S_v * H, n_tokens * n_seqs + state_rows, 1, 1 };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    quant_tensor_set_op_params_i32(result, 0, (int32_t) K);

    result->op     = QUANT_TENSOR_OP_GATED_DELTA_NET;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = g;
    result->src[4] = beta;
    result->src[5] = state;

    const bool replay = pend_k != NULL;
    QUANT_TENSOR_ASSERT((pend_v != NULL) == replay && (pend_gb != NULL) == replay && (n_rep != NULL) == replay);
    QUANT_TENSOR_ASSERT(replay || !keep);
    if (replay) {
        const int64_t n_pend = pend_k->ne[2];

        QUANT_TENSOR_ASSERT(K == 1);
        QUANT_TENSOR_ASSERT(pend_k->type == QUANT_TENSOR_TYPE_F32 && pend_v->type == QUANT_TENSOR_TYPE_F32 && pend_gb->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(n_rep->type == QUANT_TENSOR_TYPE_I32);
        QUANT_TENSOR_ASSERT(pend_k->nb[0] == sizeof(float) && pend_v->nb[0] == sizeof(float) && pend_gb->nb[0] == sizeof(float));
        QUANT_TENSOR_ASSERT(pend_k->ne[0]  == k->ne[0] && pend_k->ne[1]  == k->ne[1] && pend_k->ne[3]  == n_seqs);
        QUANT_TENSOR_ASSERT(pend_v->ne[0]  == S_v      && pend_v->ne[1]  == H        && pend_v->ne[2]  == n_pend   && pend_v->ne[3]  == n_seqs);
        QUANT_TENSOR_ASSERT(pend_gb->ne[0] == g->ne[0] && pend_gb->ne[1] == H        && pend_gb->ne[2] == 2*n_pend && pend_gb->ne[3] == n_seqs);
        QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(n_rep) && quant_tensor_nelements(n_rep) == n_seqs);

        quant_tensor_set_op_params_i32(result, 1, (int32_t) n_pend);
        quant_tensor_set_op_params_i32(result, 2, keep ? 1 : 0);

        result->src[6] = pend_k;
        result->src[7] = pend_v;
        result->src[8] = pend_gb;
        result->src[9] = n_rep;
    }

    return result;
}

struct quant_tensor_tensor * quant_tensor_gated_delta_net_ext(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * g,
        struct quant_tensor_tensor  * beta,
        struct quant_tensor_tensor  * state,
        struct quant_tensor_tensor  * pend_k,
        struct quant_tensor_tensor  * pend_v,
        struct quant_tensor_tensor  * pend_gb,
        struct quant_tensor_tensor  * n_rep,
        bool                  keep) {
    return quant_tensor_gated_delta_net_impl(ctx, q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, 1, keep);
}

struct quant_tensor_tensor * quant_tensor_gated_delta_net(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * v,
        struct quant_tensor_tensor  * g,
        struct quant_tensor_tensor  * beta,
        struct quant_tensor_tensor  * state,
        int64_t               K) {
    return quant_tensor_gated_delta_net_impl(ctx, q, k, v, g, beta, state, NULL, NULL, NULL, NULL, K, false);
}

// quant_tensor_lightning_indexer

struct quant_tensor_tensor * quant_tensor_lightning_indexer(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * q,
        struct quant_tensor_tensor  * k,
        struct quant_tensor_tensor  * weights,
        struct quant_tensor_tensor  * mask) {

    QUANT_TENSOR_ASSERT(       q->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT( weights->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(    mask->type == QUANT_TENSOR_TYPE_F16);
    QUANT_TENSOR_ASSERT(      q->ne[0] == k->ne[0]);
    QUANT_TENSOR_ASSERT(   mask->ne[0] == k->ne[2]);
    QUANT_TENSOR_ASSERT(      q->ne[1] == weights->ne[0]);
    QUANT_TENSOR_ASSERT(      k->ne[1] == 1);
    QUANT_TENSOR_ASSERT(   mask->ne[1] == q->ne[2]);
    QUANT_TENSOR_ASSERT(      q->ne[2] == weights->ne[1]);
    QUANT_TENSOR_ASSERT(weights->ne[2] == 1);
    QUANT_TENSOR_ASSERT(   mask->ne[2] == 1);
    QUANT_TENSOR_ASSERT(      q->ne[3] == k->ne[3]);
    QUANT_TENSOR_ASSERT(      k->ne[3] == weights->ne[3]);
    QUANT_TENSOR_ASSERT(weights->ne[3] % mask->ne[3] == 0);

    int64_t ne[4] = { k->ne[2], q->ne[2], 1, q->ne[3] };
    struct quant_tensor_tensor * result = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, 4, ne);

    result->op   = QUANT_TENSOR_OP_LIGHTNING_INDEXER;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = weights;
    result->src[3] = mask;

    return result;
}

// quant_tensor_dsv4_hc_comb

struct quant_tensor_tensor * quant_tensor_dsv4_hc_comb(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * mixes,
        struct quant_tensor_tensor  * scale,
        struct quant_tensor_tensor  * base,
        float                 eps,
        int32_t               n_iter) {
    QUANT_TENSOR_ASSERT(mixes->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(scale->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(base->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(n_iter > 0);

    const int64_t hc_mix_dim = mixes->ne[0];
    const int64_t n_tokens   = mixes->ne[1];

    int64_t hc = 0;
    for (int64_t i = 1; i*i + 2*i <= hc_mix_dim; ++i) {
        if ((2 + i)*i == hc_mix_dim) {
            hc = i;
            break;
        }
    }

    QUANT_TENSOR_ASSERT(hc > 0);
    QUANT_TENSOR_ASSERT(hc == 4);
    QUANT_TENSOR_ASSERT(mixes->ne[2] == 1);
    QUANT_TENSOR_ASSERT(mixes->ne[3] == 1);
    QUANT_TENSOR_ASSERT(scale->ne[0] >= 3);
    QUANT_TENSOR_ASSERT(scale->ne[1] == 1);
    QUANT_TENSOR_ASSERT(scale->ne[2] == 1);
    QUANT_TENSOR_ASSERT(scale->ne[3] == 1);
    QUANT_TENSOR_ASSERT(base->ne[0] == hc_mix_dim);
    QUANT_TENSOR_ASSERT(base->ne[1] == 1);
    QUANT_TENSOR_ASSERT(base->ne[2] == 1);
    QUANT_TENSOR_ASSERT(base->ne[3] == 1);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_3d(ctx, QUANT_TENSOR_TYPE_F32, hc, hc, n_tokens);

    quant_tensor_set_op_params_f32(result, 0, eps);
    quant_tensor_set_op_params_i32(result, 1, n_iter);

    result->op     = QUANT_TENSOR_OP_DSV4_HC_COMB;
    result->src[0] = mixes;
    result->src[1] = scale;
    result->src[2] = base;

    return result;
}

// quant_tensor_dsv4_hc_pre

static struct quant_tensor_tensor * quant_tensor_dsv4_hc_pre_impl(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * x,
        struct quant_tensor_tensor  * weights,
        float                 scale,
        bool                  gated) {
    QUANT_TENSOR_ASSERT(x->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(weights->type == QUANT_TENSOR_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    QUANT_TENSOR_ASSERT(hc > 0);
    QUANT_TENSOR_ASSERT(x->ne[3] == 1);
    if (gated) {
        QUANT_TENSOR_ASSERT(weights->ne[0] == n_embd);
        QUANT_TENSOR_ASSERT(weights->ne[1] == hc);
        QUANT_TENSOR_ASSERT(weights->ne[2] == n_tokens);
    } else {
        QUANT_TENSOR_ASSERT(weights->ne[0] == hc);
        QUANT_TENSOR_ASSERT(weights->ne[1] == n_tokens);
        QUANT_TENSOR_ASSERT(weights->ne[2] == 1);
    }
    QUANT_TENSOR_ASSERT(weights->ne[3] == 1);

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, n_embd, n_tokens);

    quant_tensor_set_op_params_f32(result, 0, scale);
    quant_tensor_set_op_params_i32(result, 1, gated ? 1 : 0);

    result->op     = QUANT_TENSOR_OP_DSV4_HC_PRE;
    result->src[0] = x;
    result->src[1] = weights;

    return result;
}

struct quant_tensor_tensor * quant_tensor_dsv4_hc_pre(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * x,
        struct quant_tensor_tensor  * weights) {
    return quant_tensor_dsv4_hc_pre_impl(ctx, x, weights, 1.0f, false);
}

struct quant_tensor_tensor * quant_tensor_dsv4_hc_pre_gated(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * x,
        struct quant_tensor_tensor  * gate,
        float                 scale) {
    return quant_tensor_dsv4_hc_pre_impl(ctx, x, gate, scale, true);
}

// quant_tensor_dsv4_hc_post

struct quant_tensor_tensor * quant_tensor_dsv4_hc_post(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * x,
        struct quant_tensor_tensor  * residual,
        struct quant_tensor_tensor  * post,
        struct quant_tensor_tensor  * comb) {
    QUANT_TENSOR_ASSERT(x->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(residual->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(post->type == QUANT_TENSOR_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    QUANT_TENSOR_ASSERT(hc > 0);
    QUANT_TENSOR_ASSERT(x->ne[2] == 1);
    QUANT_TENSOR_ASSERT(x->ne[3] == 1);

    QUANT_TENSOR_ASSERT(residual->ne[0] == n_embd);
    QUANT_TENSOR_ASSERT(residual->ne[2] == n_tokens);
    QUANT_TENSOR_ASSERT(residual->ne[3] == 1);

    QUANT_TENSOR_ASSERT(post->ne[0] == hc);
    QUANT_TENSOR_ASSERT(post->ne[1] == n_tokens);
    QUANT_TENSOR_ASSERT(post->ne[2] == 1);
    QUANT_TENSOR_ASSERT(post->ne[3] == 1);

    if (comb) {
        QUANT_TENSOR_ASSERT(comb->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(comb->ne[0] == hc);
        QUANT_TENSOR_ASSERT(comb->ne[1] == hc);
        QUANT_TENSOR_ASSERT(comb->ne[2] == n_tokens);
        QUANT_TENSOR_ASSERT(comb->ne[3] == 1);
    }

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_3d(ctx, QUANT_TENSOR_TYPE_F32, n_embd, hc, n_tokens);

    result->op     = QUANT_TENSOR_OP_DSV4_HC_POST;
    result->src[0] = x;
    result->src[1] = residual;
    result->src[2] = post;
    result->src[3] = comb;

    return result;
}

// quant_tensor_top_k_mask

struct quant_tensor_tensor * quant_tensor_top_k_mask(
        struct quant_tensor_context * ctx,
        struct quant_tensor_tensor  * mask,
        struct quant_tensor_tensor  * top_k,
        struct quant_tensor_tensor  * score,
        struct quant_tensor_tensor  * blocks,
        struct quant_tensor_tensor  * extra) {
    QUANT_TENSOR_ASSERT(mask->type == QUANT_TENSOR_TYPE_F16 || mask->type == QUANT_TENSOR_TYPE_F32);
    QUANT_TENSOR_ASSERT(mask->nb[0] == quant_tensor_type_size(mask->type));
    QUANT_TENSOR_ASSERT(top_k->type == QUANT_TENSOR_TYPE_I32);
    QUANT_TENSOR_ASSERT(top_k->ne[1] % mask->ne[1] == 0 && top_k->ne[2] % mask->ne[2] == 0 && top_k->ne[3] % mask->ne[3] == 0);

    if (score) {
        QUANT_TENSOR_ASSERT(score->type == QUANT_TENSOR_TYPE_F32);
        QUANT_TENSOR_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    }

    if (blocks) {
        QUANT_TENSOR_ASSERT(blocks->type == QUANT_TENSOR_TYPE_I32);
        QUANT_TENSOR_ASSERT(blocks->ne[2] == 1 && blocks->ne[3] == 1);
        QUANT_TENSOR_ASSERT(!score || blocks->ne[1] == score->ne[0]);
    }

    if (extra) {
        QUANT_TENSOR_ASSERT(extra->type == QUANT_TENSOR_TYPE_I32);
        QUANT_TENSOR_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    }

    struct quant_tensor_tensor * result = quant_tensor_new_tensor_4d(ctx, mask->type, mask->ne[0], top_k->ne[1], top_k->ne[2], top_k->ne[3]);

    result->op     = QUANT_TENSOR_OP_TOP_K_MASK;
    result->src[0] = mask;
    result->src[1] = top_k;
    result->src[2] = score;
    result->src[3] = blocks;
    result->src[4] = extra;

    return result;
}

////////////////////////////////////////////////////////////////////////////////

struct quant_tensor_hash_set quant_tensor_hash_set_new(size_t size) {
    size = quant_tensor_hash_size(size);
    struct quant_tensor_hash_set result;
    result.size = size;
    result.keys = QUANT_TENSOR_MALLOC(sizeof(struct quant_tensor_tensor *) * size);
    result.used = QUANT_TENSOR_CALLOC(quant_tensor_bitset_size(size), sizeof(quant_tensor_bitset_t));
    return result;
}

void quant_tensor_hash_set_reset(struct quant_tensor_hash_set * hash_set) {
    memset(hash_set->used, 0, sizeof(quant_tensor_bitset_t) * quant_tensor_bitset_size(hash_set->size));
}

void quant_tensor_hash_set_free(struct quant_tensor_hash_set * hash_set) {
    QUANT_TENSOR_FREE(hash_set->used);
    QUANT_TENSOR_FREE(hash_set->keys);
}

size_t quant_tensor_hash_size(size_t min_sz) {
    // next primes after powers of two
    static const size_t primes[] = {
        2, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031,
        2053, 4099, 8209, 16411, 32771, 65537, 131101,
        262147, 524309, 1048583, 2097169, 4194319, 8388617,
        16777259, 33554467, 67108879, 134217757, 268435459,
        536870923, 1073741827, 2147483659
    };
    static const size_t n_primes = sizeof(primes)/sizeof(primes[0]);

    // find the smallest prime that is larger or equal than min_sz
    size_t l = 0;
    size_t r = n_primes;
    while (l < r) {
        size_t m = (l + r)/2;
        if (primes[m] < min_sz) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    size_t sz = l < n_primes ? primes[l] : min_sz | 1;
    return sz;
}

struct hash_map {
    struct quant_tensor_hash_set set;
    struct quant_tensor_tensor ** vals;
};

static struct hash_map * quant_tensor_new_hash_map(size_t size) {
    struct hash_map * result = QUANT_TENSOR_MALLOC(sizeof(struct hash_map));
    result->set = quant_tensor_hash_set_new(size);
    result->vals = QUANT_TENSOR_CALLOC(result->set.size, sizeof(struct quant_tensor_tensor *));
    return result;
}

static void quant_tensor_hash_map_free(struct hash_map * map) {
    quant_tensor_hash_set_free(&map->set);
    QUANT_TENSOR_FREE(map->vals);
    QUANT_TENSOR_FREE(map);
}

// utility functions to change gradients
// isrc is the index of tensor in cgraph->visited_has_set.keys
// the corresponding gradient (accumulators) are also at position isrc
// if tensor has a gradient accumulator, modify that accumulator in-place
// else if there is no gradient for tensor, set the corresponding value
// else, just add/subtract/etc. the gradients

static void quant_tensor_add_or_set(
        struct quant_tensor_context * ctx,
        struct quant_tensor_cgraph  * cgraph,
        size_t                isrc,
        struct quant_tensor_tensor  * tensor) {
    struct quant_tensor_tensor * src = cgraph->visited_hash_set.keys[isrc];
    QUANT_TENSOR_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = quant_tensor_add_impl(ctx, cgraph->grads[isrc], tensor, /*inplace =*/ cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = tensor;
    }
    quant_tensor_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    quant_tensor_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void quant_tensor_acc_or_set(
        struct quant_tensor_context * ctx,
        struct quant_tensor_cgraph  * cgraph,
        size_t                isrc,
        struct quant_tensor_tensor  * tensor,
        const  size_t         nb1,
        const  size_t         nb2,
        const  size_t         nb3,
        const  size_t         offset) {
    struct quant_tensor_tensor * src = cgraph->visited_hash_set.keys[isrc];
    QUANT_TENSOR_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = quant_tensor_acc_impl(ctx, cgraph->grads[isrc], tensor, nb1, nb2, nb3, offset, cgraph->grad_accs[isrc]);
    } else {
        struct quant_tensor_tensor * a_zero = quant_tensor_scale(ctx, src, 0.0f); // QT-TRACKED this is going to produce NaN if a contains inf/NaN
        cgraph->grads[isrc] = quant_tensor_acc_impl(ctx, a_zero, tensor, nb1, nb2, nb3, offset, false);
    }
    quant_tensor_format_name(cgraph->grads[isrc], "grad for %s", cgraph->visited_hash_set.keys[isrc]->name);
    quant_tensor_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void quant_tensor_sub_or_set(
        struct quant_tensor_context * ctx,
        struct quant_tensor_cgraph  * cgraph,
        size_t                isrc,
        struct quant_tensor_tensor  * tensor) {
    struct quant_tensor_tensor * src = cgraph->visited_hash_set.keys[isrc];
    QUANT_TENSOR_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = quant_tensor_sub_impl(ctx, cgraph->grads[isrc], tensor, cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = quant_tensor_neg(ctx, tensor);
    }
    quant_tensor_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    quant_tensor_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void quant_tensor_compute_backward(
        struct quant_tensor_context * ctx, struct quant_tensor_cgraph * cgraph, int i, const bool * grads_needed) {
    struct quant_tensor_tensor * tensor = cgraph->nodes[i];
    struct quant_tensor_tensor * grad   = quant_tensor_graph_get_grad(cgraph, tensor);

    if (!grad) {
        return;
    }

    struct quant_tensor_tensor * src0 = tensor->src[0];
    struct quant_tensor_tensor * src1 = tensor->src[1];
    struct quant_tensor_tensor * src2 = tensor->src[2];
    struct quant_tensor_hash_set * hash_set = &cgraph->visited_hash_set;
    const size_t isrc0 = src0 ? quant_tensor_hash_find(hash_set, src0) : (size_t) -1;
    const size_t isrc1 = src1 ? quant_tensor_hash_find(hash_set, src1) : (size_t) -1;
    const size_t isrc2 = src2 ? quant_tensor_hash_find(hash_set, src2) : (size_t) -1;
    const bool src0_needs_grads = src0 && isrc0 != QUANT_TENSOR_HASHSET_FULL && quant_tensor_bitset_get(hash_set->used, isrc0) && grads_needed[isrc0];
    const bool src1_needs_grads = src1 && isrc1 != QUANT_TENSOR_HASHSET_FULL && quant_tensor_bitset_get(hash_set->used, isrc1) && grads_needed[isrc1];
    const bool src2_needs_grads = src2 && isrc2 != QUANT_TENSOR_HASHSET_FULL && quant_tensor_bitset_get(hash_set->used, isrc2) && grads_needed[isrc2];

    switch (tensor->op) {
        case QUANT_TENSOR_OP_DUP: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case QUANT_TENSOR_OP_ADD: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                struct quant_tensor_tensor * tmp = grad;
                if (!quant_tensor_are_same_shape(src0, src1)) {
                    tmp = quant_tensor_repeat_back(ctx, tmp, src1);
                }
                quant_tensor_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case QUANT_TENSOR_OP_ACC: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                const size_t nb1    = ((int32_t *) tensor->op_params)[0];
                const size_t nb2    = ((int32_t *) tensor->op_params)[1];
                const size_t nb3    = ((int32_t *) tensor->op_params)[2];
                const size_t offset = ((int32_t *) tensor->op_params)[3];

                struct quant_tensor_tensor * tensor_grad_view = quant_tensor_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);

                quant_tensor_add_or_set(ctx, cgraph, isrc1, quant_tensor_reshape(ctx, quant_tensor_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case QUANT_TENSOR_OP_SUB: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                quant_tensor_sub_or_set(ctx, cgraph, isrc1, grad);
            }
        } break;
        case QUANT_TENSOR_OP_MUL: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, grad, src1));
            }
            if (src1_needs_grads) {
                struct quant_tensor_tensor * tmp = quant_tensor_mul(ctx, src0, grad);
                if (!quant_tensor_are_same_shape(src0, src1)) {
                    tmp = quant_tensor_repeat_back(ctx, tmp, src1);
                }
                quant_tensor_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case QUANT_TENSOR_OP_DIV: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_div(ctx, grad, src1));
            }
            if (src1_needs_grads) {
                quant_tensor_sub_or_set(ctx, cgraph, isrc1, quant_tensor_mul(ctx, grad, quant_tensor_div(ctx, tensor, src1)));
            }
        } break;
        case QUANT_TENSOR_OP_SQR: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_scale(ctx, quant_tensor_mul(ctx, src0, grad), 2.0f));
            }
        } break;
        case QUANT_TENSOR_OP_SQRT: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_scale(ctx, quant_tensor_div(ctx, grad, tensor), 0.5f));
            }
        } break;
        case QUANT_TENSOR_OP_LOG: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_div(ctx, grad, src0));
            }
        } break;
        case QUANT_TENSOR_OP_SIN: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, grad, quant_tensor_cos(ctx, src0)));
            }
        } break;
        case QUANT_TENSOR_OP_COS: {
            if (src0_needs_grads) {
                quant_tensor_sub_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, grad, quant_tensor_sin(ctx, src0)));
            }
        } break;
        case QUANT_TENSOR_OP_SUM: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_repeat(ctx, grad, src0));
            }
        } break;
        case QUANT_TENSOR_OP_SUM_ROWS: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_repeat(ctx, grad, src0));
            }
        } break;
        case QUANT_TENSOR_OP_MEAN: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_repeat(ctx, quant_tensor_scale_impl(ctx, grad, 1.0f/src0->ne[0], 0.0, false), src0));
            }
        } break;
        case QUANT_TENSOR_OP_REPEAT: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_repeat_back(ctx, grad, src0));
            }
        } break;
        case QUANT_TENSOR_OP_REPEAT_BACK: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_repeat(ctx, grad, src0));
            }
        } break;
        case QUANT_TENSOR_OP_RMS_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_rms_norm_back(ctx, grad, src0, eps));
            }
        } break;
        case QUANT_TENSOR_OP_MUL_MAT: {
            // https://cs231n.github.io/optimization-2/#staged
            // # forward pass
            // s0 = np.random.randn(5, 10)
            // s1 = np.random.randn(10, 3)
            // t = s0.dot(s1)

            // # now suppose we had the gradient on t from above in the circuit
            // dt = np.random.randn(*t.shape) # same shape as t
            // ds0 = dt.dot(s1.T) #.T gives the transpose of the matrix
            // ds1 = t.T.dot(dt)

            // tensor.shape [m,p,qq,rr]
            // src0.shape   [n,m,q1,r1]
            // src1.shape   [n,p,qq,rr]

            if (src0_needs_grads) {
                QUANT_TENSOR_ASSERT(grad->ne[2] == src1->ne[2]);
                QUANT_TENSOR_ASSERT(grad->ne[3] == src1->ne[3]);
                struct quant_tensor_tensor * tmp =
                    quant_tensor_out_prod(ctx, // [n,m,qq,rr]
                        src1,          // [n,p,qq,rr]
                        grad);         // [m,p,qq,rr]
                if (!quant_tensor_are_same_shape(tmp, src0)) {
                    QUANT_TENSOR_ASSERT(tmp->ne[0] == src0->ne[0]);
                    QUANT_TENSOR_ASSERT(tmp->ne[1] == src0->ne[1]);
                    QUANT_TENSOR_ASSERT(tmp->ne[3] == 1);

                    const int64_t nr2 = tmp->ne[2] / src0->ne[2];
                    const size_t nb2 = tmp->nb[2] * nr2;
                    const size_t nb3 = tmp->nb[2];

                    tmp = quant_tensor_view_4d(ctx, tmp, src0->ne[0], src0->ne[1], src0->ne[2], nr2, tmp->nb[1], nb2, nb3, 0);
                    tmp = quant_tensor_repeat_back(ctx, tmp, src0);
                }
                quant_tensor_add_or_set(ctx, cgraph, isrc0, tmp);
            }
            if (src1_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc1,
                        // quant_tensor_mul_mat(ctx,                   // [n,p,qq,rr]
                        //     quant_tensor_cont(ctx,                  // [m,n,q1,r1]
                        //         quant_tensor_transpose(ctx, src0)), // [m,n,q1,r1]
                        //     grad),                          // [m,p,qq,rr]

                        // when src0 is bigger than tensor->grad (this is mostly the case in llama),
                        // avoid transpose of src0, rather transpose smaller tensor->grad
                        // and then use quant_tensor_out_prod
                        quant_tensor_out_prod(ctx,      // [n,p,qq,rr]
                            src0,               // [n,m,q1,r1]
                            quant_tensor_transpose(ctx, // [p,m,qq,rr]
                                grad)));        // [m,p,qq,rr]
            }
        } break;
        case QUANT_TENSOR_OP_SCALE: {
            if (src0_needs_grads) {
                float s;
                memcpy(&s, tensor->op_params, sizeof(float));
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_scale_impl(ctx, grad, s, 0.0, false));
            }
        } break;
        case QUANT_TENSOR_OP_SET: {
            const size_t nb1    = ((const int32_t *) tensor->op_params)[0];
            const size_t nb2    = ((const int32_t *) tensor->op_params)[1];
            const size_t nb3    = ((const int32_t *) tensor->op_params)[2];
            const size_t offset = ((const int32_t *) tensor->op_params)[3];

            struct quant_tensor_tensor * tensor_grad_view = NULL;

            if (src0_needs_grads || src1_needs_grads) {
                QUANT_TENSOR_ASSERT(src0->type == tensor->type);
                QUANT_TENSOR_ASSERT(!cgraph->grads[isrc0] ||                      cgraph->grads[isrc0]->type == grad->type);
                QUANT_TENSOR_ASSERT(!cgraph->grads[isrc1] || !src1_needs_grads || cgraph->grads[isrc1]->type == grad->type);

                tensor_grad_view = quant_tensor_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);
            }

            if (src0_needs_grads) {
                struct quant_tensor_tensor * tmp = quant_tensor_neg(ctx, tensor_grad_view);
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_acc_impl(ctx, grad, tmp, nb1, nb2, nb3, offset, false));
            }

            if (src1_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc1, quant_tensor_reshape(ctx, quant_tensor_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case QUANT_TENSOR_OP_CPY: {
            // cpy overwrites value of src1 by src0 and returns view(src1)
            // the overwriting is mathematically equivalent to:
            // tensor = src0 * 1 + src1 * 0
            if (src0_needs_grads) {
                // dsrc0 = dtensor * 1
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_reshape(ctx, grad, src0));
            }
            if (src1_needs_grads) {
                // dsrc1 = dtensor * 0 -> noop
            }
        } break;
        case QUANT_TENSOR_OP_CONT: {
            // same as cpy
            if (src0_needs_grads) {
                QUANT_TENSOR_ASSERT(!cgraph->grads[isrc0] || quant_tensor_is_contiguous(cgraph->grads[isrc0]));
                QUANT_TENSOR_ASSERT(quant_tensor_is_contiguous(grad));
                QUANT_TENSOR_ASSERT(quant_tensor_nelements(tensor) == quant_tensor_nelements(src0));
                quant_tensor_add_or_set(ctx, cgraph, isrc0,
                    quant_tensor_are_same_shape(tensor, src0) ? grad : quant_tensor_reshape(ctx, grad, src0));
            }
        } break;
        case QUANT_TENSOR_OP_RESHAPE: {
            if (src0_needs_grads) {
                struct quant_tensor_tensor * grad_cont = quant_tensor_is_contiguous(grad) ? grad : quant_tensor_cont(ctx, grad);
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_reshape(ctx, grad_cont, src0));
            }
        } break;
        case QUANT_TENSOR_OP_VIEW: {
            if (src0_needs_grads) {
                size_t offset;

                memcpy(&offset, tensor->op_params, sizeof(offset));

                size_t nb1 = tensor->nb[1];
                size_t nb2 = tensor->nb[2];
                size_t nb3 = tensor->nb[3];

                if (cgraph->grads[isrc0] && src0->type != cgraph->grads[isrc0]->type) {
                    // gradient is typically F32, but src0 could be other type
                    size_t ng = quant_tensor_element_size(cgraph->grads[isrc0]);
                    size_t n0 = quant_tensor_element_size(src0);
                    QUANT_TENSOR_ASSERT(offset % n0 == 0);
                    QUANT_TENSOR_ASSERT(nb1 % n0 == 0);
                    QUANT_TENSOR_ASSERT(nb2 % n0 == 0);
                    QUANT_TENSOR_ASSERT(nb3 % n0 == 0);
                    offset = (offset / n0) * ng;
                    nb1 = (nb1 / n0) * ng;
                    nb2 = (nb2 / n0) * ng;
                    nb3 = (nb3 / n0) * ng;
                }

                quant_tensor_acc_or_set(ctx, cgraph, isrc0, grad, nb1, nb2, nb3, offset);
            }
        } break;
        case QUANT_TENSOR_OP_PERMUTE: {
            if (src0_needs_grads) {
                const int32_t * axes = (const int32_t *) tensor->op_params;
                const int axis0 = axes[0] & 0x3;
                const int axis1 = axes[1] & 0x3;
                const int axis2 = axes[2] & 0x3;
                const int axis3 = axes[3] & 0x3;
                int axb[4] = {0,0,0,0}; // axes backward
                axb[axis0] = 0;
                axb[axis1] = 1;
                axb[axis2] = 2;
                axb[axis3] = 3;
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_permute(ctx, grad, axb[0], axb[1], axb[2], axb[3]));
            }
        } break;
        case QUANT_TENSOR_OP_TRANSPOSE: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_transpose(ctx, grad));
            }
        } break;
        case QUANT_TENSOR_OP_GET_ROWS: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_get_rows_back(ctx, grad, src1, src0));
            }
            if (src1_needs_grads) {
                // noop
            }
        } break;
        case QUANT_TENSOR_OP_TRI: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_tri(ctx, grad, (enum quant_tensor_tri_type) quant_tensor_get_op_params_i32(tensor, 0)));
            }
        } break;
        case QUANT_TENSOR_OP_SOFT_MAX: {
            if (src0_needs_grads) {
                float scale    = 1.0f;
                float max_bias = 0.0f;

                memcpy(&scale,    (const float *) tensor->op_params + 0, sizeof(float));
                memcpy(&max_bias, (const float *) tensor->op_params + 1, sizeof(float));

                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_soft_max_ext_back(ctx, grad, tensor, scale, max_bias));
            }
            QUANT_TENSOR_ASSERT((!src1 || !src1_needs_grads) && "backward pass for softmax mask not implemented");
        } break;
        case QUANT_TENSOR_OP_ROPE: {
            if (src0_needs_grads) {
                //const int n_past = ((int32_t *) tensor->op_params)[0];
                const int n_dims     = ((const int32_t *) tensor->op_params)[1];
                const int mode       = ((const int32_t *) tensor->op_params)[2];
                const int n_ctx_orig = ((const int32_t *) tensor->op_params)[4];
                float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
                int sections[4] = {0, 0, 0, 0};

                memcpy(&freq_base,   (const float *) tensor->op_params +  5, sizeof(float));
                memcpy(&freq_scale,  (const float *) tensor->op_params +  6, sizeof(float));
                memcpy(&ext_factor,  (const float *) tensor->op_params +  7, sizeof(float));
                memcpy(&attn_factor, (const float *) tensor->op_params +  8, sizeof(float));
                memcpy(&beta_fast,   (const float *) tensor->op_params +  9, sizeof(float));
                memcpy(&beta_slow,   (const float *) tensor->op_params + 10, sizeof(float));
                memcpy(&sections,                    tensor->op_params + 11, sizeof(sections));

                struct quant_tensor_tensor * rope_back = grad->ne[2] == src1->ne[0] ?
                    quant_tensor_rope_ext_back(ctx, grad, src1, src2, n_dims,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow) :
                    quant_tensor_rope_multi_back(ctx, grad, src1, src2, n_dims, sections,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                quant_tensor_rope_set_truncate(rope_back, quant_tensor_rope_get_truncate(tensor));
                quant_tensor_add_or_set(ctx, cgraph, isrc0, rope_back);
            }
            QUANT_TENSOR_ASSERT((!src2 || !src2_needs_grads) && "gradients for freq factors not implemented");
        } break;
        case QUANT_TENSOR_OP_IM2COL: {
            if (src1_needs_grads) {
                const int32_t s0    = quant_tensor_get_op_params_i32(tensor, 0);
                const int32_t s1    = quant_tensor_get_op_params_i32(tensor, 1);
                const int32_t p0    = quant_tensor_get_op_params_i32(tensor, 2);
                const int32_t p1    = quant_tensor_get_op_params_i32(tensor, 3);
                const int32_t d0    = quant_tensor_get_op_params_i32(tensor, 4);
                const int32_t d1    = quant_tensor_get_op_params_i32(tensor, 5);
                const bool    is_2D = quant_tensor_get_op_params_i32(tensor, 6) == 1;

                quant_tensor_add_or_set(ctx, cgraph, isrc1, quant_tensor_im2col_back(ctx, grad, src0, src1->ne, s0, s1, p0, p1, d0, d1, is_2D));
            }
        } break;
        case QUANT_TENSOR_OP_POOL_2D: {
            if (src0_needs_grads) {
                const enum quant_tensor_op_pool op = quant_tensor_get_op_params_i32(tensor, 0);
                const      int32_t      k0 = quant_tensor_get_op_params_i32(tensor, 1);
                const      int32_t      k1 = quant_tensor_get_op_params_i32(tensor, 2);
                const      int32_t      s0 = quant_tensor_get_op_params_i32(tensor, 3);
                const      int32_t      s1 = quant_tensor_get_op_params_i32(tensor, 4);
                const      int32_t      p0 = quant_tensor_get_op_params_i32(tensor, 5);
                const      int32_t      p1 = quant_tensor_get_op_params_i32(tensor, 6);

                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_pool_2d_back(ctx, grad, src0, op, k0, k1, s0, s1, p0, p1));
            }
        } break;
        case QUANT_TENSOR_OP_WIN_PART:
        case QUANT_TENSOR_OP_WIN_UNPART:
        case QUANT_TENSOR_OP_UNARY: {
            switch (quant_tensor_get_unary_op(tensor)) {
                case QUANT_TENSOR_UNARY_OP_ABS: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, quant_tensor_sgn(ctx, src0), grad));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_SGN: {
                    // noop
                } break;
                case QUANT_TENSOR_UNARY_OP_NEG: {
                    if (src0_needs_grads) {
                        quant_tensor_sub_or_set(ctx, cgraph, isrc0, grad);
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_STEP: {
                    // noop
                } break;
                case QUANT_TENSOR_UNARY_OP_RELU: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, quant_tensor_step(ctx, src0), grad));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_SILU: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_silu_back(ctx, grad, src0));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_SIGMOID: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_sigmoid_back(ctx, grad, src0));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_EXP: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, tensor, grad));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_EXPM1: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, grad, quant_tensor_exp(ctx, src0)));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_SOFTPLUS: {
                    if (src0_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, grad, quant_tensor_sigmoid(ctx, src0)));
                    }
                } break;
                case QUANT_TENSOR_UNARY_OP_TANH: {
                    if (src0_needs_grads) {
                        struct quant_tensor_tensor * tanh_sq  = quant_tensor_sqr(ctx, tensor);
                        struct quant_tensor_tensor * one_m_sq = quant_tensor_scale_bias(ctx, tanh_sq, -1.0f, 1.0f);
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_mul(ctx, grad, one_m_sq));
                    }
                } break;
                default: {
                    fprintf(stderr, "%s: unsupported unary op for backward pass: %s\n",
                        __func__, quant_tensor_unary_op_name(quant_tensor_get_unary_op(tensor)));
                    QUANT_TENSOR_ABORT("fatal error");
                } //break;
            }
        } break;
        case QUANT_TENSOR_OP_CROSS_ENTROPY_LOSS: {
            if (src0_needs_grads) {
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_cross_entropy_loss_back(ctx, grad, src0, src1));
            }
            QUANT_TENSOR_ASSERT(!src1_needs_grads && "backward pass for labels not implemented");
        } break;
        case QUANT_TENSOR_OP_GLU: {
            switch (quant_tensor_get_glu_op(tensor)) {
                case QUANT_TENSOR_GLU_OP_SWIGLU: {
                    if (src0_needs_grads) {
                        QUANT_TENSOR_ASSERT(src1 && "backward pass only implemented for split swiglu");
                        quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_silu_back(ctx, quant_tensor_mul(ctx, grad, src1), src0));
                    }
                    if (src1_needs_grads) {
                        quant_tensor_add_or_set(ctx, cgraph, isrc1, quant_tensor_mul(ctx, quant_tensor_silu(ctx, src0), grad));
                    }
                } break;
                default: {
                    QUANT_TENSOR_ABORT("unsupported glu op for backward pass: %s", quant_tensor_glu_op_name(quant_tensor_get_glu_op(tensor)));
                } //break;
            }
        } break;
        case QUANT_TENSOR_OP_CONCAT: {
            const int32_t dim = quant_tensor_get_op_params_i32(tensor, 0);
            if (src0_needs_grads) {
                size_t offset = 0;
                struct quant_tensor_tensor * grad_a = quant_tensor_view_4d(ctx, grad,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3], offset);
                quant_tensor_add_or_set(ctx, cgraph, isrc0, quant_tensor_cont(ctx, grad_a));
            }
            if (src1_needs_grads) {
                size_t offset = src0->ne[dim] * grad->nb[dim];
                struct quant_tensor_tensor * grad_b = quant_tensor_view_4d(ctx, grad,
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3], offset);
                quant_tensor_add_or_set(ctx, cgraph, isrc1, quant_tensor_cont(ctx, grad_b));
            }
        } break;
        case QUANT_TENSOR_OP_NONE: {
            // noop
        } break;
        case QUANT_TENSOR_OP_COUNT:
        default: {
            QUANT_TENSOR_ABORT("%s: unsupported quant_tensor op for backward pass: %s\n", __func__, quant_tensor_op_name(tensor->op));
        } //break;
    }

    QUANT_TENSOR_ASSERT(!src0_needs_grads || quant_tensor_are_same_shape(src0, cgraph->grads[isrc0]));
    QUANT_TENSOR_ASSERT(!src1_needs_grads || quant_tensor_are_same_shape(src1, cgraph->grads[isrc1]));
    QUANT_TENSOR_ASSERT(!src2_needs_grads || quant_tensor_are_same_shape(src2, cgraph->grads[isrc2]));
}

static size_t quant_tensor_visit_parents_graph(struct quant_tensor_cgraph * cgraph, struct quant_tensor_tensor * node, bool compute) {
    if (node->op != QUANT_TENSOR_OP_NONE && compute) {
        node->flags |= QUANT_TENSOR_TENSOR_FLAG_COMPUTE;
    }

    const size_t node_hash_pos = quant_tensor_hash_find(&cgraph->visited_hash_set, node);
    QUANT_TENSOR_ASSERT(node_hash_pos != QUANT_TENSOR_HASHSET_FULL);

    if (quant_tensor_bitset_get(cgraph->visited_hash_set.used, node_hash_pos)) {
        // already visited

        if (compute) {
            // update the compute flag regardless
            for (int i = 0; i < QUANT_TENSOR_MAX_SRC; ++i) {
                struct quant_tensor_tensor * src = node->src[i];
                if (src && ((src->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0)) {
                    quant_tensor_visit_parents_graph(cgraph, src, true);
                }
            }
        }

        return node_hash_pos;
    }

    // This is the first time we see this node in the current graph.
    cgraph->visited_hash_set.keys[node_hash_pos] = node;
    quant_tensor_bitset_set(cgraph->visited_hash_set.used, node_hash_pos);
    cgraph->use_counts[node_hash_pos] = 0;

    for (int i = 0; i < QUANT_TENSOR_MAX_SRC; ++i) {
        const int k =
            (cgraph->order == QUANT_TENSOR_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT) ? i :
            (cgraph->order == QUANT_TENSOR_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT) ? (QUANT_TENSOR_MAX_SRC-1-i) :
            /* unknown order, just fall back to using i */ i;

        struct quant_tensor_tensor * src = node->src[k];
        if (src) {
            const size_t src_hash_pos = quant_tensor_visit_parents_graph(cgraph, src, compute);

            // Update the use count for this operand.
            cgraph->use_counts[src_hash_pos]++;
        }
    }

    if (node->op == QUANT_TENSOR_OP_NONE && !(node->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM)) {
        // reached a leaf node, not part of the gradient graph (e.g. a constant)
        QUANT_TENSOR_ASSERT(cgraph->n_leafs < cgraph->size);

        if (strlen(node->name) == 0) {
            quant_tensor_format_name(node, "leaf_%d", cgraph->n_leafs);
        }

        cgraph->leafs[cgraph->n_leafs] = node;
        cgraph->n_leafs++;
    } else {
        QUANT_TENSOR_ASSERT(cgraph->n_nodes < cgraph->size);

        if (strlen(node->name) == 0) {
            quant_tensor_format_name(node, "node_%d", cgraph->n_nodes);
        }

        cgraph->nodes[cgraph->n_nodes] = node;
        cgraph->n_nodes++;
    }

    return node_hash_pos;
}

static void quant_tensor_build_forward_impl(struct quant_tensor_cgraph * cgraph, struct quant_tensor_tensor * tensor, bool expand, bool compute) {
    if (!expand) {
        // QT-TRACKED-REFACTOR: this branch isn't accessible anymore, maybe move this to quant_tensor_build_forward_expand
        quant_tensor_graph_clear(cgraph);
    }

    const int n_old = cgraph->n_nodes;

    quant_tensor_visit_parents_graph(cgraph, tensor, compute);

    const int n_new = cgraph->n_nodes - n_old;
    QUANT_TENSOR_PRINT_DEBUG("%s: visited %d new nodes\n", __func__, n_new);

    if (n_new > 0) {
        // the last added node should always be starting point
        QUANT_TENSOR_ASSERT(cgraph->nodes[cgraph->n_nodes - 1] == tensor);
    }
}

struct quant_tensor_tensor * quant_tensor_build_forward_select(
        struct quant_tensor_cgraph  * cgraph,
        struct quant_tensor_tensor ** tensors,
        int                   n_tensors,
        int                   idx) {
    QUANT_TENSOR_ASSERT(idx >= 0 && idx < n_tensors);

    for (int i = 0; i < n_tensors; i++) {
        quant_tensor_build_forward_impl(cgraph, tensors[i], true, i == idx ? true : false);
    }

    return tensors[idx];
}

void quant_tensor_build_forward_expand(struct quant_tensor_cgraph * cgraph, struct quant_tensor_tensor * tensor) {
    quant_tensor_build_forward_impl(cgraph, tensor, true, true);
}

void quant_tensor_build_forward_order(struct quant_tensor_cgraph * cgraph, struct quant_tensor_tensor * tensor) {
    quant_tensor_build_forward_impl(cgraph, tensor, true, false);
}

void quant_tensor_build_backward_expand(
        struct quant_tensor_context *  ctx,
        struct quant_tensor_cgraph  *  cgraph,
        struct quant_tensor_tensor  ** grad_accs) {
    QUANT_TENSOR_ASSERT(cgraph->n_nodes > 0);
    QUANT_TENSOR_ASSERT(cgraph->grads);
    QUANT_TENSOR_ASSERT(cgraph->grad_accs);

    const int n_nodes_f = cgraph->n_nodes;

    memset(cgraph->grads,     0, cgraph->visited_hash_set.size*sizeof(struct quant_tensor_tensor *));
    memset(cgraph->grad_accs, 0, cgraph->visited_hash_set.size*sizeof(struct quant_tensor_tensor *));
    bool * grads_needed = calloc(cgraph->visited_hash_set.size, sizeof(bool));

    {
        bool any_params = false;
        bool any_loss   = false;
        for (int i = 0; i < n_nodes_f; ++i) {
            struct quant_tensor_tensor * node = cgraph->nodes[i];
            any_params = any_params || (node->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM);
            any_loss   = any_loss   || (node->flags & QUANT_TENSOR_TENSOR_FLAG_LOSS);
        }
        QUANT_TENSOR_ASSERT(any_params && "no trainable parameters found, did you forget to call quant_tensor_set_param?");
        QUANT_TENSOR_ASSERT(any_loss && "no training loss found, did you forget to call quant_tensor_set_loss?");
    }

    for (int i = 0; i < n_nodes_f; ++i) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];

        if (node->type == QUANT_TENSOR_TYPE_I32) {
            continue;
        }

        bool node_needs_grad = (node->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM) || (node->flags & QUANT_TENSOR_TENSOR_FLAG_LOSS);
        bool ignore_src[QUANT_TENSOR_MAX_SRC] = {false};
        switch (node->op) {
            // gradients in node->src[0] for one reason or another have no effect on output gradients
            case QUANT_TENSOR_OP_IM2COL:      // only used for its shape
            case QUANT_TENSOR_OP_IM2COL_BACK: // same as IM2COL
                ignore_src[0] = true;
                break;
            case QUANT_TENSOR_OP_UNARY: {
                const enum quant_tensor_unary_op uop = quant_tensor_get_unary_op(node);
                // SGN and STEP unary ops are piecewise constant
                if (uop == QUANT_TENSOR_UNARY_OP_SGN || uop == QUANT_TENSOR_UNARY_OP_STEP) {
                    ignore_src[0] = true;
                }
            } break;

            // gradients in node->src[1] for one reason or another have no effect on output gradients
            case QUANT_TENSOR_OP_CPY:           // gradients in CPY target are irrelevant
            case QUANT_TENSOR_OP_GET_ROWS:      // row indices not differentiable
            case QUANT_TENSOR_OP_GET_ROWS_BACK: // same as for GET_ROWS
            case QUANT_TENSOR_OP_ROPE:          // positions not differentiable
                ignore_src[1] = true;
                break;

            default:
                break;
        }
        for (int j = 0; j < QUANT_TENSOR_MAX_SRC; ++j) {
            if (!node->src[j] || ignore_src[j] || !grads_needed[quant_tensor_hash_find(&cgraph->visited_hash_set, node->src[j])]) {
                continue;
            }
            QUANT_TENSOR_ASSERT(node->src[j]->type == QUANT_TENSOR_TYPE_F32 || node->src[j]->type == QUANT_TENSOR_TYPE_F16);
            node_needs_grad = true;
            break;
        }
        if (!node_needs_grad) {
            continue;
        }

        // inplace operations are currently not supported
        QUANT_TENSOR_ASSERT(!node->view_src || node->op == QUANT_TENSOR_OP_CPY || node->op == QUANT_TENSOR_OP_SET_ROWS || node->op == QUANT_TENSOR_OP_VIEW ||
            node->op == QUANT_TENSOR_OP_RESHAPE || node->op == QUANT_TENSOR_OP_PERMUTE || node->op == QUANT_TENSOR_OP_TRANSPOSE);

        const size_t ihash = quant_tensor_hash_find(&cgraph->visited_hash_set, node);
        QUANT_TENSOR_ASSERT(ihash != QUANT_TENSOR_HASHSET_FULL);
        QUANT_TENSOR_ASSERT(quant_tensor_bitset_get(cgraph->visited_hash_set.used, ihash));
        if (grad_accs && grad_accs[i]) {
            cgraph->grad_accs[ihash] = grad_accs[i];
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        } else if (node->flags & QUANT_TENSOR_TENSOR_FLAG_LOSS) {
            // loss tensors always need a gradient accumulator
            cgraph->grad_accs[ihash] = quant_tensor_new_tensor(ctx, QUANT_TENSOR_TYPE_F32, QUANT_TENSOR_MAX_DIMS, node->ne);
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        }
        grads_needed[ihash] = true;
    }

    for (int i = n_nodes_f - 1; i >= 0; --i) {
        // inplace operations to add gradients are not created by quant_tensor_compute_backward except for gradient accumulation
        // use allocator to automatically make inplace operations
        quant_tensor_compute_backward(ctx, cgraph, i, grads_needed);
    }

    free(grads_needed);
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {
    void * ptr = *p;
    ptr = (void *) QUANT_TENSOR_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static size_t quant_tensor_graph_nbytes(size_t size, bool grads) {
    size_t hash_size = quant_tensor_hash_size(size * 2);
    void * p = (char *) 1024; // workaround for ubsan error "applying non-zero offset X to null pointer"
    incr_ptr_aligned(&p, sizeof(struct quant_tensor_cgraph), 1);
    incr_ptr_aligned(&p, size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)); // nodes
    incr_ptr_aligned(&p, size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)); // leafs
    incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t)); // use_counts
    incr_ptr_aligned(&p, hash_size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)); // hash keys
    if (grads) {
        incr_ptr_aligned(&p, hash_size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)); // grads
        incr_ptr_aligned(&p, hash_size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)); // grad_accs
    }
    incr_ptr_aligned(&p, quant_tensor_bitset_size(hash_size) * sizeof(quant_tensor_bitset_t), sizeof(quant_tensor_bitset_t));

    size_t nbytes = (size_t) p;
    return nbytes - 1024;
}

size_t quant_tensor_graph_overhead_custom(size_t size, bool grads) {
    return QUANT_TENSOR_OBJECT_SIZE + QUANT_TENSOR_PAD(quant_tensor_graph_nbytes(size, grads), QUANT_TENSOR_MEM_ALIGN);
}

size_t quant_tensor_graph_overhead(void) {
    return quant_tensor_graph_overhead_custom(QUANT_TENSOR_DEFAULT_GRAPH_SIZE, false);
}

struct quant_tensor_cgraph * quant_tensor_new_graph_custom(struct quant_tensor_context * ctx, size_t size, bool grads) {
    const size_t obj_size = quant_tensor_graph_nbytes(size, grads);
    struct quant_tensor_object * obj = quant_tensor_new_object(ctx, QUANT_TENSOR_OBJECT_TYPE_GRAPH, obj_size);
    struct quant_tensor_cgraph * cgraph = (struct quant_tensor_cgraph *) ((char *) ctx->mem_buffer + obj->offs);

    // the size of the hash table is doubled since it needs to hold both nodes and leafs
    size_t hash_size = quant_tensor_hash_size(size * 2);

    void * p = cgraph + 1;

    struct quant_tensor_tensor ** nodes_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *));
    struct quant_tensor_tensor ** leafs_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *));
    int32_t             * use_counts_ptr =         incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t));
    struct quant_tensor_tensor ** hash_keys_ptr  =         incr_ptr_aligned(&p, hash_size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *));
    struct quant_tensor_tensor ** grads_ptr      = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)) : NULL;
    struct quant_tensor_tensor ** grad_accs_ptr  = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct quant_tensor_tensor *), sizeof(struct quant_tensor_tensor *)) : NULL;

    quant_tensor_bitset_t * hash_used = incr_ptr_aligned(&p, quant_tensor_bitset_size(hash_size) * sizeof(quant_tensor_bitset_t), sizeof(quant_tensor_bitset_t));

    // check that we allocated the correct amount of memory
    assert(obj_size == (size_t)((char *)p - (char *)cgraph));

    *cgraph = (struct quant_tensor_cgraph) {
        /*.size         =*/ size,
        /*.n_nodes      =*/ 0,
        /*.n_leafs      =*/ 0,
        /*.nodes        =*/ nodes_ptr,
        /*.grads        =*/ grads_ptr,
        /*.grad_accs    =*/ grad_accs_ptr,
        /*.leafs        =*/ leafs_ptr,
        /*.use_counts   =*/ use_counts_ptr,
        /*.hash_table   =*/ { hash_size, hash_used, hash_keys_ptr },
        /*.order        =*/ QUANT_TENSOR_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT,
        /*.uid          =*/ 0,
    };

    quant_tensor_hash_set_reset(&cgraph->visited_hash_set);
    if (grads) {
        memset(cgraph->grads,     0, hash_size*sizeof(struct quant_tensor_tensor *));
        memset(cgraph->grad_accs, 0, hash_size*sizeof(struct quant_tensor_tensor *));
    }

    return cgraph;
}

struct quant_tensor_cgraph * quant_tensor_new_graph(struct quant_tensor_context * ctx) {
    return quant_tensor_new_graph_custom(ctx, QUANT_TENSOR_DEFAULT_GRAPH_SIZE, false);
}

struct quant_tensor_cgraph quant_tensor_graph_view(struct quant_tensor_cgraph * cgraph0, int i0, int i1) {
    struct quant_tensor_cgraph cgraph = {
        /*.size             =*/ 0,
        /*.n_nodes          =*/ i1 - i0,
        /*.n_leafs          =*/ 0,
        /*.nodes            =*/ cgraph0->nodes + i0,
        /*.grads            =*/ NULL, // gradients would need visited_hash_set
        /*.grad_accs        =*/ NULL,
        /*.leafs            =*/ NULL,
        /*.use_counts       =*/ cgraph0->use_counts,
        /*.visited_hash_set =*/ cgraph0->visited_hash_set,
        /*.order            =*/ cgraph0->order,
        /*.uid              =*/ 0
    };

    return cgraph;
}

void quant_tensor_graph_cpy(struct quant_tensor_cgraph * src, struct quant_tensor_cgraph * dst) {
    QUANT_TENSOR_ASSERT(dst->size >= src->n_leafs);
    QUANT_TENSOR_ASSERT(dst->size >= src->n_nodes);
    QUANT_TENSOR_ASSERT(dst->visited_hash_set.size >= src->visited_hash_set.size);

    dst->n_leafs = src->n_leafs;
    dst->n_nodes = src->n_nodes;
    dst->order   = src->order;

    for (int i = 0; i < src->n_leafs; ++i) {
        dst->leafs[i] = src->leafs[i];
    }

    for (int i = 0; i < src->n_nodes; ++i) {
        dst->nodes[i] = src->nodes[i];
    }

    for (size_t i = 0; i < src->visited_hash_set.size; ++i) {
        // copy all hashset keys (tensors) that are in use
        if (quant_tensor_bitset_get(src->visited_hash_set.used, i)) {
            size_t new_hash_pos = quant_tensor_hash_insert(&dst->visited_hash_set, src->visited_hash_set.keys[i]);
            dst->use_counts[new_hash_pos] = src->use_counts[i];
        }
    }

    if (dst->grads) {
        memset(dst->grads,     0, dst->visited_hash_set.size*sizeof(struct quant_tensor_tensor *));
        memset(dst->grad_accs, 0, dst->visited_hash_set.size*sizeof(struct quant_tensor_tensor *));
    }
    if (src->grads) {
        QUANT_TENSOR_ASSERT(dst->grads     != NULL);
        QUANT_TENSOR_ASSERT(dst->grad_accs != NULL);
        for (int i = 0; i < src->n_nodes; ++i) {
            const size_t igrad_src = quant_tensor_hash_find(&src->visited_hash_set, src->nodes[i]);
            const size_t igrad_dst = quant_tensor_hash_find(&dst->visited_hash_set, dst->nodes[i]);

            QUANT_TENSOR_ASSERT(igrad_src != QUANT_TENSOR_HASHSET_FULL);
            QUANT_TENSOR_ASSERT(quant_tensor_bitset_get(src->visited_hash_set.used, igrad_src));
            QUANT_TENSOR_ASSERT(igrad_dst != QUANT_TENSOR_HASHSET_FULL);
            QUANT_TENSOR_ASSERT(quant_tensor_bitset_get(dst->visited_hash_set.used, igrad_dst));

            dst->grads[igrad_dst]     = src->grads[igrad_src];
            dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
        }
    }
}

struct quant_tensor_cgraph * quant_tensor_graph_dup(struct quant_tensor_context * ctx, struct quant_tensor_cgraph * cgraph, bool force_grads) {
    struct quant_tensor_cgraph * result = quant_tensor_new_graph_custom(ctx, cgraph->size, cgraph->grads || force_grads);
    quant_tensor_graph_cpy(cgraph, result);
    return result;
}

struct quant_tensor_tensor * quant_tensor_set_zero(struct quant_tensor_tensor * tensor) {
    if (quant_tensor_is_empty(tensor)) {
        return tensor;
    }
    if (tensor->buffer) {
        quant_tensor_backend_tensor_memset(tensor, 0, 0, quant_tensor_nbytes(tensor));
    } else {
        QUANT_TENSOR_ASSERT(tensor->data);
        memset(tensor->data, 0, quant_tensor_nbytes(tensor));
    }
    return tensor;
}

void quant_tensor_graph_reset(struct quant_tensor_cgraph * cgraph) {
    if (!cgraph) {
        return;
    }
    QUANT_TENSOR_ASSERT(cgraph->grads != NULL);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * node     = cgraph->nodes[i];
        struct quant_tensor_tensor * grad_acc = quant_tensor_graph_get_grad_acc(cgraph, node);

        if (node->op == QUANT_TENSOR_OP_OPT_STEP_ADAMW) {
            // clear momenta
            quant_tensor_set_zero(node->src[2]);
            quant_tensor_set_zero(node->src[3]);
        }

        // initial gradients of loss should be 1, 0 otherwise
        if (grad_acc) {
            if (node->flags & QUANT_TENSOR_TENSOR_FLAG_LOSS) {
                QUANT_TENSOR_ASSERT(grad_acc->type == QUANT_TENSOR_TYPE_F32);
                QUANT_TENSOR_ASSERT(quant_tensor_is_scalar(grad_acc));

                const float onef = 1.0f;
                if (grad_acc->buffer) {
                    quant_tensor_backend_tensor_set(grad_acc, &onef, 0, sizeof(float));
                } else {
                    QUANT_TENSOR_ASSERT(grad_acc->data);
                    *((float *) grad_acc->data) = onef;
                }
            } else {
                quant_tensor_set_zero(grad_acc);
            }
        }
    }
}

void quant_tensor_graph_clear(struct quant_tensor_cgraph * cgraph) {
    cgraph->n_leafs = 0;
    cgraph->n_nodes = 0;
    quant_tensor_hash_set_reset(&cgraph->visited_hash_set);
}

int quant_tensor_graph_size(struct quant_tensor_cgraph * cgraph) {
    return cgraph->size;
}

struct quant_tensor_tensor * quant_tensor_graph_node(struct quant_tensor_cgraph * cgraph, int i) {
    if (i < 0) {
        QUANT_TENSOR_ASSERT(cgraph->n_nodes + i >= 0);
        return cgraph->nodes[cgraph->n_nodes + i];
    }

    QUANT_TENSOR_ASSERT(i < cgraph->n_nodes);
    return cgraph->nodes[i];
}

struct quant_tensor_tensor ** quant_tensor_graph_nodes(struct quant_tensor_cgraph * cgraph) {
    return cgraph->nodes;
}

int quant_tensor_graph_n_nodes(struct quant_tensor_cgraph * cgraph) {
    return cgraph->n_nodes;
}

void quant_tensor_graph_add_node(struct quant_tensor_cgraph * cgraph, struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(cgraph->size > cgraph->n_nodes);
    cgraph->nodes[cgraph->n_nodes] = tensor;
    cgraph->n_nodes++;
}

struct quant_tensor_tensor * quant_tensor_graph_get_tensor(const struct quant_tensor_cgraph * cgraph, const char * name) {
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct quant_tensor_tensor * leaf = cgraph->leafs[i];

        if (strcmp(leaf->name, name) == 0) {
            return leaf;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];

        if (strcmp(node->name, name) == 0) {
            return node;
        }
    }

    return NULL;
}

struct quant_tensor_tensor * quant_tensor_graph_get_grad(const struct quant_tensor_cgraph * cgraph, const struct quant_tensor_tensor * node) {
    const size_t igrad = quant_tensor_hash_find(&cgraph->visited_hash_set, node);
    return igrad != QUANT_TENSOR_HASHSET_FULL && quant_tensor_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grads ? cgraph->grads[igrad] : NULL;
}

struct quant_tensor_tensor * quant_tensor_graph_get_grad_acc(const struct quant_tensor_cgraph * cgraph, const struct quant_tensor_tensor * node) {
    const size_t igrad = quant_tensor_hash_find(&cgraph->visited_hash_set, node);
    return igrad != QUANT_TENSOR_HASHSET_FULL && quant_tensor_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grad_accs ? cgraph->grad_accs[igrad] : NULL;
}

void quant_tensor_graph_print(const struct quant_tensor_cgraph * cgraph) {
    QUANT_TENSOR_LOG_INFO("=== GRAPH ===\n");

    QUANT_TENSOR_LOG_INFO("n_nodes = %d\n", cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * node = cgraph->nodes[i];

        QUANT_TENSOR_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 ", %5" PRId64 "] %16s %s\n",
                i,
                node->ne[0], node->ne[1], node->ne[2],
                quant_tensor_op_name(node->op), (node->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM) ? "x" :
                      quant_tensor_graph_get_grad(cgraph, node) ? "g" : " ");
    }

    QUANT_TENSOR_LOG_INFO("n_leafs = %d\n", cgraph->n_leafs);
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct quant_tensor_tensor * node = cgraph->leafs[i];

        QUANT_TENSOR_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 "] %8s %16s\n",
                i,
                node->ne[0], node->ne[1],
                quant_tensor_op_name(node->op),
                quant_tensor_get_name(node));
    }

    QUANT_TENSOR_LOG_INFO("========================================\n");
}

static int quant_tensor_node_list_find_tensor(const struct quant_tensor_cgraph * cgraph,
                                      const int *                idxs,
                                      int                        count,
                                      const struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(cgraph && idxs);
    for (int i = 0; i < count; ++i) {
        const int node_idx = idxs[i];

        if (node_idx >= cgraph->n_nodes) {
            return -1;
        }
        if (cgraph->nodes[node_idx] == tensor) {
            return i;
        }
    }
    return -1;
}

static bool quant_tensor_is_constant(const struct quant_tensor_tensor * tensor) {
    return tensor->buffer != NULL && quant_tensor_backend_buffer_get_usage(tensor->buffer) == QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS && (tensor->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM) == 0;
}

bool quant_tensor_can_fuse_subgraph_ext(const struct quant_tensor_cgraph * cgraph,
                                const int *                node_idxs,
                                int                        count,
                                const enum quant_tensor_op *       ops,
                                const int *                outputs,
                                int                        num_outputs) {
    QUANT_TENSOR_ASSERT(outputs && num_outputs > 0);

    for (int i = 0; i < count; ++i) {
        if (node_idxs[i] >= cgraph->n_nodes) {
            return false;
        }

        const struct quant_tensor_tensor * node = cgraph->nodes[node_idxs[i]];

        if (node->op != ops[i]) {
            return false;
        }

        if ((node->flags & QUANT_TENSOR_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }

        if (quant_tensor_node_list_find_tensor(cgraph, outputs, num_outputs, node) != -1) {
            continue;
        }

        if (node->flags & QUANT_TENSOR_TENSOR_FLAG_OUTPUT) {
            return false;
        }

        int subgraph_uses = 0;
        for (int j = i + 1; j < count; ++j) {
            const struct quant_tensor_tensor * other_node = cgraph->nodes[node_idxs[j]];
            for (int src_idx = 0; src_idx < QUANT_TENSOR_MAX_SRC; src_idx++) {
                if (other_node->src[src_idx] == node) {
                    subgraph_uses++;
                }
            }
        }

        if (subgraph_uses != quant_tensor_node_get_use_count(cgraph, node_idxs[i])) {
            return false;
        }

        // if node is a view, check if the view_src and all its parent view_srcs are within the subgraph.
        // external view sources are allowed only for weight tensors, which are constant for this graph execution.
        struct quant_tensor_tensor * view_src = node->view_src;
        while (view_src) {
            if (quant_tensor_node_list_find_tensor(cgraph, node_idxs, count, view_src) == -1 && !quant_tensor_is_constant(view_src)) {
                return false;
            }
            view_src = view_src->view_src;
        }
    }

    return true;
}

// check if node is part of the graph
static bool quant_tensor_graph_find(const struct quant_tensor_cgraph * cgraph, const struct quant_tensor_tensor * node) {
    if (cgraph == NULL) {
        return true;
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i] == node) {
            return true;
        }
    }

    return false;
}

static struct quant_tensor_tensor * quant_tensor_graph_get_parent(const struct quant_tensor_cgraph * cgraph, const struct quant_tensor_tensor * node) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct quant_tensor_tensor * parent = cgraph->nodes[i];
        struct quant_tensor_tensor * grad = quant_tensor_graph_get_grad(cgraph, parent);

        if (grad == node) {
            return parent;
        }
    }

    return NULL;
}

static void quant_tensor_graph_dump_dot_node_edge(FILE * fp, const struct quant_tensor_cgraph * gb, struct quant_tensor_tensor * node, struct quant_tensor_tensor * parent, const char * label)  {
    struct quant_tensor_tensor * gparent = quant_tensor_graph_get_parent(gb, node);
    struct quant_tensor_tensor * gparent0 = quant_tensor_graph_get_parent(gb, parent);
    fprintf(fp, "  \"%p\" -> \"%p\" [ arrowhead = %s; style = %s; label = \"%s\"; ]\n",
            gparent0 ? (void *) gparent0 : (void *) parent,
            gparent ? (void *) gparent : (void *) node,
            gparent ? "empty" : "vee",
            gparent ? "dashed" : "solid",
            label);
}

static void quant_tensor_graph_dump_dot_leaf_edge(FILE * fp, struct quant_tensor_tensor * node, struct quant_tensor_tensor * parent, const char * label)  {
    fprintf(fp, "  \"%p\" -> \"%p\" [ label = \"%s\"; ]\n",
            (void *) parent,
            (void *) node,
            label);
}

void quant_tensor_graph_dump_dot(const struct quant_tensor_cgraph * gb, const struct quant_tensor_cgraph * cgraph, const char * filename) {
    char color[16];

    FILE * fp = quant_tensor_fopen(filename, "w");
    QUANT_TENSOR_ASSERT(fp);

    fprintf(fp, "digraph G {\n");
    fprintf(fp, "  newrank = true;\n");
    fprintf(fp, "  rankdir = TB;\n");

    for (int i = 0; i < gb->n_nodes; i++) {
        struct quant_tensor_tensor * node = gb->nodes[i];
        struct quant_tensor_tensor * grad = quant_tensor_graph_get_grad(gb, node);

        if (quant_tensor_graph_get_parent(gb, node) != NULL) {
            continue;
        }

        if (node->flags & QUANT_TENSOR_TENSOR_FLAG_PARAM) {
            snprintf(color, sizeof(color), "yellow");
        } else if (grad) {
            if (quant_tensor_graph_find(cgraph, node)) {
                snprintf(color, sizeof(color), "green");
            } else {
                snprintf(color, sizeof(color), "lightblue");
            }
        } else {
            snprintf(color, sizeof(color), "white");
        }

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, quant_tensor_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", quant_tensor_type_name(node->type));
        }

        if (quant_tensor_is_matrix(node)) {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], quant_tensor_op_symbol(node->op));
        } else {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], node->ne[2], quant_tensor_op_symbol(node->op));
        }

        if (grad) {
            fprintf(fp, " | <g>%s\"; ]\n", quant_tensor_op_symbol(grad->op));
        } else {
            fprintf(fp, "\"; ]\n");
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct quant_tensor_tensor * node = gb->leafs[i];

        snprintf(color, sizeof(color), "pink");

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"<x>",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, quant_tensor_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", quant_tensor_type_name(node->type));
        }

        fprintf(fp, "CONST %d [%" PRId64 ", %" PRId64 "]", i, node->ne[0], node->ne[1]);
        if (quant_tensor_nelements(node) < 5 && node->data != NULL) {
            fprintf(fp, " | (");
            for (int j = 0; j < quant_tensor_nelements(node); j++) {
                // QT-TRACKED: use quant-tensor-backend to obtain the tensor data
                //if (node->type == QUANT_TENSOR_TYPE_I8 || node->type == QUANT_TENSOR_TYPE_I16 || node->type == QUANT_TENSOR_TYPE_I32) {
                //    fprintf(fp, "%d", quant_tensor_get_i32_1d(node, j));
                //}
                //else if (node->type == QUANT_TENSOR_TYPE_F32 ||
                //         node->type == QUANT_TENSOR_TYPE_F16 ||
                //         node->type == QUANT_TENSOR_TYPE_BF16) {
                //    fprintf(fp, "%.1e", (double)quant_tensor_get_f32_1d(node, j));
                //}
                //else
                {
                    fprintf(fp, "#");
                }
                if (j < quant_tensor_nelements(node) - 1) {
                    fprintf(fp, ", ");
                }
            }
            fprintf(fp, ")");
        }
        fprintf(fp, "\"; ]\n");
    }

    for (int i = 0; i < gb->n_nodes; i++) {
        struct quant_tensor_tensor * node = gb->nodes[i];

        for (int j = 0; j < QUANT_TENSOR_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                quant_tensor_graph_dump_dot_node_edge(fp, gb, node, node->src[j], label);
            }
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct quant_tensor_tensor * node = gb->leafs[i];

        for (int j = 0; j < QUANT_TENSOR_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                quant_tensor_graph_dump_dot_leaf_edge(fp, node, node->src[j], label);
            }
        }
    }

    fprintf(fp, "}\n");

    fclose(fp);

    QUANT_TENSOR_LOG_INFO("%s: dot -Tpng %s -o %s.png && open %s.png\n", __func__, filename, filename, filename);
}

////////////////////////////////////////////////////////////////////////////////

void quant_tensor_set_input(struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(tensor->op == QUANT_TENSOR_OP_NONE);
    tensor->flags |= QUANT_TENSOR_TENSOR_FLAG_INPUT;
}

void quant_tensor_set_output(struct quant_tensor_tensor * tensor) {
    for (struct quant_tensor_tensor * cur = tensor; cur != NULL; cur = cur->view_src) {
        cur->flags |= QUANT_TENSOR_TENSOR_FLAG_OUTPUT;
    }
}

void quant_tensor_set_param(struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(tensor->op == QUANT_TENSOR_OP_NONE);
    tensor->flags |= QUANT_TENSOR_TENSOR_FLAG_PARAM;
}

void quant_tensor_set_loss(struct quant_tensor_tensor * tensor) {
    QUANT_TENSOR_ASSERT(quant_tensor_is_scalar(tensor));
    QUANT_TENSOR_ASSERT(tensor->type == QUANT_TENSOR_TYPE_F32);
    tensor->flags |= QUANT_TENSOR_TENSOR_FLAG_LOSS;
}

////////////////////////////////////////////////////////////////////////////////

void quant_tensor_quantize_init(enum quant_tensor_type type) {
    quant_tensor_critical_section_start();

    switch (type) {
        case QUANT_TENSOR_TYPE_IQ2_XXS:
        case QUANT_TENSOR_TYPE_IQ2_XS:
        case QUANT_TENSOR_TYPE_IQ2_S:
        case QUANT_TENSOR_TYPE_IQ1_S:
        case QUANT_TENSOR_TYPE_IQ1_M:   iq2xs_init_impl(type); break;
        case QUANT_TENSOR_TYPE_IQ3_XXS: iq3xs_init_impl(256); break;
        case QUANT_TENSOR_TYPE_IQ3_S:   iq3xs_init_impl(512); break;
        default: // nothing
            break;
    }

    quant_tensor_critical_section_end();
}

void quant_tensor_quantize_free(void) {
    quant_tensor_critical_section_start();

    iq2xs_free_impl(QUANT_TENSOR_TYPE_IQ2_XXS);
    iq2xs_free_impl(QUANT_TENSOR_TYPE_IQ2_XS);
    iq2xs_free_impl(QUANT_TENSOR_TYPE_IQ2_S);
    iq2xs_free_impl(QUANT_TENSOR_TYPE_IQ1_S);
    iq2xs_free_impl(QUANT_TENSOR_TYPE_IQ1_M);
    iq3xs_free_impl(256);
    iq3xs_free_impl(512);

    quant_tensor_critical_section_end();
}

bool quant_tensor_quantize_requires_imatrix(enum quant_tensor_type type) {
    return
        type == QUANT_TENSOR_TYPE_IQ2_XXS ||
        type == QUANT_TENSOR_TYPE_IQ2_XS  ||
        type == QUANT_TENSOR_TYPE_IQ1_S;//   ||
        //type == QUANT_TENSOR_TYPE_IQ1_M;
}

size_t quant_tensor_quantize_chunk(
        enum quant_tensor_type   type,
           const float * src,
                  void * dst,
               int64_t   start,
               int64_t   nrows,
               int64_t   n_per_row,
           const float * imatrix) {
    const int64_t n = nrows * n_per_row;

    if (quant_tensor_quantize_requires_imatrix(type)) {
        QUANT_TENSOR_ASSERT(imatrix != NULL);
    }

    QUANT_TENSOR_ASSERT(start % type_traits[type].blck_size == 0);
    QUANT_TENSOR_ASSERT(start % n_per_row == 0);

    quant_tensor_quantize_init(type); // this is noop if already initialized

    const size_t start_row = start / n_per_row;
    const size_t row_size  = quant_tensor_row_size(type, n_per_row);

    size_t result = 0;

    switch (type) {
        case QUANT_TENSOR_TYPE_Q1_0:    result = quantize_q1_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q2_0:    result = quantize_q2_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q4_0:    result = quantize_q4_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q4_1:    result = quantize_q4_1   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q5_0:    result = quantize_q5_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q5_1:    result = quantize_q5_1   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q8_0:    result = quantize_q8_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_MXFP4:   result = quantize_mxfp4  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_NVFP4:   result = quantize_nvfp4  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_F8_E4M3: result = quantize_f8_e4m3(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q2_K:    result = quantize_q2_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q3_K:    result = quantize_q3_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q4_K:    result = quantize_q4_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q5_K:    result = quantize_q5_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_Q6_K:    result = quantize_q6_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_TQ1_0:   result = quantize_tq1_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_TQ2_0:   result = quantize_tq2_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ2_XXS: result = quantize_iq2_xxs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ2_XS:  result = quantize_iq2_xs (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ3_XXS: result = quantize_iq3_xxs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ3_S:   result = quantize_iq3_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ2_S:   result = quantize_iq2_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ1_S:   result = quantize_iq1_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ1_M:   result = quantize_iq1_m  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ4_NL:  result = quantize_iq4_nl (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_IQ4_XS:  result = quantize_iq4_xs (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case QUANT_TENSOR_TYPE_F16:
            {
                size_t elemsize = sizeof(quant_tensor_fp16_t);
                quant_tensor_fp32_to_fp16_row(src + start, (quant_tensor_fp16_t *)dst + start, n);
                result = n * elemsize;
            } break;
        case QUANT_TENSOR_TYPE_BF16:
            {
                size_t elemsize = sizeof(quant_tensor_bf16_t);
                quant_tensor_fp32_to_bf16_row_ref(src + start, (quant_tensor_bf16_t *)dst + start, n);
                result = n * elemsize;
            } break;
        case QUANT_TENSOR_TYPE_F32:
            {
                size_t elemsize = sizeof(float);
                result = n * elemsize;
                memcpy((uint8_t *)dst + start * elemsize, src + start, result);
            } break;
        default:
            assert(false);
    }

    QUANT_TENSOR_ASSERT(result == nrows * row_size);

    return result;
}

////////////////////////////////////////////////////////////////////////////////

void quant_tensor_log_get(quant_tensor_log_callback * log_callback, void ** user_data) {
    *log_callback = g_logger_state.log_callback;
    *user_data    = g_logger_state.log_callback_user_data;
}

void quant_tensor_log_set(quant_tensor_log_callback log_callback, void * user_data) {
    g_logger_state.log_callback = log_callback ? log_callback : quant_tensor_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

void quant_tensor_threadpool_params_init(struct quant_tensor_threadpool_params * p, int n_threads) {
    p->n_threads  = n_threads;
    p->prio       = 0;     // default priority (usually means normal or inherited)
    p->poll       = 50;    // hybrid-polling enabled
    p->strict_cpu = false; // no strict placement (all threads share same cpumask)
    p->paused     = false; // threads are ready to go
    memset(p->cpumask, 0, QUANT_TENSOR_MAX_N_THREADS); // all-zero means use the default affinity (usually inherited)
}

struct quant_tensor_threadpool_params quant_tensor_threadpool_params_default(int n_threads) {
    struct quant_tensor_threadpool_params p;
    quant_tensor_threadpool_params_init(&p, n_threads);
    return p;
}

bool quant_tensor_threadpool_params_match(const struct quant_tensor_threadpool_params * p0, const struct quant_tensor_threadpool_params * p1) {
    if (p0->n_threads  != p1->n_threads  ) return false;
    if (p0->prio       != p1->prio       ) return false;
    if (p0->poll       != p1->poll       ) return false;
    if (p0->strict_cpu != p1->strict_cpu ) return false;
    return memcmp(p0->cpumask, p1->cpumask, QUANT_TENSOR_MAX_N_THREADS) == 0;
}
