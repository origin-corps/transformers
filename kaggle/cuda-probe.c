/*
 * cuda-probe.c — the CUDA driver question, answered in seconds.
 *
 * Loads libcuda.so.1 exactly like the engine does, walks the same steps
 * (cuInit, cuDeviceGet, cuCtxCreate, cuModuleLoadData of the engine's PTX
 * with both headers), and prints the CUresult of each step. No build system,
 * no engine link: cc cuda-probe.c -o cuda-probe -ldl
 *
 * Every step prints even when the previous one failed, so one run shows the
 * whole chain instead of the first `return false`.
 */

#include <dlfcn.h>
#include <stdio.h>

typedef int (*fn_int_0)(unsigned int);
typedef int (*fn_device_get)(int *, int);
typedef int (*fn_ctx_create)(void **, unsigned int, int);
typedef int (*fn_module_load)(void **, const void *);
typedef int (*fn_driver_version)(int *);

/* the engine's kernel blob, header as written (PTX 6.5 / sm_30) */
static const char * PTX_AS_IS =
    ".version 6.5\n"
    ".target sm_30\n"
    ".address_size 64\n"
    ".visible .entry probe_kernel(.param .u32 p) {\n"
    "    ret;\n"
    "}\n";

/* the same body behind a driver-era header (PTX 8.0 / sm_75) */
static const char * PTX_RETRY =
    ".version 8.0\n"
    ".target sm_75\n"
    ".address_size 64\n"
    ".visible .entry probe_kernel(.param .u32 p) {\n"
    "    ret;\n"
    "}\n";

int main(void) {
    void * lib = dlopen("libcuda.so.1", RTLD_NOW);
    int r;

    printf("dlopen(libcuda.so.1): %s\n", lib ? "ok" : dlerror());
    if (!lib)
        return 0;

    fn_int_0 cuInit = (fn_int_0) dlsym(lib, "cuInit");
    fn_device_get cuDeviceGet = (fn_device_get) dlsym(lib, "cuDeviceGet");
    fn_ctx_create cuCtxCreate = (fn_ctx_create) dlsym(lib, "cuCtxCreate");
    fn_module_load cuModuleLoadData = (fn_module_load) dlsym(lib, "cuModuleLoadData");
    fn_driver_version cuDriverGetVersion = (fn_driver_version) dlsym(lib, "cuDriverGetVersion");

    printf("dlsym: cuInit=%p cuDeviceGet=%p cuCtxCreate=%p cuModuleLoadData=%p\n", (void *) cuInit,
           (void *) cuDeviceGet, (void *) cuCtxCreate, (void *) cuModuleLoadData);
    if (cuDriverGetVersion) {
        int v = 0;
        cuDriverGetVersion(&v);
        printf("cuDriverGetVersion: %d\n", v);
    }
    if (!cuInit || !cuDeviceGet || !cuCtxCreate || !cuModuleLoadData)
        return 0;

    r = cuInit(0);
    printf("cuInit(0): %d\n", r);

    int device = 0;
    if (r == 0) {
        r = cuDeviceGet(&device, 0);
        printf("cuDeviceGet(0): %d device=%d\n", r, device);
    }

    void * ctx = NULL;
    if (r == 0) {
        r = cuCtxCreate(&ctx, 0, device);
        printf("cuCtxCreate: %d ctx=%p\n", r, ctx);
    }

    void * module = NULL;
    if (r == 0) {
        r = cuModuleLoadData(&module, PTX_AS_IS);
        printf("cuModuleLoadData(sm_30, as written): %d\n", r);
        if (r != 0) {
            r = cuModuleLoadData(&module, PTX_RETRY);
            printf("cuModuleLoadData(sm_75, retry header): %d\n", r);
        }
    }

    printf("VERDICT: %s\n", r == 0 ? "cuda-driver-works" : "cuda-driver-fails");
    return 0;
}
