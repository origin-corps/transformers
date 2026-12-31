/*
 * ptx-min-probe.c — bisect the invalid construct in relu_kernel.
 * v7 proved the header + PTX 6.5/sm_30 load fine (trivial kernel = 0) and
 * gemm/softmax/attention/layernorm entries load, while relu's own body answers
 * 218. This probe loads relu's body with ONE construct removed at a time,
 * plus a set of synthetic candidates, naming the smallest body that loads.
 *
 *   cc ptx-min-probe.c -o min-probe -ldl && ./min-probe
 */
#include <dlfcn.h>
#include <stdio.h>
typedef int (*fn_int_0)(unsigned int);
typedef int (*fn_device_get)(int *, int);
typedef int (*fn_ctx_create)(void **, unsigned int, int);
typedef int (*fn_module_load)(void **, const void *);

#define HDR ".version 6.5\n.target sm_30\n.address_size 64\n"

static const struct {
    const char * name;
    const char * ptx;
} CASES[] = {
    { "relu-as-written",
      ".visible .entry k(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
      "    .reg .u32 %idx, %nt, %rN; .reg .pred %p; .reg .f32 %fX, %fZ; .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
      "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
      "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
      "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
      "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
      "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
      "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
      "L_EXIT: ret;\n}\n" },
    { "relu-label-on-own-line",
      ".visible .entry k(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
      "    .reg .u32 %idx, %nt, %rN; .reg .pred %p; .reg .f32 %fX, %fZ; .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
      "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
      "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
      "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
      "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
      "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
      "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
      "L_EXIT:\n    ret;\n}\n" },
    { "relu-multiline-regs",
      ".visible .entry k(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
      "    .reg .u32 %idx, %nt, %rN;\n    .reg .pred %p;\n    .reg .f32 %fX, %fZ;\n"
      "    .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
      "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
      "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
      "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
      "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
      "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
      "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
      "L_EXIT:\n    ret;\n}\n" },
    { "relu-no-ntid",
      ".visible .entry k(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
      "    .reg .u32 %idx, %rN; .reg .pred %p; .reg .f32 %fX, %fZ; .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
      "    mov.u32 %idx, %ctaid.x; mad.lo.u32 %idx, %idx, 256, %tid.x;\n"
      "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
      "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
      "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
      "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
      "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
      "L_EXIT:\n    ret;\n}\n" },
    { "relu-no-f32z",
      ".visible .entry k(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
      "    .reg .u32 %idx, %nt, %rN; .reg .pred %p; .reg .f32 %fX; .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
      "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
      "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
      "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
      "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
      "    max.f32 %fX, %fX, 0f00000000;\n"
      "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
      "L_EXIT:\n    ret;\n}\n" },
    { "minimal-elementwise",
      ".visible .entry k(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
      "    .reg .u32 %i, %n;\n    .reg .u64 %a, %b, %o;\n    .reg .f32 %v;\n"
      "    mov.u32 %i, %ctaid.x;\n    ld.param.u32 %n, [N];\n"
      "    setp.ge.u32 %p, %i, %n; @%p bra D; ld.param.u64 %a, [X]; cvt.u64.u32 %o, %i; shl.b64 %o, %o, 2;\n"
      "    add.u64 %a, %a, %o; ld.global.f32 %v, [%a];\n    ld.param.u64 %b, [Y]; add.u64 %b, %b, %o; st.global.f32 "
      "[%b], %v;\n"
      "D:\n    ret;\n}\n" },
    { "reduce-shared-extern",
      ".visible .entry k(.param .u64 R) {\n"
      "    .reg .u32 %t; .reg .f32 %v;\n    .extern .shared .align 4 .b8 s[];\n"
      "    mov.u32 %t, %tid.x; cvt.u64.u32 %o, %t;\n"
      "    mov.u64 %p, s; add.u64 %p, %p, %o; st.shared.f32 [%p], 0f3f800000;\n"
      "    bar.sync 0;\n    ret;\n}\n" },
};
static const char * HDR2 = ".version 6.5\n.target sm_30\n.address_size 64\n.shared .align 4 .b8 smem_rs[4096];\n";
static const char * CASE_SHARED_MODULE =
    ".visible .entry k(.param .u64 R) {\n"
    "    .reg .u32 %t; .reg .u64 %o, %p;\n    .extern .shared .align 4 .b8 smem_rs[];\n"
    "    mov.u32 %t, %tid.x; cvt.u64.u32 %o, %t;\n    shl.b64 %o, %o, 2;\n"
    "    mov.u64 %p, smem_rs; add.u64 %p, %p, %o; st.shared.f32 [%p], 0f3f800000;\n"
    "    bar.sync 0;\n    ret;\n}\n";

int main(void) {
    void * lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!lib) {
        printf("dlopen failed: %s\n", dlerror());
        return 1;
    }
    fn_int_0 cuInit = (fn_int_0) dlsym(lib, "cuInit");
    fn_device_get cuDeviceGet = (fn_device_get) dlsym(lib, "cuDeviceGet");
    fn_ctx_create cuCtxCreate = (fn_ctx_create) dlsym(lib, "cuCtxCreate");
    fn_module_load cuModuleLoadData = (fn_module_load) dlsym(lib, "cuModuleLoadData");
    if (cuInit(0) != 0) {
        printf("cuInit failed\n");
        return 1;
    }
    int dev = 0;
    cuDeviceGet(&dev, 0);
    void * ctx = 0;
    if (cuCtxCreate(&ctx, 0, dev) != 0) {
        printf("ctx failed\n");
        return 1;
    }
    static char buf[1 << 18];
    for (unsigned i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) {
        snprintf(buf, sizeof buf, "%s%s", HDR, CASES[i].ptx);
        void * mod = 0;
        int r = cuModuleLoadData(&mod, buf);
        printf("%-28s %d%s\n", CASES[i].name, r, r ? "  <-- INVALID" : "");
    }
    snprintf(buf, sizeof buf, "%s%s", HDR2, CASE_SHARED_MODULE);
    void * mod = 0;
    int r = cuModuleLoadData(&mod, buf);
    printf("%-28s %d%s\n", "shared-module-scope", r, r ? "  <-- INVALID" : "");
    return 0;
}
