/*
 * ptx-one-probe.c — why does gemm load and relu not?
 *
 * v8 proved every simplification of relu still answers 218, so the invalid
 * thing is a construct the PASSING kernels avoid. This probe loads the exact
 * gemm text (passes) and the exact relu text (fails) as written in the
 * engine, then relu with one gemm-only trait grafted at a time, so the
 * difference that matters is named.
 *
 *   cc ptx-one-probe.c -o one-probe -ldl && ./one-probe
 */
#include <dlfcn.h>
#include <stdio.h>
typedef int (*fn_int_0)(unsigned int);
typedef int (*fn_device_get)(int *, int);
typedef int (*fn_ctx_create)(void **, unsigned int, int);
typedef int (*fn_module_load)(void **, const void *);
#define HDR ".version 6.5\n.target sm_30\n.address_size 64\n"

static const char * GEMM_EXACT =
    ".visible .entry gemm_kernel(\n"
    "    .param .f32 alpha, .param .u64 A, .param .u64 B, .param .f32 beta, .param .u64 C,\n"
    "    .param .u32 M, .param .u32 N, .param .u32 K) {\n"
    "    .reg .u32 %tx, %ty, %bx, %by, %rCol, %rRow, %rM, %rN, %rK, %k, %aIdx, %bIdx, %cIdx;\n"
    "    .reg .f32 %fA, %fB, %fSum, %fAlpha, %fBeta, %fC;\n"
    "    .reg .pred %pExit, %pK;\n"
    "    .reg .u64 %ptr, %ptrA, %ptrB, %ptrC, %offset;\n"
    "\n"
    "    mov.u32 %tx, %tid.x; mov.u32 %ty, %tid.y;\n"
    "    mov.u32 %bx, %ctaid.x; mov.u32 %by, %ctaid.y;\n"
    "    mad.lo.u32 %rCol, %bx, 16, %tx;\n"
    "    mad.lo.u32 %rRow, %by, 16, %ty;\n"
    "    ld.param.u32 %rM, [M]; ld.param.u32 %rN, [N]; ld.param.u32 %rK, [K];\n"
    "    setp.ge.u32 %pExit, %rCol, %rN; @%pExit bra L_EXIT;\n"
    "    setp.ge.u32 %pExit, %rRow, %rM; @%pExit bra L_EXIT;\n"
    "\n"
    "    mov.f32 %fSum, 0.0; mov.u32 %k, 0;\n"
    "    ld.param.u64 %ptrA, [A]; ld.param.u64 %ptrB, [B];\n"
    "\n"
    "L_LOOP:\n"
    "    setp.ge.u32 %pK, %k, %rK; @%pK bra L_END_LOOP;\n"
    "    mad.lo.u32 %aIdx, %rRow, %rK, %k;\n"
    "    cvt.u64.u32 %offset, %aIdx; shl.b64 %offset, %offset, 2; add.u64 %ptr, %ptrA, %offset;\n"
    "    ld.global.f32 %fA, [%ptr];\n"
    "    mad.lo.u32 %bIdx, %k, %rN, %rCol;\n"
    "    cvt.u64.u32 %offset, %bIdx; shl.b64 %offset, %offset, 2; add.u64 %ptr, %ptrB, %offset;\n"
    "    ld.global.f32 %fB, [%ptr];\n"
    "    fma.rn.f32 %fSum, %fA, %fB, %fSum;\n"
    "    add.u32 %k, %k, 1;\n"
    "    bra L_LOOP;\n"
    "L_END_LOOP:\n"
    "    ld.param.f32 %fAlpha, [alpha]; ld.param.f32 %fBeta, [beta]; ld.param.u64 %ptrC, [C];\n"
    "    mul.f32 %fSum, %fSum, %fAlpha;\n"
    "    mad.lo.u32 %cIdx, %rRow, %rN, %rCol;\n"
    "    cvt.u64.u32 %offset, %cIdx; shl.b64 %offset, %offset, 2; add.u64 %ptr, %ptrC, %offset;\n"
    "    setp.eq.f32 %pExit, %fBeta, 0.0; @%pExit bra L_STORE;\n"
    "    ld.global.f32 %fC, [%ptr];\n"
    "    fma.rn.f32 %fSum, %fC, %fBeta, %fSum;\n"
    "L_STORE:\n"
    "    st.global.f32 [%ptr], %fSum;\n"
    "L_EXIT:\n"
    "    ret;\n"
    "}\n";

static const char * RELU_EXACT =
    ".visible .entry relu_kernel(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
    "    .reg .u32 %idx, %nt, %rN; .reg .pred %p; .reg .f32 %fX, %fZ; .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
    "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
    "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
    "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
    "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
    "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
    "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
    "L_EXIT: ret;\n"
    "}\n";

static const char * RELU_MULTILINE_PARAMS =
    ".visible .entry relu_kernel(\n"
    "    .param .u64 X, .param .u64 Y, .param .u32 N)\n"
    "{\n"
    "    .reg .u32 %idx, %nt, %rN; .reg .pred %p; .reg .f32 %fX, %fZ; .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
    "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
    "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
    "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
    "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
    "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
    "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
    "L_EXIT: ret;\n"
    "}\n";
static const char * RELU_SPLIT_REGS =
    ".visible .entry relu_kernel(.param .u64 X, .param .u64 Y, .param .u32 N) {\n"
    "    .reg .u32 %idx, %nt, %rN;\n"
    "    .reg .f32 %fX, %fZ;\n"
    "    .reg .pred %p;\n"
    "    .reg .u64 %ptrX, %ptrY, %offset, %ptr;\n"
    "\n"
    "    mov.u32 %idx, %ctaid.x; mov.u32 %nt, %ntid.x; mad.lo.u32 %idx, %idx, %nt, %tid.x;\n"
    "    ld.param.u32 %rN, [N]; setp.ge.u32 %p, %idx, %rN; @%p bra L_EXIT;\n"
    "    ld.param.u64 %ptrX, [X]; cvt.u64.u32 %offset, %idx; shl.b64 %offset, %offset, 2;\n"
    "    add.u64 %ptr, %ptrX, %offset; ld.global.f32 %fX, [%ptr];\n"
    "    mov.f32 %fZ, 0.0; max.f32 %fX, %fX, %fZ;\n"
    "    ld.param.u64 %ptrY, [Y]; add.u64 %ptr, %ptrY, %offset; st.global.f32 [%ptr], %fX;\n"
    "L_EXIT: ret;\n"
    "}\n";

struct entry {
    const char * name;
    const char * body;
};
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
    struct entry ENTRIES[] = {
        { "gemm-exact(pass-known)", GEMM_EXACT },
        { "relu-exact(fail-known)", RELU_EXACT },
        { "relu-multiline-params", RELU_MULTILINE_PARAMS },
        { "relu-split-regs", RELU_SPLIT_REGS },
        { "gemm-1line-params", NULL },
    };
    /* gemm with its params joined onto the entry line */
    static char gemm_1line[1 << 16];
    {
        const char * g = GEMM_EXACT;
        size_t gi = 0;
        gemm_1line[gi++] = ' ';
        for (const char * c = g; *c; c++) {
            if (*c == '\n') {
                gemm_1line[gi++] = ' ';
            } else
                gemm_1line[gi++] = *c;
        }
        gemm_1line[gi] = 0;
        ENTRIES[4].body = gemm_1line;
    }
    static char buf[1 << 18];
    const unsigned n = (unsigned) (sizeof(ENTRIES) / sizeof(ENTRIES[0]));
    for (unsigned i = 0; i < n; i++) {
        snprintf(buf, sizeof buf, "%s%s\n", HDR, ENTRIES[i].body);
        void * mod = 0;
        int r = cuModuleLoadData(&mod, buf);
        printf("%-26s %d%s\n", ENTRIES[i].name, r, r ? "  <-- INVALID" : "");
    }
    return 0;
}
