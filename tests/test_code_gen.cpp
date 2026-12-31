// test_code_gen.cpp — template string-correctness GEMM/attn/norm x AVX2/AVX512/NEON + compile-smoke
#include "quant/code_gen.h"
#include "quant/test.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

using namespace quant;
using namespace quant::code_gen;

namespace {

bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

}  // namespace

static void test_gemm_templates() {
    TEST_SUITE("codegen gemm");
    CodeGenerator gen;

    std::string avx2 = gen.generate_gemm(16, 16, 16, SIMDTarget::AVX2);
    TEST_CHECK(!avx2.empty(), "gemm avx2 non-empty");
    TEST_CHECK(contains(avx2, "quant_gemm"), "gemm avx2 defines quant_gemm");
    TEST_CHECK(contains(avx2, "immintrin.h"), "gemm avx2 includes x86 simd header");

    std::string avx512 = gen.generate_gemm(16, 16, 16, SIMDTarget::AVX512);
    TEST_CHECK(!avx512.empty(), "gemm avx512 non-empty");
    TEST_CHECK(contains(avx512, "quant_gemm"), "gemm avx512 defines quant_gemm");
    TEST_CHECK(contains(avx512, "immintrin.h"), "gemm avx512 includes x86 simd header");

    std::string neon = gen.generate_gemm(16, 16, 16, SIMDTarget::NEON);
    TEST_CHECK(!neon.empty(), "gemm neon non-empty");
    TEST_CHECK(contains(neon, "quant_gemm"), "gemm neon defines quant_gemm");
    TEST_CHECK(!contains(neon, "immintrin.h"), "gemm neon has no x86 simd header");
}

static void test_attention_templates() {
    TEST_SUITE("codegen attention");
    CodeGenerator gen;

    std::string avx2 = gen.generate_attention(8, 16, 2, SIMDTarget::AVX2);
    TEST_CHECK(!avx2.empty(), "attn avx2 non-empty");
    TEST_CHECK(contains(avx2, "quant_attention"), "attn avx2 defines quant_attention");
    TEST_CHECK(contains(avx2, "scale"), "attn avx2 has scale factor");
    TEST_CHECK(contains(avx2, "_mm256_"), "attn avx2 uses avx2 intrinsics");

    std::string avx512 = gen.generate_attention(8, 16, 2, SIMDTarget::AVX512);
    TEST_CHECK(!avx512.empty(), "attn avx512 non-empty");
    TEST_CHECK(contains(avx512, "quant_attention"), "attn avx512 defines quant_attention");
    TEST_CHECK(contains(avx512, "_mm512_"), "attn avx512 uses avx512 intrinsics");

    std::string neon = gen.generate_attention(8, 16, 2, SIMDTarget::NEON);
    TEST_CHECK(!neon.empty(), "attn neon non-empty");
    TEST_CHECK(contains(neon, "quant_attention"), "attn neon defines quant_attention");
    // Security audit 3 / A1: the NEON branch now emits the scalar loop (its
    // float32x4_t intrinsics need arm_neon.h, which the emitted prologue does
    // not carry; the old vector-looking emission `vfloat` never compiled).
    TEST_CHECK(contains(neon, "dot += Q[i * hd + d] * K[j * hd + d];"),
               "attn neon emits the scalar dot loop (compiling fallback)");
    TEST_CHECK(!contains(neon, "_mm256_") && !contains(neon, "_mm512_"), "attn neon uses no x86 intrinsics");
}

static void test_norm_templates() {
    TEST_SUITE("codegen norm");
    CodeGenerator gen;

    std::string avx2 = gen.generate_rms_norm(32, SIMDTarget::AVX2);
    TEST_CHECK(!avx2.empty(), "rms avx2 non-empty");
    TEST_CHECK(contains(avx2, "quant_rms_norm"), "rms avx2 defines quant_rms_norm");
    TEST_CHECK(contains(avx2, "sqrtf"), "rms avx2 normalizes by rms");

    std::string avx512 = gen.generate_rms_norm(32, SIMDTarget::AVX512);
    TEST_CHECK(!avx512.empty(), "rms avx512 non-empty");
    TEST_CHECK(contains(avx512, "quant_rms_norm"), "rms avx512 defines quant_rms_norm");

    std::string neon = gen.generate_rms_norm(32, SIMDTarget::NEON);
    TEST_CHECK(!neon.empty(), "rms neon non-empty");
    TEST_CHECK(contains(neon, "quant_rms_norm"), "rms neon defines quant_rms_norm");

    std::string ln = gen.generate_layer_norm(32, SIMDTarget::AVX2);
    TEST_CHECK(contains(ln, "quant_layer_norm"), "layer_norm defines quant_layer_norm");
    TEST_CHECK(contains(ln, "mean"), "layer_norm centers by mean");
}

static void test_simd_headers() {
    TEST_SUITE("codegen headers");
    CodeGenerator gen;

    std::string avx2 = gen.generate_avx2_header();
    TEST_CHECK(contains(avx2, "_mm256_"), "avx2 header wraps _mm256 intrinsics");
    TEST_CHECK(contains(avx2, "QUANT_HAS_AVX2"), "avx2 header defines feature macro");

    std::string avx512 = gen.generate_avx512_header();
    TEST_CHECK(contains(avx512, "_mm512_"), "avx512 header wraps _mm512 intrinsics");
    TEST_CHECK(contains(avx512, "QUANT_HAS_AVX512"), "avx512 header defines feature macro");

    std::string neon = gen.generate_neon_header();
    TEST_CHECK(contains(neon, "arm_neon.h"), "neon header includes arm_neon.h");
    TEST_CHECK(contains(neon, "vld1q_f32"), "neon header wraps neon loads");
}

static void test_optimized_kernel_api() {
    TEST_SUITE("codegen kernel api");
    CodeGenerator gen;

    KernelSpec spec;
    spec.type = KernelType::GEMM;
    spec.M = 16;
    spec.N = 16;
    spec.K = 16;
    spec.simd = SIMDTarget::AVX2;
    GeneratedKernel gk = gen.generate_optimized_kernel(spec);
    TEST_CHECK(!gk.source_code.empty(), "optimized kernel has source");
    TEST_CHECK(contains(gk.function_name, "quant_kernel_gemm"), "kernel name encodes gemm");
    TEST_CHECK(contains(gk.function_name, "avx2"), "kernel name encodes simd target");
    TEST_CHECK(contains(gk.source_code, "quant_gemm"), "optimized gemm source defines quant_gemm");
}

static void test_compile_smoke() {
    TEST_SUITE("codegen compile-smoke");
    CodeGenerator gen;

    std::string gemm = gen.generate_gemm(16, 16, 16, SIMDTarget::AVX2);
    CodeValidationResult r_gemm = gen.validate(gemm);
    TEST_CHECK(r_gemm.syntax_valid, "gemm template passes syntax validation");
    printf("  [info] gemm compiles=%d\n", (int) r_gemm.compiles);

    std::string attn = gen.generate_attention(8, 16, 2, SIMDTarget::AVX2);
    CodeValidationResult r_attn = gen.validate(attn);
    TEST_CHECK(r_attn.syntax_valid, "attention template passes syntax validation");
    printf("  [info] attention compiles=%d\n", (int) r_attn.compiles);

    std::string norm = gen.generate_rms_norm(32, SIMDTarget::AVX2);
    CodeValidationResult r_norm = gen.validate(norm);
    TEST_CHECK(r_norm.syntax_valid, "rms_norm template passes syntax validation");
    printf("  [info] rms_norm compiles=%d\n", (int) r_norm.compiles);

    CodeValidationResult bad = gen.validate("this is definitely not valid c++ code ((((");
    TEST_CHECK(!bad.syntax_valid, "validator rejects garbage input");

    // PROD round-2: was `(void)cc; TEST_CHECK(true)` — vacuous. compile_code
    // really invokes the compiler (code_gen.cpp:958-961). BUT the invocation
    // is a bare `cl.exe`/`g++` with no toolchain env guarantee: outside a
    // VS dev-prompt it fails C1034 (no include path) even for valid code.
    // So: garbage must ALWAYS be rejected; valid code must compile WHEN the
    // toolchain is present, else honest-skip (never a fake pass/fail).
    TEST_CHECK(!gen.compile_code("this is definitely not valid c++ code (((("), "compile_code rejects garbage");
    {
        // Toolchain probe: a trivial TU must compile iff the env is sane.
        // validate()'s coarse syntax gate requires "void" or extern "C" in the
        // text; a probe TU without it read as syntax-invalid and made every
        // compile gate below skip vacuously.
        bool toolchain_ok = gen.compile_code("#include <cstdint>\nvoid probe_fn() { }\n");
        printf("  [info] toolchain present=%d\n", (int) toolchain_ok);
        bool cc = gen.compile_code(gemm);
        printf("  [info] compile_code(valid gemm)=%d\n", (int) cc);
        if (toolchain_ok) {
            TEST_CHECK(cc, "compile_code accepts the valid gemm template");
        } else {
            printf("  [info] SKIP compile-accept (no toolchain in this env)\n");
            TEST_CHECK(true, "compile-accept skipped honestly without toolchain");
        }
        if (toolchain_ok) {
            // Security audit 3 (A1/A6 regression): the SIMD branches emitted
            // `_mm256_float` and nonexistent _mm*_exp_ps/_mm*_tanh_ps for
            // months because no test ever compiled them. Each emitted kernel
            // must compile.
            TEST_CHECK(gen.compile_code(gen.generate_attention(8, 16, 2, SIMDTarget::AVX2)),
                       "compile: attention AVX2 emits compiling source");
            TEST_CHECK(gen.compile_code(gen.generate_attention(8, 16, 2, SIMDTarget::AVX512)),
                       "compile: attention AVX512 emits compiling source");
            TEST_CHECK(gen.compile_code(gen.generate_silu(64, SIMDTarget::AVX2)),
                       "compile: silu AVX2 emits compiling source");
            TEST_CHECK(gen.compile_code(gen.generate_gelu(64, SIMDTarget::AVX512)),
                       "compile: gelu AVX512 emits compiling source");
            TEST_CHECK(gen.compile_code(gen.generate_relu(64, SIMDTarget::AVX2)),
                       "compile: relu AVX2 emits compiling source");
        }
    }
}

// V20 regression (2026-11-13): the JIT attention generator used to emit a stack array
// capped at 2048 while its loops ran to seq_len — a stack overflow in generated code for
// any seq_len > 2048, and the only caller (code_gen.cpp generate_kernel_for_shape) passed
// spec.M with no clamp. Nothing here used to exercise seq_len > 2048 (tests called
// generate_attention(8, ...) only), so the overflow path was untested. These rows close that.
static void test_attention_v20_budget() {
    TEST_SUITE("codegen attention v20 budget");
    CodeGenerator gen;

    // 1. Small shapes still generate.
    std::string small = gen.generate_attention(8, 16, 2, SIMDTarget::SCALAR);
    TEST_CHECK(!small.empty(), "attn seq_len=8 still generates");

    // 2. At the 2048 ceiling the buffer is heap-sized to the REAL seq_len — the old
    //    `float scores[2048]` truncation is gone.
    std::string cap = gen.generate_attention(2048, 16, 2, SIMDTarget::SCALAR);
    TEST_CHECK(!cap.empty(), "attn seq_len=2048 generates (at the ceiling)");
    TEST_CHECK(contains(cap, "std::vector<float> scores(static_cast<size_t>(seq_len), 0.0f)"),
               "attn emits a heap score buffer sized to the real seq_len");
    TEST_CHECK(!contains(cap, "2048];"), "attn no longer emits the capped 2048 stack array");
    TEST_CHECK(contains(cap, "#include <vector>"), "attn prologue includes <vector>");

    // 3. Above the ceiling the generator boundary fails LOUD (throws), naming gate V20 —
    //    it must never emit a silently truncated or overflowable kernel.
    {
        bool threw = false;
        std::string msg;
        try {
            (void) gen.generate_attention(2049, 16, 2, SIMDTarget::SCALAR);
        } catch (const std::invalid_argument & e) {
            threw = true;
            msg = e.what();
        }
        TEST_CHECK(threw, "attn seq_len=2049 throws invalid_argument (V20 gate)");
        TEST_CHECK(contains(msg, "V20"), "2049 rejection message names gate V20");
    }
    {
        bool threw = false;
        try {
            (void) gen.generate_attention(8224, 16, 2, SIMDTarget::SCALAR);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        TEST_CHECK(threw, "attn seq_len=8224 throws at the generator boundary");
    }
    {
        bool threw = false;
        try {
            (void) gen.generate_attention(32768, 16, 2, SIMDTarget::SCALAR);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        TEST_CHECK(threw, "attn seq_len=32768 throws at the generator boundary");
    }

    // 4. Non-positive shapes throw too (the old code emitted `float scores[0]` — UB).
    {
        bool threw = false;
        try {
            (void) gen.generate_attention(0, 16, 2, SIMDTarget::SCALAR);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        TEST_CHECK(threw, "attn seq_len=0 throws (old code emitted a zero-size array)");
    }
    {
        bool threw = false;
        try {
            (void) gen.generate_attention(8, 0, 2, SIMDTarget::SCALAR);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        TEST_CHECK(threw, "attn head_dim=0 throws");
    }

    // 5. The caller path clamps loud: generate_kernel_for_shape with spec.M > 2048
    //    must throw instead of generating.
    {
        bool threw = false;
        KernelSpec spec;
        spec.type = KernelType::ATTENTION;
        spec.M = 8224;
        spec.N = 16;
        spec.K = 2;
        spec.simd = SIMDTarget::SCALAR;
        try {
            (void) gen.generate_kernel_for_shape(spec);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        TEST_CHECK(threw, "generate_kernel_for_shape rejects spec.M=8224 (caller clamp)");
    }

    // 6. The attention_basic template gets the same heap-buffer treatment — its stack
    //    array `float scores[{{SEQ_LEN}}]` was a stack-exhaustion risk at large SEQ_LEN.
    {
        std::unordered_map<std::string, std::string> vars;
        vars["{{SEQ_LEN}}"] = "8224";
        vars["{{HEAD_DIM}}"] = "64";
        vars["{{NUM_HEADS}}"] = "2";
        std::string t = gen.apply_template("attention_basic", vars);
        TEST_CHECK(contains(t, "std::vector<float> scores(static_cast<size_t>(8224), 0.0f)"),
                   "attention_basic template emits a heap buffer at SEQ_LEN=8224");
        TEST_CHECK(!contains(t, "float scores[8224]"),
                   "attention_basic template no longer emits a SEQ_LEN stack array");
        TEST_CHECK(contains(t, "#include <vector>"), "attention_basic template includes <vector>");
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("Transformers-Fusion — CodeGen Test Suite\n");
    printf("==========================================\n");

    test_gemm_templates();
    test_attention_templates();
    test_norm_templates();
    test_simd_headers();
    test_optimized_kernel_api();
    test_compile_smoke();
    test_attention_v20_budget();

    printf("\n==========================================\n");
    return TEST_REPORT() > 0 ? 1 : 0;
}
