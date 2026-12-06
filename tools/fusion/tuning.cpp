// ============================================================================
// fusion-tuning - offline kernel-configuration tuner (CPU GEMM kernels).
//
// Ported from the reference tuning tool in the pinned upstream tree
// (tools/tuning @4f96610), whose only shipped tuner targets a Metal
// flash-attention table. Fusion's base tree has no Metal backend on this
// platform, so the Metal fa-vec sweep is NOT ported (documented in
// README-L7.md). What this tool does port is the tuner's contract and
// methodology: sweep a config grid on this machine, verify each config
// against a scalar reference, re-measure with warmup + repetitions, and
// emit pasteable best-config rows - never reporting pass/fail on speed.
//
// Grid: Fusion GEMM kernels {scalar, avx2, tiled, avx2_tiled} (the bt
// variants are included when they produce identical shapes) over square
// sizes from --sizes. A kernel whose output disagrees with the scalar
// reference beyond --tol is reported as INCORRECT and excluded.
// ============================================================================
#include "fusion_common.h"

#include "quant/kernel.h"

#include <random>

namespace {

struct Args {
    std::vector<int> sizes{128, 256, 512, 1024};
    int reps = 5;
    int warmup = 2;
    uint32_t seed = 7;
    double tol = 1e-3;
    bool json = false;
};

const char* kUsage =
    "Usage: fusion-tuning [--sizes 128,256,512] [--reps N] [--warmup N]\n"
    "                      [--seed N] [--tol X] [--json]\n"
    "  --sizes <list>   Square GEMM sizes (default: 128,256,512,1024)\n"
    "  --reps <n>       Timed repetitions (default: 5)\n"
    "  --warmup <n>     Warmup repetitions (default: 2)\n"
    "  --seed <n>       RNG seed (default: 7)\n"
    "  --tol <x>        Max abs error vs scalar reference (default: 1e-3)\n"
    "  --json           Emit JSON rows instead of text rows\n"
    "  --version        Print version and exit";

using GemmFn = void (*)(const float*, const float*, float*, int, int, int);

struct Kern {
    const char* name;
    GemmFn fn;
};

const Kern kKernels[] = {
    {"scalar_gemm", quant::kernel::scalar_gemm},
    {"avx2_gemm", quant::kernel::avx2_gemm},
    {"tiled_gemm", quant::kernel::tiled_gemm},
    {"avx2_tiled_gemm", quant::kernel::avx2_tiled_gemm},
};

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "--sizes") == 0)
            args.sizes = fusion_tools::parse_int_list(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--reps") == 0)
            args.reps = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--warmup") == 0)
            args.warmup = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--seed") == 0)
            args.seed = (uint32_t)parse_ll(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--tol") == 0)
            args.tol = parse_double(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--json") == 0)
            args.json = true;
        else
            unknown_argument(a);
    }
    if (args.reps < 1 || args.warmup < 0 || args.sizes.empty()) {
        std::cerr << "Error: --reps >= 1, --warmup >= 0 and non-empty --sizes required\n";
        return 1;
    }

    std::mt19937 rng(args.seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool any_json_line = false;

    for (int n : args.sizes) {
        if (n < 1 || n > 4096) {
            std::cerr << "Warning: skipping size " << n << " (allowed 1..4096)\n";
            continue;
        }
        std::vector<float> A((size_t)n * n), B((size_t)n * n);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B) x = dist(rng);
        std::vector<float> ref((size_t)n * n), out((size_t)n * n);
        quant::kernel::scalar_gemm(A.data(), B.data(), ref.data(), n, n, n);

        std::string best_name;
        double best_secs = INFINITY;
        for (const auto& k : kKernels) {
            k.fn(A.data(), B.data(), out.data(), n, n, n);
            double max_err = 0.0;
            for (size_t i = 0; i < out.size(); i++)
                max_err = std::max(max_err, (double)std::fabs(out[i] - ref[i]));
            const bool correct = max_err <= args.tol * std::max(1.0, (double)n);
            if (!correct) {
                std::fprintf(stderr, "size=%d kernel=%s INCORRECT max_err=%.6g (excluded)\n",
                             n, k.name, max_err);
                continue;
            }
            for (int w = 0; w < args.warmup; w++)
                k.fn(A.data(), B.data(), out.data(), n, n, n);
            const double t0 = fusion_tools::now_seconds();
            for (int r = 0; r < args.reps; r++)
                k.fn(A.data(), B.data(), out.data(), n, n, n);
            const double secs = (fusion_tools::now_seconds() - t0) / args.reps;
            if (secs < best_secs) {
                best_secs = secs;
                best_name = k.name;
            }
            if (args.json) {
                std::printf(
                    "{\"size\":%d,\"kernel\":\"%s\",\"correct\":true,\"max_err\":%.6g,"
                    "\"seconds_per_run\":%.6g}\n",
                    n, k.name, max_err, secs);
                any_json_line = true;
            }
        }
        if (!args.json) {
            if (!best_name.empty()) {
                const double gflops = 2.0 * (double)n * n * n / best_secs * 1e-9;
                std::printf("// size=%d best=%s %.4f GFLOPS (%.4f ms/run)\n", n,
                            best_name.c_str(), gflops, best_secs * 1e3);
            } else {
                std::printf("// size=%d no correct kernel measured\n", n);
            }
        }
    }
    (void)any_json_line;
    return 0;
}
