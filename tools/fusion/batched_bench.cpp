// ============================================================================
// fusion-batched-bench - parallel-sequence throughput sweep.
//
// Ported from the reference batched-bench tool in the pinned upstream tree
// (tools/batched-bench/batched-bench.cpp @4f96610): PP phase feeds `pl`
// sequences of `pp` tokens, TG phase generates `tg` tokens for all of them.
//
// Fusion limitation (documented, not hidden): the base DenseModel KV cache
// is batch-1 only (Attention uses full-window causal attention for B > 1
// and ignores the cache). So the PP phase here is a true batched forward
// [pl, pp], while the TG phase measures batched single-token forwards
// [pl, 1] without KV history - it captures the batched GEMM token rate,
// which is what this tool exists to measure, but not KV-attention growth.
// True batched decode needs the L2 runtime; see README-L7.md.
// ============================================================================
#include "fusion_common.h"

#include <random>

namespace {

struct Args {
    std::string model_path;
    std::vector<int> pp{128};
    std::vector<int> tg{128};
    std::vector<int> pl{1, 2, 4, 8};
    int reps = 1;
    uint32_t seed = 1234;
    bool jsonl = false;
};

const char* kUsage =
    "Usage: fusion-batched-bench -m <model.quant> [--pp 128,256] [--tg 128]\n"
    "                            [--pl 1,2,4,8] [--reps N] [--seed N] [--jsonl]\n"
    "  -m, --model <path>   Native .quant model (required)\n"
    "  --pp <list>          Prompt tokens per sequence (default: 128)\n"
    "  --tg <list>          Generated tokens per sequence (default: 128)\n"
    "  --pl <list>          Parallel sequences (default: 1,2,4,8)\n"
    "  --reps <n>           Timed repetitions per cell (default: 1)\n"
    "  --seed <n>           RNG seed (default: 1234)\n"
    "  --jsonl              Emit JSON lines instead of the table\n"
    "  --version            Print version and exit";

struct Cell {
    int pp = 0, tg = 0, pl = 0;
    double t_pp = 0, t_tg = 0;  // mean seconds
};

std::pair<double, double> measure_once(quant::DenseModel& model,
                                       std::mt19937& rng, int pp, int tg, int pl) {
    const int64_t vocab = model.config.vocab_size;
    std::uniform_int_distribution<int> d(0, (int)vocab - 1);
    quant::Tensor input({pl, pp});
    quant::Tensor positions({pl, pp});
    for (int64_t b = 0; b < pl; b++)
        for (int64_t i = 0; i < pp; i++) {
            input.data<float>()[b * pp + i] = (float)d(rng);
            positions.data<float>()[b * pp + i] = (float)i;
        }
    const double t0 = fusion_tools::now_seconds();
    quant::Tensor logits = model.forward(input, positions, nullptr);
    const double t1 = fusion_tools::now_seconds();
    (void)logits;

    // TG: batched single-token forwards (see header limitation).
    std::vector<int> cur((size_t)pl);
    for (int b = 0; b < pl; b++) cur[(size_t)b] = d(rng);
    const double t2 = fusion_tools::now_seconds();
    // Perf pass: buffers hoisted out of the timed loop (see fusion-bench).
    quant::Tensor one({pl, 1});
    quant::Tensor pos({pl, 1});
    for (int t = 0; t < tg; t++) {
        for (int b = 0; b < pl; b++) {
            one.data<float>()[b] = (float)cur[(size_t)b];
            pos.data<float>()[b] = (float)(pp + t);
            cur[(size_t)b] = d(rng);
        }
        model.forward(one, pos, nullptr);
    }
    const double t3 = fusion_tools::now_seconds();
    return {t1 - t0, t3 - t2};
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0)
            args.model_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--pp") == 0)
            args.pp = fusion_tools::parse_int_list(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--tg") == 0)
            args.tg = fusion_tools::parse_int_list(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--pl") == 0)
            args.pl = fusion_tools::parse_int_list(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--reps") == 0)
            args.reps = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--seed") == 0)
            args.seed = (uint32_t)parse_ll(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--jsonl") == 0)
            args.jsonl = true;
        else
            unknown_argument(a);
    }
    if (args.model_path.empty()) {
        std::cerr << "Error: -m/--model is required\n" << kUsage << "\n";
        return 1;
    }
    if (args.reps < 1) {
        std::cerr << "Error: --reps must be >= 1\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        std::mt19937 rng(args.seed);
        std::vector<Cell> cells;
        for (int pp : args.pp)
            for (int tg : args.tg)
                for (int pl : args.pl) {
                    if (pp < 1 || tg < 1 || pl < 1) continue;
                    double spp = 0, stg = 0;
                    for (int r = 0; r < args.reps; r++) {
                        auto [a, b] = measure_once(model, rng, pp, tg, pl);
                        spp += a;
                        stg += b;
                    }
                    cells.push_back({pp, tg, pl, spp / args.reps, stg / args.reps});
                }
        if (cells.empty()) {
            std::cerr << "Error: no bench cells ran (check --pp/--tg/--pl values)\n";
            return 1;
        }
        if (args.jsonl) {
            for (const auto& c : cells) {
                const double total_tok = (double)c.pl * (c.pp + c.tg);
                const double total_s = c.t_pp + c.t_tg;
                std::printf(
                    "{\"model\":\"%s\",\"pp\":%d,\"tg\":%d,\"pl\":%d,"
                    "\"t_pp_s\":%.4f,\"s_pp_t_s\":%.2f,\"t_tg_s\":%.4f,\"s_tg_t_s\":%.2f,"
                    "\"t_s\":%.4f,\"s_t_s\":%.2f}\n",
                    fusion_tools::json_escape(args.model_path).c_str(), c.pp, c.tg, c.pl,
                    c.t_pp, c.t_pp > 0 ? (double)c.pl * c.pp / c.t_pp : 0.0, c.t_tg,
                    c.t_tg > 0 ? (double)c.pl * c.tg / c.t_tg : 0.0, total_s,
                    total_s > 0 ? total_tok / total_s : 0.0);
            }
        } else {
            std::printf("| %6s | %6s | %4s | %8s | %8s | %8s | %8s | %8s | %8s |\n",
                        "PP", "TG", "PL", "T_PP s", "S_PP t/s", "T_TG s", "S_TG t/s",
                        "T s", "S t/s");
            for (const auto& c : cells) {
                const double total = c.t_pp + c.t_tg;
                std::printf("| %6d | %6d | %4d | %8.4f | %8.2f | %8.4f | %8.2f | %8.4f | %8.2f |\n",
                            c.pp, c.tg, c.pl, c.t_pp,
                            c.t_pp > 0 ? (double)c.pl * c.pp / c.t_pp : 0.0, c.t_tg,
                            c.t_tg > 0 ? (double)c.pl * c.tg / c.t_tg : 0.0, total,
                            total > 0 ? (double)c.pl * (c.pp + c.tg) / total : 0.0);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
