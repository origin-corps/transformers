// ============================================================================
// fusion-fit-params - pick a context size that fits a memory budget.
//
// Ported from the reference fit-params tool in the pinned upstream tree
// (tools/fit-params/fit-params.cpp @4f96610; the heavy lifting there is
// common_fit_params over the upstream runtime's device memory model).
// That memory model does not exist in the Fusion base tree (L2 runtime),
// so this tool implements the same contract - "print fitted CLI args" -
// over an explicit, documented Fusion estimator:
//
//   total(ctx) = model_file_bytes
//              + kv_bytes_per_token * ctx          (F32 K+V, all layers)
//              + 2 * ctx * hidden * 4              (two activation buffers)
//              + ctx * vocab * 4                   (logits, conservative)
//
// kv_bytes_per_token = layers * kv_heads * head_dim * 2 * 4.
// The largest ctx with total(ctx) <= --memory-mib budget is printed as
// "-c <n>" (the same stdout shape as the reference tool), optionally with
// a --print breakdown. There is no GPU-layer split to fit in Fusion's
// native format, so no -ngl/-ts/-ot output is produced; documented here
// and in README-L7.md rather than faked.
// ============================================================================
#include "fusion_common.h"

#include <filesystem>

namespace {

struct Args {
    std::string model_path;
    double memory_mib = 8192.0;
    int64_t ctx_min = 512;
    bool print_breakdown = false;
};

const char* kUsage =
    "Usage: fusion-fit-params -m <model.quant> [--memory-mib N] [--ctx-min N] [--print]\n"
    "  -m, --model <path>     Native .quant model (required)\n"
    "  --memory-mib <n>       Total memory budget in MiB (default: 8192)\n"
    "  --ctx-min <n>          Minimum acceptable context (default: 512)\n"
    "  --print                Also print the memory breakdown\n"
    "  --version              Print version and exit";

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0)
            args.model_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--memory-mib") == 0)
            args.memory_mib = parse_double(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--ctx-min") == 0)
            args.ctx_min = parse_ll(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--print") == 0)
            args.print_breakdown = true;
        else
            unknown_argument(a);
    }
    if (args.model_path.empty()) {
        std::cerr << "Error: -m/--model is required\n" << kUsage << "\n";
        return 1;
    }
    if (!(args.memory_mib > 0.0) || args.ctx_min < 1) {
        std::cerr << "Error: --memory-mib must be > 0 and --ctx-min >= 1\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        const auto& cfg = model.config;
        const uint64_t model_bytes = fusion_tools::file_size_bytes(args.model_path);
        const int64_t kv_heads = cfg.num_kv_heads > 0 ? cfg.num_kv_heads : cfg.num_heads;
        const double kv_per_token =
            (double)cfg.num_layers * (double)kv_heads * (double)cfg.head_dim * 2.0 * 4.0;
        const double act_per_token = 2.0 * (double)cfg.hidden_size * 4.0;
        const double logits_per_token = (double)cfg.vocab_size * 4.0;
        const double per_token = kv_per_token + act_per_token + logits_per_token;
        const double budget = args.memory_mib * 1024.0 * 1024.0;

        auto total = [&](int64_t ctx) {
            return (double)model_bytes + per_token * (double)ctx;
        };
        if (total(args.ctx_min) > budget) {
            std::cerr << "Error: even --ctx-min=" << args.ctx_min
                      << " exceeds the budget (needs " << total(args.ctx_min) / 1048576.0
                      << " MiB of " << args.memory_mib << " MiB)\n";
            return 1;
        }
        int64_t ctx = (int64_t)((budget - (double)model_bytes) / per_token);
        ctx = std::max(ctx, args.ctx_min);
        if (ctx > cfg.max_seq_len && args.ctx_min <= cfg.max_seq_len)
            ctx = cfg.max_seq_len;  // budget allows more than the model supports
        if (ctx > cfg.max_seq_len) {
            std::cerr << "Error: --ctx-min=" << args.ctx_min
                      << " exceeds model max_seq_len=" << cfg.max_seq_len << "\n";
            return 1;
        }

        if (args.print_breakdown) {
            std::fprintf(stderr,
                         "model=%.2f MiB  kv/token=%.0f B  activations/token=%.0f B  "
                         "logits/token=%.0f B  ctx=%lld  total=%.2f MiB / %.2f MiB\n",
                         model_bytes / 1048576.0, kv_per_token, act_per_token,
                         logits_per_token, (long long)ctx, total(ctx) / 1048576.0,
                         args.memory_mib);
        }
        std::printf("-c %lld\n", (long long)ctx);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
