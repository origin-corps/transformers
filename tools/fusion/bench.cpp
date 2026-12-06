// ============================================================================
// fusion-bench - prompt-processing / generation throughput sweep.
//
// Ported from the reference bench tool in the pinned upstream tree
// (tools/llama-bench/llama-bench.cpp @4f96610), sweep structure and output
// formats (table/csv/json) preserved. Fusion changes:
//   * Measures the native .quant DenseModel: PP = one full forward over
//     n_prompt random tokens; TG = greedy KV-cache decode (same loop shape
//     as quant::Generator, argmax instead of sampling for reproducibility).
//   * Upstream device/backend selection (-dev, tensor-split, RPC servers,
//     buft overrides) has no Fusion base equivalent yet (L2 backends) and
//     is NOT offered; the CPU path is always measured. Documented in
//     README-L7.md instead of silently accepting flags that do nothing.
// ============================================================================
#include "fusion_common.h"

#include <random>

namespace {

struct Args {
    std::string model_path;
    std::vector<int> pp{512};
    std::vector<int> tg{128};
    int reps = 3;
    int warmup_reps = 1;
    uint32_t seed = 1234;
    std::string output_format = "md";  // md | csv | json
    std::string out_file;
    bool jsonl = false;
};

const char* kUsage =
    "Usage: fusion-bench -m <model.quant> [--pp 512,1024] [--tg 128,256]\n"
    "                      [--reps N] [--warmup-reps N] [--seed N]\n"
    "                      [-o <fmt>] [--out-file <path>] [--jsonl]\n"
    "  -m, --model <path>     Native .quant model (required)\n"
    "  --pp <list>            Prompt token counts (default: 512)\n"
    "  --tg <list>            Generation token counts (default: 128)\n"
    "  --reps <n>             Timed repetitions per cell (default: 3)\n"
    "  --warmup-reps <n>      Untimed warmup repetitions (default: 1)\n"
    "  --seed <n>             RNG seed for random prompt tokens (default: 1234)\n"
    "  -o, --output <fmt>     md | csv | json (default: md)\n"
    "  --out-file <path>      Write report to file (default: stdout)\n"
    "  --jsonl                With -o json: one object per line instead of an array\n"
    "  --version              Print version and exit";

struct Cell {
    int pp = 0, tg = 0;
    fusion_tools::SampleStats pp_ts, tg_ts;  // tokens/sec
    double pp_ms = 0, tg_ms = 0;            // mean latency ms
};

std::vector<int> random_tokens(std::mt19937& rng, int n, int vocab) {
    std::vector<int> t((size_t)n);
    std::uniform_int_distribution<int> d(0, vocab - 1);
    for (int& x : t) x = d(rng);
    return t;
}

// One untimed-or-timed PP+TG measurement. Returns {pp_seconds, tg_seconds}.
std::pair<double, double> measure_once(quant::DenseModel& model,
                                       const std::vector<int>& prompt, int tg,
                                       int eos_id) {
    const int64_t npp = (int64_t)prompt.size();
    const int64_t vocab = model.config.vocab_size;
    // PP: single forward over the prompt.
    quant::Tensor input({1, npp});
    quant::Tensor positions({1, npp});
    for (int64_t i = 0; i < npp; i++) {
        input.data<float>()[i] = (float)prompt[(size_t)i];
        positions.data<float>()[i] = (float)i;
    }
    const double t_pp0 = fusion_tools::now_seconds();
    model.forward(input, positions, nullptr);
    const double t_pp1 = fusion_tools::now_seconds();

    // TG: greedy decode with KV cache (prompt reused as the prefill).
    quant::KVCache cache;
    cache.init((int)model.config.num_layers, model.config.max_seq_len,
               model.config.num_heads, model.config.head_dim);
    quant::Tensor logits = model.forward(input, positions, &cache);
    auto argmax = [&](const float* row) {
        int best = 0;
        for (int64_t v = 1; v < vocab; v++)
            if (row[v] > row[best]) best = (int)v;
        return best;
    };
    int next = argmax(logits.data<float>() + (npp - 1) * vocab);
    const double t_tg0 = fusion_tools::now_seconds();
    // Perf pass: single-token buffers allocated once, outside the timed
    // loop, so allocator behavior cannot leak into TG measurements.
    quant::Tensor one({1, 1});
    quant::Tensor pos({1, 1});
    for (int t = 1; t < tg; t++) {
        if (next == eos_id) break;
        one.data<float>()[0] = (float)next;
        pos.data<float>()[0] = (float)(npp + t - 1);
        logits = model.forward(one, pos, &cache);
        next = argmax(logits.data<float>());
    }
    const double t_tg1 = fusion_tools::now_seconds();
    return {t_pp1 - t_pp0, t_tg1 - t_tg0};
}

std::string fmt(double v, int prec = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return buf;
}

void emit(const Args& args, const std::vector<Cell>& cells,
          const std::string& model_path) {
    std::ostream* out = &std::cout;
    std::ofstream file;
    if (!args.out_file.empty()) {
        file.open(args.out_file);
        out = &file;
    }
    if (args.output_format == "csv") {
        *out << "model,pp,tg,pp_t_s,tg_t_s,pp_ms,tg_ms,reps\n";
        for (const auto& c : cells)
            *out << model_path << "," << c.pp << "," << c.tg << ","
                 << fmt(c.pp_ts.mean) << "," << fmt(c.tg_ts.mean) << ","
                 << fmt(c.pp_ms) << "," << fmt(c.tg_ms) << "," << c.pp_ts.n << "\n";
    } else if (args.output_format == "json") {
        auto one = [&](const Cell& c) {
            return std::string("{\"model\":\"") +
                   fusion_tools::json_escape(model_path) + "\",\"pp\":" +
                   std::to_string(c.pp) + ",\"tg\":" + std::to_string(c.tg) +
                   ",\"pp_t_s\":" + fmt(c.pp_ts.mean, 4) +
                   ",\"tg_t_s\":" + fmt(c.tg_ts.mean, 4) +
                   ",\"pp_t_s_stddev\":" + fmt(c.pp_ts.stddev, 4) +
                   ",\"tg_t_s_stddev\":" + fmt(c.tg_ts.stddev, 4) +
                   ",\"pp_ms\":" + fmt(c.pp_ms, 4) + ",\"tg_ms\":" + fmt(c.tg_ms, 4) +
                   ",\"reps\":" + std::to_string(c.pp_ts.n) + "}";
        };
        if (args.jsonl) {
            for (const auto& c : cells) *out << one(c) << "\n";
        } else {
            *out << "[\n";
            for (size_t i = 0; i < cells.size(); i++)
                *out << "  " << one(cells[i]) << (i + 1 < cells.size() ? ",\n" : "\n");
            *out << "]\n";
        }
    } else {  // markdown table (upstream default shape)
        *out << "| model | pp | tg | pp t/s | tg t/s | pp ms | tg ms |\n";
        *out << "| --- | --- | --- | --- | --- | --- | --- |\n";
        for (const auto& c : cells)
            *out << "| " << model_path << " | " << c.pp << " | " << c.tg << " | "
                 << fmt(c.pp_ts.mean) << " | " << fmt(c.tg_ts.mean) << " | "
                 << fmt(c.pp_ms) << " | " << fmt(c.tg_ms) << " |\n";
    }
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
        else if (std::strcmp(a, "--reps") == 0)
            args.reps = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--warmup-reps") == 0)
            args.warmup_reps = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--seed") == 0)
            args.seed = (uint32_t)parse_ll(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "-o") == 0 || std::strcmp(a, "--output") == 0)
            args.output_format = next_value(argc, argv, i);
        else if (std::strcmp(a, "--out-file") == 0)
            args.out_file = next_value(argc, argv, i);
        else if (std::strcmp(a, "--jsonl") == 0)
            args.jsonl = true;
        else
            unknown_argument(a);
    }

    if (args.model_path.empty()) {
        std::cerr << "Error: -m/--model is required\n" << kUsage << "\n";
        return 1;
    }
    if (args.reps < 1 || args.warmup_reps < 0) {
        std::cerr << "Error: --reps must be >= 1 and --warmup-reps >= 0\n";
        return 1;
    }
    if (args.output_format != "md" && args.output_format != "csv" &&
        args.output_format != "json") {
        std::cerr << "Error: -o must be md, csv or json\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        const int64_t max_seq = model.config.max_seq_len;
        const int vocab = (int)model.config.vocab_size;
        std::mt19937 rng(args.seed);
        const int eos_id = 2;  // Fusion tokenizer convention (BPETokenizer eos)

        std::vector<Cell> cells;
        for (int pp : args.pp) {
            if (pp < 1) continue;
            if (pp > max_seq) {
                std::cerr << "Warning: pp=" << pp << " exceeds max_seq_len=" << max_seq
                          << ", clamping\n";
                pp = (int)max_seq;
            }
            for (int tg : args.tg) {
                if (tg < 1) continue;
                if (pp + tg - 1 > max_seq) {
                    std::cerr << "Warning: pp+tg exceeds max_seq_len=" << max_seq
                              << " (pp=" << pp << ", tg=" << tg << "), clamping tg\n";
                    tg = (int)std::max<int64_t>(1, max_seq - pp + 1);
                }
                auto prompt = random_tokens(rng, pp, vocab);
                for (int w = 0; w < args.warmup_reps; w++)
                    (void)measure_once(model, prompt, tg, eos_id);
                std::vector<double> pp_ts, tg_ts, pp_secs, tg_secs;
                for (int r = 0; r < args.reps; r++) {
                    auto [spp, stg] = measure_once(model, prompt, tg, eos_id);
                    pp_secs.push_back(spp);
                    tg_secs.push_back(stg);
                    pp_ts.push_back(spp > 0 ? pp / spp : 0.0);
                    tg_ts.push_back(stg > 0 ? tg / stg : 0.0);
                }
                Cell c;
                c.pp = pp;
                c.tg = tg;
                c.pp_ts = fusion_tools::summarize(pp_ts);
                c.tg_ts = fusion_tools::summarize(tg_ts);
                c.pp_ms = fusion_tools::summarize(pp_secs).mean * 1e3;
                c.tg_ms = fusion_tools::summarize(tg_secs).mean * 1e3;
                cells.push_back(c);
            }
        }
        if (cells.empty()) {
            std::cerr << "Error: no bench cells ran (check --pp/--tg values)\n";
            return 1;
        }
        emit(args, cells, args.model_path);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
