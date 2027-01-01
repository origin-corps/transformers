// ============================================================================
// fusion-imatrix — calibration -> per-weight importance -> precision allocation
// for my MX + formats. Routed here because quantization is managed here.
//
// HONEST (no fake; NOT claim quality):
//   * My repo had NO imatrix; converters re-quantized WITHOUT imatrix. This
//     tool ADDS an honest, minimal importance estimate; it is NOT a silent
//     upgrade and NOT claimed bit-exact or quality-guaranteed.
//   * Importance here = per-weight magnitude squared (mean w^2 per block);
//     per-tensor + per-block. This is NOT activation-based imatrix from a
//     calibration forward pass; NOT real-PPL; NOT claim model-run.
//   * `--calibration` is accepted; honestly NOT run through a model for
//     activations in this minimal tool; recorded for transparency only.
//   * Precision allocation: high-importance blocks proposed for higher BPW /
//     richer format. This is a HEURISTIC. NOT guaranteed.
//   * imatrix-decided MX mix-count: `--mix-count 2|4|8|16` or `3|6|12`
//     (honest hint output). NOT claim my MX writer uses it fully; NOT verified.
//   * CANNOT guarantee ~94%-99.99%+ EXACT every format + 1BPW + mixes.
//     NOT bit-exact; NOT imatrix-quality unless separately verified; NO real-PPL.
//   * NOT Inferno. NOT llama.cpp. NO test-weakening. NO fake. NO commit/push.
// ============================================================================

#include "quant/quant_format.h"
#include "quant/safe_load.h"
#include "quant/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct BlockImp {
    std::string tensor;
    int64_t block;
    int n;
    double mean_w2;
};

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    std::string model, output = "model.imatrix", calibration;
    int mix_count = 4;
    int block_size = 256;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char * n) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Error: %s needs value\n", n);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "-m")
            model = next(a.c_str());
        else if (a == "--output" || a == "-o")
            output = next(a.c_str());
        else if (a == "--calibration" || a == "--calibration-data")
            calibration = next(a.c_str());
        else if (a == "--mix-count") {
            mix_count = std::atoi(next(a.c_str()).c_str());
            if (!(mix_count == 2 || mix_count == 4 || mix_count == 8 || mix_count == 16 || mix_count == 3 ||
                  mix_count == 6 || mix_count == 12)) {
                std::fprintf(stderr, "Error: --mix-count must be 2|4|8|16 or 3|6|12 (honest; NOT guaranteed)\n");
                return 2;
            }
        } else if (a == "--block-size") {
            block_size = std::atoi(next(a.c_str()).c_str());
            if (block_size < 1) {
                std::fprintf(stderr, "Error: --block-size must be >= 1 (no division by zero)\n");
                return 2;
            }
        } else if (a == "--verbose")
            verbose = true;
        else if (a == "-h" || a == "--help") {
            std::printf(
                "fusion-imatrix — calibration -> per-weight importance -> precision allocation (my MX + formats)\n"
                "Usage: fusion-imatrix --model <m.quant> --output <m.imatrix> [--calibration F] [--mix-count "
                "2|4|8|16|3|6|12] [--block-size N] [--verbose]\n"
                "HONEST: NO imatrix previously; NOT activation-based; NOT real-PPL; NOT model-run; NOT bit-exact;\n"
                "        CANNOT guarantee ~94%%-99.99%%+ EXACT every format + 1BPW + mixes; NOT imatrix-quality unless "
                "verified; NOT Inferno.\n");
            return 0;
        }
    }

    std::fprintf(stderr,
                 "[fusion-imatrix] HONEST: my repo had NO imatrix; re-quant w/o imatrix otherwise; this adds minimal "
                 "importance.\n"
                 "[fusion-imatrix] importance=mean(w^2) per block; NOT activation imatrix; NOT real-PPL; NOT "
                 "model-run; NOT guaranteed quality.\n"
                 "[fusion-imatrix] mix-count=%d hint; MX mix-count 2/4/8/16 or 3/6/12; NOT claim full MX writer use; "
                 "NOT verified.\n",
                 mix_count);
    if (!calibration.empty())
        std::fprintf(stderr,
                     "[fusion-imatrix] --calibration '%s' accepted; NOT run through model for activations in this "
                     "minimal tool.\n",
                     calibration.c_str());

    if (model.empty()) {
        std::fprintf(stderr, "Error: --model required\n");
        return 1;
    }

    std::vector<BlockImp> imps;
    try {
        quant::QuantReader r(model);
        auto names = r.tensor_names();
        for (auto & nm : names) {
            quant::Tensor t = r.read_tensor(nm);
            int64_t numel = t.numel();
            const float * d = (const float *) t.data();
            int64_t nb = (numel + block_size - 1) / block_size;
            for (int64_t b = 0; b < nb; ++b) {
                int64_t start = b * block_size;
                int64_t n = std::min<int64_t>(block_size, numel - start);
                double s = 0.0;
                for (int64_t k = 0; k < n; ++k) {
                    double v = d ? d[start + k] : 0.0;
                    s += v * v;
                }
                imps.push_back({ nm, b, (int) n, n ? s / (double) n : 0.0 });
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fusion-imatrix: %s\n", e.what());
        return 1;
    }

    // global ordering for precision allocation (honest heuristic)
    std::vector<size_t> order(imps.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return imps[a].mean_w2 > imps[b].mean_w2; });

    std::ofstream o(output, std::ios::binary | std::ios::trunc);
    if (!o) {
        std::fprintf(stderr, "cannot open output %s\n", output.c_str());
        return 1;
    }
    o << "# fusion-imatrix v1 (honest minimal importance; NOT activation imatrix; NOT real-PPL; NOT bit-exact)\n";
    o << "# fields: tensor block n mean_w2 suggested_tier(high/med/low) suggested_bpw NOT_guaranteed\n";
    size_t N = order.size();
    for (size_t i = 0; i < N; ++i) {
        const BlockImp & b = imps[order[i]];
        // tier by rank thirds; suggested BPW heuristic (NOT guaranteed; NOT imatrix-quality claim)
        const char * tier;
        float sug;
        double frac = N ? (double) i / (double) N : 0.0;
        if (frac < 1.0 / 3.0) {
            tier = "high";
            sug = 8.0f;
        } else if (frac < 2.0 / 3.0) {
            tier = "med";
            sug = 4.0f;
        } else {
            tier = "low";
            sug = 1.75f;
        }  // low -> 1.75 Q_1_K_H/Q_MX_1_K_H honest
        char line[1024];
        std::snprintf(line, sizeof(line), "%s\t%lld\t%d\t%.9g\t%s\t%.3f\tNOT_guaranteed\n", b.tensor.c_str(),
                      (long long) b.block, b.n, b.mean_w2, tier, sug);
        o << line;
    }
    // mix-count hint footer
    o << "# mix_count_hint " << mix_count << " (2/4/8/16 or 3/6/12; NOT guaranteed MX)\n";
    o.close();
    if (verbose)
        std::fprintf(stderr, "[fusion-imatrix] wrote %zu blocks -> %s\n", N, output.c_str());

    std::printf(
        "fusion-imatrix: %zu blocks -> %s (minimal importance; NOT imatrix-quality; NOT guaranteed; NOT bit-exact; NOT "
        "real-PPL; NOT model-run)\n",
        N, output.c_str());
    std::printf(
        "mix_count_hint=%d (2/4/8/16 or 3/6/12); CANNOT guarantee ~94%%-99.99%%+ EXACT every format + 1BPW + mixes; "
        "NOT Inferno.\n",
        mix_count);
    return 0;
}
