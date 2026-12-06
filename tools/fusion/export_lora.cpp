// ============================================================================
// fusion-export-lora - export a LoRA-style delta between two Fusion models.
//
// Ported from the reference export-lora tool in the pinned upstream tree
// (tools/export-lora/export-lora.cpp @4f96610), which extracts lora_A /
// lora_B pairs from an adapter file into a standalone GGUF. Fusion's base
// tree has no LoRA adapter file format (adapters.h is a forwarding header
// to the not-yet-migrated src/adapters tree), so the honest equivalent is
// delta extraction: given a base .quant and a fine-tuned .quant, emit per
// projection weight the delta (tuned - base), either full-rank
// ("<name>.delta", F32) or truncated to --rank r via deflated power-iteration
// SVD ("<name>.lora_A" [in x r], "<name>.lora_B" [r x out], B@A ~= delta).
// Weights come from DenseModel's public shaped tensors (QuantReader returns
// flat tensors without shapes). GGUF layout is ne0-contiguous; delta tensors
// store data[o*in + i] with ne=[in, out] (documented in README-L7.md).
// Tensor suffixes are wire identifiers (exempt, listed in README-L7.md).
// ============================================================================
#include "fusion_common.h"
#include "fusion_gguf.h"

#include <random>
#include <utility>

namespace {

struct Args {
    std::string base_path, tuned_path, out_path;
    int rank = 0;  // 0 = full delta
    bool include_lm_head = false;
    uint32_t seed = 11;
};

const char* kUsage =
    "Usage: fusion-export-lora --base <base.quant> --tuned <tuned.quant>\n"
    "                          --out <out.gguf> [--rank R] [--include-lm-head]\n"
    "  --base <path>          Base .quant model\n"
    "  --tuned <path>         Fine-tuned .quant model (same architecture)\n"
    "  --out <path>           Output GGUF\n"
    "  --rank <r>             Truncated-SVD rank (0 = full delta, default)\n"
    "  --include-lm-head      Also export lm_head.weight delta\n"
    "  --version              Print version and exit";

// Deterministic pseudo-random unit vector (seeded; reproducible exports).
std::vector<float> rand_unit(int n, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v((size_t)n);
    double norm = 0.0;
    for (auto& x : v) {
        x = d(rng);
        norm += (double)x * x;
    }
    norm = std::sqrt(norm);
    if (norm > 0)
        for (auto& x : v) x = (float)(x / norm);
    return v;
}

using NamedWeight = std::pair<std::string, const quant::Tensor*>;

std::vector<NamedWeight> projection_weights(const quant::DenseModel& m,
                                            bool include_lm_head) {
    std::vector<NamedWeight> out;
    for (size_t i = 0; i < m.layers.size(); i++) {
        const auto& blk = *m.layers[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        out.emplace_back(p + "attention.q_proj.weight", &blk.attention.q_proj.weight);
        out.emplace_back(p + "attention.k_proj.weight", &blk.attention.k_proj.weight);
        out.emplace_back(p + "attention.v_proj.weight", &blk.attention.v_proj.weight);
        out.emplace_back(p + "attention.o_proj.weight", &blk.attention.o_proj.weight);
        out.emplace_back(p + "ffn.gate_proj.weight", &blk.ffn.gate_proj.weight);
        out.emplace_back(p + "ffn.up_proj.weight", &blk.ffn.up_proj.weight);
        out.emplace_back(p + "ffn.down_proj.weight", &blk.ffn.down_proj.weight);
    }
    if (include_lm_head) out.emplace_back("lm_head.weight", &m.lm_head->weight);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace quant::cli_parse;
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;

    Args args;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (std::strcmp(a, "--base") == 0)
            args.base_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--tuned") == 0)
            args.tuned_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--out") == 0)
            args.out_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--rank") == 0)
            args.rank = parse_int(a, next_value(argc, argv, i));
        else if (std::strcmp(a, "--include-lm-head") == 0)
            args.include_lm_head = true;
        else
            unknown_argument(a);
    }
    if (args.base_path.empty() || args.tuned_path.empty() || args.out_path.empty()) {
        std::cerr << "Error: --base, --tuned and --out are required\n" << kUsage << "\n";
        return 1;
    }
    if (args.rank < 0) {
        std::cerr << "Error: --rank must be >= 0\n";
        return 1;
    }

    try {
        quant::DenseModel base = fusion_tools::load_model(args.base_path);
        quant::DenseModel tuned = fusion_tools::load_model(args.tuned_path);
        const auto& bcfg = base.config;
        const auto& tcfg = tuned.config;
        if (bcfg.num_layers != tcfg.num_layers ||
            bcfg.hidden_size != tcfg.hidden_size ||
            bcfg.vocab_size != tcfg.vocab_size ||
            bcfg.ffn_hidden_size != tcfg.ffn_hidden_size) {
            std::cerr << "Error: base and tuned architectures differ\n";
            return 1;
        }
        auto bweights = projection_weights(base, args.include_lm_head);
        auto tweights = projection_weights(tuned, args.include_lm_head);
        if (bweights.size() != tweights.size() || bweights.empty()) {
            std::cerr << "Error: no projection weights to export\n";
            return 1;
        }

        size_t payload = 0;
        for (const auto& [name, t] : bweights) {
            (void)name;
            payload += (size_t)t->numel() * 4;
        }
        fusion_tools::GgufBuilder builder(payload);
        builder.set_str("general.type", "fusion-lora-delta");  // wire string
        builder.set_str("fusion.lora.base", args.base_path.c_str());
        builder.set_str("fusion.lora.tuned", args.tuned_path.c_str());
        builder.set_u32("fusion.lora.rank", (uint32_t)args.rank);

        std::mt19937 rng(args.seed);
        int exported = 0;
        for (size_t idx = 0; idx < bweights.size(); idx++) {
            const std::string& name = bweights[idx].first;
            const quant::Tensor& tb = *bweights[idx].second;
            const quant::Tensor& tt = *tweights[idx].second;
            if (tb.numel() != tt.numel() || tb.rank() != 2 || tt.rank() != 2) {
                std::cerr << "Error: shape mismatch on " << name << "\n";
                return 1;
            }
            const int64_t out = tb.dim(0), in = tb.dim(1);
            std::vector<float> delta((size_t)(out * in));
            const float* bd = tb.data<float>();
            const float* td = tt.data<float>();
            for (int64_t i = 0; i < out * in; i++)
                delta[(size_t)i] = td[i] - bd[i];

            if (args.rank == 0) {
                // Full delta, GGUF layout ne=[in, out]: stored[o*in + i].
                builder.add_raw(name + ".delta", QUANT_TENSOR_TYPE_F32, in, out,
                                delta.data(), delta.size() * 4);
                exported++;
            } else {
                const int r = (int)std::min<int64_t>(args.rank, std::min(out, in));
                std::vector<float> work = delta;  // deflated in place
                std::vector<std::vector<float>> us, vs;  // u: [out], v: [in]
                std::vector<float> sigmas;
                for (int c = 0; c < r; c++) {
                    auto v = rand_unit((int)in, rng);
                    std::vector<float> u((size_t)out), w((size_t)in);
                    for (int it = 0; it < 60; it++) {
                        for (int64_t o = 0; o < out; o++) {
                            double s = 0;
                            for (int64_t i = 0; i < in; i++)
                                s += work[(size_t)(o * in + i)] * v[(size_t)i];
                            u[(size_t)o] = (float)s;
                        }
                        for (int64_t i = 0; i < in; i++) {
                            double s = 0;
                            for (int64_t o = 0; o < out; o++)
                                s += work[(size_t)(o * in + i)] * u[(size_t)o];
                            w[(size_t)i] = (float)s;
                        }
                        double norm = 0;
                        for (float x : w) norm += (double)x * x;
                        norm = std::sqrt(norm);
                        if (norm == 0) break;
                        for (auto& x : w) x = (float)(x / norm);
                        v = w;
                    }
                    for (int64_t o = 0; o < out; o++) {
                        double s = 0;
                        for (int64_t i = 0; i < in; i++)
                            s += work[(size_t)(o * in + i)] * v[(size_t)i];
                        u[(size_t)o] = (float)s;
                    }
                    double sigma = 0;
                    for (float x : u) sigma += (double)x * x;
                    sigma = std::sqrt(sigma);
                    if (sigma == 0) break;
                    for (auto& x : u) x = (float)(x / sigma);
                    for (int64_t o = 0; o < out; o++)
                        for (int64_t i = 0; i < in; i++)
                            work[(size_t)(o * in + i)] -=
                                (float)sigma * u[(size_t)o] * v[(size_t)i];
                    us.push_back(u);
                    vs.push_back(v);
                    sigmas.push_back((float)sigma);
                }
                const int rr = (int)us.size();
                if (rr == 0) continue;  // zero delta: nothing to export
                // B = U*Sigma, stored ne=[r, out]: data[o*r + j] = B[o][j]
                std::vector<float> bmat((size_t)(out * rr));
                for (int64_t o = 0; o < out; o++)
                    for (int j = 0; j < rr; j++)
                        bmat[(size_t)(o * rr + j)] =
                            us[(size_t)j][(size_t)o] * sigmas[(size_t)j];
                // A = V^T, stored ne=[in, r]: data[j*in + i] = A[j][i]
                std::vector<float> amat((size_t)(rr * in));
                for (int j = 0; j < rr; j++)
                    for (int64_t i = 0; i < in; i++)
                        amat[(size_t)(j * in + i)] = vs[(size_t)j][(size_t)i];
                builder.add_raw(name + ".lora_B", QUANT_TENSOR_TYPE_F32, rr, out,
                                bmat.data(), bmat.size() * 4);
                builder.add_raw(name + ".lora_A", QUANT_TENSOR_TYPE_F32, in, rr,
                                amat.data(), amat.size() * 4);
                exported++;
            }
        }
        if (!builder.write(args.out_path)) {
            std::cerr << "Error: failed to write " << args.out_path << "\n";
            return 1;
        }
        std::printf("Wrote %s: %d projection deltas (rank=%d)\n",
                    args.out_path.c_str(), exported, args.rank);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
