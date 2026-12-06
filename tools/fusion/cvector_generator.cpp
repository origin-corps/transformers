// ============================================================================
// fusion-cvector-generator - build a control vector from prompt pairs.
//
// Ported from the reference cvector-generator tool in the pinned upstream
// tree (tools/cvector-generator/cvector-generator.cpp @4f96610 + pca.hpp):
// collect last-token hidden states for positive/negative prompt sets, then
// emit either the mean-difference vector or its first principal component
// (sign oriented positive-minus-negative). Fusion captures hidden states
// with the exact manual forward in fusion_common.h (no tensor hooks in
// base) and writes a tensor-core GGUF with one F32 tensor (wire name
// "control_vector", exempt-listed in README-L7.md).
// ============================================================================
#include "fusion_common.h"
#include "fusion_gguf.h"

#include <random>

namespace {

struct Args {
    std::string model_path, model_dir, pos_path, neg_path, out_path;
    bool pca = true;
};

const char* kUsage =
    "Usage: fusion-cvector-generator -m <model.quant> --positive <pos.txt>\n"
    "                                --negative <neg.txt> -o <out.gguf> [--no-pca]\n"
    "  -m, --model <path>     Native .quant model (required)\n"
    "  --model-dir <dir>      Tokenizer dir (default: model's directory)\n"
    "  --positive <path>      Positive prompts, one per line (required)\n"
    "  --negative <path>      Negative prompts, one per line (required)\n"
    "  -o, --out <path>       Output GGUF (required)\n"
    "  --no-pca               Use mean difference instead of first PC\n"
    "  --version              Print version and exit";

std::vector<std::string> read_lines(const std::string& path) {
    std::istringstream in(fusion_tools::read_text_file(path));
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

std::vector<std::vector<float>> collect(quant::DenseModel& model,
                                        quant::Tokenizer& tok,
                                        const std::vector<std::string>& prompts) {
    std::vector<std::vector<float>> vecs;
    const int64_t hidden = model.config.hidden_size;
    for (const auto& p : prompts) {
        auto ids = tok.encode(p);
        if (ids.empty()) continue;
        quant::Tensor h = fusion_tools::forward_with_capture(model, ids, nullptr);
        const float* d = h.data<float>();
        const int64_t S = (int64_t)ids.size();
        vecs.emplace_back(d + (S - 1) * hidden, d + S * hidden);
    }
    return vecs;
}

std::vector<float> mean_vec(const std::vector<std::vector<float>>& vecs) {
    std::vector<float> m(vecs[0].size(), 0.0f);
    for (const auto& v : vecs)
        for (size_t i = 0; i < m.size(); i++) m[i] += v[i];
    for (auto& x : m) x /= (float)vecs.size();
    return m;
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
        else if (std::strcmp(a, "--model-dir") == 0)
            args.model_dir = next_value(argc, argv, i);
        else if (std::strcmp(a, "--positive") == 0)
            args.pos_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--negative") == 0)
            args.neg_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "-o") == 0 || std::strcmp(a, "--out") == 0)
            args.out_path = next_value(argc, argv, i);
        else if (std::strcmp(a, "--no-pca") == 0)
            args.pca = false;
        else
            unknown_argument(a);
    }
    if (args.model_path.empty() || args.pos_path.empty() ||
        args.neg_path.empty() || args.out_path.empty()) {
        std::cerr << "Error: -m/--model, --positive, --negative and -o/--out are required\n"
                  << kUsage << "\n";
        return 1;
    }

    try {
        quant::DenseModel model = fusion_tools::load_model(args.model_path);
        if (args.model_dir.empty())
            args.model_dir = fusion_tools::default_model_dir(args.model_path);
        auto tokenizer = fusion_tools::load_tokenizer(args.model_dir);

        auto pos = collect(model, *tokenizer, read_lines(args.pos_path));
        auto neg = collect(model, *tokenizer, read_lines(args.neg_path));
        if (pos.empty() || neg.empty()) {
            std::cerr << "Error: need at least one usable prompt per set\n";
            return 1;
        }
        const size_t dim = pos[0].size();
        auto mpos = mean_vec(pos), mneg = mean_vec(neg);
        std::vector<float> diff(dim);
        for (size_t i = 0; i < dim; i++) diff[i] = mpos[i] - mneg[i];

        std::vector<float> vec = diff;
        if (args.pca) {
            // Power iteration on the implicit covariance of all centered
            // vectors (positive and negative sets), deterministic init.
            std::vector<std::vector<float>> all = pos;
            all.insert(all.end(), neg.begin(), neg.end());
            std::mt19937 rng(3);
            std::uniform_real_distribution<float> d(-1.0f, 1.0f);
            std::vector<float> v(dim);
            double nrm = 0;
            for (auto& x : v) {
                x = d(rng);
                nrm += (double)x * x;
            }
            nrm = std::sqrt(nrm);
            for (auto& x : v) x = (float)(x / nrm);
            for (int it = 0; it < 100; it++) {
                std::vector<float> w(dim, 0.0f);
                for (const auto& x : all) {
                    double s = 0;
                    for (size_t i = 0; i < dim; i++) s += x[i] * v[i];
                    for (size_t i = 0; i < dim; i++) w[i] += x[i] * (float)s;
                }
                double nn = 0;
                for (float x : w) nn += (double)x * x;
                nn = std::sqrt(nn);
                if (nn == 0) break;
                for (auto& x : w) x = (float)(x / nn);
                v = w;
            }
            // Orient: PC must point from negative toward positive.
            double proj = 0;
            for (size_t i = 0; i < dim; i++) proj += (mpos[i] - mneg[i]) * v[i];
            if (proj < 0)
                for (auto& x : v) x = -x;
            vec = v;
        }

        fusion_tools::GgufBuilder builder(dim * 4);
        builder.set_str("general.type", "fusion-cvector");
        builder.set_str("fusion.cvector.method", args.pca ? "pca1" : "mean-diff");
        builder.set_u32("fusion.cvector.positive", (uint32_t)pos.size());
        builder.set_u32("fusion.cvector.negative", (uint32_t)neg.size());
        builder.add_f32_1d("control_vector", vec.data(), (int64_t)dim);
        if (!builder.write(args.out_path)) {
            std::cerr << "Error: failed to write " << args.out_path << "\n";
            return 1;
        }
        std::printf("Wrote %s: dim=%zu method=%s pos=%zu neg=%zu\n",
                    args.out_path.c_str(), dim, args.pca ? "pca1" : "mean-diff",
                    pos.size(), neg.size());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
