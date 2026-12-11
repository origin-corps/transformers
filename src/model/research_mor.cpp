// EXPERIMENTAL — see include/quant/research_mor.h.

#include "quant/research_mor.h"
#include "quant/types.h"

#include <cmath>
#include <algorithm>
#include <numeric>

namespace quant::research {
namespace {

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void check_tokens(const MorBlock& block, const std::vector<std::vector<float>>& tokens,
                  const char* fn) {
    if (tokens.empty()) throw Error(std::string(fn) + ": empty token set");
    for (const auto& t : tokens)
        if ((int)t.size() != block.dim())
            throw Error(std::string(fn) + ": token dim mismatch");
}

void finish_result(MorResult& r, int n_tokens, int max_depth) {
    r.exit_distribution.assign((size_t)max_depth, 0.0);
    double depth_sum = 0.0;
    int dead = 0;
    for (int d : r.exit_depth) {
        if (d >= 1 && d <= max_depth) r.exit_distribution[(size_t)d - 1] += 1.0;
        depth_sum += d;
        if (d <= 1) ++dead;
    }
    for (double& v : r.exit_distribution) v /= (double)n_tokens;
    r.mean_depth = depth_sum / (double)n_tokens;
    r.dead_token_ratio = (double)dead / (double)n_tokens;
}

} // namespace

MorBlock::MorBlock(const MorConfig& cfg) : cfg_(cfg) {
    if (cfg.dim <= 0 || cfg.max_depth <= 0)
        throw Error("MorBlock: dim/max_depth must be > 0");
    W_.assign((size_t)cfg.dim * cfg.dim, 0.0f);
    // Deterministic pseudo-random init (LCG; no global RNG state).
    uint32_t s = 0x9E3779B9u;
    auto next = [&]() {
        s = s * 1664525u + 1013904223u;
        return (float)(((s >> 8) & 0xFFFF) / 32768.0f - 1.0f) * cfg.seed_scale;
    };
    for (float& v : W_) v = next();
    b_.assign((size_t)cfg.dim, 0.0f);
}

std::vector<float> MorBlock::apply(const std::vector<float>& h) const {
    if ((int)h.size() != cfg_.dim) throw Error("MorBlock::apply: dim mismatch");
    std::vector<float> out = h;
    for (int i = 0; i < cfg_.dim; ++i) {
        float acc = b_[(size_t)i];
        const float* row = &W_[(size_t)i * cfg_.dim];
        for (int j = 0; j < cfg_.dim; ++j) acc += row[j] * h[(size_t)j];
        out[(size_t)i] = h[(size_t)i] + std::tanh(acc);
    }
    return out;
}

MorResult mor_run_uniform(const MorBlock& block, const std::vector<std::vector<float>>& tokens) {
    check_tokens(block, tokens, "mor_run_uniform");
    MorResult r;
    const int N_r = block.config().max_depth;
    r.final_h = tokens;
    r.exit_depth.assign(tokens.size(), N_r);
    for (auto& h : r.final_h)
        for (int step = 0; step < N_r; ++step) { h = block.apply(h); ++r.block_applications; }
    finish_result(r, (int)tokens.size(), N_r);
    return r;
}

MorResult mor_run_expert(const MorBlock& block, const std::vector<std::vector<float>>& tokens,
                         const std::vector<std::vector<float>>& theta) {
    check_tokens(block, tokens, "mor_run_expert");
    const int N_r = block.config().max_depth;
    const int dim = block.dim();
    if ((int)theta.size() != N_r - 1)
        throw Error("mor_run_expert: theta must have N_r-1 rows");
    for (const auto& t : theta)
        if ((int)t.size() != dim) throw Error("mor_run_expert: theta dim mismatch");
    MorResult r;
    const int T = (int)tokens.size();
    r.final_h = tokens;
    r.exit_depth.assign((size_t)T, N_r);
    std::vector<char> active((size_t)T, 1);
    for (int step = 0; step < N_r; ++step) {
        // Apply block to active tokens (expert-choice gate multiplies the
        // block output residual-style in the paper; here selection itself
        // is the routing decision, which is the accounting we test).
        for (int i = 0; i < T; ++i) {
            if (!active[(size_t)i]) continue;
            r.final_h[(size_t)i] = block.apply(r.final_h[(size_t)i]);
            ++r.block_applications;
        }
        if (step == N_r - 1) break;
        // Score active tokens; keep the top (N_r-step-1)/N_r fraction of ALL
        // tokens (capacity sequence mor.md §1.3; percentile threshold).
        std::vector<float> scores((size_t)T, -1.0f);
        std::vector<int> idx;
        for (int i = 0; i < T; ++i) {
            if (!active[(size_t)i]) continue;
            float sc = 0.0f;
            for (int j = 0; j < dim; ++j) sc += theta[(size_t)step][(size_t)j] * r.final_h[(size_t)i][(size_t)j];
            scores[(size_t)i] = sigmoidf(sc);
            idx.push_back(i);
        }
        int keep_total = (int)std::lround((double)T * (double)(N_r - step - 1) / (double)N_r);
        if (keep_total < 0) keep_total = 0;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return scores[(size_t)a] > scores[(size_t)b]; });
        std::vector<char> next_active((size_t)T, 0);
        for (int k = 0; k < keep_total && k < (int)idx.size(); ++k) next_active[(size_t)idx[(size_t)k]] = 1;
        for (int i = 0; i < T; ++i) {
            if (active[(size_t)i] && !next_active[(size_t)i])
                r.exit_depth[(size_t)i] = step + 1;  // applied step+1 recursions
        }
        active = next_active;
    }
    finish_result(r, T, N_r);
    return r;
}

MorResult mor_run_token(const MorBlock& block, const std::vector<std::vector<float>>& tokens,
                        const std::vector<std::vector<float>>& theta) {
    check_tokens(block, tokens, "mor_run_token");
    const int N_r = block.config().max_depth;
    const int dim = block.dim();
    if ((int)theta.size() != N_r)
        throw Error("mor_run_token: theta must have N_r rows");
    for (const auto& t : theta)
        if ((int)t.size() != dim) throw Error("mor_run_token: theta dim mismatch");
    MorResult r;
    const int T = (int)tokens.size();
    r.final_h = tokens;
    r.exit_depth.assign((size_t)T, 1);
    for (int i = 0; i < T; ++i) {
        int best = 0;
        float best_s = -std::numeric_limits<float>::max();
        for (int d = 0; d < N_r; ++d) {
            float sc = 0.0f;
            for (int j = 0; j < dim; ++j) sc += theta[(size_t)d][(size_t)j] * tokens[(size_t)i][(size_t)j];
            float s = sigmoidf(sc);
            if (s > best_s) { best_s = s; best = d; }
        }
        int depth = best + 1;
        r.exit_depth[(size_t)i] = depth;
        for (int step = 0; step < depth; ++step) {
            r.final_h[(size_t)i] = block.apply(r.final_h[(size_t)i]);
            ++r.block_applications;
        }
    }
    finish_result(r, T, N_r);
    return r;
}

} // namespace quant::research
