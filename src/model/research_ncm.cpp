// EXPERIMENTAL — see include/quant/research_ncm.h.

#include "quant/research_ncm.h"
#include "quant/types.h"

#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>

namespace quant::research {

std::vector<int> ncm_level_lengths(NcmSchedule sched, int K, int L_total) {
    if (K < 1 || L_total < K)
        throw Error("ncm_level_lengths: need L_total >= K >= 1");
    std::vector<double> w((size_t)K, 1.0);
    for (int k = 0; k < K; ++k) {
        double t = (K == 1) ? 0.0 : (double)k / (double)(K - 1);  // 0..1
        switch (sched) {
            case NcmSchedule::Linear:      w[(size_t)k] = 1.0 + t * (double)(L_total - 1); break;
            case NcmSchedule::Quadratic:   w[(size_t)k] = 1.0 + t * t * (double)(L_total - 1); break;
            case NcmSchedule::Sqrt:        w[(size_t)k] = std::sqrt(1.0 + t * (double)(L_total * L_total - 1)); break;
            case NcmSchedule::Logarithmic: w[(size_t)k] = 1.0 + std::log1p(t * (std::exp(1.0) - 1.0)) * (double)(L_total - 1); break;
            case NcmSchedule::Exponential: w[(size_t)k] = std::exp(t * std::log((double)L_total)); break;
            case NcmSchedule::Cosine:      w[(size_t)k] = 1.0 + 0.5 * (1.0 - std::cos(3.141592653589793 * t)) * (double)(L_total - 1); break;
        }
    }
    // The schedule defines RATIOS ending at L_total; level lengths are the
    // successive differences scaled so the last level reaches L_total.
    // Simpler exact construction: cumulative endpoints e_k, lengths are
    // differences with e_0 = first endpoint offset handled by rounding.
    std::vector<int> lens((size_t)K, 1);
    double sum = std::accumulate(w.begin(), w.end(), 0.0);
    std::vector<double> exact((size_t)K);
    double assigned = 0.0;
    for (int k = 0; k < K; ++k) {
        exact[(size_t)k] = w[(size_t)k] / sum * (double)L_total;
        assigned += exact[(size_t)k];
        lens[(size_t)k] = std::max(1, (int)std::floor(exact[(size_t)k]));
    }
    // Fix the sum to exactly L_total (largest-remainder style, deterministic).
    int cur = std::accumulate(lens.begin(), lens.end(), 0);
    int k = K - 1;
    while (cur < L_total) { lens[(size_t)(k % K)]++; ++cur; --k; }
    while (cur > L_total) {
        int idx = k % K; if (idx < 0) idx += K;
        if (lens[(size_t)idx] > 1) { lens[(size_t)idx]--; --cur; }
        --k;
    }
    // Non-decreasing enforcement (schedules are monotone; rounding repair).
    for (int i = 1; i < K; ++i)
        if (lens[(size_t)i] < lens[(size_t)i - 1]) lens[(size_t)i] = lens[(size_t)i - 1];
    // Re-balance after the monotone pass (move mass from the tail back).
    cur = std::accumulate(lens.begin(), lens.end(), 0);
    while (cur > L_total) {
        for (int i = K - 1; i >= 0 && cur > L_total; --i)
            if (lens[(size_t)i] > 1) { lens[(size_t)i]--; --cur; }
    }
    while (cur < L_total) { lens[(size_t)K - 1]++; ++cur; }
    (void)assigned;
    return lens;
}

std::vector<double> ncm_level_weights(const std::vector<int>& lengths, double alpha) {
    if (lengths.empty()) throw Error("ncm_level_weights: empty lengths");
    if (!std::isfinite(alpha)) throw Error("ncm_level_weights: non-finite alpha");
    std::vector<double> w(lengths.size());
    double sum = 0.0;
    for (size_t k = 0; k < lengths.size(); ++k) {
        if (lengths[k] <= 0) throw Error("ncm_level_weights: non-positive length");
        w[k] = std::pow((double)lengths[k], -alpha);
        sum += w[k];
    }
    for (double& v : w) v /= sum;
    return w;
}

int ncm_apply_corruption(std::vector<int>& codes, const std::vector<int>& lengths,
                         int codebook_size, double p_max, double p_min, uint64_t rng_seed) {
    if (codebook_size < 1) throw Error("ncm_apply_corruption: codebook_size < 1");
    if (!(p_max >= 0.0 && p_max <= 1.0) || !(p_min >= 0.0 && p_min <= 1.0))
        throw Error("ncm_apply_corruption: rates must be in [0,1]");
    int total = std::accumulate(lengths.begin(), lengths.end(), 0);
    if ((int)codes.size() != total)
        throw Error("ncm_apply_corruption: codes size != sum(lengths)");
    for (int c : codes)
        if (c < 0 || c >= codebook_size)
            throw Error("ncm_apply_corruption: code out of codebook range");
    const int K = (int)lengths.size();
    std::mt19937_64 rng(rng_seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::uniform_int_distribution<int> pick(0, codebook_size - 1);
    int corrupted = 0;
    int pos = 0;
    for (int k = 0; k < K; ++k) {
        double p = (K == 1) ? p_max : p_max + (p_min - p_max) * (double)k / (double)(K - 1);
        for (int j = 0; j < lengths[(size_t)k]; ++j, ++pos) {
            if (uni(rng) < p) {
                codes[(size_t)pos] = pick(rng);
                ++corrupted;
            }
        }
    }
    return corrupted;
}

bool ncm_block_diagonal_allows(int level_i, int level_j) {
    return level_i == level_j;
}

// ---------------- NcmTokenizer ----------------

NcmTokenizer::NcmTokenizer(int dim, int codebook_size, int levels, uint64_t seed)
    : dim_(dim), codebook_size_(codebook_size), levels_(levels) {
    if (dim_ <= 0 || codebook_size_ <= 0 || levels_ <= 0)
        throw Error("NcmTokenizer: dim/codebook_size/levels must be > 0");
    codebooks_.assign((size_t)levels, std::vector<float>((size_t)codebook_size * dim, 0.0f));
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (auto& cb : codebooks_)
        for (float& v : cb) v = nd(rng);
}

void NcmTokenizer::fit(const float* data, int n, int sweeps) {
    if (data == nullptr || n <= 0 || sweeps <= 0)
        throw Error("NcmTokenizer::fit: bad arguments");
    std::vector<float> residual(data, data + (size_t)n * dim_);
    for (int lvl = 0; lvl < levels_; ++lvl) {
        auto& cb = codebooks_[(size_t)lvl];
        // Lloyd refinement on this level's residual.
        std::vector<int> assign((size_t)n, 0);
        for (int sweep = 0; sweep < sweeps; ++sweep) {
            // Assign each residual vector to nearest codeword.
            for (int i = 0; i < n; ++i) {
                const float* x = &residual[(size_t)i * dim_];
                double best = std::numeric_limits<double>::max();
                int bi = 0;
                for (int c = 0; c < codebook_size_; ++c) {
                    const float* cw = &cb[(size_t)c * dim_];
                    double d = 0.0;
                    for (int j = 0; j < dim_; ++j) { double df = (double)x[j] - cw[j]; d += df * df; }
                    if (d < best) { best = d; bi = c; }
                }
                assign[(size_t)i] = bi;
            }
            // Update codewords to member means (empty clusters keep value).
            std::vector<double> sums((size_t)codebook_size_ * dim_, 0.0);
            std::vector<int> counts((size_t)codebook_size_, 0);
            for (int i = 0; i < n; ++i) {
                int c = assign[(size_t)i];
                counts[(size_t)c]++;
                const float* x = &residual[(size_t)i * dim_];
                for (int j = 0; j < dim_; ++j) sums[(size_t)c * dim_ + j] += x[j];
            }
            for (int c = 0; c < codebook_size_; ++c) {
                if (counts[(size_t)c] == 0) continue;
                for (int j = 0; j < dim_; ++j)
                    cb[(size_t)c * dim_ + j] = (float)(sums[(size_t)c * dim_ + j] / counts[(size_t)c]);
            }
        }
        // Subtract this level's reconstruction from the residual.
        for (int i = 0; i < n; ++i) {
            int c = assign[(size_t)i];
            const float* cw = &cb[(size_t)c * dim_];
            for (int j = 0; j < dim_; ++j) residual[(size_t)i * dim_ + j] -= cw[j];
        }
    }
    fitted_ = true;
}

std::vector<int> NcmTokenizer::encode(const float* x) const {
    if (!fitted_) throw Error("NcmTokenizer::encode: tokenizer not fitted");
    if (x == nullptr) throw Error("NcmTokenizer::encode: null input");
    std::vector<float> res(x, x + dim_);
    std::vector<int> codes;
    codes.reserve((size_t)levels_);
    for (int lvl = 0; lvl < levels_; ++lvl) {
        const auto& cb = codebooks_[(size_t)lvl];
        double best = std::numeric_limits<double>::max();
        int bi = 0;
        for (int c = 0; c < codebook_size_; ++c) {
            const float* cw = &cb[(size_t)c * dim_];
            double d = 0.0;
            for (int j = 0; j < dim_; ++j) { double df = (double)res[(size_t)j] - cw[j]; d += df * df; }
            if (d < best) { best = d; bi = c; }
        }
        codes.push_back(bi);
        const float* cw = &cb[(size_t)bi * dim_];
        for (int j = 0; j < dim_; ++j) res[(size_t)j] -= cw[j];
    }
    return codes;
}

void NcmTokenizer::decode_prefix(const std::vector<int>& codes, int k, float* out) const {
    if (!fitted_) throw Error("NcmTokenizer::decode: tokenizer not fitted");
    if (out == nullptr) throw Error("NcmTokenizer::decode: null out");
    if (k < 1 || k > levels_ || (int)codes.size() != levels_)
        throw Error("NcmTokenizer::decode_prefix: bad k/codes size");
    for (int j = 0; j < dim_; ++j) out[j] = 0.0f;
    for (int lvl = 0; lvl < k; ++lvl) {
        int c = codes[(size_t)lvl];
        if (c < 0 || c >= codebook_size_) throw Error("NcmTokenizer::decode: code out of range");
        const float* cw = &codebooks_[(size_t)lvl][(size_t)c * dim_];
        for (int j = 0; j < dim_; ++j) out[j] += cw[j];
    }
}

void NcmTokenizer::decode(const std::vector<int>& codes, float* out) const {
    decode_prefix(codes, levels_, out);
}

void ncm_generate_unimplemented() {
    throw Error("ncm_generate: NOT IMPLEMENTED — needs trained VQ-VAE tokenizer + "
                "level-wise transformer (FLAGSHIP E-11..E-13, Wave-6 step 6.5)");
}

} // namespace quant::research
