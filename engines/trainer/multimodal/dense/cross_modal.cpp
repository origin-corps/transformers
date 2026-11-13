#include "cross_modal.h"
#include "projection.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace multimodal_dense {

Tensor cosine_similarity_matrix(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(1))
        throw std::runtime_error("[cross-modal] cosine shape mismatch");
    int64_t Na = a.dim(0), Nb = b.dim(0), D = a.dim(1);
    Tensor an = l2_normalize(a);
    Tensor bn = l2_normalize(b);
    Tensor out = Tensor::zeros({Na, Nb});
    const float* ad = an.data<float>();
    const float* bd = bn.data<float>();
    float* o = out.data<float>();
    for (int64_t i = 0; i < Na; i++)
        for (int64_t j = 0; j < Nb; j++) {
            double acc = 0.0;
            for (int64_t d = 0; d < D; d++)
                acc += (double)ad[i * D + d] * (double)bd[j * D + d];
            o[i * Nb + j] = (float)acc;
        }
    return out;
}

Tensor similarity_matrix(const Tensor& a, const Tensor& b,
                         const SimilarityConfig& cfg) {
    if (cfg.cosine) return cosine_similarity_matrix(a, b);
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(1))
        throw std::runtime_error("[cross-modal] similarity shape mismatch");
    int64_t Na = a.dim(0), Nb = b.dim(0), D = a.dim(1);
    Tensor out = Tensor::zeros({Na, Nb});
    const float* ad = a.data<float>();
    const float* bd = b.data<float>();
    float* o = out.data<float>();
    for (int64_t i = 0; i < Na; i++)
        for (int64_t j = 0; j < Nb; j++) {
            double acc = 0.0;
            for (int64_t d = 0; d < D; d++)
                acc += (double)ad[i * D + d] * (double)bd[j * D + d];
            o[i * Nb + j] = (float)acc;
        }
    return out;
}

float info_nce_loss(const Tensor& a, const Tensor& b, const SimilarityConfig& cfg) {
    Tensor sim = similarity_matrix(a, b, cfg);
    int64_t N = sim.dim(0), M = sim.dim(1);
    const float* s = sim.data<float>();
    float T = cfg.temperature > 0 ? cfg.temperature : 0.07f;
    double sum = 0.0;
    for (int64_t i = 0; i < N; i++) {
        float row_max = s[i * M];
        for (int64_t j = 1; j < M; j++) row_max = std::max(row_max, s[i * M + j]);
        double denom = 0.0;
        for (int64_t j = 0; j < M; j++) denom += std::exp((s[i * M + j] - row_max) / T);
        double lse = row_max / T + std::log(denom);
        double num = s[i * M + (i % M)] / T;
        sum += lse - num;
    }
    return N > 0 ? (float)(sum / (double)N) : 0.0f;
}

float symmetric_contrastive_loss(const Tensor& a, const Tensor& b,
                                 const SimilarityConfig& cfg) {
    float f1 = info_nce_loss(a, b, cfg);
    float f2 = info_nce_loss(b, a, cfg);
    return 0.5f * (f1 + f2);
}

RetrievalMetrics retrieval_metrics(const Tensor& sim_matrix) {
    RetrievalMetrics m;
    if (sim_matrix.rank() != 2) return m;
    int64_t N = sim_matrix.dim(0), M = sim_matrix.dim(1);
    const float* s = sim_matrix.data<float>();
    int64_t hit1 = 0, hit5 = 0, hit10 = 0;
    double rr_sum = 0.0;
    std::vector<float> ranks;
    for (int64_t i = 0; i < N; i++) {
        std::vector<std::pair<float, int64_t>> row;
        for (int64_t j = 0; j < M; j++) row.emplace_back(s[i * M + j], j);
        std::sort(row.begin(), row.end(),
                  [](const auto& x, const auto& y) { return x.first > y.first; });
        int64_t target = i % M;
        int64_t rank = -1;
        for (int64_t j = 0; j < M; j++)
            if (row[j].second == target) { rank = j; break; }
        if (rank < 0) continue;
        if (rank == 0) hit1++;
        if (rank < 5) hit5++;
        if (rank < 10) hit10++;
        rr_sum += 1.0 / (double)(rank + 1);
        ranks.push_back((float)(rank + 1));
    }
    if (N > 0) {
        m.recall_at_1 = (float)hit1 / (float)N;
        m.recall_at_5 = (float)hit5 / (float)N;
        m.recall_at_10 = (float)hit10 / (float)N;
        m.mrr = (float)(rr_sum / (double)N);
    }
    if (!ranks.empty()) {
        std::nth_element(ranks.begin(), ranks.begin() + ranks.size() / 2, ranks.end());
        m.median_rank = ranks[ranks.size() / 2];
    }
    return m;
}

std::vector<int64_t> topk_argsort(const std::vector<float>& row, int k) {
    int64_t n = (int64_t)row.size();
    std::vector<int64_t> order((size_t)n);
    for (int64_t i = 0; i < n; i++) order[(size_t)i] = i;
    int64_t kk = k > 0 ? std::min<int64_t>(k, n) : n;
    std::partial_sort(order.begin(), order.begin() + kk, order.end(),
                      [&](int64_t a, int64_t b) { return row[(size_t)a] > row[(size_t)b]; });
    order.resize((size_t)kk);
    return order;
}

} // namespace multimodal_dense
} // namespace quant
