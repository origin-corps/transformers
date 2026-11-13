#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_dense {

struct SimilarityConfig {
    float temperature = 0.07f;
    bool normalize = true;
    bool cosine = true;
};

Tensor cosine_similarity_matrix(const Tensor& a, const Tensor& b);
Tensor similarity_matrix(const Tensor& a, const Tensor& b,
                         const SimilarityConfig& cfg);
float info_nce_loss(const Tensor& a, const Tensor& b, const SimilarityConfig& cfg);
float symmetric_contrastive_loss(const Tensor& a, const Tensor& b,
                                 const SimilarityConfig& cfg);

struct RetrievalMetrics {
    float recall_at_1 = 0.0f;
    float recall_at_5 = 0.0f;
    float recall_at_10 = 0.0f;
    float mrr = 0.0f;
    float median_rank = 0.0f;
};

RetrievalMetrics retrieval_metrics(const Tensor& sim_matrix);
std::vector<int64_t> topk_argsort(const std::vector<float>& row, int k);

} // namespace multimodal_dense
} // namespace quant
