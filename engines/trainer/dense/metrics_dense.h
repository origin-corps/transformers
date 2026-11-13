#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

float compute_token_accuracy(const std::vector<int>& preds,
                             const std::vector<int>& labels);
float compute_f1(const std::vector<int>& preds, const std::vector<int>& labels);
float compute_bleu(const std::vector<int>& candidate,
                   const std::vector<int>& reference, int max_n = 4);
float compute_rouge_l(const std::vector<int>& candidate,
                      const std::vector<int>& reference);
float compute_perplexity(float avg_nll);

struct ConfusionMatrix {
    int64_t classes = 0;
    std::vector<std::vector<int64_t>> matrix;
    void increment(int64_t truth, int64_t pred);
    float accuracy() const;
    float precision(int64_t c) const;
    float recall(int64_t c) const;
    float f1(int64_t c) const;
};

struct ClassificationReport {
    float accuracy = 0.0f;
    float macro_f1 = 0.0f;
    float weighted_f1 = 0.0f;
    float macro_precision = 0.0f;
    float macro_recall = 0.0f;
};

ClassificationReport build_report(const ConfusionMatrix& cm);

std::vector<int> argmax_rows(const Tensor& logits);
float top1_accuracy(const Tensor& logits, const std::vector<int>& labels);
float topk_accuracy(const Tensor& logits, const std::vector<int>& labels, int k);

} // namespace dense_engine
} // namespace quant
