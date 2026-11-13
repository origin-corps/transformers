#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

float cross_entropy_loss(const Tensor& logits, const Tensor& labels,
                         float label_smoothing = 0.0f);
float focal_loss(const Tensor& logits, const Tensor& labels, float alpha = 0.25f,
                 float gamma = 2.0f);
float huber_loss(const Tensor& predictions, const Tensor& targets,
                 float delta = 1.0f);
float hinge_loss(const Tensor& logits, const Tensor& labels);
float binary_cross_entropy_with_logits(const Tensor& logits,
                                       const Tensor& targets);
float contrastive_loss(const Tensor& z1, const Tensor& z2, float temperature = 0.07f);
float triplet_loss(const Tensor& anchor, const Tensor& positive,
                   const Tensor& negative, float margin = 1.0f);
float mean_squared_error(const Tensor& predictions, const Tensor& targets);
float mean_absolute_error(const Tensor& predictions, const Tensor& targets);
float kl_divergence(const Tensor& log_p, const Tensor& q);
float js_divergence(const Tensor& p, const Tensor& q);
float cosine_similarity_loss(const Tensor& x, const Tensor& y);
float l1_regularization(const std::vector<Tensor*>& params, float lambda);
float l2_regularization(const std::vector<Tensor*>& params, float lambda);
float max_margin_loss(const Tensor& scores, const Tensor& labels, float margin = 1.0f);

} // namespace dense_engine
} // namespace quant
