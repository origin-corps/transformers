#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_dense {

struct PatchSpec {
    int64_t patch = 16;
    int64_t image_h = 224;
    int64_t image_w = 224;
    int64_t channels = 3;
    int64_t embed_dim = 768;
    int64_t num_heads = 12;
    int64_t num_layers = 12;
    int64_t mlp_ratio = 4;
    int64_t num_classes = 1000;
};

Tensor patchify(const Tensor& image_chw, int64_t patch);
Tensor unpatchify(const Tensor& patches, const PatchSpec& spec);
Tensor pos_embed_sincos_1d(int64_t num_tokens, int64_t dim);
Tensor pos_embed_sincos_2d(int64_t h, int64_t w, int64_t dim);
Tensor layernorm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                 float eps = 1e-5f);
Tensor matmul2d(const Tensor& a, const Tensor& b);
Tensor softmax_rows(const Tensor& logits);

class PatchEmbedder {
public:
    explicit PatchEmbedder(const PatchSpec& spec);
    Tensor forward(const Tensor& image_chw) const;
    int64_t param_count() const;
    Tensor& proj() { return proj_; }
private:
    PatchSpec spec_;
    Tensor proj_;
};

struct ViTBlockTensors {
    Tensor wq, wk, wv, wo;
    Tensor g1, b1, g2, b2;
    Tensor w1, w2;
};

class VisionEncoder {
public:
    explicit VisionEncoder(const PatchSpec& spec);
    Tensor forward_features(const Tensor& image_chw);
    Tensor forward(const Tensor& image_chw, bool cls_only = true);
    int64_t param_count() const;
    ViTBlockTensors& block(int i) { return blocks_[(size_t)i]; }
private:
    PatchSpec spec_;
    PatchEmbedder embed_;
    std::vector<ViTBlockTensors> blocks_;
    Tensor cls_pos_;
    Tensor cls_head_;
    Tensor encode_tokens(const Tensor& tokens);
};

} // namespace multimodal_dense
} // namespace quant
