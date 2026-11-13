#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace multimodal_dense {

struct VideoSpec {
    int64_t frames = 16;
    int64_t height = 224;
    int64_t width = 224;
    int64_t channels = 3;
    int64_t patch = 16;
    int64_t embed_dim = 768;
    int64_t num_heads = 12;
    int64_t num_layers = 4;
    int64_t mlp_ratio = 4;
    bool temporal_attn = true;
};

Tensor video_patchify(const Tensor& video_thwc, int64_t patch);
Tensor temporal_pos_embed(int64_t frames, int64_t dim);
Tensor frame_aggregate(const Tensor& frame_tokens, int64_t frames);

struct VideoBlockTensors {
    Tensor wq, wk, wv, wo, w1, w2, g1, b1, g2, b2;
};

class VideoEncoder {
public:
    explicit VideoEncoder(const VideoSpec& spec);
    Tensor forward_features(const Tensor& video_thwc);
    Tensor forward(const Tensor& video_thwc, bool mean_pool = true);
    int64_t param_count() const;
private:
    VideoSpec spec_;
    std::vector<VideoBlockTensors> blocks_;
    Tensor proj_;
    Tensor frame_embed_;
    Tensor encode(std::vector<Tensor>& tokens);
};

} // namespace multimodal_dense
} // namespace quant
