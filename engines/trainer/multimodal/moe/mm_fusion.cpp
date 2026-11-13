#include "mm_fusion.h"
#include "vision.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace multimodal_moe {

namespace {

void init_matrix(Tensor& t, int64_t rows, int64_t cols, uint64_t seed) {
    t = Tensor::zeros({rows, cols});
    float* d = t.data<float>();
    double scale = 1.0 / std::sqrt((double)cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0xF0510ull;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

} // namespace

Tensor pad_to_length(const Tensor& x, int64_t target_len) {
    if (x.rank() != 2)
        throw std::runtime_error("[mm-fusion] pad_to_length needs 2-D");
    int64_t N = x.dim(0), D = x.dim(1);
    if (N >= target_len) return x.slice(0, 0, target_len);
    Tensor out = Tensor::zeros({target_len, D});
    std::memcpy(out.data<float>(), x.data<float>(), N * D * sizeof(float));
    return out;
}

Tensor stack_padded(const std::vector<Tensor>& seqs, int64_t dim) {
    (void)dim;
    if (seqs.empty()) return Tensor();
    int64_t maxlen = 0, D = seqs[0].dim(1);
    for (auto& s : seqs) maxlen = std::max(maxlen, s.dim(0));
    Tensor out = Tensor::zeros({(int64_t)seqs.size() * maxlen, D});
    float* o = out.data<float>();
    for (size_t i = 0; i < seqs.size(); i++) {
        int64_t N = seqs[i].dim(0);
        std::memcpy(o + i * maxlen * D, seqs[i].data<float>(), N * D * sizeof(float));
    }
    return out;
}

ModalityFusion::ModalityFusion(const MMFusionConfig& cfg) : cfg_(cfg) {
    for (int64_t m = 0; m < cfg_.num_modalities; m++)
        proj_.push_back(Tensor());
    for (int64_t m = 0; m < cfg_.num_modalities; m++) {
        Tensor p;
        init_matrix(p, cfg_.hidden_dim, cfg_.hidden_dim, 0x500 + (uint64_t)m);
        proj_[(size_t)m] = std::move(p);
    }
    Tensor g;
    init_matrix(g, cfg_.num_experts, cfg_.hidden_dim, 0x6A7Eull);
    gate_ = std::move(g);
}

ModalityFusion::Output ModalityFusion::forward(
    const std::vector<Tensor>& modality_feats,
    const std::vector<int>& modality_ids) const {
    if (modality_feats.empty())
        throw std::runtime_error("[mm-fusion] need at least one modality");
    int64_t D = cfg_.hidden_dim;
    Output o;
    Tensor pooled = Tensor::zeros({1, D});
    float* acc = pooled.data<float>();

    for (size_t i = 0; i < modality_feats.size(); i++) {
        const Tensor& feat = modality_feats[i];
        if (feat.rank() != 2 || feat.dim(1) != D)
            throw std::runtime_error("[mm-fusion] feature dim mismatch");
        int64_t N = feat.dim(0);
        const float* f = feat.data<float>();
        std::vector<double> mean((size_t)D, 0.0);
        for (int64_t n = 0; n < N; n++)
            for (int64_t d = 0; d < D; d++) mean[(size_t)d] += f[n * D + d];
        for (int64_t d = 0; d < D; d++) mean[(size_t)d] /= (double)N;

        int64_t mid = i < modality_ids.size() ? modality_ids[i] : 0;
        if (mid < 0 || mid >= cfg_.num_modalities) mid = 0;
        const float* pr = proj_[(size_t)mid].data<float>();
        std::vector<double> proj_mean((size_t)D, 0.0);
        for (int64_t d = 0; d < D; d++)
            for (int64_t k = 0; k < D; k++)
                proj_mean[(size_t)d] += pr[d * D + k] * mean[(size_t)k];
        for (int64_t d = 0; d < D; d++) acc[d] += (float)proj_mean[(size_t)d];
    }

    o.hidden = pooled;
    const float* h = pooled.data<float>();
    const float* g = gate_.data<float>();
    Tensor logits = Tensor::zeros({1, cfg_.num_experts});
    float* lg = logits.data<float>();
    float scale = 1.0f / std::sqrt((float)D);
    for (int64_t e = 0; e < cfg_.num_experts; e++) {
        double s = 0.0;
        for (int64_t d = 0; d < D; d++)
            s += (double)h[d] * (double)g[e * D + d];
        lg[e] = (float)(s * (double)scale / (double)cfg_.gate_temperature);
    }
    float mx = lg[0];
    for (int64_t e = 1; e < cfg_.num_experts; e++) mx = std::max(mx, lg[e]);
    double sum = 0.0;
    for (int64_t e = 0; e < cfg_.num_experts; e++) {
        lg[e] = std::exp(lg[e] - mx);
        sum += lg[e];
    }
    o.gate = logits;
    for (int64_t e = 0; e < cfg_.num_experts; e++)
        o.modality_weights.push_back((float)((double)lg[e] / sum));
    return o;
}

int64_t ModalityFusion::param_count() const {
    return cfg_.num_modalities * cfg_.hidden_dim * cfg_.hidden_dim +
           cfg_.num_experts * cfg_.hidden_dim;
}

} // namespace multimodal_moe
} // namespace quant
