#include "video.h"
#include "vision.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace multimodal_dense {

namespace {

void init_matrix(Tensor& t, int64_t rows, int64_t cols, uint64_t seed) {
    t = Tensor::zeros({rows, cols});
    float* d = t.data<float>();
    double scale = 1.0 / std::sqrt((double)cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1DEAull;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}

void init_vec(Tensor& t, int64_t n, float fill) {
    t = Tensor::zeros({n});
    float* d = t.data<float>();
    for (int64_t i = 0; i < n; i++) d[i] = fill;
}

} // namespace

Tensor video_patchify(const Tensor& video_thwc, int64_t patch) {
    if (video_thwc.rank() != 4)
        throw std::runtime_error("[video] patchify needs THWC input");
    int64_t T = video_thwc.dim(0), H = video_thwc.dim(1), W = video_thwc.dim(2),
            C = video_thwc.dim(3);
    if (patch <= 0 || H % patch != 0 || W % patch != 0)
        throw std::runtime_error("[video] dims must divide patch");
    int64_t gh = H / patch, gw = W / patch;
    int64_t tokens = gh * gw;
    int64_t dim = C * patch * patch;
    Tensor out = Tensor::zeros({T, tokens, dim});
    const float* v = video_thwc.data<float>();
    float* o = out.data<float>();
    for (int64_t t = 0; t < T; t++)
        for (int64_t ph = 0; ph < gh; ph++)
            for (int64_t pw = 0; pw < gw; pw++) {
                int64_t token = ph * gw + pw;
                int64_t d = 0;
                for (int64_t c = 0; c < C; c++)
                    for (int64_t y = 0; y < patch; y++)
                        for (int64_t x = 0; x < patch; x++) {
                            int64_t iy = ph * patch + y, ix = pw * patch + x;
                            int64_t src = t * H * W * C + iy * W * C + ix * C + c;
                            o[(t * tokens + token) * dim + d++] = v[src];
                        }
            }
    return out;
}

Tensor temporal_pos_embed(int64_t frames, int64_t dim) {
    Tensor out = Tensor::zeros({frames, dim});
    float* o = out.data<float>();
    for (int64_t t = 0; t < frames; t++)
        for (int64_t i = 0; i < dim; i += 2) {
            float div = std::pow(10000.0f, (float)i / (float)dim);
            float angle = (float)t / div;
            o[t * dim + i] = std::sin(angle);
            if (i + 1 < dim) o[t * dim + i + 1] = std::cos(angle);
        }
    return out;
}

Tensor frame_aggregate(const Tensor& frame_tokens, int64_t frames) {
    if (frame_tokens.rank() != 3)
        throw std::runtime_error("[video] aggregate needs [T, N, D]");
    int64_t N = frame_tokens.dim(1), D = frame_tokens.dim(2);
    int64_t T = frame_tokens.dim(0);
    Tensor out = Tensor::zeros({N, D});
    const float* ft = frame_tokens.data<float>();
    float* o = out.data<float>();
    for (int64_t n = 0; n < N; n++)
        for (int64_t d = 0; d < D; d++) {
            double acc = 0.0;
            for (int64_t t = 0; t < T; t++) acc += ft[(t * N + n) * D + d];
            o[n * D + d] = (float)(acc / (double)T);
        }
    return out;
}

VideoEncoder::VideoEncoder(const VideoSpec& spec) : spec_(spec) {
    int64_t D = spec.embed_dim;
    init_matrix(proj_, spec.channels * spec.patch * spec.patch, D, 0x9DEull);
    init_vec(frame_embed_, D, 0.05f);
    blocks_.resize((size_t)spec.num_layers);
    for (int64_t l = 0; l < spec.num_layers; l++) {
        uint64_t seed = 0x20000ull + (uint64_t)l * 0x7E1ull;
        auto& bl = blocks_[(size_t)l];
        init_matrix(bl.wq, D, D, seed + 1);
        init_matrix(bl.wk, D, D, seed + 2);
        init_matrix(bl.wv, D, D, seed + 3);
        init_matrix(bl.wo, D, D, seed + 4);
        init_matrix(bl.w1, D, D * spec.mlp_ratio, seed + 5);
        init_matrix(bl.w2, D * spec.mlp_ratio, D, seed + 6);
        init_vec(bl.g1, D, 1.0f);
        init_vec(bl.b1, D, 0.0f);
        init_vec(bl.g2, D, 1.0f);
        init_vec(bl.b2, D, 0.0f);
    }
}

Tensor VideoEncoder::encode(std::vector<Tensor>& tokens) {
    int64_t D = spec_.embed_dim;
    int64_t heads = spec_.num_heads, hd = D / heads;
    float scale = 1.0f / std::sqrt((float)hd);
    for (size_t l = 0; l < blocks_.size(); l++) {
        const auto& bl = blocks_[l];
        for (auto& x : tokens) {
            int64_t N = x.dim(0);
            Tensor xn = layernorm(x, bl.g1, bl.b1);
            Tensor q = matmul2d(xn, bl.wq);
            Tensor k = matmul2d(xn, bl.wk);
            Tensor v = matmul2d(xn, bl.wv);
            Tensor attn_out = Tensor::zeros({N, D});
            float* ao = attn_out.data<float>();
            const float* qp = q.data<float>();
            const float* kp = k.data<float>();
            const float* vp = v.data<float>();
            for (int64_t hs = 0; hs < heads; hs++) {
                int64_t off = hs * hd;
                Tensor scores = Tensor::zeros({N, N});
                float* sc = scores.data<float>();
                for (int64_t i = 0; i < N; i++)
                    for (int64_t j = 0; j < N; j++) {
                        double acc = 0.0;
                        for (int64_t d = 0; d < hd; d++)
                            acc += (double)qp[i * D + off + d] * (double)kp[j * D + off + d];
                        sc[i * N + j] = (float)(acc * (double)scale);
                    }
                Tensor probs = softmax_rows(scores);
                const float* pp = probs.data<float>();
                for (int64_t i = 0; i < N; i++)
                    for (int64_t d = 0; d < hd; d++) {
                        double acc = 0.0;
                        for (int64_t j = 0; j < N; j++)
                            acc += (double)pp[i * N + j] * (double)vp[j * D + off + d];
                        ao[i * D + off + d] = (float)acc;
                    }
            }
            Tensor proj = matmul2d(attn_out, bl.wo);
            float* xp = x.data<float>();
            const float* pd = proj.data<float>();
            for (int64_t i = 0; i < N * D; i++) xp[i] += pd[i];

            Tensor xn2 = layernorm(x, bl.g2, bl.b2);
            Tensor h = matmul2d(xn2, bl.w1);
            float* hd2 = h.data<float>();
            for (int64_t i = 0; i < N * D * spec_.mlp_ratio; i++)
                hd2[i] = 0.5f * hd2[i] * (1.0f + std::tanh(0.7978845608f * (hd2[i] + 0.044715f * hd2[i] * hd2[i] * hd2[i])));
            Tensor down = matmul2d(h, bl.w2);
            const float* dd = down.data<float>();
            for (int64_t i = 0; i < N * D; i++) xp[i] += dd[i];
        }
    }
    return tokens[0];
}

Tensor VideoEncoder::forward_features(const Tensor& video_thwc) {
    int64_t D = spec_.embed_dim;
    Tensor patches = video_patchify(video_thwc, spec_.patch);
    int64_t T = patches.dim(0), N = patches.dim(1), dim = patches.dim(2);
    std::vector<Tensor> frames;
    const float* pd = patches.data<float>();
    for (int64_t t = 0; t < T; t++) {
        Tensor frame = Tensor::zeros({N, dim});
        std::memcpy(frame.data<float>(), pd + t * N * dim, N * dim * sizeof(float));
        Tensor toks = matmul2d(frame, proj_);
        float* td = toks.data<float>();
        for (int64_t i = 0; i < N; i++)
            for (int64_t d = 0; d < D; d++)
                td[i * D + d] += frame_embed_.data<float>()[d];
        frames.push_back(std::move(toks));
    }
    encode(frames);
    // Average the per-frame token tensors [N,D] over T frames. (Passing
    // frames[0] into frame_aggregate() is wrong: that helper expects a stacked
    // [T,N,D] tensor, so a rank-2 frame threw.)
    int64_t outN = frames[0].dim(0), outD = frames[0].dim(1);
    Tensor agg = Tensor::zeros({outN, outD});
    float* ap = agg.data<float>();
    for (auto& fr : frames) {
        const float* fp = fr.data<float>();
        for (int64_t i = 0; i < outN * outD; i++) ap[i] += fp[i];
    }
    float inv = 1.0f / (float)frames.size();
    for (int64_t i = 0; i < outN * outD; i++) ap[i] *= inv;
    return agg;
}

Tensor VideoEncoder::forward(const Tensor& video_thwc, bool mean_pool) {
    Tensor feats = forward_features(video_thwc);
    if (!mean_pool) return feats;
    int64_t N = feats.dim(0), D = feats.dim(1);
    Tensor out = Tensor::zeros({1, D});
    const float* f = feats.data<float>();
    float* o = out.data<float>();
    for (int64_t d = 0; d < D; d++) {
        double acc = 0.0;
        for (int64_t n = 0; n < N; n++) acc += f[n * D + d];
        o[d] = (float)(acc / (double)N);
    }
    return out;
}

int64_t VideoEncoder::param_count() const {
    int64_t D = spec_.embed_dim;
    int64_t per_layer = 4 * D * D + 2 * D * D * spec_.mlp_ratio + 4 * D;
    return spec_.channels * spec_.patch * spec_.patch * D + D +
           spec_.num_layers * per_layer;
}

} // namespace multimodal_dense
} // namespace quant
