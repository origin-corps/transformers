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
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x85EBCA77ull;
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

float gelu(float v) {
    return 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
}

} // namespace

Tensor matmul2d(const Tensor& a, const Tensor& b) {
    if (a.rank() != 2 || b.rank() != 2 || a.dim(1) != b.dim(0))
        throw std::runtime_error("[vision] matmul2d shape mismatch");
    int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
    Tensor out = Tensor::zeros({M, N});
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    float* po = out.data<float>();
    for (int64_t i = 0; i < M; i++) {
        for (int64_t k = 0; k < K; k++) {
            float av = pa[i * K + k];
            if (av == 0.0f) continue;
            const float* brow = pb + k * N;
            float* orow = po + i * N;
            for (int64_t j = 0; j < N; j++) orow[j] += av * brow[j];
        }
    }
    return out;
}

Tensor softmax_rows(const Tensor& logits) {
    if (logits.rank() != 2)
        throw std::runtime_error("[vision] softmax_rows needs 2-D");
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    Tensor out = logits.clone();
    float* d = out.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        float* row = d + r * cols;
        float m = row[0];
        for (int64_t c = 1; c < cols; c++) m = std::max(m, row[c]);
        double s = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            row[c] = std::exp(row[c] - m);
            s += row[c];
        }
        for (int64_t c = 0; c < cols; c++) row[c] = (float)((double)row[c] / s);
    }
    return out;
}

Tensor layernorm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                 float eps) {
    if (x.rank() != 2)
        throw std::runtime_error("[vision] layernorm needs 2-D");
    int64_t rows = x.dim(0), cols = x.dim(1);
    const float* xd = x.data<float>();
    const float* g = gamma.data<float>();
    const float* b = beta.data<float>();
    Tensor out = Tensor::zeros({rows, cols});
    float* od = out.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        const float* row = xd + r * cols;
        double mean = 0.0;
        for (int64_t c = 0; c < cols; c++) mean += row[c];
        mean /= (double)cols;
        double var = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            double d = row[c] - mean;
            var += d * d;
        }
        var /= (double)cols;
        float inv = (float)(1.0 / std::sqrt(var + (double)eps));
        for (int64_t c = 0; c < cols; c++)
            od[r * cols + c] = ((float)(row[c] - mean) * inv) * g[c] + b[c];
    }
    return out;
}

Tensor patchify(const Tensor& image_chw, int64_t patch) {
    if (image_chw.rank() != 3)
        throw std::runtime_error("[vision] patchify needs CHW input");
    int64_t C = image_chw.dim(0), H = image_chw.dim(1), W = image_chw.dim(2);
    if (patch <= 0 || H % patch != 0 || W % patch != 0)
        throw std::runtime_error("[vision] image dims must divide patch size");
    int64_t gh = H / patch, gw = W / patch;
    int64_t tokens = gh * gw;
    int64_t dim = C * patch * patch;
    Tensor out = Tensor::zeros({tokens, dim});
    const float* img = image_chw.data<float>();
    float* o = out.data<float>();
    int64_t t = 0;
    for (int64_t ph = 0; ph < gh; ph++) {
        for (int64_t pw = 0; pw < gw; pw++) {
            int64_t d = 0;
            for (int64_t c = 0; c < C; c++)
                for (int64_t y = 0; y < patch; y++)
                    for (int64_t x = 0; x < patch; x++) {
                        int64_t iy = ph * patch + y, ix = pw * patch + x;
                        o[t * dim + d++] = img[c * H * W + iy * W + ix];
                    }
            t++;
        }
    }
    return out;
}

Tensor unpatchify(const Tensor& patches, const PatchSpec& spec) {
    if (patches.rank() != 2)
        throw std::runtime_error("[vision] unpatchify needs 2-D");
    int64_t tokens = patches.dim(0);
    int64_t patch = spec.patch;
    int64_t gh = spec.image_h / patch, gw = spec.image_w / patch;
    if (gh * gw != tokens)
        throw std::runtime_error("[vision] token count mismatch in unpatchify");
    int64_t dim = patches.dim(1);
    int64_t C = spec.channels;
    if (C * patch * patch != dim)
        throw std::runtime_error("[vision] patch dim mismatch in unpatchify");
    Tensor out = Tensor::zeros({C, spec.image_h, spec.image_w});
    const float* p = patches.data<float>();
    float* o = out.data<float>();
    for (int64_t t = 0; t < tokens; t++) {
        int64_t ph = t / gw, pw = t % gw;
        int64_t d = 0;
        for (int64_t c = 0; c < C; c++)
            for (int64_t y = 0; y < patch; y++)
                for (int64_t x = 0; x < patch; x++) {
                    int64_t iy = ph * patch + y, ix = pw * patch + x;
                    o[c * spec.image_h * spec.image_w + iy * spec.image_w + ix] =
                        p[t * dim + d++];
                }
    }
    return out;
}

Tensor pos_embed_sincos_1d(int64_t num_tokens, int64_t dim) {
    Tensor out = Tensor::zeros({num_tokens, dim});
    float* o = out.data<float>();
    for (int64_t t = 0; t < num_tokens; t++) {
        for (int64_t i = 0; i < dim; i += 2) {
            float div = std::pow(10000.0f, (float)i / (float)dim);
            float angle = (float)t / div;
            o[t * dim + i] = std::sin(angle);
            if (i + 1 < dim) o[t * dim + i + 1] = std::cos(angle);
        }
    }
    return out;
}

Tensor pos_embed_sincos_2d(int64_t h, int64_t w, int64_t dim) {
    int64_t half = (dim / 2 / 2) * 2;
    Tensor out = Tensor::zeros({h * w, dim});
    float* o = out.data<float>();
    for (int64_t y = 0; y < h; y++) {
        for (int64_t x = 0; x < w; x++) {
            int64_t t = y * w + x;
            for (int64_t i = 0; i < half; i += 2) {
                float div = std::pow(10000.0f, (float)i / (float)(half));
                o[t * dim + i] = std::sin((float)x / div);
                if (i + 1 < dim) o[t * dim + i + 1] = std::cos((float)x / div);
                if (i + 2 < half) o[t * dim + i + 2] = std::sin((float)y / div);
                if (i + 3 < dim) o[t * dim + i + 3] = std::cos((float)y / div);
            }
        }
    }
    return out;
}

PatchEmbedder::PatchEmbedder(const PatchSpec& spec) : spec_(spec) {
    init_matrix(proj_, spec.channels * spec.patch * spec.patch, spec.embed_dim,
                0xA11CEull + (uint64_t)spec.patch);
}

Tensor PatchEmbedder::forward(const Tensor& image_chw) const {
    Tensor patches = patchify(image_chw, spec_.patch);
    return matmul2d(patches, proj_);
}

int64_t PatchEmbedder::param_count() const {
    return spec_.channels * spec_.patch * spec_.patch * spec_.embed_dim;
}

VisionEncoder::VisionEncoder(const PatchSpec& spec)
    : spec_(spec), embed_(spec) {
    int64_t D = spec.embed_dim;
    blocks_.resize((size_t)spec.num_layers);
    for (int64_t l = 0; l < spec.num_layers; l++) {
        uint64_t seed = 0x10000ull + (uint64_t)l * 0x9E1ull;
        auto& bl = blocks_[(size_t)l];
        init_matrix(bl.wq, D, D, seed + 1);
        init_matrix(bl.wk, D, D, seed + 2);
        init_matrix(bl.wv, D, D, seed + 3);
        init_matrix(bl.wo, D, D, seed + 4);
        init_vec(bl.g1, D, 1.0f);
        init_vec(bl.b1, D, 0.0f);
        init_vec(bl.g2, D, 1.0f);
        init_vec(bl.b2, D, 0.0f);
        init_matrix(bl.w1, D, D * spec.mlp_ratio, seed + 5);
        init_matrix(bl.w2, D * spec.mlp_ratio, D, seed + 6);
    }
    init_vec(cls_pos_, D, 0.1f);
    init_matrix(cls_head_, D, spec.num_classes, 0xC1A5ull);
}

Tensor VisionEncoder::encode_tokens(const Tensor& tokens_in) {
    int64_t D = spec_.embed_dim;
    int64_t heads = spec_.num_heads;
    int64_t hd = D / heads;
    float scale = 1.0f / std::sqrt((float)hd);

    Tensor x = tokens_in.clone();
    for (size_t l = 0; l < blocks_.size(); l++) {
        const auto& bl = blocks_[l];
        Tensor gamma1 = Tensor::zeros({D});
        Tensor beta1 = Tensor::zeros({D});
        Tensor gamma2 = Tensor::zeros({D});
        Tensor beta2 = Tensor::zeros({D});
        std::memcpy(gamma1.data<float>(), bl.g1.data<float>(), D * sizeof(float));
        std::memcpy(beta1.data<float>(), bl.b1.data<float>(), D * sizeof(float));
        std::memcpy(gamma2.data<float>(), bl.g2.data<float>(), D * sizeof(float));
        std::memcpy(beta2.data<float>(), bl.b2.data<float>(), D * sizeof(float));

        Tensor xn = layernorm(x, gamma1, beta1);
        int64_t N = xn.dim(0);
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
        for (int64_t i = 0; i < N * D; i++) x.data<float>()[i] += proj.data<float>()[i];

        Tensor xn2 = layernorm(x, gamma2, beta2);
        Tensor h = matmul2d(xn2, bl.w1);
        float* hp = h.data<float>();
        for (int64_t i = 0; i < N * D * spec_.mlp_ratio; i++) hp[i] = gelu(hp[i]);
        Tensor down = matmul2d(h, bl.w2);
        float* xp = x.data<float>();
        const float* dp = down.data<float>();
        for (int64_t i = 0; i < N * D; i++) xp[i] += dp[i];
    }
    return x;
}

Tensor VisionEncoder::forward_features(const Tensor& image_chw) {
    int64_t D = spec_.embed_dim;
    Tensor tokens = embed_.forward(image_chw);
    int64_t gh = spec_.image_h / spec_.patch, gw = spec_.image_w / spec_.patch;
    Tensor pos = pos_embed_sincos_2d(gh, gw, D);
    Tensor all = Tensor::zeros({tokens.dim(0) + 1, D});
    const float* tp = tokens.data<float>();
    const float* pp = pos.data<float>();
    float* ap = all.data<float>();
    for (int64_t i = 0; i < tokens.dim(0) * D; i++)
        ap[(i + D) % (int64_t)(all.numel())] = 0;
    for (int64_t i = 0; i < tokens.dim(0); i++)
        for (int64_t d = 0; d < D; d++) {
            ap[D + i * D + d] = tp[i * D + d] + pp[i * D + d];
        }
    const float* cp = cls_pos_.data<float>();
    for (int64_t d = 0; d < D; d++) ap[d] = cp[d];
    Tensor encoded = encode_tokens(all);
    return encoded;
}

Tensor VisionEncoder::forward(const Tensor& image_chw, bool cls_only) {
    Tensor feats = forward_features(image_chw);
    if (!cls_only) return feats;
    int64_t D = spec_.embed_dim;
    Tensor cls = Tensor::zeros({1, D});
    std::memcpy(cls.data<float>(), feats.data<float>(), D * sizeof(float));
    Tensor logits = matmul2d(cls, cls_head_);
    return logits;
}

int64_t VisionEncoder::param_count() const {
    int64_t D = spec_.embed_dim;
    int64_t per_layer = 4 * D * D + 2 * D + D * D * spec_.mlp_ratio * 2;
    return embed_.param_count() + spec_.num_layers * per_layer + D +
           D * spec_.num_classes;
}

} // namespace multimodal_dense
} // namespace quant
