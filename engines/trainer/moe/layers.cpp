#include "layers.h"
#include "routers.h"
#include "aux_losses.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace moe_engine {

namespace {
void init_matrix(Tensor& t, int64_t rows, int64_t cols, uint64_t seed) {
    t = Tensor::zeros({rows, cols});
    float* d = t.data<float>();
    double scale = 1.0 / std::sqrt((double)cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (int64_t i = 0; i < rows * cols; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        float u = (float)((s >> 11) & 0x1FFFFF) / (float)0x1FFFFF - 0.5f;
        d[i] = (float)(u * 2.0 * scale);
    }
}
float act(float v, int kind) {
    switch (kind) {
        case 1: return v > 0.0f ? v : 0.0f;
        case 2: return 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        case 3: return v / (1.0f + std::exp(-v));
        default: return v;
    }
}
} // namespace

ExpertLayer::ExpertLayer(const ExpertFFNConfig& cfg, int64_t in_dim, int64_t out_dim)
    : cfg_(cfg), in_dim_(in_dim), out_dim_(out_dim) {
    init_matrix(w1_, cfg.intermediate_size, in_dim, 0xA11CEull + (uint64_t)in_dim);
    init_matrix(w2_, out_dim, cfg.intermediate_size, 0xB0Bull + (uint64_t)out_dim);
    init_matrix(w3_, cfg.intermediate_size, in_dim, 0xC0FFEEull + (uint64_t)in_dim);
}

Tensor ExpertLayer::forward(const Tensor& x) const {
    if (x.rank() != 2 || x.dim(1) != in_dim_)
        throw std::runtime_error("[moe-layers] ExpertLayer bad input shape");
    int64_t rows = x.dim(0), inter = cfg_.intermediate_size;
    Tensor h = Tensor::zeros({rows, inter});
    Tensor g = Tensor::zeros({rows, inter});
    const float* xd = x.data<float>();
    const float* w1 = w1_.data<float>();
    const float* w3 = w3_.data<float>();
    float* hd = h.data<float>();
    float* gd = g.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t j = 0; j < inter; j++) {
            double a = 0.0, b = 0.0;
            for (int64_t i = 0; i < in_dim_; i++) {
                double v = (double)xd[r * in_dim_ + i];
                a += v * (double)w1[j * in_dim_ + i];
                b += v * (double)w3[j * in_dim_ + i];
            }
            hd[r * inter + j] = (float)act((float)a, cfg_.activation);
            gd[r * inter + j] = (float)b;
        }
    }
    Tensor out = Tensor::zeros({rows, out_dim_});
    const float* w2 = w2_.data<float>();
    float* od = out.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t o = 0; o < out_dim_; o++) {
            double acc = 0.0;
            for (int64_t j = 0; j < inter; j++)
                acc += (double)hd[r * inter + j] * (double)gd[r * inter + j] *
                       (double)w2[o * inter + j];
            od[r * out_dim_ + o] = (float)acc;
        }
    }
    return out;
}

int64_t ExpertLayer::param_count() const {
    return cfg_.intermediate_size * in_dim_ * 3 + out_dim_ * cfg_.intermediate_size;
}

void ExpertLayer::get_parameters(std::vector<Tensor*>& params) {
    params.push_back(&w1_);
    params.push_back(&w2_);
    params.push_back(&w3_);
}

MoELayer::MoELayer(const MoELayerConfig& cfg) : cfg_(cfg) {
    if (cfg_.num_experts <= 0 || cfg_.top_k <= 0 || cfg_.top_k > cfg_.num_experts)
        throw std::runtime_error("[moe-layers] bad experts/top_k");
    init_matrix(router_, cfg_.num_experts, cfg_.hidden_size,
                cfg_.seed ^ 0x52017Eull);
    for (int64_t e = 0; e < cfg_.num_experts; e++) {
        ExpertFFNConfig ec;
        ec.hidden_size = cfg_.hidden_size;
        ec.intermediate_size = cfg_.intermediate_size;
        experts_.push_back(std::make_unique<ExpertLayer>(
            ec, cfg_.hidden_size, cfg_.hidden_size));
    }
    for (int64_t e = 0; e < cfg_.num_shared_experts; e++) {
        ExpertFFNConfig ec;
        ec.hidden_size = cfg_.hidden_size;
        ec.intermediate_size = cfg_.intermediate_size;
        shared_.push_back(std::make_unique<ExpertLayer>(
            ec, cfg_.hidden_size, cfg_.hidden_size));
    }
}

MoELayer::Output MoELayer::forward(const Tensor& x, bool training) {
    if (x.rank() != 2 || x.dim(1) != cfg_.hidden_size)
        throw std::runtime_error("[moe-layers] MoELayer bad input shape");
    int64_t rows = x.dim(0);
    Tensor logits = Tensor::zeros({rows, cfg_.num_experts});
    float* lg = logits.data<float>();
    const float* xd = x.data<float>();
    const float* rw = router_.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t e = 0; e < cfg_.num_experts; e++) {
            double acc = 0.0;
            for (int64_t i = 0; i < cfg_.hidden_size; i++)
                acc += (double)xd[r * cfg_.hidden_size + i] *
                       (double)rw[e * cfg_.hidden_size + i];
            lg[r * cfg_.num_experts + e] = (float)acc;
        }
    }

    RouteConfig rc;
    rc.kind = RouterKind::TopK;
    rc.top_k = cfg_.top_k;
    rc.capacity_factor = cfg_.capacity_factor;
    rc.jitter_epsilon = cfg_.router_noise;
    rc.hash_seed = cfg_.seed;
    RouteOutput route = route_logits(logits, rc);

    Tensor out = Tensor::zeros({rows, cfg_.hidden_size});
    float* od = out.data<float>();
    const int* ix = route.indices.data<int>();
    const float* w = route.weights.data<float>();
    std::vector<double> importance((size_t)cfg_.num_experts, 0.0);

    for (int64_t r = 0; r < rows; r++) {
        for (int64_t k = 0; k < cfg_.top_k; k++) {
            int e = ix[r * cfg_.top_k + k];
            if (e < 0 || e >= cfg_.num_experts) continue;
            float wt = w[r * cfg_.top_k + k];
            Tensor slice = x.slice(0, r, r + 1);
            Tensor y = experts_[(size_t)e]->forward(slice);
            const float* yd = y.data<float>();
            for (int64_t d = 0; d < cfg_.hidden_size; d++)
                od[r * cfg_.hidden_size + d] += wt * yd[d];
            importance[(size_t)e] += (double)wt;
        }
    }

    for (auto& s : shared_) {
        Tensor y = s->forward(x);
        const float* yd = y.data<float>();
        for (int64_t i = 0; i < rows * cfg_.hidden_size; i++) od[i] += yd[i];
    }

    if (training) {
        std::vector<float> imp;
        for (auto v : importance) imp.push_back((float)v);
        double sum = 0.0;
        for (auto v : importance) sum += v;
        double mean = sum / (double)cfg_.num_experts;
        double var = 0.0;
        for (auto v : importance) {
            double d = v - mean;
            var += d * d;
        }
        double cv2 = mean > 0 ? var / (double)cfg_.num_experts / (mean * mean) : 0.0;
        lb_loss_ = (float)(0.01 * cv2);
        z_loss_ = router_z_loss(logits);
        last_counts_ = route.assignment_counts;
    }

    Output o;
    o.hidden = out;
    o.router_logits = logits;
    o.probs = route.probs;
    o.indices = route.indices;
    o.weights = route.weights;
    o.dropped = route.dropped;
    return o;
}

int64_t MoELayer::param_count() const {
    int64_t n = cfg_.num_experts * experts_[0]->param_count() +
                cfg_.num_experts * cfg_.hidden_size;
    for (auto& s : shared_) n += s->param_count();
    return n;
}

int64_t MoELayer::activated_param_count() const {
    int64_t per = experts_.empty() ? 0 : experts_[0]->param_count();
    int64_t n = cfg_.top_k * per;
    for (auto& s : shared_) n += s->param_count();
    return n + cfg_.num_experts * cfg_.hidden_size;
}

void MoELayer::get_parameters(std::vector<Tensor*>& params) {
    params.push_back(&router_);
    for (auto& e : experts_) e->get_parameters(params);
    for (auto& s : shared_) s->get_parameters(params);
}

float MoELayer::expert_utilization() const {
    int64_t total = 0;
    for (auto c : last_counts_) total += c;
    if (total <= 0 || last_counts_.empty()) return 0.0f;
    int64_t used = 0;
    for (auto c : last_counts_) if (c > 0) used++;
    return (float)((double)used / (double)last_counts_.size());
}

} // namespace moe_engine
} // namespace quant
