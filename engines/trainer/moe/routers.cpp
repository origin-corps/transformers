#include "routers.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace quant {
namespace moe_engine {

namespace {

void softmax_row(const float* in, float* out, int64_t n) {
    float m = in[0];
    for (int64_t i = 1; i < n; i++) m = std::max(m, in[i]);
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) {
        out[i] = std::exp(in[i] - m);
        s += out[i];
    }
    for (int64_t i = 0; i < n; i++) out[i] = (float)((double)out[i] / s);
}

void count_assignments(const Tensor& idx, int64_t experts,
                       std::vector<int64_t>& counts) {
    counts.assign((size_t)experts, 0);
    if (idx.rank() != 2) return;
    int64_t rows = idx.dim(0), k = idx.dim(1);
    const int* ix = idx.data<int>();
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < k; c++) {
            int e = ix[r * k + c];
            if (e >= 0 && e < experts) counts[(size_t)e]++;
        }
}

RouteOutput make_output(int64_t rows, int64_t k, int64_t experts) {
    RouteOutput o;
    o.weights = Tensor::zeros({rows, k});
    o.indices = Tensor::zeros({rows, k}, DType::I32);
    o.probs = Tensor::zeros({rows, experts});
    return o;
}

} // namespace

Tensor router_probs(const Tensor& logits, bool softmax) {
    if (logits.rank() != 2)
        throw std::runtime_error("[moe-engine] router_probs needs 2-D");
    int64_t rows = logits.dim(0), experts = logits.dim(1);
    const float* lg = logits.data<float>();
    Tensor probs = Tensor::zeros({rows, experts});
    float* p = probs.data<float>();
    if (!softmax) {
        std::memcpy(p, lg, (size_t)(rows * experts) * sizeof(float));
        return probs;
    }
    for (int64_t r = 0; r < rows; r++) softmax_row(lg + r * experts, p + r * experts, experts);
    return probs;
}

float router_entropy(const Tensor& probs) {
    if (probs.rank() != 2)
        throw std::runtime_error("[moe-engine] router_entropy needs 2-D");
    int64_t rows = probs.dim(0), experts = probs.dim(1);
    const float* p = probs.data<float>();
    double sum = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        double h = 0.0;
        for (int64_t e = 0; e < experts; e++) {
            double v = (double)p[r * experts + e];
            if (v > 1e-12) h -= v * std::log(v);
        }
        sum += h;
    }
    return rows > 0 ? (float)(sum / (double)rows) : 0.0f;
}

std::vector<int64_t> topk_indices(const std::vector<float>& row, int64_t k) {
    int64_t n = (int64_t)row.size();
    std::vector<int64_t> order((size_t)n);
    for (int64_t i = 0; i < n; i++) order[(size_t)i] = i;
    int64_t kk = k > n ? n : k;
    std::partial_sort(order.begin(), order.begin() + kk, order.end(),
                      [&](int64_t a, int64_t b) { return row[(size_t)a] > row[(size_t)b]; });
    order.resize((size_t)kk);
    return order;
}

RouteOutput route_topk_softmax(const Tensor& logits, int64_t top_k) {
    RouteConfig cfg;
    cfg.kind = RouterKind::TopK;
    cfg.top_k = top_k;
    return route_logits(logits, cfg);
}

RouteOutput route_logits(const Tensor& logits, const RouteConfig& cfg) {
    if (logits.rank() != 2)
        throw std::runtime_error("[moe-engine] route_logits needs 2-D");
    int64_t rows = logits.dim(0), experts = logits.dim(1);
    if (cfg.kind == RouterKind::Hash) {
        throw std::runtime_error("[moe-engine] use route_hash for Hash router");
    }
    if (cfg.kind == RouterKind::ExpertChoice) {
        int64_t cap = (int64_t)((double)rows * (double)cfg.top_k /
                                (double)experts * cfg.capacity_factor + 0.5);
        if (cap < 1) cap = 1;
        return route_expert_choice(logits, cap);
    }

    int64_t k = cfg.kind == RouterKind::SoftmaxAll ? experts : cfg.top_k;
    if (k <= 0 || k > experts)
        throw std::runtime_error("[moe-engine] bad top_k for router");

    Tensor probs = router_probs(logits, true);
    RouteOutput out = make_output(rows, k, experts);
    float* w = out.weights.data<float>();
    int* ix = out.indices.data<int>();
    float* pr = out.probs.data<float>();
    std::memcpy(pr, probs.data<float>(), (size_t)(rows * experts) * sizeof(float));

    std::mt19937_64 rng(cfg.hash_seed ^ 0xD1B54A32D192ED03ull);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    for (int64_t r = 0; r < rows; r++) {
        const float* prow = pr + r * experts;
        std::vector<float> score((size_t)experts);
        if (cfg.kind == RouterKind::NoisyTopK) {
            for (int64_t e = 0; e < experts; e++) {
                float noise = std::log(std::max(1e-9f, uni(rng)));
                score[(size_t)e] = prow[e] + cfg.jitter_epsilon * noise * cfg.noise_scale;
            }
        } else if (cfg.kind == RouterKind::TopP) {
            for (int64_t e = 0; e < experts; e++) score[(size_t)e] = prow[e];
        } else {
            for (int64_t e = 0; e < experts; e++) score[(size_t)e] = prow[e];
        }

        std::vector<int64_t> order;
        if (cfg.kind == RouterKind::TopP) {
            order = topk_indices(score, experts);
            double cum = 0.0;
            int64_t cut = 0;
            for (; cut < (int64_t)order.size(); cut++) {
                cum += score[(size_t)order[(size_t)cut]];
                if (cum >= cfg.top_p) { cut++; break; }
            }
            order.resize((size_t)std::max<int64_t>(1, cut));
            k = (int64_t)order.size();
        } else {
            order = topk_indices(score, k);
        }

        float wsum = 0.0f;
        for (auto e : order) wsum += prow[e];
        if (wsum <= 0.0f) wsum = 1.0f;
        for (int64_t c = 0; c < (int64_t)order.size(); c++) {
            int64_t e = order[(size_t)c];
            ix[r * k + c] = (int)e;
            w[r * k + c] = prow[e] / wsum;
        }
        for (int64_t c = (int64_t)order.size(); c < k; c++) {
            ix[r * k + c] = 0;
            w[r * k + c] = 0.0f;
        }
    }

    count_assignments(out.indices, experts, out.assignment_counts);
    return out;
}

RouteOutput route_top_p(const Tensor& logits, float top_p) {
    RouteConfig cfg;
    cfg.kind = RouterKind::TopP;
    cfg.top_p = top_p;
    cfg.top_k = 8;
    return route_logits(logits, cfg);
}

RouteOutput route_noisy_topk(const Tensor& logits, int64_t top_k,
                             float jitter_epsilon, uint64_t seed) {
    RouteConfig cfg;
    cfg.kind = RouterKind::NoisyTopK;
    cfg.top_k = top_k;
    cfg.jitter_epsilon = jitter_epsilon;
    cfg.hash_seed = seed;
    return route_logits(logits, cfg);
}

RouteOutput route_expert_choice(const Tensor& logits, int64_t capacity_per_expert) {
    if (logits.rank() != 2)
        throw std::runtime_error("[moe-engine] expert_choice needs 2-D");
    int64_t rows = logits.dim(0), experts = logits.dim(1);
    if (capacity_per_expert <= 0)
        throw std::runtime_error("[moe-engine] expert_choice capacity must be > 0");
    Tensor probs = router_probs(logits, true);
    const float* pr = probs.data<float>();

    RouteOutput out = make_output(rows, 1, experts);
    float* w = out.weights.data<float>();
    int* ix = out.indices.data<int>();
    std::memcpy(out.probs.data<float>(), pr,
                (size_t)(rows * experts) * sizeof(float));
    std::fill(ix, ix + rows, -1);
    std::fill(w, w + rows, 0.0f);

    std::vector<int64_t> filled((size_t)experts, 0);
    std::vector<std::pair<float, int64_t>> pairs;
    pairs.reserve((size_t)(rows * experts));
    for (int64_t r = 0; r < rows; r++)
        for (int64_t e = 0; e < experts; e++)
            pairs.emplace_back(pr[r * experts + e], r * experts + e);
    std::sort(pairs.begin(), pairs.end(),
              [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) {
                  return a.first > b.first;
              });
    std::vector<bool> assigned((size_t)rows, false);
    for (auto& p : pairs) {
        int64_t flat = p.second;
        int64_t r = flat / experts, e = flat % experts;
        if (assigned[(size_t)r]) continue;
        if (filled[(size_t)e] >= capacity_per_expert) continue;
        ix[r] = (int)e;
        w[r] = 1.0f;
        assigned[(size_t)r] = true;
        filled[(size_t)e]++;
    }
    for (int64_t r = 0; r < rows; r++)
        if (ix[r] < 0) out.dropped++;

    out.assignment_counts = filled;
    return out;
}

RouteOutput route_hash(const std::vector<int64_t>& tokens, int64_t experts,
                       uint64_t seed) {
    if (experts <= 0)
        throw std::runtime_error("[moe-engine] route_hash needs experts > 0");
    int64_t rows = (int64_t)tokens.size();
    RouteOutput o = make_output(rows, 1, experts);
    int* ix = o.indices.data<int>();
    float* w = o.weights.data<float>();
    float* pr = o.probs.data<float>();
    std::fill(w, w + rows, 1.0f);
    for (int64_t r = 0; r < rows; r++) {
        uint64_t h = (uint64_t)tokens[(size_t)r] ^ seed;
        h ^= h >> 33; h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33; h *= 0xC4CEB9FE1A85EC53ull;
        h ^= h >> 33;
        int64_t e = (int64_t)(h % (uint64_t)experts);
        ix[r] = (int)e;
        pr[r * experts + e] = 1.0f;
    }
    count_assignments(o.indices, experts, o.assignment_counts);
    return o;
}

std::string router_kind_name(RouterKind k) {
    switch (k) {
        case RouterKind::TopK: return "topk";
        case RouterKind::TopP: return "topp";
        case RouterKind::NoisyTopK: return "noisy_topk";
        case RouterKind::ExpertChoice: return "expert_choice";
        case RouterKind::Hash: return "hash";
        case RouterKind::SoftmaxAll: return "softmax_all";
    }
    return "unknown";
}

bool router_kind_parse(const std::string& s, RouterKind* out) {
    if (s == "topk") { *out = RouterKind::TopK; return true; }
    if (s == "topp") { *out = RouterKind::TopP; return true; }
    if (s == "noisy_topk") { *out = RouterKind::NoisyTopK; return true; }
    if (s == "expert_choice") { *out = RouterKind::ExpertChoice; return true; }
    if (s == "hash") { *out = RouterKind::Hash; return true; }
    if (s == "softmax_all") { *out = RouterKind::SoftmaxAll; return true; }
    return false;
}

} // namespace moe_engine
} // namespace quant
