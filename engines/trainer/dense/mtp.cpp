#include "mtp.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace dense_engine {

MTPHead::MTPHead(const TransformerConfig& cfg, int64_t num_heads, uint64_t seed)
    : cfg_(cfg), num_heads_(num_heads) {
    (void)seed;
    for (int64_t h = 0; h < num_heads_; h++)
        heads_.push_back(std::make_unique<Linear>(cfg.hidden_size, cfg.vocab_size));
}

std::vector<Tensor> MTPHead::forward(const Tensor& hidden) const {
    if (hidden.rank() != 2 || hidden.dim(1) != cfg_.hidden_size)
        throw std::runtime_error("[mtp] hidden needs [N, hidden_size]");
    std::vector<Tensor> out;
    for (auto& h : heads_) out.push_back(h->forward(hidden));
    return out;
}

float MTPHead::loss(const std::vector<Tensor>& logits,
                    const Tensor& labels) const {
    if (logits.empty() || logits.size() != (size_t)num_heads_) return 0.0f;
    int64_t rows = labels.rank() >= 1 ? labels.numel() : 0;
    if (rows <= 0) return 0.0f;
    const int* lb = labels.data<int>();
    double total = 0.0;
    int64_t heads_used = 0;
    for (size_t h = 0; h < logits.size(); h++) {
        const Tensor& lg = logits[h];
        if (lg.rank() != 2) continue;
        int64_t cols = lg.dim(1);
        int64_t n = std::min(rows, lg.dim(0));
        const float* d = lg.data<float>();
        double sum = 0.0;
        for (int64_t r = 0; r < n; r++) {
            float m = d[r * cols];
            for (int64_t c = 1; c < cols; c++) m = std::max(m, d[r * cols + c]);
            double s = 0.0;
            for (int64_t c = 0; c < cols; c++) s += std::exp((double)d[r * cols + c] - (double)m);
            double lse = (double)m + std::log(s);
            int64_t y = lb[r];
            if (y < 0 || y >= cols) continue;
            sum += lse - (double)d[r * cols + y];
        }
        if (n > 0) total += sum / (double)n;
        heads_used++;
    }
    return heads_used > 0 ? (float)(total / (double)heads_used) : 0.0f;
}

int64_t MTPHead::param_count() const {
    int64_t n = 0;
    for (auto& h : heads_) n += (int64_t)h->param_count();
    return n;
}

void MTPHead::get_parameters(std::vector<Tensor*>& params) {
    for (auto& h : heads_) {
        params.push_back(&h->weight);
        params.push_back(&h->bias);
    }
}

float mtp_total_loss(const std::vector<Tensor>& mtp_logits,
                     const Tensor& labels, float weight) {
    if (mtp_logits.empty() || labels.rank() < 1 || labels.numel() == 0)
        return 0.0f;
    int64_t rows = labels.numel();
    const int* lb = labels.data<int>();
    double sum = 0.0;
    for (const auto& lg : mtp_logits) {
        if (lg.rank() != 2) continue;
        int64_t cols = lg.dim(1);
        int64_t n = std::min(rows, lg.dim(0));
        const float* d = lg.data<float>();
        for (int64_t r = 0; r < n; r++) {
            float m = d[r * cols];
            for (int64_t c = 1; c < cols; c++) m = std::max(m, d[r * cols + c]);
            double s = 0.0;
            for (int64_t c = 0; c < cols; c++) s += std::exp((double)d[r * cols + c] - (double)m);
            double lse = (double)m + std::log(s);
            int64_t y = lb[r];
            if (y < 0 || y >= cols) continue;
            sum += lse - (double)d[r * cols + y];
        }
    }
    return (float)(weight * sum / (double)rows);
}

std::vector<Tensor> shift_labels(const Tensor& labels, int64_t shift) {
    std::vector<Tensor> out;
    if (labels.rank() < 1) return out;
    int64_t rows = labels.numel();
    for (int64_t s = 1; s <= shift; s++) {
        Tensor shifted = Tensor::zeros({rows});
        const int* lb = labels.data<int>();
        int* sd = shifted.data<int>();
        for (int64_t r = 0; r + s < rows; r++) sd[r] = lb[r + s];
        for (int64_t r = std::max<int64_t>(0, rows - s); r < rows; r++) sd[r] = 0;
        out.push_back(shifted);
    }
    return out;
}

} // namespace dense_engine
} // namespace quant
