#include "distill.h"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace quant {
namespace dense_engine {

Tensor softmax_temperature(const Tensor& logits, float temperature) {
    if (logits.rank() != 2)
        throw std::runtime_error("[distill] softmax_temperature needs 2-D");
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    const float* lg = logits.data<float>();
    Tensor out = Tensor::zeros({rows, cols});
    float* d = out.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        float m = lg[r * cols];
        for (int64_t c = 1; c < cols; c++) m = std::max(m, lg[r * cols + c]);
        double s = 0.0;
        for (int64_t c = 0; c < cols; c++) {
            d[r * cols + c] = std::exp((lg[r * cols + c] - m) / temperature);
            s += d[r * cols + c];
        }
        for (int64_t c = 0; c < cols; c++) d[r * cols + c] = (float)((double)d[r * cols + c] / s);
    }
    return out;
}

DistillationLoss::DistillationLoss(const DistillConfig& cfg) : cfg_(cfg) {}

float DistillationLoss::hard_loss(const Tensor& logits, const Tensor& labels) {
    if (logits.rank() != 2 || labels.rank() != 1)
        throw std::runtime_error("[distill] hard_loss shape mismatch");
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    const float* lg = logits.data<float>();
    const int* lb = labels.data<int>();
    double sum = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        float m = lg[r * cols];
        for (int64_t c = 1; c < cols; c++) m = std::max(m, lg[r * cols + c]);
        double s = 0.0;
        for (int64_t c = 0; c < cols; c++) s += std::exp((double)lg[r * cols + c] - (double)m);
        double lse = (double)m + std::log(s);
        sum += lse - (double)lg[r * cols + lb[r]];
    }
    return rows > 0 ? (float)(sum / (double)rows) : 0.0f;
}

float DistillationLoss::kd_loss(const Tensor& student, const Tensor& teacher) {
    if (student.rank() != 2 || teacher.rank() != 2 ||
        student.dim(0) != teacher.dim(0) || student.dim(1) != teacher.dim(1))
        throw std::runtime_error("[distill] kd_loss shape mismatch");
    float T = cfg_.temperature;
    if (T <= 0.0f) T = 1.0f;
    Tensor sp = softmax_temperature(student, T);
    Tensor tp = softmax_temperature(teacher, T);
    int64_t rows = sp.dim(0), cols = sp.dim(1);
    const float* spd = sp.data<float>();
    const float* tpd = tp.data<float>();
    double sum = 0.0;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++) {
            double ps = (double)spd[r * cols + c];
            double pt = (double)tpd[r * cols + c];
            if (pt > 1e-12) sum += pt * (std::log(pt) - std::log(ps > 1e-12 ? ps : 1e-12));
        }
    }
    double kl = rows > 0 ? sum / (double)rows : 0.0;
    return (float)(kl * (double)T * (double)T);
}

float DistillationLoss::compute(const Tensor& student_logits,
                                const Tensor& teacher_logits,
                                const Tensor& labels) {
    float kd = kd_loss(student_logits, teacher_logits);
    if (!cfg_.use_hard_labels) return kd;
    float hard = hard_loss(student_logits, labels);
    return (float)((1.0 - cfg_.alpha) * hard + cfg_.alpha * kd);
}

} // namespace dense_engine
} // namespace quant
