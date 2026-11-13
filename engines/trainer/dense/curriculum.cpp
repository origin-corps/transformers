#include "curriculum.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace quant {
namespace dense_engine {

CurriculumScheduler::CurriculumScheduler(const CurriculumConfig& cfg)
    : cfg_(cfg), current_seq_(cfg.start_seq) {}

int64_t CurriculumScheduler::seq_length_at(int step) const {
    if (step < 0) step = 0;
    if (cfg_.total_epochs <= 0) return cfg_.max_seq;
    float t = (float)step / (float)(cfg_.total_epochs * cfg_.steps_per_epoch);
    if (t > 1.0f) t = 1.0f;
    float v = (float)cfg_.start_seq +
              ((float)cfg_.max_seq - (float)cfg_.start_seq) * t;
    return (int64_t)v;
}

float CurriculumScheduler::difficulty_at(int step) const {
    int64_t target = seq_length_at(step);
    if (cfg_.max_seq <= 0) return 0.0f;
    return (float)target / (float)cfg_.max_seq;
}

void CurriculumScheduler::step_epoch(int epoch) {
    int64_t target = seq_length_at(epoch * cfg_.steps_per_epoch);
    if (cfg_.ramp_seq) current_seq_ = target;
    current_difficulty_ = difficulty_at(epoch * cfg_.steps_per_epoch);
}

bool CurriculumScheduler::should_train_sample(int64_t seq_len, int step) const {
    if (!cfg_.ramp_seq) return true;
    int64_t target = seq_length_at(step);
    return seq_len <= target;
}

std::vector<SampleDifficulty> rank_by_difficulty(
    const std::vector<float>& losses) {
    std::vector<SampleDifficulty> ranked;
    ranked.reserve(losses.size());
    for (size_t i = 0; i < losses.size(); i++) {
        SampleDifficulty sd;
        sd.index = (int64_t)i;
        sd.loss = losses[i];
        ranked.push_back(sd);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const SampleDifficulty& a, const SampleDifficulty& b) {
                  return a.loss < b.loss;
              });
    for (size_t i = 0; i < ranked.size(); i++)
        ranked[i].seq_len = (int64_t)ranked[i].loss;
    return ranked;
}

} // namespace dense_engine
} // namespace quant
