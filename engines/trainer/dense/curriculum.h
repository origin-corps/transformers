#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

struct CurriculumConfig {
    int64_t start_seq = 64;
    int64_t max_seq = 512;
    int total_epochs = 3;
    int64_t steps_per_epoch = 1000;
    bool ramp_seq = true;
    bool ramp_difficulty = false;
};

class CurriculumScheduler {
public:
    explicit CurriculumScheduler(const CurriculumConfig& cfg = CurriculumConfig{});
    int64_t seq_length_at(int step) const;
    float difficulty_at(int step) const;
    void step_epoch(int epoch);
    bool should_train_sample(int64_t seq_len, int step) const;
    int64_t current_seq() const { return current_seq_; }
    float current_difficulty() const { return current_difficulty_; }
private:
    CurriculumConfig cfg_;
    int current_seq_ = 0;
    float current_difficulty_ = 0.0f;
};

struct SampleDifficulty {
    int64_t seq_len = 0;
    float loss = 0.0f;
    int64_t index = 0;
};

std::vector<SampleDifficulty> rank_by_difficulty(
    const std::vector<float>& losses);

} // namespace dense_engine
} // namespace quant
