#pragma once
#include "quant/scheduler.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

struct ScheduleConfig {
    std::string kind = "warmup_cosine";
    float base_lr = 3e-4f;
    float min_lr = 1e-6f;
    int warmup_steps = 100;
    int total_steps = 10000;
    float power = 1.0f;
    int step_size = 1000;
    float gamma = 0.5f;
    int cycle_mode = 0;
};

std::unique_ptr<LRScheduler> make_scheduler(const ScheduleConfig& cfg);

float warmup_stable_decay_lr(int step, float base_lr, int warmup_steps,
                             int hold_steps, int decay_steps, float min_lr,
                             float power = 1.0f);
float cosine_with_hard_restarts_lr(int step, float base_lr, int period,
                                   float min_lr);
float polynomial_lr(int step, float base_lr, float end_lr, int total_steps,
                    float power);
float exponential_lr(int step, float base_lr, float decay_rate, int decay_steps,
                     bool staircase = false);
float one_cycle_lr(int step, float max_lr, int total_steps, float pct_start = 0.3f,
                   float div_factor = 25.0f, float final_div_factor = 1e4f);
float step_decay_lr(int step, float base_lr, int step_size, float gamma = 0.5f);
float multi_step_decay_lr(int step, float base_lr,
                          const std::vector<int>& milestones, float gamma = 0.5f);
float cyclic_lr(int step, float base_lr, float max_lr, int step_size_up,
                int step_size_down, float decay, int mode);

} // namespace dense_engine
} // namespace quant
