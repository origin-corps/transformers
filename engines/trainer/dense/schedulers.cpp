#include "schedulers.h"
#include <cmath>
#include <memory>
#include <stdexcept>

namespace quant {
namespace dense_engine {

std::unique_ptr<LRScheduler> make_scheduler(const ScheduleConfig& cfg) {
    if (cfg.kind == "constant") {
        return std::make_unique<ConstantScheduler>(cfg.base_lr);
    }
    if (cfg.kind == "linear") {
        return std::make_unique<LinearDecayScheduler>(cfg.base_lr, cfg.min_lr,
                                                      cfg.total_steps);
    }
    if (cfg.kind == "cosine") {
        return std::make_unique<CosineDecayScheduler>(cfg.base_lr, cfg.min_lr,
                                                      cfg.total_steps);
    }
    if (cfg.kind == "exponential") {
        return std::make_unique<ExponentialDecayScheduler>(
            cfg.base_lr, cfg.gamma, cfg.step_size);
    }
    if (cfg.kind == "step") {
        return std::make_unique<StepDecayScheduler>(cfg.base_lr, cfg.step_size,
                                                    cfg.gamma);
    }
    if (cfg.kind == "one_cycle") {
        return std::make_unique<OneCycleScheduler>(cfg.base_lr, cfg.total_steps);
    }
    if (cfg.kind == "poly") {
        return std::make_unique<PolyScheduler>(cfg.base_lr, cfg.min_lr,
                                               cfg.total_steps, cfg.power);
    }
    if (cfg.kind == "multistep") {
        return std::make_unique<MultiStepDecay>(cfg.base_lr, std::vector<int>{},
                                                cfg.gamma);
    }
    if (cfg.kind == "warmup_cosine" || cfg.kind == "warmup_stable_decay") {
        // OWNERSHIP: capture the decay scheduler via shared_ptr so the lambda
        // keeps it alive. (A raw base.get() would dangle once the local
        // unique_ptr is destroyed at return → use-after-free.)
        int decay_steps = cfg.total_steps - cfg.warmup_steps;
        if (decay_steps < 1) decay_steps = 1;
        auto owned = std::make_shared<CosineDecayScheduler>(cfg.base_lr, cfg.min_lr,
                                                            decay_steps);
        float base_lr = cfg.base_lr;
        int warmup = cfg.warmup_steps;
        return std::make_unique<LambdaScheduler>(
            [owned, base_lr, warmup](int step) -> float {
                if (warmup > 0 && step < warmup)
                    return base_lr * (float)step / (float)warmup;
                return owned->get_lr(step - warmup);
            });
    }
    return std::make_unique<ConstantScheduler>(cfg.base_lr);
}

float warmup_stable_decay_lr(int step, float base_lr, int warmup_steps,
                             int hold_steps, int decay_steps, float min_lr,
                             float power) {
    if (step < warmup_steps && warmup_steps > 0) {
        return base_lr * (float)step / (float)warmup_steps;
    }
    int s = step - warmup_steps;
    if (s < hold_steps) return base_lr;
    int d = s - hold_steps;
    if (decay_steps <= 0) return min_lr;
    float t = (float)d / (float)decay_steps;
    if (t >= 1.0f) return min_lr;
    float c = 0.5f * (1.0f + std::cos(3.14159265358979323846f * t));
    return min_lr + (base_lr - min_lr) * std::pow(c, power);
}

float cosine_with_hard_restarts_lr(int step, float base_lr, int period,
                                   float min_lr) {
    if (period <= 0) return base_lr;
    int cs = step % period;
    float t = (float)cs / (float)period;
    float c = 0.5f * (1.0f + std::cos(3.14159265358979323846f * t));
    return min_lr + (base_lr - min_lr) * c;
}

float polynomial_lr(int step, float base_lr, float end_lr, int total_steps,
                    float power) {
    if (total_steps <= 0) return base_lr;
    int s = step > total_steps ? total_steps : step;
    float t = (float)s / (float)total_steps;
    return end_lr + (base_lr - end_lr) * std::pow(1.0f - t, power);
}

float exponential_lr(int step, float base_lr, float decay_rate, int decay_steps,
                     bool staircase) {
    if (decay_steps <= 0) return base_lr;
    if (staircase) {
        int n = step / decay_steps;
        return base_lr * std::pow(decay_rate, (float)n);
    }
    return base_lr * std::pow(decay_rate, (float)step / (float)decay_steps);
}

float one_cycle_lr(int step, float max_lr, int total_steps, float pct_start,
                   float div_factor, float final_div_factor) {
    if (total_steps <= 0) return max_lr;
    int s = step > total_steps ? total_steps : step;
    float init_lr = max_lr / div_factor;
    float final_lr = init_lr / final_div_factor;
    int step_up = (int)(pct_start * (float)total_steps);
    if (s <= step_up && step_up > 0) {
        float t = (float)s / (float)step_up;
        return init_lr + (max_lr - init_lr) * t;
    }
    int step_down = total_steps - step_up;
    if (step_down <= 0) return max_lr;
    float t = (float)(s - step_up) / (float)step_down;
    float c = 0.5f * (1.0f + std::cos(3.14159265358979323846f * t));
    return final_lr + (max_lr - final_lr) * c;
}

float step_decay_lr(int step, float base_lr, int step_size, float gamma) {
    if (step_size <= 0) return base_lr;
    int n = step / step_size;
    return base_lr * std::pow(gamma, (float)n);
}

float multi_step_decay_lr(int step, float base_lr,
                          const std::vector<int>& milestones, float gamma) {
    float lr = base_lr;
    for (int m : milestones) {
        if (step >= m) lr *= gamma;
    }
    return lr;
}

float cyclic_lr(int step, float base_lr, float max_lr, int step_size_up,
                int step_size_down, float decay, int mode) {
    if (step_size_up <= 0) return base_lr;
    int sd = step_size_down > 0 ? step_size_down : step_size_up;
    int cycle = 1 + step / (2 * step_size_up);
    float x = (float)(step % (2 * step_size_up)) / (float)step_size_up;
    float tmp = x > 1.0f ? 2.0f - x : x;
    if (tmp < 0.0f) tmp = 0.0f;
    float lr = base_lr + (max_lr - base_lr) * std::max(0.0f, tmp);
    if (decay > 0.0f) {
        lr = base_lr + (lr - base_lr) * std::pow(decay, (float)cycle);
    }
    if (mode == 1) {
        lr = max_lr - (lr - base_lr);
    } else if (mode == 2) {
        lr = base_lr + (lr - base_lr) * std::pow(decay, (float)cycle);
    }
    return lr;
}

} // namespace dense_engine
} // namespace quant
