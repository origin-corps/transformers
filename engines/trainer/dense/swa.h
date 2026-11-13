#pragma once
#include "quant/tensor.h"
#include "quant/scheduler.h"
#include <cstdint>
#include <vector>

namespace quant {
namespace dense_engine {

class SWA {
public:
    SWA(const std::vector<Tensor*>& params, int start_epoch = 0, int swa_freq = 1);
    void update(int epoch);
    void swap_to_averaged();
    void swap_back();
    bool active() const { return active_; }
    int64_t num_averaged() const { return n_averaged_; }
    const std::vector<Tensor>& averaged() const { return avg_; }
private:
    std::vector<Tensor*> params_;
    std::vector<Tensor> avg_;
    std::vector<Tensor> backup_;
    int start_epoch_;
    int swa_freq_;
    int64_t n_averaged_ = 0;
    bool active_ = false;
    bool swapped_ = false;
};

class SWALR : public LRScheduler {
public:
    SWALR(float swa_lr, float anneal_epochs, float base_lr);
    float get_lr(int step) override;
    float get_lr_epoch(int epoch) const;
private:
    float swa_lr_;
    float anneal_epochs_;
    float base_lr_;
};

struct LRFinderConfig {
    float start_lr = 1e-7f;
    float end_lr = 1.0f;
    int num_iter = 100;
    float smooth = 0.05f;
    float diverge_threshold = 4.0f;
    bool use_log_space = true;
};

struct LRFinderResult {
    std::vector<float> lrs;
    std::vector<float> losses;
    float suggested_lr = 0.0f;
    float min_loss = 1e30f;
    int diverged_at = -1;
};

LRFinderResult analyze_lr_finder(const LRFinderConfig& cfg,
                                 const std::vector<float>& losses);

} // namespace dense_engine
} // namespace quant
