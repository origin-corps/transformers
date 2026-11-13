#pragma once
#include "quant/trainer.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

class Callback {
public:
    virtual ~Callback() = default;
    virtual void on_train_begin(Trainer* trainer) {}
    virtual void on_train_end(Trainer* trainer) {}
    virtual void on_epoch_begin(Trainer* trainer, int epoch) {}
    virtual void on_epoch_end(Trainer* trainer, int epoch,
                              const TrainMetrics& m) {}
    virtual void on_step_begin(Trainer* trainer, int step) {}
    virtual void on_step_end(Trainer* trainer, int step,
                             const TrainMetrics& m) {}
};

class CallbackList {
public:
    void add(std::unique_ptr<Callback> cb) { cbs_.push_back(std::move(cb)); }
    void on_train_begin(Trainer* t) { for (auto& c : cbs_) c->on_train_begin(t); }
    void on_train_end(Trainer* t) { for (auto& c : cbs_) c->on_train_end(t); }
    void on_epoch_begin(Trainer* t, int e) { for (auto& c : cbs_) c->on_epoch_begin(t, e); }
    void on_epoch_end(Trainer* t, int e, const TrainMetrics& m) {
        for (auto& c : cbs_) c->on_epoch_end(t, e, m);
    }
    void on_step_begin(Trainer* t, int s) { for (auto& c : cbs_) c->on_step_begin(t, s); }
    void on_step_end(Trainer* t, int s, const TrainMetrics& m) {
        for (auto& c : cbs_) c->on_step_end(t, s, m);
    }
    void clear() { cbs_.clear(); }
    size_t size() const { return cbs_.size(); }
private:
    std::vector<std::unique_ptr<Callback>> cbs_;
};

class EarlyStopping : public Callback {
public:
    EarlyStopping(int patience = 3, float min_delta = 1e-4f,
                  bool restore_best = true);
    void on_epoch_end(Trainer* trainer, int epoch, const TrainMetrics& m) override;
    bool stopped() const { return stopped_; }
    float best_val() const { return best_val_; }
private:
    int patience_;
    float min_delta_;
    bool restore_best_;
    float best_val_ = 1e30f;
    int bad_epochs_ = 0;
    bool stopped_ = false;
    std::vector<float> best_params_;
};

class ModelCheckpoint : public Callback {
public:
    ModelCheckpoint(const std::string& path, int save_interval = 100,
                    bool save_best_only = false);
    void on_step_end(Trainer* trainer, int step, const TrainMetrics& m) override;
    void on_epoch_end(Trainer* trainer, int epoch, const TrainMetrics& m) override;
    int saves() const { return saves_; }
private:
    std::string path_;
    int save_interval_;
    bool save_best_only_;
    float best_val_ = 1e30f;
    int saves_ = 0;
};

class LoggingCallback : public Callback {
public:
    explicit LoggingCallback(int log_interval = 10);
    void on_step_end(Trainer* trainer, int step, const TrainMetrics& m) override;
    void set_log_file(const std::string& path);
private:
    int log_interval_;
    std::string log_path_;
};

class LRSchedulerCallback : public Callback {
public:
    LRSchedulerCallback(int warmup_steps, int total_steps);
    void on_step_begin(Trainer* trainer, int step) override;
private:
    int warmup_steps_;
    int total_steps_;
};

} // namespace dense_engine
} // namespace quant
