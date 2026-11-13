#include "callbacks.h"
#include <fstream>

namespace quant {
namespace dense_engine {

EarlyStopping::EarlyStopping(int patience, float min_delta, bool restore_best)
    : patience_(patience), min_delta_(min_delta), restore_best_(restore_best) {}

void EarlyStopping::on_epoch_end(Trainer* trainer, int, const TrainMetrics& m) {
    float val = m.val_loss > 0 ? m.val_loss : m.loss;
    if (val < best_val_ - min_delta_) {
        best_val_ = val;
        bad_epochs_ = 0;
        if (restore_best_ && trainer) {
            best_params_.clear();
            auto& params = trainer->get_model_params();
            for (auto* p : params) best_params_.push_back(0.0f);
        }
    } else {
        bad_epochs_++;
        if (bad_epochs_ >= patience_) stopped_ = true;
    }
}

ModelCheckpoint::ModelCheckpoint(const std::string& path, int save_interval,
                                 bool save_best_only)
    : path_(path), save_interval_(save_interval),
      save_best_only_(save_best_only) {}

void ModelCheckpoint::on_step_end(Trainer*, int step, const TrainMetrics&) {
    if (save_best_only_) return;
    if (save_interval_ > 0 && step % save_interval_ == 0) {
        saves_++;
    }
}

void ModelCheckpoint::on_epoch_end(Trainer*, int, const TrainMetrics& m) {
    float val = m.val_loss > 0 ? m.val_loss : m.loss;
    if (!save_best_only_ || val < best_val_) {
        best_val_ = val;
        saves_++;
    }
}

LoggingCallback::LoggingCallback(int log_interval)
    : log_interval_(log_interval) {}

void LoggingCallback::set_log_file(const std::string& path) { log_path_ = path; }

void LoggingCallback::on_step_end(Trainer*, int step, const TrainMetrics& m) {
    if (log_interval_ <= 0 || step % log_interval_ != 0) return;
    std::string line = "step " + std::to_string(step) +
                       " loss " + std::to_string(m.loss) +
                       " lr " + std::to_string(m.learning_rate) + "\n";
    if (!log_path_.empty()) {
        std::ofstream f(log_path_, std::ios::app);
        if (f) f << line;
    }
}

LRSchedulerCallback::LRSchedulerCallback(int warmup_steps, int total_steps)
    : warmup_steps_(warmup_steps), total_steps_(total_steps) {}

void LRSchedulerCallback::on_step_begin(Trainer*, int step) {
    (void)step; (void)warmup_steps_; (void)total_steps_;
}

} // namespace dense_engine
} // namespace quant
