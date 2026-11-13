#include "moe_pipeline.h"
#include <cmath>
#include <stdexcept>

namespace quant {
namespace moe_engine {

MoETrainingPipeline::MoETrainingPipeline(MoETrainerEngine* engine, Tokenizer* tok,
                                         const std::string& train_path,
                                         const std::string& val_path)
    : engine_(engine), tok_(tok), train_path_(train_path), val_path_(val_path) {
    if (!engine_ || !tok_)
        throw std::runtime_error("[moe-pipeline] needs engine + tokenizer");
}

void MoETrainingPipeline::configure(const MoETrainConfig& cfg) {
    cfg_ = cfg;
    engine_->compile(cfg_);
}

void MoETrainingPipeline::set_log_file(const std::string& path) {
    log_path_ = path;
    log_.open(path, std::ios::app);
    if (!log_) throw std::runtime_error("[moe-pipeline] cannot open log: " + path);
}

float MoETrainingPipeline::train_epoch(DataLoader& dl, int epoch) {
    dl.reset();
    Tensor in, lb;
    double sum = 0.0;
    int64_t n = 0;
    int64_t cap = pipe_.train_steps_per_epoch > 0 ? pipe_.train_steps_per_epoch
                                                  : cfg_.train_steps;
    while (n < cap && dl.next_batch(in, lb)) {
        float l = engine_->train_step(in, lb);
        sum += l;
        n++;
        int interval = pipe_.log_interval > 0 ? pipe_.log_interval : cfg_.log_interval;
        if ((n % (interval > 0 ? interval : 10)) == 0 && log_.is_open()) {
            log_ << "epoch " << epoch << " step " << n << " loss " << l
                 << " aux " << engine_->metrics().aux_loss << "\n";
        }
    }
    return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

float MoETrainingPipeline::eval_epoch(DataLoader& dl) {
    return engine_->eval_loss(dl, 20);
}

float MoETrainingPipeline::run_epoch(int epoch) {
    DataLoader tdl(tok_, train_path_, pipe_.batch_size > 0 ? pipe_.batch_size
                                                            : cfg_.batch_size,
                   pipe_.seq_length > 0 ? pipe_.seq_length : cfg_.seq_length);
    float tr = train_epoch(tdl, epoch);
    float vl = tr;
    if (!val_path_.empty()) {
        DataLoader vdl(tok_, val_path_, pipe_.batch_size > 0 ? pipe_.batch_size
                                                               : cfg_.batch_size,
                      pipe_.seq_length > 0 ? pipe_.seq_length : cfg_.seq_length);
        vl = eval_epoch(vdl);
    }
    if (vl < best_val_ - pipe_.min_delta) {
        best_val_ = vl;
        no_improve_ = 0;
    } else {
        no_improve_++;
        if (no_improve_ >= pipe_.patience) stopped_ = true;
    }
    if (!pipe_.checkpoint_dir.empty()) {
        std::string ckpt = pipe_.checkpoint_dir + "/moe_epoch" +
                           std::to_string(epoch) + ".quant";
        engine_->save_checkpoint(ckpt);
    }
    return vl;
}

float MoETrainingPipeline::run(int epochs) {
    int ep = epochs > 0 ? epochs : cfg_.num_epochs;
    float last = 0.0f;
    for (int e = 0; e < ep; e++) {
        last = run_epoch(e);
        if (stopped_) break;
    }
    if (log_.is_open()) log_.close();
    return last;
}

} // namespace moe_engine
} // namespace quant
