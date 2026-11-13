#pragma once
#include "moe.h"
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace quant {
namespace moe_engine {

struct MoEPipelineConfig {
    int epochs = 3;
    int train_steps_per_epoch = 10000;
    int val_interval = 500;
    int log_interval = 10;
    int patience = 3;
    float min_delta = 1e-4f;
    std::string checkpoint_dir;
    std::string log_path;
    int64_t batch_size = 8;
    int64_t seq_length = 512;
};

class MoETrainingPipeline {
public:
    MoETrainingPipeline(MoETrainerEngine* engine, Tokenizer* tok,
                        const std::string& train_path,
                        const std::string& val_path = "");
    void configure(const MoETrainConfig& cfg);
    float run_epoch(int epoch);
    float run(int epochs = -1);
    float best_val() const { return best_val_; }
    bool stopped() const { return stopped_; }
    void set_log_file(const std::string& path);
private:
    MoETrainerEngine* engine_ = nullptr;
    Tokenizer* tok_ = nullptr;
    std::string train_path_;
    std::string val_path_;
    MoETrainConfig cfg_;
    MoEPipelineConfig pipe_;
    std::string log_path_;
    std::ofstream log_;
    float best_val_ = 1e30f;
    int no_improve_ = 0;
    bool stopped_ = false;
    float train_epoch(DataLoader& dl, int epoch);
    float eval_epoch(DataLoader& dl);
};

} // namespace moe_engine
} // namespace quant
