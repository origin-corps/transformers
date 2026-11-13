#pragma once
#include "moe.h"
#include <cstdint>

namespace quant {
namespace moe_engine {

struct MoEEvalResult {
    float loss = 0.0f;
    float perplexity = 0.0f;
    float accuracy = 0.0f;
    float expert_utilization = 0.0f;
    float load_balance_loss = 0.0f;
    float aux_loss = 0.0f;
    int64_t batches = 0;
    int64_t tokens = 0;
    int64_t dropped_tokens = 0;
};

class MoEEvaluator {
public:
    MoEEvaluator(MoEModel* model, Tokenizer* tok, ExpertParallel* ep = nullptr);
    MoEEvalResult evaluate(DataLoader& dl, int64_t max_batches = 50);
    float perplexity() const { return last_.perplexity; }
    const MoEEvalResult& last() const { return last_; }
private:
    MoETrainerEngine engine_;
    MoEEvalResult last_;
};

float expert_utilization_report(MoETrainerEngine& engine, int steps);

} // namespace moe_engine
} // namespace quant
