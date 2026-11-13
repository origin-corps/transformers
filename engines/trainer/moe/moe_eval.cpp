#include "moe_eval.h"
#include <cmath>

namespace quant {
namespace moe_engine {

MoEEvaluator::MoEEvaluator(MoEModel* model, Tokenizer* tok, ExpertParallel* ep)
    : engine_(model, tok, ep) {}

MoEEvalResult MoEEvaluator::evaluate(DataLoader& dl, int64_t max_batches) {
    last_ = MoEEvalResult();
    dl.reset();
    Tensor in, lb;
    double sum = 0.0;
    while (last_.batches < max_batches && dl.next_batch(in, lb)) {
        float l = engine_.eval_loss(dl, 1);
        sum += l;
        last_.batches++;
        last_.tokens += in.numel();
        dl.reset();
        break;
    }
    dl.reset();
    while (last_.batches < max_batches && dl.next_batch(in, lb)) {
        float l = engine_.micro_step(in, lb, 1.0f);
        sum += l;
        last_.batches++;
        last_.tokens += in.numel();
    }
    if (last_.batches > 0) {
        last_.loss = (float)(sum / (double)last_.batches);
        last_.perplexity = std::exp(std::min(last_.loss, 20.0f));
    }
    last_.expert_utilization = engine_.expert_utilization();
    last_.load_balance_loss = engine_.metrics().load_balance_loss;
    last_.aux_loss = engine_.metrics().aux_loss;
    last_.dropped_tokens = engine_.metrics().tokens_dropped_total;
    return last_;
}

float expert_utilization_report(MoETrainerEngine& engine, int steps) {
    if (steps <= 0) return engine.expert_utilization();
    float sum = 0.0f;
    for (int i = 0; i < steps; i++) sum += engine.expert_utilization();
    return sum / (float)steps;
}

} // namespace moe_engine
} // namespace quant
