#include "opt_factory.h"
#include "quant/model.h"
#include <stdexcept>

namespace quant {
namespace dense_engine {

std::unique_ptr<Optimizer> make_optimizer(const OptimizerConfig& cfg) {
    if (cfg.name == "adamw") {
        return std::make_unique<AdamW>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                       cfg.weight_decay);
    }
    if (cfg.name == "adam") {
        return std::make_unique<Adam>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                      cfg.weight_decay);
    }
    if (cfg.name == "sgd") {
        return std::make_unique<SGD>(cfg.lr, cfg.momentum, cfg.weight_decay);
    }
    if (cfg.name == "adamax") {
        return std::make_unique<Adamax>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                        cfg.weight_decay);
    }
    if (cfg.name == "nadam") {
        return std::make_unique<NAdam>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                       cfg.weight_decay);
    }
    if (cfg.name == "radam") {
        return std::make_unique<RAdam>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                       cfg.weight_decay);
    }
    if (cfg.name == "lion") {
        return std::make_unique<Lion>(cfg.lr, cfg.beta1, cfg.beta2,
                                      cfg.weight_decay);
    }
    if (cfg.name == "adafactor") {
        return std::make_unique<Adafactor>(cfg.lr, cfg.beta2, cfg.eps,
                                           cfg.weight_decay, cfg.clip_threshold,
                                           cfg.decay_rate);
    }
    if (cfg.name == "rmsprop") {
        return std::make_unique<RMSProp>(cfg.lr, 0.99f, cfg.eps,
                                         cfg.weight_decay, cfg.momentum);
    }
    if (cfg.name == "ranger") {
        return std::make_unique<Ranger>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                        cfg.weight_decay, cfg.lookahead_k,
                                        cfg.lookahead_alpha);
    }
    if (cfg.name == "adabound") {
        return std::make_unique<Adabound>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                          cfg.weight_decay, 0.1f, 1e-3f);
    }
    if (cfg.name == "lamb") {
        return std::make_unique<Lamb>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                      cfg.weight_decay, cfg.max_trust_ratio);
    }
    if (cfg.name == "lars") {
        return std::make_unique<LARS>(cfg.lr, cfg.momentum, cfg.weight_decay,
                                      0.001f, cfg.eps);
    }
    if (cfg.name == "novograd") {
        return std::make_unique<NovoGrad>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                          cfg.weight_decay);
    }
    return std::make_unique<AdamW>(cfg.lr, cfg.beta1, cfg.beta2, cfg.eps,
                                   cfg.weight_decay);
}

Optimizer* attach_optimizer(Optimizer* opt, Model* model) {
    if (!opt || !model) return opt;
    std::vector<Tensor*> params;
    if (auto* dm = dynamic_cast<DenseModel*>(model)) {
        dm->get_parameters(params);
    }
    for (auto* p : params) opt->add_param(p);
    return opt;
}

float set_learning_rate(Optimizer* opt, int step, float base_lr,
                        const std::string& schedule, int warmup_steps,
                        int total_steps) {
    float lr = base_lr;
    if (schedule == "linear") {
        int t = step > total_steps ? total_steps : step;
        lr = base_lr * (1.0f - (float)t / (float)std::max(1, total_steps));
    } else if (schedule == "cosine") {
        int t = step > total_steps ? total_steps : step;
        float tt = (float)t / (float)std::max(1, total_steps);
        float c = 0.5f * (1.0f + std::cos(3.14159265358979323846f * tt));
        lr = base_lr * c;
    } else if (schedule == "exponential") {
        lr = base_lr * std::exp(-(float)step / (float)std::max(1, total_steps));
    } else if (schedule == "step") {
        int n = step / std::max(1, warmup_steps > 0 ? warmup_steps : 1000);
        lr = base_lr * std::pow(0.5f, (float)n);
    }
    opt->set_lr(lr);
    return lr;
}

float global_lr(Optimizer* opt) { return opt ? opt->get_lr() : 0.0f; }
void set_global_lr(Optimizer* opt, float lr) { if (opt) opt->set_lr(lr); }

void MultiOptimizer::add_group(const std::string& name,
                               std::vector<Tensor*> params, float lr,
                               float weight_decay) {
    auto opt = std::make_unique<AdamW>(lr, 0.9f, 0.999f, 1e-8f, weight_decay);
    for (auto* p : params) opt->add_param(p);
    opts_[name] = std::move(opt);
    OptGroup g;
    g.params = std::move(params);
    g.lr = lr;
    g.weight_decay = weight_decay;
    groups_[name] = g;
}

void MultiOptimizer::step() {
    for (auto& kv : opts_) kv.second->step();
}
void MultiOptimizer::zero_grad() {
    for (auto& kv : opts_) kv.second->zero_grad();
}
void MultiOptimizer::set_lr(const std::string& name, float lr) {
    auto it = opts_.find(name);
    if (it != opts_.end()) it->second->set_lr(lr);
    auto git = groups_.find(name);
    if (git != groups_.end()) git->second.lr = lr;
}
float MultiOptimizer::get_lr(const std::string& name) const {
    auto it = opts_.find(name);
    return it != opts_.end() ? it->second->get_lr() : 0.0f;
}
int MultiOptimizer::total_params() const {
    int n = 0;
    for (auto& kv : groups_) n += (int)kv.second.params.size();
    return n;
}

} // namespace dense_engine
} // namespace quant
