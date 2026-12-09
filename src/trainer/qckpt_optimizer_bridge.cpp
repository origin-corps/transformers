// ============================================================================
// qckpt_optimizer_bridge.cpp — AdamW <-> "optimizer.adamw" section bridge.
// Lives in the trainer library so quant_format stays free of trainer deps.
// ============================================================================
#include "quant/qckpt_format.h"

#include "quant/optimizer.h"

#include <cstdio>

namespace quant {

bool qckpt_optimizer_from_adamw(
    const Optimizer& opt,
    const std::unordered_map<const Tensor*, std::string>& names,
    QckptOptimizerState& out, std::string& error) {
    out = QckptOptimizerState{};
    out.step = static_cast<uint64_t>(opt.step_count());
    out.lr = opt.get_lr();
    out.weight_decay = opt.get_weight_decay();
    for (const auto& kv : opt.all_state()) {
        const Tensor* p = kv.first;
        const auto it = names.find(p);
        if (it == names.end()) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%p", static_cast<const void*>(p));
            error = std::string("qckpt optimizer: no checkpoint name for param tensor ") + buf;
            return false;
        }
        QckptOptimizerEntry e;
        e.name = it->second;
        e.m = kv.second.m;
        e.v = kv.second.v;
        e.u = kv.second.u;
        out.entries.push_back(std::move(e));
    }
    return true;
}

bool qckpt_restore_adamw(
    Optimizer& opt, const QckptOptimizerState& state,
    const std::unordered_map<std::string, Tensor*>& by_name, std::string& error) {
    opt.set_step_count(static_cast<int>(state.step));
    opt.set_lr(state.lr);
    opt.set_weight_decay(state.weight_decay);
    for (const auto& e : state.entries) {
        const auto it = by_name.find(e.name);
        if (it == by_name.end()) {
            error = "qckpt optimizer restore: unknown param name '" + e.name + "'";
            return false;
        }
        Tensor* p = it->second;
        auto& ps = opt.get_state(p);
        auto assign_moment = [&](Tensor& dst, const Tensor& src, const char* what) {
            if (src.data<float>() == nullptr || src.numel() == 0) {
                dst = Tensor();
                return true;
            }
            if (src.numel() != p->numel()) {
                error = std::string("qckpt optimizer restore: ") + what +
                        " numel mismatch for param '" + e.name + "' (" +
                        std::to_string(src.numel()) + " vs " + std::to_string(p->numel()) + ")";
                return false;
            }
            dst = src;
            // Restore the shaped form the optimizer expects.
            dst = dst.reshape(p->shape());
            return true;
        };
        if (!assign_moment(ps.m, e.m, "m") || !assign_moment(ps.v, e.v, "v") ||
            !assign_moment(ps.u, e.u, "u")) {
            return false;
        }
    }
    return true;
}

} // namespace quant
