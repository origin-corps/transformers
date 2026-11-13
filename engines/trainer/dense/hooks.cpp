#include "hooks.h"
#include <cmath>
#include <stdexcept>

namespace quant {
namespace dense_engine {

int64_t TensorHookRegistry::register_backward_hook(TensorHook fn) {
    int64_t id = next_id_++;
    hooks_.push_back({id, std::move(fn)});
    return id;
}

bool TensorHookRegistry::remove_backward_hook(int64_t id) {
    for (auto it = hooks_.begin(); it != hooks_.end(); ++it) {
        if (it->id == id) { hooks_.erase(it); return true; }
    }
    return false;
}

Tensor TensorHookRegistry::fire_backward_hooks(const Tensor& grad) const {
    Tensor g = grad;
    for (const auto& h : hooks_) g = h.fn(g);
    return g;
}

int64_t ModuleHookRegistry::register_forward_hook(ForwardHook fn) {
    int64_t id = next_id_++;
    forwards_.push_back({id, std::move(fn)});
    names_[id] = "forward";
    return id;
}

int64_t ModuleHookRegistry::register_forward_pre_hook(ForwardPreHook fn) {
    int64_t id = next_id_++;
    pres_.push_back({id, std::move(fn)});
    names_[id] = "forward_pre";
    return id;
}

int64_t ModuleHookRegistry::register_full_backward_hook(BackwardHook fn) {
    int64_t id = next_id_++;
    backwards_.push_back({id, std::move(fn)});
    names_[id] = "backward";
    return id;
}

bool ModuleHookRegistry::remove(int64_t id) {
    bool removed = false;
    for (auto it = forwards_.begin(); it != forwards_.end(); ++it)
        if (it->id == id) { forwards_.erase(it); removed = true; break; }
    for (auto it = pres_.begin(); it != pres_.end(); ++it)
        if (it->id == id) { pres_.erase(it); removed = true; break; }
    for (auto it = backwards_.begin(); it != backwards_.end(); ++it)
        if (it->id == id) { backwards_.erase(it); removed = true; break; }
    names_.erase(id);
    return removed;
}

std::string ModuleHookRegistry::name_of(int64_t id) const {
    auto it = names_.find(id);
    return it != names_.end() ? it->second : std::string();
}

void ModuleHookRegistry::fire_forward_pre(const std::string& name, Tensor& input) {
    for (auto& h : pres_) input = h.fn(name, input);
}

void ModuleHookRegistry::fire_forward(const std::string& name, const Tensor& input,
                                      const Tensor& output) {
    for (auto& h : forwards_) h.fn(name, input, output);
}

void ModuleHookRegistry::fire_backward(const std::string& name, const Tensor& grad_in,
                                       const Tensor& grad_out) {
    for (auto& h : backwards_) h.fn(name, grad_in, grad_out);
}

void ModuleHookRegistry::clear() {
    forwards_.clear();
    pres_.clear();
    backwards_.clear();
    names_.clear();
}

void ActivationStats::update(const Tensor& t) {
    const float* d = t.data<float>();
    int64_t n = t.numel();
    for (int64_t i = 0; i < n; i++) {
        sum += (double)d[i];
        sum_sq += (double)d[i] * (double)d[i];
        if (d[i] < min_v) min_v = d[i];
        if (d[i] > max_v) max_v = d[i];
    }
    count += n;
}

float ActivationStats::mean() const {
    return count > 0 ? (float)(sum / (double)count) : 0.0f;
}

float ActivationStats::var() const {
    if (count <= 0) return 0.0f;
    double m = sum / (double)count;
    double v = sum_sq / (double)count - m * m;
    return v > 0.0 ? (float)v : 0.0f;
}

float ActivationStats::stddev() const { return std::sqrt(var()); }

} // namespace dense_engine
} // namespace quant
