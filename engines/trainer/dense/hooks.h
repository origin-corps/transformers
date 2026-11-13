#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {
namespace dense_engine {

using TensorHook = std::function<Tensor(const Tensor&)>;
using VoidTensorHook = std::function<void(const Tensor&)>;

class TensorHookRegistry {
public:
    int64_t register_backward_hook(TensorHook fn);
    bool remove_backward_hook(int64_t id);
    Tensor fire_backward_hooks(const Tensor& grad) const;
    int64_t num_hooks() const { return (int64_t)hooks_.size(); }
private:
    struct Entry { int64_t id; TensorHook fn; };
    std::vector<Entry> hooks_;
    int64_t next_id_ = 1;
};

class ModuleHookRegistry {
public:
    using ForwardHook = std::function<void(const std::string&, const Tensor&, const Tensor&)>;
    using ForwardPreHook = std::function<Tensor(const std::string&, const Tensor&)>;
    using BackwardHook = std::function<void(const std::string&, const Tensor&, const Tensor&)>;

    int64_t register_forward_hook(ForwardHook fn);
    int64_t register_forward_pre_hook(ForwardPreHook fn);
    int64_t register_full_backward_hook(BackwardHook fn);
    bool remove(int64_t id);
    // The name field of a removed handle is cleared.
    std::string name_of(int64_t id) const;

    void fire_forward_pre(const std::string& name, Tensor& input);
    void fire_forward(const std::string& name, const Tensor& input, const Tensor& output);
    void fire_backward(const std::string& name, const Tensor& grad_in, const Tensor& grad_out);

    void clear();
    size_t size() const { return forwards_.size() + pres_.size() + backwards_.size(); }
private:
    struct Fwd { int64_t id; ForwardHook fn; };
    struct Pre { int64_t id; ForwardPreHook fn; };
    struct Bwd { int64_t id; BackwardHook fn; };
    std::vector<Fwd> forwards_;
    std::vector<Pre> pres_;
    std::vector<Bwd> backwards_;
    int64_t next_id_ = 1;
    std::unordered_map<int64_t, std::string> names_;
};

class HookHandle {
public:
    HookHandle() = default;
    HookHandle(ModuleHookRegistry* reg, int64_t id) : reg_(reg), id_(id) {}
    void remove() {
        if (reg_ && id_ > 0) reg_->remove(id_);
        reg_ = nullptr;
        id_ = 0;
    }
    bool valid() const { return reg_ != nullptr && id_ > 0; }
private:
    ModuleHookRegistry* reg_ = nullptr;
    int64_t id_ = 0;
};

// Activation statistics capture (used by forward hooks / quantization calibration).
struct ActivationStats {
    int64_t count = 0;
    double sum = 0.0;
    double sum_sq = 0.0;
    float min_v = 1e30f;
    float max_v = -1e30f;
    void update(const Tensor& t);
    float mean() const;
    float var() const;
    float stddev() const;
};

} // namespace dense_engine
} // namespace quant
