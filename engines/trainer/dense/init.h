#pragma once
#include "quant/tensor.h"
#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace dense_engine {

float calculate_gain(const std::string& nonlinearity, float param = 0.0f);

void uniform_(Tensor& t, float a = 0.0f, float b = 1.0f, uint64_t seed = 0);
void normal_(Tensor& t, float mean = 0.0f, float std = 1.0f, uint64_t seed = 0);
void constant_(Tensor& t, float val);
void zeros_(Tensor& t);
void ones_(Tensor& t);
void eye_(Tensor& t);
void dirac_(Tensor& t);

void xavier_uniform_(Tensor& t, float gain = 1.0f, uint64_t seed = 0);
void xavier_normal_(Tensor& t, float gain = 1.0f, uint64_t seed = 0);
void kaiming_uniform_(Tensor& t, float a = 0.0f, bool fan_in = true,
                      const std::string& nonlinearity = "leaky_relu",
                      uint64_t seed = 0);
void kaiming_normal_(Tensor& t, float a = 0.0f, bool fan_in = true,
                     const std::string& nonlinearity = "leaky_relu",
                     uint64_t seed = 0);
void orthogonal_(Tensor& t, float gain = 1.0f, uint64_t seed = 0);
void truncated_normal_(Tensor& t, float mean = 0.0f, float std = 1.0f,
                       uint64_t seed = 0);
void sparse_(Tensor& t, float sparsity, float std, uint64_t seed = 0);

struct Fan {
    int64_t fan_in = 0;
    int64_t fan_out = 0;
};
Fan _calculate_fan_in_and_fan_out(const Tensor& t);

} // namespace dense_engine
} // namespace quant
