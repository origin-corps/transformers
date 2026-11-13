#include "init.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace quant {
namespace dense_engine {

namespace {

uint64_t mix(uint64_t s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
}

float next_uniform(std::mt19937_64& rng) {
    std::uniform_real_distribution<float> d(0.0f, 1.0f);
    return d(rng);
}

} // namespace

float calculate_gain(const std::string& nonlinearity, float param) {
    if (nonlinearity == "linear" || nonlinearity == "sigmoid" ||
        nonlinearity == "identity")
        return 1.0f;
    if (nonlinearity == "tanh") return 5.0f / 3.0f;
    if (nonlinearity == "relu") return std::sqrt(2.0f);
    if (nonlinearity == "leaky_relu") return std::sqrt(2.0f / (1.0f + param * param));
    if (nonlinearity == "selu") return 3.0f / 4.0f;
    return 1.0f;
}

Fan _calculate_fan_in_and_fan_out(const Tensor& t) {
    Fan f;
    if (t.rank() < 2) {
        f.fan_in = t.numel();
        f.fan_out = t.numel();
        return f;
    }
    int64_t num_in = t.dim(1);
    int64_t num_out = t.dim(0);
    int64_t receptive = 1;
    for (int i = 2; i < t.rank(); i++) receptive *= t.dim(i);
    f.fan_in = num_in * receptive;
    f.fan_out = num_out * receptive;
    return f;
}

void uniform_(Tensor& t, float a, float b, uint64_t seed) {
    float* d = t.data<float>();
    int64_t n = t.numel();
    std::mt19937_64 rng(seed ? seed : 0x1234ull);
    std::uniform_real_distribution<float> dist(a, b);
    for (int64_t i = 0; i < n; i++) d[i] = dist(rng);
}

void normal_(Tensor& t, float mean, float std, uint64_t seed) {
    float* d = t.data<float>();
    int64_t n = t.numel();
    std::mt19937_64 rng(seed ? seed : 0x5678ull);
    std::normal_distribution<float> dist(mean, std);
    for (int64_t i = 0; i < n; i++) d[i] = dist(rng);
}

void constant_(Tensor& t, float val) {
    float* d = t.data<float>();
    int64_t n = t.numel();
    for (int64_t i = 0; i < n; i++) d[i] = val;
}

void zeros_(Tensor& t) { constant_(t, 0.0f); }
void ones_(Tensor& t) { constant_(t, 1.0f); }

void eye_(Tensor& t) {
    if (t.rank() != 2)
        throw std::runtime_error("[init] eye_ needs 2-D");
    int64_t rows = t.dim(0), cols = t.dim(1);
    float* d = t.data<float>();
    for (int64_t i = 0; i < rows * cols; i++) d[i] = 0.0f;
    int64_t m = std::min(rows, cols);
    for (int64_t i = 0; i < m; i++) d[i * cols + i] = 1.0f;
}

void dirac_(Tensor& t) {
    if (t.rank() < 2)
        throw std::runtime_error("[init] dirac_ needs >= 2-D");
    zeros_(t);
    int64_t rows = t.dim(0), cols = t.dim(1);
    int64_t m = std::min(rows, cols);
    float* d = t.data<float>();
    for (int64_t i = 0; i < m; i++) d[i * cols + i] = 1.0f;
}

void xavier_uniform_(Tensor& t, float gain, uint64_t seed) {
    Fan f = _calculate_fan_in_and_fan_out(t);
    float bound = gain * std::sqrt(6.0f / (float)(f.fan_in + f.fan_out));
    uniform_(t, -bound, bound, seed);
}

void xavier_normal_(Tensor& t, float gain, uint64_t seed) {
    Fan f = _calculate_fan_in_and_fan_out(t);
    float std = gain * std::sqrt(2.0f / (float)(f.fan_in + f.fan_out));
    normal_(t, 0.0f, std, seed);
}

void kaiming_uniform_(Tensor& t, float a, bool fan_in, const std::string& nonlinearity,
                      uint64_t seed) {
    Fan f = _calculate_fan_in_and_fan_out(t);
    int64_t fan = fan_in ? f.fan_in : f.fan_out;
    float gain = calculate_gain(nonlinearity, a);
    float bound = gain * std::sqrt(3.0f / (float)fan);
    uniform_(t, -bound, bound, seed);
}

void kaiming_normal_(Tensor& t, float a, bool fan_in, const std::string& nonlinearity,
                     uint64_t seed) {
    Fan f = _calculate_fan_in_and_fan_out(t);
    int64_t fan = fan_in ? f.fan_in : f.fan_out;
    float gain = calculate_gain(nonlinearity, a);
    float std = gain / std::sqrt((float)fan);
    normal_(t, 0.0f, std, seed);
}

void orthogonal_(Tensor& t, float gain, uint64_t seed) {
    if (t.rank() != 2)
        throw std::runtime_error("[init] orthogonal_ needs 2-D");
    int64_t rows = t.dim(0), cols = t.dim(1);
    bool transpose = rows < cols;
    int64_t r = transpose ? cols : rows;
    int64_t c = transpose ? rows : cols;
    float* d = t.data<float>();
    std::mt19937_64 rng(seed ? seed : 0xA5A5ull);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    // Gram-Schmidt on rows of the r x c matrix.
    for (int64_t i = 0; i < r; i++) {
        for (int64_t j = 0; j < c; j++)
            d[i * c + j] = dist(rng);
        for (int64_t k = 0; k < i; k++) {
            double dot = 0.0;
            for (int64_t j = 0; j < c; j++) dot += (double)d[i * c + j] * (double)d[k * c + j];
            for (int64_t j = 0; j < c; j++)
                d[i * c + j] = (float)((double)d[i * c + j] - dot * (double)d[k * c + j]);
        }
        double norm = 0.0;
        for (int64_t j = 0; j < c; j++) norm += (double)d[i * c + j] * (double)d[i * c + j];
        norm = std::sqrt(norm);
        if (norm > 1e-12)
            for (int64_t j = 0; j < c; j++) d[i * c + j] = (float)((double)d[i * c + j] / norm);
    }
    for (int64_t i = 0; i < rows * cols; i++) d[i] *= gain;
}

void truncated_normal_(Tensor& t, float mean, float std, uint64_t seed) {
    float* d = t.data<float>();
    int64_t n = t.numel();
    std::mt19937_64 rng(seed ? seed : 0x9E37ull);
    std::normal_distribution<float> dist(mean, std);
    for (int64_t i = 0; i < n; i++) {
        float v;
        do { v = dist(rng); } while (std::abs(v - mean) > 2.0f * std);
        d[i] = v;
    }
}

void sparse_(Tensor& t, float sparsity, float std, uint64_t seed) {
    float* d = t.data<float>();
    int64_t n = t.numel();
    std::mt19937_64 rng(seed ? seed : 0x5A5Aull);
    std::normal_distribution<float> dist(0.0f, std);
    std::uniform_real_distribution<float> coin(0.0f, 1.0f);
    for (int64_t i = 0; i < n; i++)
        d[i] = (coin(rng) > sparsity) ? dist(rng) : 0.0f;
}

} // namespace dense_engine
} // namespace quant
