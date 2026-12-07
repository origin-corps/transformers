#include "quant/kv_cache_quant4.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace quant {

// ===========================================================================
// Q4KVCache — Q4-quantized KV cache implementation
// ===========================================================================

Q4KVCache::Q4KVCache(int num_layers, int64_t max_seq_len, int64_t num_heads,
                           int64_t head_dim, int64_t block_size) {
    init(num_layers, max_seq_len, num_heads, head_dim, block_size);
}

void Q4KVCache::init(int num_layers, int64_t max_seq_len, int64_t num_heads,
                         int64_t head_dim, int64_t block_size) {
    if (num_layers < 0 || max_seq_len <= 0 || num_heads <= 0 || head_dim <= 0)
        throw std::invalid_argument(
            "Q4KVCache::init: num_layers>=0, max_seq_len>0, num_heads>0, head_dim>0 required");
    num_layers_ = num_layers;
    max_seq_len_ = max_seq_len;
    num_heads_ = num_heads;
    head_dim_ = head_dim;
    block_size_ = block_size;

    if (block_size_ != 32 && block_size_ != 64 && block_size_ != 128)
        block_size_ = 64;

    caches_.resize(num_layers);
    for (int i = 0; i < num_layers; i++) {
        auto& c = caches_[i];
        int64_t total = total_elements();
        int64_t nblocks = total_blocks();
        c.k_indices.assign((size_t)((total + 1) / 2), 0);
        c.v_indices.assign((size_t)((total + 1) / 2), 0);
        c.k_codebooks.assign((size_t)(nblocks * Q4_CODEBOOK_SIZE), 0);
        c.v_codebooks.assign((size_t)(nblocks * Q4_CODEBOOK_SIZE), 0);
        c.current_pos = 0;
    }
}

int64_t Q4KVCache::elements_per_block() const {
    return block_size_;
}

int64_t Q4KVCache::indices_per_token() const {
    return num_heads_ * head_dim_;
}

int64_t Q4KVCache::total_elements() const {
    return max_seq_len_ * num_heads_ * head_dim_;
}

int64_t Q4KVCache::total_blocks() const {
    // One codebook per token (see header): blocks == token slots.
    return max_seq_len_;
}

int64_t Q4KVCache::codebook_bytes_per_block() const {
    return Q4_CODEBOOK_SIZE * 2; // 16 × FP16
}

int64_t Q4KVCache::index_bytes_per_block() const {
    return (elements_per_block() + 1) / 2;
}

int64_t Q4KVCache::bytes_per_block() const {
    return index_bytes_per_block() + codebook_bytes_per_block();
}

// ===========================================================================
// Lloyd-Max quantizer for 16 centroids
// ===========================================================================

namespace {

void lloyd_max_16(const float* data, int64_t n, uint16_t* codebook_fp16,
                   uint8_t* indices) {
    if (n == 0) return;

    float min_val = data[0], max_val = data[0];
    for (int64_t i = 1; i < n; i++) {
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }

    if (max_val - min_val < 1e-10f) {
        for (int64_t i = 0; i < n; i++) indices[i] = 8;
        for (int i = 0; i < 16; i++)
            codebook_fp16[i] = CodebookQ4::float_to_half(min_val);
        return;
    }

    // Initialize centroids uniformly
    float centroids[16];
    for (int i = 0; i < 16; i++) {
        centroids[i] = min_val + (max_val - min_val) * (i + 0.5f) / 16.0f;
    }

    // Lloyd-Max iterations (up to 20)
    float sorted_data[4096];
    int64_t actual_n = (n > 4096) ? 4096 : n;
    std::memcpy(sorted_data, data, (size_t)actual_n * sizeof(float));
    std::sort(sorted_data, sorted_data + actual_n);

    for (int iter = 0; iter < 20; iter++) {
        // Assignment: assign each data point to nearest centroid
        for (int64_t i = 0; i < actual_n; i++) {
            float best_dist = std::fabs(sorted_data[i] - centroids[0]);
            int best_idx = 0;
            for (int c = 1; c < 16; c++) {
                float dist = std::fabs(sorted_data[i] - centroids[c]);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = c;
                }
            }
            indices[i] = (uint8_t)best_idx;
        }

        // Update: recompute centroids as cluster means
        float sums[16] = {};
        int counts[16] = {};
        for (int64_t i = 0; i < actual_n; i++) {
            int idx = indices[i];
            sums[idx] += sorted_data[i];
            counts[idx]++;
        }
        for (int c = 0; c < 16; c++) {
            if (counts[c] > 0)
                centroids[c] = sums[c] / counts[c];
        }
    }

    // Now assign all n elements
    for (int64_t i = 0; i < n; i++) {
        float best_dist = std::fabs(data[i] - centroids[0]);
        int best_idx = 0;
        for (int c = 1; c < 16; c++) {
            float dist = std::fabs(data[i] - centroids[c]);
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = c;
            }
        }
        indices[i] = (uint8_t)best_idx;
    }

    // Store as FP16
    for (int i = 0; i < 16; i++)
        codebook_fp16[i] = CodebookQ4::float_to_half(centroids[i]);
}

void dequantize_16(const uint8_t* indices, const uint16_t* codebook_fp16,
                    float* dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint8_t idx = indices[i] & 0x0F;
        dst[i] = CodebookQ4::half_to_float(codebook_fp16[idx]);
    }
}

} // anonymous namespace

void Q4KVCache::quantize_block_quant4(const float* src, uint8_t* indices,
                                        uint16_t* codebook_fp16, int64_t n) {
    lloyd_max_16(src, n, codebook_fp16, indices);
}

void Q4KVCache::dequantize_block_quant4(const uint8_t* indices,
                                          const uint16_t* codebook_fp16,
                                          float* dst, int64_t n) {
    dequantize_16(indices, codebook_fp16, dst, n);
}

// ===========================================================================
// Pack/unpack 4-bit indices (2 per byte, low nibble first)
// ===========================================================================

namespace {

// 4-bit stream access over the token-major flat index space (2 per byte,
// low nibble first). Streaming appends write whole tokens sequentially,
// so a token may start at an odd flat offset; nibble-granular access
// stays correct where byte-aligned chunk packing did not.
inline void set_nibble(std::vector<uint8_t>& buf, int64_t flat, uint8_t val) {
    uint8_t& b = buf[(size_t)(flat / 2)];
    if ((flat & 1) == 0) b = (uint8_t)((b & 0xF0) | (val & 0x0F));
    else                 b = (uint8_t)((b & 0x0F) | ((val & 0x0F) << 4));
}

inline uint8_t get_nibble(const std::vector<uint8_t>& buf, int64_t flat) {
    const uint8_t b = buf[(size_t)(flat / 2)];
    return (flat & 1) == 0 ? (uint8_t)(b & 0x0F) : (uint8_t)((b >> 4) & 0x0F);
}

inline void validate_layer(int layer, int num_layers, const char* who) {
    if (layer < 0 || layer >= num_layers)
        throw std::out_of_range(std::string(who) + ": layer " + std::to_string(layer) +
                                " out of range [0," + std::to_string(num_layers) + ")");
}

} // anonymous namespace

// ===========================================================================
// Core operations
// ===========================================================================

void Q4KVCache::append(int layer, const Tensor& k, const Tensor& v) {
    validate_layer(layer, num_layers_, "Q4KVCache::append");
    if (k.rank() != 4 || v.rank() != 4 || k.dim(0) != 1 || v.dim(0) != 1 ||
        k.dim(1) != num_heads_ || v.dim(1) != num_heads_ ||
        k.dim(3) != head_dim_ || v.dim(3) != head_dim_ ||
        k.dim(2) != v.dim(2) || k.dim(2) < 1 ||
        k.data<float>() == nullptr || v.data<float>() == nullptr)
        throw std::invalid_argument(
            "Q4KVCache::append: k/v must be {1,num_heads,seq>=1,head_dim} matching cache dims");
    auto& c = caches_[(size_t)layer];
    const int64_t seq_len = k.dim(2);
    const int64_t h = num_heads_;
    const int64_t d = head_dim_;
    const int64_t per_token = h * d;
    if ((int64_t)c.current_pos + seq_len > max_seq_len_)
        throw std::out_of_range("Q4KVCache::append: exceeds max_seq_len (no state mutated)");

    const float* ksrc = k.data<float>();
    const float* vsrc = v.data<float>();
    std::vector<float> token_data((size_t)per_token);
    std::vector<uint8_t> raw_indices((size_t)per_token);
    std::vector<uint16_t> cb(Q4_CODEBOOK_SIZE);

    for (int64_t s = 0; s < seq_len; s++) {
        const int64_t pos = (int64_t)c.current_pos + s;
        // Gather this token (all heads) from the head-major input.
        for (int64_t hh = 0; hh < h; hh++) {
            std::memcpy(&token_data[(size_t)(hh * d)], ksrc + hh * seq_len * d + s * d,
                        (size_t)d * sizeof(float));
        }
        lloyd_max_16(token_data.data(), per_token, cb.data(), raw_indices.data());
        std::memcpy(&c.k_codebooks[(size_t)(pos * Q4_CODEBOOK_SIZE)], cb.data(),
                    Q4_CODEBOOK_SIZE * sizeof(uint16_t));
        for (int64_t i = 0; i < per_token; i++)
            set_nibble(c.k_indices, pos * per_token + i, raw_indices[(size_t)i]);

        for (int64_t hh = 0; hh < h; hh++) {
            std::memcpy(&token_data[(size_t)(hh * d)], vsrc + hh * seq_len * d + s * d,
                        (size_t)d * sizeof(float));
        }
        lloyd_max_16(token_data.data(), per_token, cb.data(), raw_indices.data());
        std::memcpy(&c.v_codebooks[(size_t)(pos * Q4_CODEBOOK_SIZE)], cb.data(),
                    Q4_CODEBOOK_SIZE * sizeof(uint16_t));
        for (int64_t i = 0; i < per_token; i++)
            set_nibble(c.v_indices, pos * per_token + i, raw_indices[(size_t)i]);
    }
    c.current_pos += (int)seq_len;
}

std::pair<Tensor, Tensor> Q4KVCache::get_range(int layer, int64_t start,
                                                    int64_t end) const {
    auto empty_pair = [this]() {
        return std::pair<Tensor, Tensor>{Tensor(Shape{1, num_heads_, 0, head_dim_}),
                                         Tensor(Shape{1, num_heads_, 0, head_dim_})};
    };
    if (end <= start) return empty_pair();
    if (start < 0)
        throw std::invalid_argument("Q4KVCache::get_range: negative start position");
    validate_layer(layer, num_layers_, "Q4KVCache::get_range");
    const auto& c = caches_[(size_t)layer];
    int64_t len = std::min(end, (int64_t)c.current_pos) - start;
    if (len <= 0) return empty_pair();

    const int64_t h = num_heads_;
    const int64_t d = head_dim_;
    const int64_t per_token = h * d;

    Tensor k_out(Shape{1, h, len, d});
    Tensor v_out(Shape{1, h, len, d});
    float* kdst = k_out.data<float>();
    float* vdst = v_out.data<float>();
    if (kdst == nullptr || vdst == nullptr)
        throw std::runtime_error("Q4KVCache::get_range: output tensor allocation failed");

    std::vector<uint8_t> raw_indices((size_t)per_token);
    std::vector<float> deq((size_t)per_token);
    for (int64_t s = 0; s < len; s++) {
        const int64_t pos = start + s;
        for (int64_t i = 0; i < per_token; i++)
            raw_indices[(size_t)i] = get_nibble(c.k_indices, pos * per_token + i);
        dequantize_16(raw_indices.data(), &c.k_codebooks[(size_t)(pos * Q4_CODEBOOK_SIZE)],
                      deq.data(), per_token);
        for (int64_t hh = 0; hh < h; hh++)
            std::memcpy(kdst + hh * len * d + s * d, &deq[(size_t)(hh * d)],
                        (size_t)d * sizeof(float));

        for (int64_t i = 0; i < per_token; i++)
            raw_indices[(size_t)i] = get_nibble(c.v_indices, pos * per_token + i);
        dequantize_16(raw_indices.data(), &c.v_codebooks[(size_t)(pos * Q4_CODEBOOK_SIZE)],
                      deq.data(), per_token);
        for (int64_t hh = 0; hh < h; hh++)
            std::memcpy(vdst + hh * len * d + s * d, &deq[(size_t)(hh * d)],
                        (size_t)d * sizeof(float));
    }
    return {k_out, v_out};
}

std::pair<Tensor, Tensor> Q4KVCache::get_all(int layer) const {
    validate_layer(layer, num_layers_, "Q4KVCache::get_all");
    return get_range(layer, 0, caches_[(size_t)layer].current_pos);
}

int Q4KVCache::context_len() const {
    return caches_.empty() ? 0 : caches_[0].current_pos;
}

int Q4KVCache::context_len(int layer) const {
    return (layer >= 0 && layer < (int)caches_.size()) ? caches_[(size_t)layer].current_pos : 0;
}

size_t Q4KVCache::size_bytes() const {
    size_t total = 0;
    for (auto& c : caches_) {
        total += c.k_indices.size() + c.v_indices.size();
        total += c.k_codebooks.size() * sizeof(uint16_t);
        total += c.v_codebooks.size() * sizeof(uint16_t);
    }
    return total;
}

size_t Q4KVCache::size_bytes_fp32_equivalent() const {
    int64_t per_token = num_heads_ * head_dim_;
    int64_t tokens = caches_.empty() ? 0 : caches_[0].current_pos;
    return (size_t)(tokens * per_token * 2 * sizeof(float));
}

double Q4KVCache::compression_ratio() const {
    size_t fp32_eq = size_bytes_fp32_equivalent();
    size_t quant4 = size_bytes();
    if (quant4 == 0) return 0.0;
    return (double)fp32_eq / (double)quant4;
}

void Q4KVCache::clear() {
    for (auto& c : caches_) {
        std::fill(c.k_indices.begin(), c.k_indices.end(), 0);
        std::fill(c.v_indices.begin(), c.v_indices.end(), 0);
        std::fill(c.k_codebooks.begin(), c.k_codebooks.end(), 0);
        std::fill(c.v_codebooks.begin(), c.v_codebooks.end(), 0);
        c.current_pos = 0;
    }
}

void Q4KVCache::resize(int64_t new_max_seq_len) {
    if (new_max_seq_len <= 0)
        throw std::invalid_argument("Q4KVCache::resize: new_max_seq_len must be > 0");
    max_seq_len_ = new_max_seq_len;
    for (int i = 0; i < num_layers_; i++) {
        auto& c = caches_[i];
        int64_t total = total_elements();
        int64_t nblocks = total_blocks();
        c.k_indices.assign((size_t)((total + 1) / 2), 0);
        c.v_indices.assign((size_t)((total + 1) / 2), 0);
        c.k_codebooks.assign((size_t)(nblocks * Q4_CODEBOOK_SIZE), 0);
        c.v_codebooks.assign((size_t)(nblocks * Q4_CODEBOOK_SIZE), 0);
        c.current_pos = 0;
    }
}

} // namespace quant
