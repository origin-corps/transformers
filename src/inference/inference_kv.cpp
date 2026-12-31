// Phase 5-F6 split of src/inference/inference_opt.cpp (verbatim move, no behavior change).
// This file: CompressedKVCache (D4) + decode_quant helper + PrefixCache (D5)
// + flash_decoding (D7). Declarations stay in include/quant/inference_opt.h.
#include "quant/inference_opt.h"
#include "quant/int8_quant.h"
#include "quant/math.h"
#include "quant/random.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
namespace quant {

// ===========================================================================
// D4: Compressed KV cache — Q4 Quant encoding
// ===========================================================================
CompressedKVCache::CompressedKVCache(int64_t max_seq, int64_t n_layers, int64_t head_dim) :
    max_seq_(max_seq),
    n_layers_(n_layers),
    head_dim_(head_dim) {
    if (max_seq <= 0 || n_layers <= 0)
        throw std::invalid_argument("CompressedKVCache: max_seq and n_layers must be > 0");
    layer_pos_.assign((size_t) n_layers, 0);
    k_blocks_.resize((size_t) n_layers);
    v_blocks_.resize((size_t) n_layers);
    block_len_.resize((size_t) n_layers);
    for (int64_t l = 0; l < n_layers; l++) {
        k_blocks_[(size_t) l].resize((size_t) max_seq);
        v_blocks_[(size_t) l].resize((size_t) max_seq);
        block_len_[(size_t) l].assign((size_t) max_seq, 0);
    }
}

void CompressedKVCache::append(int layer, const Tensor & k, const Tensor & v) {
    if (layer < 0 || layer >= n_layers_)
        throw std::out_of_range("CompressedKVCache::append: layer out of range");
    const bool has_data = k.data<float>() != nullptr && v.data<float>() != nullptr;
    if (!has_data || k.numel() != v.numel() || k.numel() <= 0)
        throw std::invalid_argument("CompressedKVCache::append: k/v must be equal-size non-empty tensors");
    const int64_t pos = layer_pos_[(size_t) layer];
    if (pos >= max_seq_)
        throw std::out_of_range("CompressedKVCache::append: layer position exceeds max_seq");
    int64_t n = k.numel();
    auto & kblk = k_blocks_[(size_t) layer][(size_t) pos];
    auto & vblk = v_blocks_[(size_t) layer][(size_t) pos];
    const size_t needed = (size_t) ((n + 3) / 4);
    kblk.k_data.assign(needed, 0);
    vblk.v_data.assign(needed, 0);
    const float * kd = k.data<float>();
    const float * vd = v.data<float>();
    for (int64_t i = 0; i < n; i++) {
        // Ternary quant (compressed KV): 2 bits per element, packed 4 per byte
        // 00 = -1, 01 = 0, 10 = +1
        int8_t k_ter = (kd[i] > 0.1f) ? 1 : ((kd[i] < -0.1f) ? -1 : 0);
        int8_t v_ter = (vd[i] > 0.1f) ? 1 : ((vd[i] < -0.1f) ? -1 : 0);
        size_t byte_idx = (size_t) i / 4;
        size_t bit_off = ((size_t) i % 4) * 2;
        uint8_t k_val = (uint8_t) ((k_ter + 1) & 0x03);  // -1→0, 0→1, +1→2
        uint8_t v_val = (uint8_t) ((v_ter + 1) & 0x03);
        if (bit_off == 0) {
            kblk.k_data[byte_idx] = k_val;
            vblk.v_data[byte_idx] = v_val;
        } else {
            kblk.k_data[byte_idx] |= (uint8_t) (k_val << bit_off);
            vblk.v_data[byte_idx] |= (uint8_t) (v_val << bit_off);
        }
    }
    block_len_[(size_t) layer][(size_t) pos] = n;
    layer_pos_[(size_t) layer] = pos + 1;
    if (pos + 1 > seq_len_)
        seq_len_ = pos + 1;
}

static float decode_quant(uint8_t packed, size_t idx) {
    size_t bit_off = (idx % 4) * 2;
    uint8_t val = (packed >> bit_off) & 0x03;
    return (val == 0) ? -1.0f : ((val == 2) ? 1.0f : 0.0f);
}

Tensor CompressedKVCache::get_k(int layer, int64_t pos) const {
    if (layer < 0 || layer >= n_layers_)
        throw std::out_of_range("CompressedKVCache::get_k: layer out of range");
    if (pos < 0 || pos >= layer_pos_[(size_t) layer])
        return Tensor();
    const size_t n = (size_t) block_len_[(size_t) layer][(size_t) pos];
    Tensor out({ (int64_t) n });
    float * od = out.data<float>();
    const auto & blk = k_blocks_[(size_t) layer][(size_t) pos];
    for (size_t i = 0; i < n; i++) {
        od[i] = decode_quant(blk.k_data[i / 4], i);
    }
    return out;
}

Tensor CompressedKVCache::get_v(int layer, int64_t pos) const {
    if (layer < 0 || layer >= n_layers_)
        throw std::out_of_range("CompressedKVCache::get_v: layer out of range");
    if (pos < 0 || pos >= layer_pos_[(size_t) layer])
        return Tensor();
    const size_t n = (size_t) block_len_[(size_t) layer][(size_t) pos];
    Tensor out({ (int64_t) n });
    float * od = out.data<float>();
    const auto & blk = v_blocks_[(size_t) layer][(size_t) pos];
    for (size_t i = 0; i < n; i++) {
        od[i] = decode_quant(blk.v_data[i / 4], i);
    }
    return out;
}

void CompressedKVCache::clear() {
    std::fill(layer_pos_.begin(), layer_pos_.end(), 0);
    seq_len_ = 0;
}

// ===========================================================================
// D5: Prefix caching — share KV cache across requests with common prefix
// ===========================================================================
PrefixCache::PrefixCache(int64_t layer_count) : layers_(layer_count) {}

int64_t PrefixCache::match_prefix(const std::vector<int> & tokens) {
    int64_t best_len = -1;
    for (size_t i = 0; i < entries_.size(); i++) {
        auto & entry = entries_[i];
        int64_t match = 0;
        size_t min_len = std::min(tokens.size(), entry.prefix.size());
        for (size_t j = 0; j < min_len; j++) {
            if (tokens[j] == entry.prefix[j])
                match++;
            else
                break;
        }
        if (match > best_len)
            best_len = match;
    }
    return best_len;
}

void PrefixCache::store(
    const std::vector<int> & tokens, int64_t cache_id, int64_t max_seq_len, int64_t num_heads, int64_t head_dim) {
    KVCache cache((int) layers_, max_seq_len, num_heads, head_dim);
    if (cache_id >= 0 && cache_id < (int64_t) entries_.size()) {
        PrefixEntry & e = entries_[(size_t) cache_id];
        e.prefix = tokens;
        e.cache = std::make_unique<KVCache>(std::move(cache));
    } else {
        entries_.push_back(PrefixEntry{ tokens, std::make_unique<KVCache>(std::move(cache)) });
    }
}

KVCache * PrefixCache::get_cache(int64_t id, int64_t layer) {
    if (id >= 0 && id < (int64_t) entries_.size()) {
        return entries_[(size_t) id].cache.get();
    }
    return nullptr;
}

// ===========================================================================
// D7: Flash decoding — tiled online softmax reduction for multi-turn
// ===========================================================================
Tensor flash_decoding(const Tensor & Q, const Tensor & K, const Tensor & V, int64_t block_size) {
    // Security audit 4 / A4-04: the loops indexed K/V with Q's {B,H,N,D} after
    // checking only Q's rank, so a smaller K/V read past its buffer. Require
    // K and V to match Q's shape on every axis used.
    if (Q.rank() != 4 || K.rank() != 4 || V.rank() != 4) {
        throw std::invalid_argument("flash_decoding: Q, K, V must all be rank 4");
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (K.dim(axis) != Q.dim(axis) || V.dim(axis) != Q.dim(axis)) {
            throw std::invalid_argument("flash_decoding: K and V must match Q's shape (axis " + std::to_string(axis) +
                                        ")");
        }
    }
    int64_t B = Q.dim(0), H = Q.dim(1), N = Q.dim(2), D = Q.dim(3);
    Tensor out({ B, H, N, D });
    out.zero_();
    const float * q = Q.data<float>();
    const float * k = K.data<float>();
    const float * v = V.data<float>();
    float * o = out.data<float>();
    float scale = 1.0f / std::sqrt((float) D);

    for (int64_t b = 0; b < B; b++) {
        for (int64_t h = 0; h < H; h++) {
            int64_t bh_offset = (b * H + h) * N * D;
            const float * q_bh = q + bh_offset;
            const float * k_bh = k + bh_offset;
            const float * v_bh = v + bh_offset;
            float * o_bh = o + bh_offset;

            std::vector<float> row_max((size_t) N, -INFINITY);
            std::vector<float> row_sum((size_t) N, 0.0f);

            for (int64_t blk_start = 0; blk_start < N; blk_start += block_size) {
                int64_t blk_end = std::min(blk_start + block_size, N);

                for (int64_t i = 0; i < N; i++) {
                    float m_prev = row_max[(size_t) i];
                    float m_new = m_prev;

                    for (int64_t j = blk_start; j < blk_end; j++) {
                        float dot = 0;
                        for (int64_t d = 0; d < D; d++)
                            dot += q_bh[i * D + d] * k_bh[j * D + d];
                        float score = dot * scale;
                        m_new = std::max(m_new, score);
                    }

                    float rescale = (m_prev != -INFINITY) ? std::exp(m_prev - m_new) : 0.0f;
                    for (int64_t d = 0; d < D; d++)
                        o_bh[i * D + d] *= rescale;
                    row_sum[(size_t) i] *= rescale;

                    for (int64_t j = blk_start; j < blk_end; j++) {
                        float dot = 0;
                        for (int64_t d = 0; d < D; d++)
                            dot += q_bh[i * D + d] * k_bh[j * D + d];
                        float score = dot * scale;
                        float e = std::exp(score - m_new);
                        row_sum[(size_t) i] += e;
                        for (int64_t d = 0; d < D; d++)
                            o_bh[i * D + d] += e * v_bh[j * D + d];
                    }

                    row_max[(size_t) i] = m_new;
                }
            }

            for (int64_t i = 0; i < N; i++) {
                float inv = 1.0f / (row_sum[(size_t) i] + 1e-10f);
                for (int64_t d = 0; d < D; d++)
                    o_bh[i * D + d] *= inv;
            }
        }
    }
    return out;
}

}  // namespace quant
