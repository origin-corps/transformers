#pragma once
#include "quant/types.h"
#include "quant/tensor.h"
#include "quant/codebook.h"
#include <vector>
#include <cstdint>

namespace quant {

// ===========================================================================
// Q4KVCache — Q4-quantized KV cache (4-bit indices + FP16 codebook)
//
// Layout (KV completion slice): token-major flat stream
//   flat = pos * (heads*head_dim) + head * head_dim + i
// packed 2 indices/byte (low nibble first). One 16-centroid codebook per
// TOKEN (16 × FP16), so streaming appends never need a partially-filled
// block's codebook — the previous per-64-elements-block scheme quantized
// partial chunks with chunk-local codebooks it then failed to store.
// Input/output tensors are {1,H,S,D} head-major (Tensor convention);
// append/get_range scatter/gather per (token, head).
//
// Bounds are loud: bad layer/shape/overflow throws and mutates nothing.
// block_size_ {32,64,128} is retained as the historical config accessor
// (quantize_block_quant4 helper granularity); storage blocks are tokens.
// ===========================================================================

class Q4KVCache {
public:
    Q4KVCache() = default;
    Q4KVCache(int num_layers, int64_t max_seq_len, int64_t num_heads,
                int64_t head_dim, int64_t block_size = 64);

    void init(int num_layers, int64_t max_seq_len, int64_t num_heads,
              int64_t head_dim, int64_t block_size = 64);

    void append(int layer, const Tensor& k, const Tensor& v);
    std::pair<Tensor, Tensor> get_range(int layer, int64_t start, int64_t end) const;
    std::pair<Tensor, Tensor> get_all(int layer) const;

    int context_len() const;
    int context_len(int layer) const;
    int64_t max_seq_len() const { return max_seq_len_; }
    int64_t block_size() const { return block_size_; }
    int num_layers() const { return num_layers_; }
    int64_t num_heads() const { return num_heads_; }
    int64_t head_dim() const { return head_dim_; }

    size_t size_bytes() const;
    size_t size_bytes_fp32_equivalent() const;
    double compression_ratio() const;

    void clear();
    void resize(int64_t new_max_seq_len);

    static void quantize_block_quant4(const float* src, uint8_t* indices,
                                     uint16_t* codebook_fp16, int64_t n);
    static void dequantize_block_quant4(const uint8_t* indices,
                                       const uint16_t* codebook_fp16,
                                       float* dst, int64_t n);

    static constexpr int Q4_CODEBOOK_SIZE = 16;

private:
    struct LayerCache {
        std::vector<uint8_t> k_indices;
        std::vector<uint8_t> v_indices;
        std::vector<uint16_t> k_codebooks;
        std::vector<uint16_t> v_codebooks;
        int current_pos = 0;
    };

    std::vector<LayerCache> caches_;
    int num_layers_ = 0;
    int64_t max_seq_len_ = 0;
    int64_t num_heads_ = 0;
    int64_t head_dim_ = 0;
    int64_t block_size_ = 64;

    int64_t elements_per_block() const;
    int64_t indices_per_token() const;
    int64_t total_elements() const;
    int64_t total_blocks() const;
    int64_t codebook_bytes_per_block() const;
    int64_t index_bytes_per_block() const;
    int64_t bytes_per_block() const;
};

} // namespace quant
