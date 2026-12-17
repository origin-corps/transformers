#pragma once
#include "quant/quant_format.h"
#include "quant/gguf_min.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

namespace quant {

// Qwen35Engine: C++ inference for qwen35 hybrid (GDN/gated-delta-net + full
// attention) `.quant` models. No Inferno.
//
// TWO tensor layouts are supported (detected at load):
//
//  (A) LEGACY HF layout (kept for back-compat):
//      `model.language_model.embed_tokens.weight`, `model.language_model.norm.weight`,
//      `lm_head.weight`, `model.language_model.layers.N.*`; hidden 4096, 32
//      layers, vocab 248320, full-attn `(L+1)%4==0`, GLA inner 8192/4096/32,
//      RMSNorm `x*(1+w)`, `linear_attn.A_log` raw; num heads 16, kv 4, hd 256.
//
//  (B) qwen35 GGUF `blk.*` layout (this mode; NOT Inferno):
//      `token_embd.weight`, `output.weight`, `output_norm.weight`,
//      `blk.N.*`; hidden `qwen35.embedding_length`, `qwen35.block_count`
//      (main layers + `qwen35.nextn_predict_layers`; MTP block NOT executed),
//      ffn `qwen35.feed_forward_length`, full-attn `(L+1)%full_attention_interval==0`,
//      GDN `qwen35.ssm.*` (inner/state/group_count/time_step_rank/conv_kernel),
//      heads `qwen35.attention.head_count`/`head_count_kv`, key/value_length,
//      rope `qwen35.rope.dimension_count`/`freq_base`, RMSNorm `x*w`,
//      `blk.N.ssm_a` already `-exp(A_log)` (multiplicative `gate=softplus*ssm_a`),
//      separate `attn_q`(q+gate merged)/`attn_k`/`attn_v`, `attn_gate` z,
//      `ssm_conv1d` kernel-major. Tensors named `blk.N.*`.
//
// `.quant` stores no shape; dims come from numel + qwen35 constants.
//
// PrismML Hadamard: GGUF/wire tensors listed in prism.hadamard.weight_names
// (fold-before-matmul) and inverse_weight_names (token_embd) are stored
// pre-rotation-folded (v' = H(s . perm(v)) per block). When the metadata
// contract matches (normalized-sylvester-walsh-hadamard, axis
// input-last-dimension, explicit/identity signs, pow2 block), the streaming
// decode un-rotates each row in flight (FWHT + signs + GDN grouped->tiled
// perm for .ssm_out.) so inference sees primal weights. Native (non-wire,
// non-GGUF) `.quant` tensors were already un-rotated by the converter and
// are NOT re-applied. Unsupported metadata still refuses loudly at load.
class Qwen35Engine {
public:
    Qwen35Engine();
    ~Qwen35Engine();

    // `.quant` (QuantReader) OR GGUF (v2/v3, incl. Q2_0 type-42 + PrismML
    // `blk.*` qwen35 + Hadamard metadata reading + embedded tokenizer) auto-
    // detected by magic bytes. `quant_path` may point at `.quant` or `.gguf`.
    bool load(const std::string& quant_path);
    bool ok() const { return ok_; }

    void reset();                                    // clear all caches/states
    void prefill(const std::vector<int>& ids);       // batched forward, no sampling
    void append_token(int id);                       // single-token decode step
    int sample(float temperature, int top_k);        // sample from last logits
    size_t pos() const { return pos_; }
    int vocab() const { return vocab_; }
    int hid() const { return hid_; }
    int n_layer() const { return n_layer_; }
    bool blk_mode() const { return mode_blk_; }
    const float* logits() const { return logits_.data(); }
    const std::vector<float>& last_h() const { return last_h_; }
    const float* trace(int L) const { return trace_.data() + (size_t)L * hid_; }

private:
    struct Th {
        uint32_t start = 0; uint32_t count = 0; Format fmt = Format::Q_32;
        uint32_t rows = 0; uint32_t cols = 0;
        std::string name;                 // registered tensor name (un-rotate lookup)
        // ---- GGUF native backend ----
        bool gguf = false;            // tensor lives in `gguf_blob_`, not `reader_`
        uint64_t raw_off64 = 0;       // absolute byte offset (wire `.quant` AND GGUF; >4GiB-safe)
        uint32_t blk_w = 256;         // weights per block (.quant 256; GGUF Q2_0 64)
        uint32_t raw_block_bytes = 0; // bytes per block (.quant varies; GGUF Q2_0 18)
    };

    const Th* th(const std::string& n) const {
        auto it = th_.find(n);
        return it == th_.end() ? nullptr : &it->second;
    }
    bool resolve(const std::string& name, uint32_t rows, uint32_t cols);
    bool load_layer(int L);                          // legacy mode
    bool resolve_opt(const std::string& name, uint32_t rows, uint32_t cols); // no error
    // GGUF native: register `name`; rows/cols inferred from GGUF dims unless
    // overridden; verifies `want_rows`/`want_cols` (0 = infer). Q2_0 type-42.
    bool resolve_gguf(const std::string& name, uint32_t want_rows = 0, uint32_t want_cols = 0);
    bool read_gguf_f32(const std::string& name, std::vector<float>& out) const;

    // ---- legacy gemm/norm/gemm dispatch (hid_ aware) ----
    void gemm(const Th& t, const float* X, float* Y, int B);   // Y[B][rows] = X[B][cols] @ W^T
    void decode_one(const Th& t, uint64_t idx_in_tensor, int bw, float* out) const;  // one block
    void setup_hadamard(const std::string& transform, const std::string& axis,
                        const std::string& sign_mode, uint32_t block_size,
                        bool gdn_grouped, int64_t ssm_rank, int64_t ssm_groups,
                        const std::vector<std::string>& fold_names,
                        const std::vector<std::string>& inv_names,
                        const std::vector<int32_t>& sign_widths,
                        const std::vector<int32_t>& sign_values);
    bool parse_folded_config(const std::vector<uint8_t>& cfg);  // FHM1 blob -> setup_hadamard
    void unrotate_row(float* row, uint32_t row_len, const std::string& name) const;
    void gm_gdn_perm_row(std::vector<float>& row, int64_t n_in, int64_t hd,
                         int64_t nk, int64_t rep) const;   // grouped -> tiled
    void rmsnorm(float* out, const float* x, const float* w, int n);      // x * r * (1+w)
    void rmsnorm_mul(float* out, const float* x, const float* w, int n);  // x * r * w

    // ---- legacy qwen35 (model.language_model.*) single-token + prefill ----
    void gla_step(int L, const float* x, float* y);            // single token
    void attn_step(int L, const float* x, float* y, int pos);
    void mlp_step(int L, const float* x, float* y);
    void run_logits(const float* h);
    void gla_prefill(int L, const float* qkv_vec, const float* z_vec, const float* a_vec,
                     const float* b_vec, float* y);
    void attn_prefill(int L, const float* qvec, const float* kvec, const float* vvec,
                      int pos, float* y);

    // ---- qwen35 `blk.*` mode ----
    bool load_qwen35_blk();                          // detect + load `blk.*`
    bool has(const std::string& name) const;
    uint64_t numel_of(const std::string& name) const;
    void load_const(const std::string& name, std::vector<float>& out);   // read_tensor -> f32
    void prefill_blk(const std::vector<int>& ids);   // batched, chunked MAX_BATCH
    void append_token_blk(int id);                   // single-token decode
    void blk_embed(int id, float* out);              // row of token_embd -> out[hid_]
    void blk_gdn_step(int L, const float* x, float* y);   // GDN single token
    void blk_attn_step(int L, const float* x, float* y, int pos); // full-attn single token
    void blk_mlp_step(int L, const float* x, float* y);
    std::string blk(int L, const char* suffix) const;     // "blk.N.suffix"
    int full_layer_index(int L) const;               // kv-cache slot for full-attn layer L

    // ---- GGUF native backend state ----
    bool gguf_ = false;                       // reading GGUF (not `.quant`)
    std::unique_ptr<gguf::File> gguf_file_;   // parsed GGUF (blob + KV + tensors)
    bool gguf_hadamard_ = false;              // prism.hadamard.* present (contract matched -> streaming un-rotate)
    uint32_t gguf_hadamard_block_ = 0;
    bool gguf_hadamard_unsupported_ = false;  // present but contract mismatch -> load refuses (honest)
    bool folded_native_ = false;              // native `.quant` stored Hadamard-folded (FHM1 config); un-rotate like GGUF loads
    bool hd_folded_tensor(const std::string& n) const { return hd_fold_.count(n) != 0; }
    bool hd_inverse_tensor(const std::string& n) const { return hd_inv_.count(n) != 0; }
    std::unordered_map<std::string, bool> hd_fold_, hd_inv_;  // name -> true (presence)
    std::unordered_map<uint32_t, std::vector<int32_t>> hd_signs_;
    bool hd_gdn_grouped_ = false;
    int64_t hd_ssm_rank_ = 0, hd_ssm_groups_ = 0;
    // Wire-carrying `.quant`: tensor payloads live only in the QW01
    // section (zero native blocks for non-F32). Decoded through the
    // same GGUF arms over the QuantReader mapping.
    bool wire_ = false;
    const uint8_t* wire_base_ = nullptr;
    uint64_t wire_size_ = 0;
    std::unordered_map<std::string, uint64_t> wire_numel_;
    bool try_load_wire_section();

    QuantReader* reader_;
    bool ok_;
    bool skip_full_ = false;   // debug: bypass full-attention layers
    bool skip_gla_ = false;    // debug: bypass GLA layers
    bool mode_blk_ = false;    // qwen35 `blk.*` mode
    int vocab_;
    int hid_ = 4096;           // hidden size (mode-dependent)
    int n_layer_ = 32;         // main layers executed (excludes MTP block)
    int n_full_ = 8;           // number of full-attention layers
    std::unordered_map<std::string, Th> th_;

    // qwen35 `blk.*` dims (read from tensor numel + known qwen35 semantics)
    int ffn_ = 12288;
    int n_heads_ = 16, n_kv_heads_ = 4, head_dim_ = 256, rope_dim_ = 64;
    float rope_theta_ = 1e7f, eps_ = 1e-6f;
    int full_attn_interval_ = 4;
    int ssm_inner_ = 4096;     // value_dim
    int n_k_heads_ = 16, n_v_heads_ = 32, head_k_ = 128, head_v_ = 128, conv_kernel_ = 4;
    int conv_dim_ = 8192;      // key_dim*2 + value_dim

    size_t pos_;                       // tokens seen (incl. prefill)
    std::vector<float> h_;             // hid_
    std::vector<float> logits_;        // vocab_
    std::vector<float> last_h_;        // last token post-final-norm (debug)
    std::vector<float> trace_;         // per-layer hidden traces (n_layer*hid_, debug)

    // persistent per-layer state (legacy sized; blk mode sized n_layer_/n_*)
    std::vector<float> conv_state_;    // legacy 24*8192*3 ; blk n_layer*conv_dim*(conv_kernel-1)
    std::vector<float> gla_state_;     // legacy 24*32*128*128 ; blk n_layer*n_v_heads*head_k*head_v
    std::vector<float> kv_k_;          // kv cache
    std::vector<float> kv_v_;
    int max_kv_;

    // per-tensor small constants loaded at init
    std::vector<std::vector<float>> A_log_, dt_bias_, conv_w_, gnorm_w_, qnorm_w_, knorm_w_, ln1_w_, ln2_w_;
    std::vector<std::vector<float>> ssm_a_, ssm_dt_, ssm_conv_, ssm_norm_, blk_qnorm_, blk_knorm_;  // blk mode
    std::vector<float> final_norm_w_;

    // work buffers
    std::vector<float> qkv_;
    std::vector<float> xb_, ob_;
    std::vector<float> ga_, up_;
    std::vector<float> tmp_;
    float* scratch_;

    uint64_t rng_;

    static void decode_block(const QuantReader& rd, uint32_t block_id, uint32_t nw, float* out);
};

} // namespace quant
