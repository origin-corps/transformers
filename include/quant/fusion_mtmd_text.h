#pragma once

// Fusion text-model interface used by the multimodal library
// (include/quant/fusion_mtmd.h, include/quant/fusion_mtmd_helper.h).
//
// This header is the L4 slice's own contract for the text-model services the
// multimodal code needs: tokenization, vocab queries, batch construction and
// sequence processing. It is deliberately small and stable:
//
//   - token / position / sequence identifiers are plain int32_t values;
//   - the model, vocab, context and memory handles are opaque pointers owned
//     by the caller (the text-model library, slice L1/L2);
//   - a batch (fusion_mtmd_text_batch_ext) is a container owned by the caller
//     of fusion_mtmd_text_batch_ext_init() and filled through the
//     fusion_mtmd_text_batch_ext_* functions below.
//
// GAP-L4-TEXT-01: the real text-model implementation is owned by the L1/L2
// slices and is not part of this slice. The accompanying stub implementation
// (src/fusion_mtmd/fusion_mtmd_text_glue.cpp) therefore returns safe failure
// values (null handles, -1, INT32_MIN for tokenize) instead of crashing, so
// the multimodal library builds and its media paths work without a text
// model. Callers must check for failure; tokenizing with a null vocab or
// processing a batch through a stub context fails cleanly. When L1/L2 land,
// replace the stub implementation with real backing storage behind these
// exact declarations; the multimodal call sites do not change.
//
// Wire note: the architecture key helper
// (fusion_mtmd_text_arch_kv_name) reproduces the exact GGUF key strings for
// the three synthetic architectures the multimodal library materializes
// (qwen3, tiny-voca, granite). Those strings are wire format and must not
// change; see docs/fusion-mtmd-port.md.

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

    typedef int32_t fusion_mtmd_text_token;
    typedef int32_t fusion_mtmd_text_pos;
    typedef int32_t fusion_mtmd_text_seq_id;

#define FUSION_MTMD_TEXT_TOKEN_NULL (-1)

    struct fusion_mtmd_text_model;
    struct fusion_mtmd_text_vocab;
    struct fusion_mtmd_text_context;
    struct fusion_mtmd_text_memory_i;
    typedef struct fusion_mtmd_text_memory_i * fusion_mtmd_text_memory_t;

    enum fusion_mtmd_text_flash_attn_type {
        FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_AUTO     = -1,
        FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_DISABLED = 0,
        FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_ENABLED  = 1,
    };

    enum fusion_mtmd_text_rope_type {
        FUSION_MTMD_TEXT_ROPE_TYPE_NONE   = -1,
        FUSION_MTMD_TEXT_ROPE_TYPE_NORM   = 0,
        FUSION_MTMD_TEXT_ROPE_TYPE_NEOX   = QUANT_TENSOR_ROPE_TYPE_NEOX,
        FUSION_MTMD_TEXT_ROPE_TYPE_MROPE  = QUANT_TENSOR_ROPE_TYPE_MROPE,
        FUSION_MTMD_TEXT_ROPE_TYPE_IMROPE = QUANT_TENSOR_ROPE_TYPE_IMROPE,
        FUSION_MTMD_TEXT_ROPE_TYPE_VISION = QUANT_TENSOR_ROPE_TYPE_VISION,
    };

    enum fusion_mtmd_text_process_type {
        FUSION_MTMD_TEXT_PROCESS_TYPE_ENCODE,
        FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE,
    };

    enum fusion_mtmd_text_pooling_type {
        FUSION_MTMD_TEXT_POOLING_TYPE_UNSPECIFIED = -1,
        FUSION_MTMD_TEXT_POOLING_TYPE_NONE        = 0,
        FUSION_MTMD_TEXT_POOLING_TYPE_MEAN        = 1,
        FUSION_MTMD_TEXT_POOLING_TYPE_CLS         = 2,
        FUSION_MTMD_TEXT_POOLING_TYPE_LAST        = 3,
        FUSION_MTMD_TEXT_POOLING_TYPE_RANK        = 4,
    };

    enum fusion_mtmd_text_attention_type {
        FUSION_MTMD_TEXT_ATTENTION_TYPE_UNSPECIFIED = -1,
        FUSION_MTMD_TEXT_ATTENTION_TYPE_CAUSAL      = 0,
        FUSION_MTMD_TEXT_ATTENTION_TYPE_NON_CAUSAL  = 1,
    };

    enum fusion_mtmd_text_token_attr {
        FUSION_MTMD_TEXT_TOKEN_ATTR_UNDEFINED    = 0,
        FUSION_MTMD_TEXT_TOKEN_ATTR_UNKNOWN      = 1 << 0,
        FUSION_MTMD_TEXT_TOKEN_ATTR_UNUSED       = 1 << 1,
        FUSION_MTMD_TEXT_TOKEN_ATTR_NORMAL       = 1 << 2,
        FUSION_MTMD_TEXT_TOKEN_ATTR_CONTROL      = 1 << 3,
        FUSION_MTMD_TEXT_TOKEN_ATTR_USER_DEFINED = 1 << 4,
        FUSION_MTMD_TEXT_TOKEN_ATTR_BYTE         = 1 << 5,
        FUSION_MTMD_TEXT_TOKEN_ATTR_NORMALIZED   = 1 << 6,
        FUSION_MTMD_TEXT_TOKEN_ATTR_LSTRIP       = 1 << 7,
        FUSION_MTMD_TEXT_TOKEN_ATTR_RSTRIP       = 1 << 8,
        FUSION_MTMD_TEXT_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
    };

    struct fusion_mtmd_text_logit_bias {
        fusion_mtmd_text_token token;
        float                   bias;
    };

    struct fusion_mtmd_text_context_params {
        uint32_t n_ctx;
        uint32_t n_batch;
        uint32_t n_ubatch;
        uint32_t n_seq_max;
        int32_t  n_threads;
        int32_t  n_threads_batch;

        enum fusion_mtmd_text_pooling_type   pooling_type;
        enum fusion_mtmd_text_attention_type attention_type;
        enum fusion_mtmd_text_flash_attn_type flash_attn_type;

        float rope_freq_base;
        float rope_freq_scale;

        bool embeddings;
        bool no_perf;
    };

    struct fusion_mtmd_text_model_params {
        quant_tensor_backend_dev_t * devices;
        int32_t                      n_gpu_layers;
    };

    struct fusion_mtmd_text_embd {
        const float * data;
        size_t        n_rows;
        size_t        n_embd;
    };

    struct fusion_mtmd_text_batch_ext;

    typedef void (*fusion_mtmd_text_model_set_tensor_data_fn)(struct quant_tensor_tensor * tensor, void * userdata);

    struct fusion_mtmd_text_model_params fusion_mtmd_text_model_default_params(void);
    struct fusion_mtmd_text_context_params fusion_mtmd_text_context_default_params(void);

    const char * fusion_mtmd_text_flash_attn_type_name(enum fusion_mtmd_text_flash_attn_type flash_attn_type);

    void fusion_mtmd_text_model_free(struct fusion_mtmd_text_model * model);
    void fusion_mtmd_text_free(struct fusion_mtmd_text_context * ctx);

    struct fusion_mtmd_text_context * fusion_mtmd_text_init_from_model(
            struct fusion_mtmd_text_model * model,
            struct fusion_mtmd_text_context_params params);

    struct fusion_mtmd_text_model * fusion_mtmd_text_model_load_from_file(
            const char * path, struct fusion_mtmd_text_model_params params);

    struct fusion_mtmd_text_model * fusion_mtmd_text_model_init_from_user(
            struct gguf_context * metadata,
            fusion_mtmd_text_model_set_tensor_data_fn set_tensor_data,
            void * set_tensor_data_ud,
            struct fusion_mtmd_text_model_params params);

    const struct fusion_mtmd_text_vocab * fusion_mtmd_text_model_get_vocab(const struct fusion_mtmd_text_model * model);
    const struct fusion_mtmd_text_model * fusion_mtmd_text_get_model(const struct fusion_mtmd_text_context * ctx);
    fusion_mtmd_text_memory_t fusion_mtmd_text_get_memory(const struct fusion_mtmd_text_context * ctx);

    int32_t fusion_mtmd_text_model_n_embd_inp(const struct fusion_mtmd_text_model * model);
    int32_t fusion_mtmd_text_model_n_embd(const struct fusion_mtmd_text_model * model);
    int32_t fusion_mtmd_text_model_n_ctx_train(const struct fusion_mtmd_text_model * model);
    uint32_t fusion_mtmd_text_model_n_tokens_delay(const struct fusion_mtmd_text_model * model);
    bool fusion_mtmd_text_model_classifier_free_guidance(const struct fusion_mtmd_text_model * model);
    enum fusion_mtmd_text_rope_type fusion_mtmd_text_model_rope_type(const struct fusion_mtmd_text_model * model);
    const char * fusion_mtmd_text_model_chat_template(const struct fusion_mtmd_text_model * model, const char * name);
    uint32_t fusion_mtmd_text_model_get_tok_embd(const struct fusion_mtmd_text_model * model, float * out);
    uint32_t fusion_mtmd_text_model_get_tok_embd_rows(const struct fusion_mtmd_text_model * model,
                                                      const fusion_mtmd_text_token * tokens, uint32_t n_tokens, float * out);

    void fusion_mtmd_text_memory_clear(fusion_mtmd_text_memory_t mem, bool data);
    bool fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_memory_t mem, fusion_mtmd_text_seq_id seq_id,
                                        fusion_mtmd_text_pos p0, fusion_mtmd_text_pos p1);
    fusion_mtmd_text_pos fusion_mtmd_text_memory_seq_pos_max(fusion_mtmd_text_memory_t mem, fusion_mtmd_text_seq_id seq_id);

    int32_t fusion_mtmd_text_vocab_n_tokens(const struct fusion_mtmd_text_vocab * vocab);
    fusion_mtmd_text_token fusion_mtmd_text_vocab_bos(const struct fusion_mtmd_text_vocab * vocab);
    fusion_mtmd_text_token fusion_mtmd_text_vocab_eos(const struct fusion_mtmd_text_vocab * vocab);
    bool fusion_mtmd_text_vocab_get_add_bos(const struct fusion_mtmd_text_vocab * vocab);
    bool fusion_mtmd_text_vocab_get_add_eos(const struct fusion_mtmd_text_vocab * vocab);
    const char * fusion_mtmd_text_vocab_get_text(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token);
    enum fusion_mtmd_text_token_attr fusion_mtmd_text_vocab_get_attr(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token);
    bool fusion_mtmd_text_vocab_is_eog(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token);
    bool fusion_mtmd_text_vocab_is_control(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token);

    // Tokenize text[0..text_len). Returns the number of tokens written, a
    // negative value whose magnitude is the required buffer size, or
    // INT32_MIN when tokenization is unavailable (see GAP-L4-TEXT-01).
    int32_t fusion_mtmd_text_tokenize(const struct fusion_mtmd_text_vocab * vocab,
                                      const char * text, int32_t text_len,
                                      fusion_mtmd_text_token * tokens, int32_t n_tokens_max,
                                      bool add_special, bool parse_special);

    int32_t fusion_mtmd_text_token_to_piece(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token,
                                            char * buf, int32_t length, int32_t lstrip, bool special);

    struct fusion_mtmd_text_batch_ext * fusion_mtmd_text_batch_ext_init(struct fusion_mtmd_text_context * ctx);
    void fusion_mtmd_text_batch_ext_free(struct fusion_mtmd_text_batch_ext * batch);
    void fusion_mtmd_text_batch_ext_clear(struct fusion_mtmd_text_batch_ext * batch);
    int32_t fusion_mtmd_text_batch_ext_add_token(struct fusion_mtmd_text_batch_ext * batch,
                                                 fusion_mtmd_text_seq_id seq_id, fusion_mtmd_text_token id);
    int32_t fusion_mtmd_text_batch_ext_add_embd(struct fusion_mtmd_text_batch_ext * batch,
                                                fusion_mtmd_text_seq_id seq_id, struct fusion_mtmd_text_embd embd);
    bool fusion_mtmd_text_batch_ext_set_pos(struct fusion_mtmd_text_batch_ext * batch, int32_t idx,
                                            const fusion_mtmd_text_pos * pos);
    bool fusion_mtmd_text_batch_ext_set_output_embd(struct fusion_mtmd_text_batch_ext * batch, int32_t idx, bool value);
    bool fusion_mtmd_text_batch_ext_set_output_logits(struct fusion_mtmd_text_batch_ext * batch, int32_t idx, bool value);

    // 0 on success, < 0 on failure.
    int32_t fusion_mtmd_text_process(struct fusion_mtmd_text_context * ctx,
                                     enum fusion_mtmd_text_process_type type,
                                     struct fusion_mtmd_text_batch_ext * batch);

    float * fusion_mtmd_text_get_embeddings(struct fusion_mtmd_text_context * ctx);
    float * fusion_mtmd_text_get_embeddings_ith(struct fusion_mtmd_text_context * ctx, int32_t ith);
    float * fusion_mtmd_text_get_logits_ith(struct fusion_mtmd_text_context * ctx, int32_t ith);

    int32_t fusion_mtmd_text_n_ctx_seq(const struct fusion_mtmd_text_context * ctx);
    int32_t fusion_mtmd_text_n_batch(const struct fusion_mtmd_text_context * ctx);
    int32_t fusion_mtmd_text_n_ubatch(const struct fusion_mtmd_text_context * ctx);
    int32_t fusion_mtmd_text_n_seq_max(const struct fusion_mtmd_text_context * ctx);
    int32_t fusion_mtmd_text_n_threads(struct fusion_mtmd_text_context * ctx);
    int32_t fusion_mtmd_text_n_threads_batch(struct fusion_mtmd_text_context * ctx);
    void fusion_mtmd_text_set_causal_attn(struct fusion_mtmd_text_context * ctx, bool causal_attn);
    void fusion_mtmd_text_perf_context_print(const struct fusion_mtmd_text_context * ctx);

    size_t fusion_mtmd_text_state_seq_get_size(struct fusion_mtmd_text_context * ctx, fusion_mtmd_text_seq_id seq_id);
    size_t fusion_mtmd_text_state_seq_get_data(struct fusion_mtmd_text_context * ctx, uint8_t * dst, size_t size,
                                               fusion_mtmd_text_seq_id seq_id);
    size_t fusion_mtmd_text_state_seq_set_data(struct fusion_mtmd_text_context * ctx, const uint8_t * src, size_t size,
                                               fusion_mtmd_text_seq_id dest_seq_id);

    // Synthetic architectures materialized by the multimodal library.
    enum fusion_mtmd_text_arch {
        FUSION_MTMD_TEXT_ARCH_UNKNOWN = 0,
        FUSION_MTMD_TEXT_ARCH_QWEN3,
        FUSION_MTMD_TEXT_ARCH_TINY_VOCA,
        FUSION_MTMD_TEXT_ARCH_GRANITE,
    };

    enum fusion_mtmd_text_kv {
        FUSION_MTMD_TEXT_KV_GENERAL_ARCHITECTURE = 0,
        FUSION_MTMD_TEXT_KV_TOKENIZER_MODEL,
        FUSION_MTMD_TEXT_KV_VOCAB_SIZE,
        FUSION_MTMD_TEXT_KV_CONTEXT_LENGTH,
        FUSION_MTMD_TEXT_KV_EMBEDDING_LENGTH,
        FUSION_MTMD_TEXT_KV_FEED_FORWARD_LENGTH,
        FUSION_MTMD_TEXT_KV_BLOCK_COUNT,
        FUSION_MTMD_TEXT_KV_ATTENTION_HEAD_COUNT,
        FUSION_MTMD_TEXT_KV_ATTENTION_HEAD_COUNT_KV,
        FUSION_MTMD_TEXT_KV_ATTENTION_LAYERNORM_RMS_EPS,
        FUSION_MTMD_TEXT_KV_ATTENTION_LAYERNORM_EPS,
        FUSION_MTMD_TEXT_KV_ROPE_FREQ_BASE,
        FUSION_MTMD_TEXT_KV_ATTENTION_CAUSAL,
        FUSION_MTMD_TEXT_KV_ATTENTION_KEY_LENGTH,
        FUSION_MTMD_TEXT_KV_ATTENTION_VALUE_LENGTH,
        FUSION_MTMD_TEXT_KV_LOGIT_SCALE,
        FUSION_MTMD_TEXT_KV_ROPE_SCALING_FINETUNED,
    };

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <string>
#include <vector>
#include <memory>

const char * fusion_mtmd_text_arch_name(enum fusion_mtmd_text_arch arch);
std::string fusion_mtmd_text_arch_kv_name(enum fusion_mtmd_text_arch arch, enum fusion_mtmd_text_kv key);

using fusion_mtmd_text_tokens = std::vector<fusion_mtmd_text_token>;

struct fusion_mtmd_text_model_deleter {
    void operator()(fusion_mtmd_text_model * model) { fusion_mtmd_text_model_free(model); }
};
struct fusion_mtmd_text_context_deleter {
    void operator()(fusion_mtmd_text_context * ctx) { fusion_mtmd_text_free(ctx); }
};
struct fusion_mtmd_text_batch_ext_deleter {
    void operator()(fusion_mtmd_text_batch_ext * batch) { fusion_mtmd_text_batch_ext_free(batch); }
};

typedef std::unique_ptr<fusion_mtmd_text_model, fusion_mtmd_text_model_deleter> fusion_mtmd_text_model_ptr;
typedef std::unique_ptr<fusion_mtmd_text_context, fusion_mtmd_text_context_deleter> fusion_mtmd_text_context_ptr;
typedef std::unique_ptr<fusion_mtmd_text_batch_ext, fusion_mtmd_text_batch_ext_deleter> fusion_mtmd_text_batch_ext_ptr;

struct fusion_mtmd_text_batch_ext {
    struct entry {
        fusion_mtmd_text_token token = FUSION_MTMD_TEXT_TOKEN_NULL;
        bool has_embd = false;
        size_t embd_off = 0;
        fusion_mtmd_text_seq_id seq_id = 0;
        fusion_mtmd_text_pos pos[4] = {0, 0, 0, 0};
        bool output_logits = false;
        bool output_embd = false;
    };
    std::vector<entry> entries;
    std::vector<float> embd_pool;
    size_t n_embd_inp = 0;
};
#endif
