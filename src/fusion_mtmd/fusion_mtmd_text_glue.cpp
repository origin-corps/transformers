// Fusion text-model glue for the multimodal library (see
// include/quant/fusion_mtmd_text.h, GAP-L4-TEXT-01).
//
// This is the L4 slice's stub implementation of the text-model contract:
// every entry point fails cleanly (null handle / -1 / INT32_MIN) because the
// real text-model library belongs to the L1/L2 slices. The batch container
// below is a real, working container (it stores tokens, embedding rows and
// positions exactly as the multimodal callers add them); only processing a
// batch through a context is unavailable until L2 lands. The architecture
// key helper reproduces exact GGUF key strings for the three synthetic
// architectures (wire format, must not change).

#include "quant/fusion_mtmd_text.h"

#include <algorithm>
#include <limits>

struct fusion_mtmd_text_model {
    int reserved = 0;
};
struct fusion_mtmd_text_vocab {
    int reserved = 0;
};
struct fusion_mtmd_text_context {
    int32_t n_threads = 4;
    int32_t n_threads_batch = 4;
};
struct fusion_mtmd_text_memory_i {
    int reserved = 0;
};

extern "C" {

struct fusion_mtmd_text_model_params fusion_mtmd_text_model_default_params(void) {
    return {nullptr, 0};
}

struct fusion_mtmd_text_context_params fusion_mtmd_text_context_default_params(void) {
    fusion_mtmd_text_context_params p = {};
    p.n_ctx = 0;
    p.n_batch = 2048;
    p.n_ubatch = 512;
    p.n_seq_max = 1;
    p.n_threads = 4;
    p.n_threads_batch = 4;
    p.pooling_type = FUSION_MTMD_TEXT_POOLING_TYPE_NONE;
    p.attention_type = FUSION_MTMD_TEXT_ATTENTION_TYPE_CAUSAL;
    p.flash_attn_type = FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_AUTO;
    p.rope_freq_base = 0.0f;
    p.rope_freq_scale = 0.0f;
    p.embeddings = false;
    p.no_perf = false;
    return p;
}

const char * fusion_mtmd_text_flash_attn_type_name(enum fusion_mtmd_text_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_AUTO:     return "auto";
        case FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_DISABLED: return "disabled";
        case FUSION_MTMD_TEXT_FLASH_ATTN_TYPE_ENABLED:  return "enabled";
    }
    return "auto";
}

void fusion_mtmd_text_model_free(struct fusion_mtmd_text_model * model) {
    delete model;
}

void fusion_mtmd_text_free(struct fusion_mtmd_text_context * ctx) {
    delete ctx;
}

struct fusion_mtmd_text_context * fusion_mtmd_text_init_from_model(
        struct fusion_mtmd_text_model * model, struct fusion_mtmd_text_context_params params) {
    (void) model;
    (void) params;
    return nullptr; // GAP-L4-TEXT-01
}

struct fusion_mtmd_text_model * fusion_mtmd_text_model_load_from_file(
        const char * path, struct fusion_mtmd_text_model_params params) {
    (void) path;
    (void) params;
    return nullptr; // GAP-L4-TEXT-01
}

struct fusion_mtmd_text_model * fusion_mtmd_text_model_init_from_user(
        struct gguf_context * metadata, fusion_mtmd_text_model_set_tensor_data_fn set_tensor_data,
        void * set_tensor_data_ud, struct fusion_mtmd_text_model_params params) {
    (void) metadata;
    (void) set_tensor_data;
    (void) set_tensor_data_ud;
    (void) params;
    return nullptr; // GAP-L4-TEXT-01
}

const struct fusion_mtmd_text_vocab * fusion_mtmd_text_model_get_vocab(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return nullptr;
}

const struct fusion_mtmd_text_model * fusion_mtmd_text_get_model(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return nullptr;
}

fusion_mtmd_text_memory_t fusion_mtmd_text_get_memory(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return nullptr;
}

int32_t fusion_mtmd_text_model_n_embd_inp(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return 0;
}

int32_t fusion_mtmd_text_model_n_embd(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return 0;
}

int32_t fusion_mtmd_text_model_n_ctx_train(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return 0;
}

uint32_t fusion_mtmd_text_model_n_tokens_delay(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return 0;
}

bool fusion_mtmd_text_model_classifier_free_guidance(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return false;
}

enum fusion_mtmd_text_rope_type fusion_mtmd_text_model_rope_type(const struct fusion_mtmd_text_model * model) {
    (void) model;
    return FUSION_MTMD_TEXT_ROPE_TYPE_NORM;
}

const char * fusion_mtmd_text_model_chat_template(const struct fusion_mtmd_text_model * model, const char * name) {
    (void) model;
    (void) name;
    return nullptr;
}

uint32_t fusion_mtmd_text_model_get_tok_embd(const struct fusion_mtmd_text_model * model, float * out) {
    (void) model;
    (void) out;
    return 0;
}

uint32_t fusion_mtmd_text_model_get_tok_embd_rows(const struct fusion_mtmd_text_model * model,
                                                  const fusion_mtmd_text_token * tokens, uint32_t n_tokens, float * out) {
    (void) model;
    (void) tokens;
    (void) n_tokens;
    (void) out;
    return 0;
}

void fusion_mtmd_text_memory_clear(fusion_mtmd_text_memory_t mem, bool data) {
    (void) mem;
    (void) data;
}

bool fusion_mtmd_text_memory_seq_rm(fusion_mtmd_text_memory_t mem, fusion_mtmd_text_seq_id seq_id,
                                    fusion_mtmd_text_pos p0, fusion_mtmd_text_pos p1) {
    (void) mem;
    (void) seq_id;
    (void) p0;
    (void) p1;
    return false;
}

fusion_mtmd_text_pos fusion_mtmd_text_memory_seq_pos_max(fusion_mtmd_text_memory_t mem, fusion_mtmd_text_seq_id seq_id) {
    (void) mem;
    (void) seq_id;
    return -1;
}

int32_t fusion_mtmd_text_vocab_n_tokens(const struct fusion_mtmd_text_vocab * vocab) {
    (void) vocab;
    return 0;
}

fusion_mtmd_text_token fusion_mtmd_text_vocab_bos(const struct fusion_mtmd_text_vocab * vocab) {
    (void) vocab;
    return FUSION_MTMD_TEXT_TOKEN_NULL;
}

fusion_mtmd_text_token fusion_mtmd_text_vocab_eos(const struct fusion_mtmd_text_vocab * vocab) {
    (void) vocab;
    return FUSION_MTMD_TEXT_TOKEN_NULL;
}

bool fusion_mtmd_text_vocab_get_add_bos(const struct fusion_mtmd_text_vocab * vocab) {
    (void) vocab;
    return false;
}

bool fusion_mtmd_text_vocab_get_add_eos(const struct fusion_mtmd_text_vocab * vocab) {
    (void) vocab;
    return false;
}

const char * fusion_mtmd_text_vocab_get_text(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    (void) vocab;
    (void) token;
    return "";
}

enum fusion_mtmd_text_token_attr fusion_mtmd_text_vocab_get_attr(
        const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    (void) vocab;
    (void) token;
    return FUSION_MTMD_TEXT_TOKEN_ATTR_UNDEFINED;
}

bool fusion_mtmd_text_vocab_is_eog(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    (void) vocab;
    (void) token;
    return false;
}

bool fusion_mtmd_text_vocab_is_control(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    (void) vocab;
    (void) token;
    return false;
}

int32_t fusion_mtmd_text_tokenize(const struct fusion_mtmd_text_vocab * vocab,
                                  const char * text, int32_t text_len,
                                  fusion_mtmd_text_token * tokens, int32_t n_tokens_max,
                                  bool add_special, bool parse_special) {
    (void) vocab;
    (void) text;
    (void) text_len;
    (void) tokens;
    (void) n_tokens_max;
    (void) add_special;
    (void) parse_special;
    // INT32_MIN is the documented "tokenization unavailable" signal; the
    // multimodal tokenizer turns it into a clean error instead of aborting.
    return std::numeric_limits<int32_t>::min();
}

int32_t fusion_mtmd_text_token_to_piece(const struct fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token,
                                        char * buf, int32_t length, int32_t lstrip, bool special) {
    (void) vocab;
    (void) token;
    (void) buf;
    (void) length;
    (void) lstrip;
    (void) special;
    return -1;
}

struct fusion_mtmd_text_batch_ext * fusion_mtmd_text_batch_ext_init(struct fusion_mtmd_text_context * ctx) {
    auto * batch = new fusion_mtmd_text_batch_ext();
    if (ctx) {
        const int32_t cap = fusion_mtmd_text_n_batch(ctx);
        if (cap > 0) {
            // OPTIMIZATION (glue): reserve once up front so chunk-by-chunk
            // batch building does not reallocate per entry.
            batch->entries.reserve((size_t) cap);
        }
    }
    return batch;
}

void fusion_mtmd_text_batch_ext_free(struct fusion_mtmd_text_batch_ext * batch) {
    delete batch;
}

void fusion_mtmd_text_batch_ext_clear(struct fusion_mtmd_text_batch_ext * batch) {
    if (!batch) {
        return;
    }
    batch->entries.clear();
    batch->embd_pool.clear();
}

int32_t fusion_mtmd_text_batch_ext_add_token(struct fusion_mtmd_text_batch_ext * batch,
                                             fusion_mtmd_text_seq_id seq_id, fusion_mtmd_text_token id) {
    if (!batch || id == FUSION_MTMD_TEXT_TOKEN_NULL) {
        return -2;
    }
    fusion_mtmd_text_batch_ext::entry e;
    e.token = id;
    e.seq_id = seq_id;
    batch->entries.push_back(e);
    return (int32_t) batch->entries.size() - 1;
}

int32_t fusion_mtmd_text_batch_ext_add_embd(struct fusion_mtmd_text_batch_ext * batch,
                                            fusion_mtmd_text_seq_id seq_id, struct fusion_mtmd_text_embd embd) {
    if (!batch || !embd.data || embd.n_rows == 0 || embd.n_embd == 0) {
        return -2;
    }
    fusion_mtmd_text_batch_ext::entry e;
    e.has_embd = true;
    e.embd_off = batch->embd_pool.size();
    e.seq_id = seq_id;
    const size_t total = embd.n_rows * embd.n_embd;
    batch->embd_pool.insert(batch->embd_pool.end(), embd.data, embd.data + total);
    batch->n_embd_inp = embd.n_embd;
    batch->entries.push_back(e);
    return (int32_t) batch->entries.size() - 1;
}

bool fusion_mtmd_text_batch_ext_set_pos(struct fusion_mtmd_text_batch_ext * batch, int32_t idx,
                                        const fusion_mtmd_text_pos * pos) {
    if (!batch || !pos || idx < 0 || (size_t) idx >= batch->entries.size()) {
        return false;
    }
    for (int i = 0; i < 4; i++) {
        batch->entries[(size_t) idx].pos[i] = pos[i];
    }
    return true;
}

bool fusion_mtmd_text_batch_ext_set_output_embd(struct fusion_mtmd_text_batch_ext * batch, int32_t idx, bool value) {
    if (!batch || idx < 0 || (size_t) idx >= batch->entries.size()) {
        return false;
    }
    batch->entries[(size_t) idx].output_embd = value;
    return true;
}

bool fusion_mtmd_text_batch_ext_set_output_logits(struct fusion_mtmd_text_batch_ext * batch, int32_t idx, bool value) {
    if (!batch || idx < 0 || (size_t) idx >= batch->entries.size()) {
        return false;
    }
    batch->entries[(size_t) idx].output_logits = value;
    return true;
}

int32_t fusion_mtmd_text_process(struct fusion_mtmd_text_context * ctx,
                                 enum fusion_mtmd_text_process_type type,
                                 struct fusion_mtmd_text_batch_ext * batch) {
    (void) ctx;
    (void) type;
    (void) batch;
    return -1; // GAP-L4-TEXT-01: no text context exists yet
}

float * fusion_mtmd_text_get_embeddings(struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return nullptr;
}

float * fusion_mtmd_text_get_embeddings_ith(struct fusion_mtmd_text_context * ctx, int32_t ith) {
    (void) ctx;
    (void) ith;
    return nullptr;
}

float * fusion_mtmd_text_get_logits_ith(struct fusion_mtmd_text_context * ctx, int32_t ith) {
    (void) ctx;
    (void) ith;
    return nullptr;
}

int32_t fusion_mtmd_text_n_ctx_seq(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return 0;
}

int32_t fusion_mtmd_text_n_batch(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return 2048;
}

int32_t fusion_mtmd_text_n_ubatch(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return 512;
}

int32_t fusion_mtmd_text_n_seq_max(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
    return 1;
}

int32_t fusion_mtmd_text_n_threads(struct fusion_mtmd_text_context * ctx) {
    return ctx ? ctx->n_threads : 4;
}

int32_t fusion_mtmd_text_n_threads_batch(struct fusion_mtmd_text_context * ctx) {
    return ctx ? ctx->n_threads_batch : 4;
}

void fusion_mtmd_text_set_causal_attn(struct fusion_mtmd_text_context * ctx, bool causal_attn) {
    (void) ctx;
    (void) causal_attn;
}

void fusion_mtmd_text_perf_context_print(const struct fusion_mtmd_text_context * ctx) {
    (void) ctx;
}

size_t fusion_mtmd_text_state_seq_get_size(struct fusion_mtmd_text_context * ctx, fusion_mtmd_text_seq_id seq_id) {
    (void) ctx;
    (void) seq_id;
    return 0;
}

size_t fusion_mtmd_text_state_seq_get_data(struct fusion_mtmd_text_context * ctx, uint8_t * dst, size_t size,
                                           fusion_mtmd_text_seq_id seq_id) {
    (void) ctx;
    (void) dst;
    (void) size;
    (void) seq_id;
    return 0;
}

size_t fusion_mtmd_text_state_seq_set_data(struct fusion_mtmd_text_context * ctx, const uint8_t * src, size_t size,
                                           fusion_mtmd_text_seq_id dest_seq_id) {
    (void) ctx;
    (void) src;
    (void) size;
    (void) dest_seq_id;
    return 0;
}

} // extern "C"

const char * fusion_mtmd_text_arch_name(enum fusion_mtmd_text_arch arch) {
    switch (arch) {
        case FUSION_MTMD_TEXT_ARCH_QWEN3:     return "qwen3";
        case FUSION_MTMD_TEXT_ARCH_TINY_VOCA: return "tiny-voca";
        case FUSION_MTMD_TEXT_ARCH_GRANITE:   return "granite";
        case FUSION_MTMD_TEXT_ARCH_UNKNOWN:
        default:                              return "(unknown)";
    }
}

std::string fusion_mtmd_text_arch_kv_name(enum fusion_mtmd_text_arch arch, enum fusion_mtmd_text_kv key) {
    // Wire strings: exact GGUF keys. "%s" is the architecture name.
    const char * pattern = nullptr;
    switch (key) {
        case FUSION_MTMD_TEXT_KV_GENERAL_ARCHITECTURE:      return "general.architecture";
        case FUSION_MTMD_TEXT_KV_TOKENIZER_MODEL:           return "tokenizer.ggml.model";
        case FUSION_MTMD_TEXT_KV_VOCAB_SIZE:                pattern = "%s.vocab_size"; break;
        case FUSION_MTMD_TEXT_KV_CONTEXT_LENGTH:            pattern = "%s.context_length"; break;
        case FUSION_MTMD_TEXT_KV_EMBEDDING_LENGTH:          pattern = "%s.embedding_length"; break;
        case FUSION_MTMD_TEXT_KV_FEED_FORWARD_LENGTH:       pattern = "%s.feed_forward_length"; break;
        case FUSION_MTMD_TEXT_KV_BLOCK_COUNT:               pattern = "%s.block_count"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_HEAD_COUNT:      pattern = "%s.attention.head_count"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_HEAD_COUNT_KV:   pattern = "%s.attention.head_count_kv"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_LAYERNORM_RMS_EPS: pattern = "%s.attention.layer_norm_rms_epsilon"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_LAYERNORM_EPS:   pattern = "%s.attention.layer_norm_epsilon"; break;
        case FUSION_MTMD_TEXT_KV_ROPE_FREQ_BASE:            pattern = "%s.rope.freq_base"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_CAUSAL:          pattern = "%s.attention.causal"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_KEY_LENGTH:      pattern = "%s.attention.key_length"; break;
        case FUSION_MTMD_TEXT_KV_ATTENTION_VALUE_LENGTH:    pattern = "%s.attention.value_length"; break;
        case FUSION_MTMD_TEXT_KV_LOGIT_SCALE:               pattern = "%s.logit_scale"; break;
        case FUSION_MTMD_TEXT_KV_ROPE_SCALING_FINETUNED:    pattern = "%s.rope.scaling.finetuned"; break;
    }
    std::string out = pattern ? pattern : "%s";
    const std::string arch_name = fusion_mtmd_text_arch_name(arch);
    const size_t pos = out.find("%s");
    if (pos != std::string::npos) {
        out.replace(pos, 2, arch_name);
    }
    return out;
}
