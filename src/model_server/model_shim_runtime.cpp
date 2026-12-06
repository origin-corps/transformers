// FUSION-SERVER-SHIM (L3 debt): stub implementations for model_shim_runtime.h.
// Every entry point is unreachable in router mode and fails closed in
// single-model mode (model loading itself lives in the common shim).

#include "model_shim_runtime.h"

#include <chrono>

int64_t fusion_tensor_time_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

int64_t fusion_tensor_time_ms() {
    return fusion_tensor_time_us() / 1000;
}

size_t fusion_tensor_backend_dev_count() {
    return 0;
}

fusion_tensor_backend_dev_t fusion_tensor_backend_dev_get(size_t) {
    return nullptr;
}

const char * fusion_tensor_backend_dev_name(fusion_tensor_backend_dev_t) {
    return "";
}

void fusion_model_batch_ext_deleter::operator()(fusion_model_batch_ext * val) {
    delete val;
}

void fusion_model_backend_init() {}
void fusion_model_backend_free() {}
void fusion_model_numa_init(fusion_tensor_numa_strategy) {}
size_t fusion_model_max_devices() {
    return 1;
}

int32_t fusion_model_decode(fusion_model_context *, fusion_model_batch) {
    return -1;
}

int32_t fusion_model_process(fusion_model_context *, fusion_model_process_type, fusion_model_batch_ext *) {
    return -1;
}

void fusion_model_synchronize(fusion_model_context *) {}

uint32_t fusion_model_n_ctx(const fusion_model_context *) { return 0; }
uint32_t fusion_model_n_ctx_seq(const fusion_model_context *) { return 0; }
uint32_t fusion_model_n_batch(const fusion_model_context *) { return 0; }
uint32_t fusion_model_n_ubatch(const fusion_model_context *) { return 0; }
uint32_t fusion_model_n_rs_seq(const fusion_model_context *) { return 0; }
const fusion_model * fusion_model_get_model(const fusion_model_context *) { return nullptr; }
float * fusion_model_get_logits_ith(fusion_model_context *, int32_t) { return nullptr; }
float * fusion_model_get_embeddings_ith(fusion_model_context *, int32_t) { return nullptr; }
float * fusion_model_get_embeddings_seq(fusion_model_context *, fusion_model_seq_id) { return nullptr; }
float * fusion_model_get_embeddings_pool_span(fusion_model_context *, int32_t) { return nullptr; }
fusion_model_token * fusion_model_get_sampled_candidates_ith(fusion_model_context *, int32_t) { return nullptr; }
uint32_t fusion_model_get_sampled_logits_count_ith(fusion_model_context *, int32_t) { return 0; }
void fusion_model_set_embeddings(fusion_model_context *, bool) {}
bool fusion_model_set_sampler(fusion_model_context *, fusion_model_seq_id, fusion_model_sampler *) { return false; }
bool fusion_model_get_causal_attn(const fusion_model_context *) { return true; }
fusion_model_pooling_type fusion_model_get_pooling_type(const fusion_model_context *) { return FUSION_MODEL_POOLING_TYPE_UNSPECIFIED; }

int32_t fusion_model_detokenize(const fusion_model_vocab *, const fusion_model_token *, int32_t, char * text, int32_t text_len_max, bool, bool) {
    if (text != nullptr && text_len_max > 0) {
        text[0] = '\0';
    }
    return 0;
}

fusion_model_perf_context_data fusion_model_perf_context(const fusion_model_context *) {
    return {};
}

fusion_model_memory_t fusion_model_get_memory(const fusion_model_context *) {
    return nullptr;
}

fusion_model_memory_breakdown fusion_model_get_memory_breakdown(const fusion_model_context *) {
    return {};
}

bool fusion_model_batch_ext_set_attn_scope(fusion_model_batch_ext *, int32_t, int32_t) { return false; }
bool fusion_model_batch_ext_set_pool_span(fusion_model_batch_ext *, int32_t, int32_t) { return false; }
bool fusion_model_batch_ext_set_pool_span_type(fusion_model_batch_ext *, int32_t, fusion_model_pool_span_type) { return false; }

fusion_model_token fusion_model_vocab_bos(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_eos(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_sep(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_mask(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_fim_pre(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_fim_suf(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_fim_mid(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_fim_pad(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_fim_rep(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
fusion_model_token fusion_model_vocab_fim_sep(const fusion_model_vocab *) { return FUSION_MODEL_TOKEN_NULL; }
const char * fusion_model_vocab_get_text(const fusion_model_vocab *, fusion_model_token) { return ""; }
fusion_model_token_attr fusion_model_vocab_get_attr(const fusion_model_vocab *, fusion_model_token) { return FUSION_MODEL_TOKEN_ATTR_UNDEFINED; }
bool fusion_model_vocab_is_control(const fusion_model_vocab *, fusion_model_token) { return false; }
bool fusion_model_vocab_is_eog(const fusion_model_vocab *, fusion_model_token) { return false; }
int32_t fusion_model_vocab_n_tokens(const fusion_model_vocab *) { return 0; }
enum fusion_model_vocab_type fusion_model_vocab_type(const fusion_model_vocab *) { return FUSION_MODEL_VOCAB_TYPE_NONE; }
bool fusion_model_vocab_get_add_bos(const fusion_model_vocab *) { return false; }
bool fusion_model_vocab_get_add_eos(const fusion_model_vocab *) { return false; }
bool fusion_model_vocab_get_add_sep(const fusion_model_vocab *) { return false; }

const fusion_model_vocab * fusion_model_model_get_vocab(const fusion_model *) { return nullptr; }
int32_t fusion_model_model_n_ctx_train(const fusion_model *) { return 0; }
int32_t fusion_model_model_n_embd(const fusion_model *) { return 0; }
int32_t fusion_model_model_n_embd_inp(const fusion_model *) { return 0; }
int32_t fusion_model_model_n_embd_out(const fusion_model *) { return 0; }
uint64_t fusion_model_model_n_params(const fusion_model *) { return 0; }
uint32_t fusion_model_model_n_cls_out(const fusion_model *) { return 0; }
int32_t fusion_model_model_n_swa(const fusion_model *) { return 0; }
uint64_t fusion_model_model_size(const fusion_model *) { return 0; }
fusion_model_ftype fusion_model_model_ftype(const fusion_model *) { return FUSION_MODEL_FTYPE_ALL_F32; }

const char * fusion_model_ftype_name(fusion_model_ftype ftype) {
    switch (ftype) {
        case FUSION_MODEL_FTYPE_ALL_F32:   return "allF32";
        case FUSION_MODEL_FTYPE_MOSTLY_F16: return "mostlyF16";
        case FUSION_MODEL_FTYPE_MOSTLY_Q4_0: return "mostlyQ4_0";
        case FUSION_MODEL_FTYPE_MOSTLY_Q4_1: return "mostlyQ4_1";
        case FUSION_MODEL_FTYPE_MOSTLY_Q5_0: return "mostlyQ5_0";
        case FUSION_MODEL_FTYPE_MOSTLY_Q5_1: return "mostlyQ5_1";
        case FUSION_MODEL_FTYPE_MOSTLY_Q8_0: return "mostlyQ8_0";
        default:                            return "unknown";
    }
}

bool fusion_model_model_is_hybrid(const fusion_model *) { return false; }
bool fusion_model_model_is_recurrent(const fusion_model *) { return false; }
int32_t fusion_model_model_meta_count(const fusion_model *) { return 0; }
int32_t fusion_model_model_meta_key_by_index(const fusion_model *, int32_t, char * buf, size_t buf_size) {
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return 0;
}
int32_t fusion_model_model_meta_val_str(const fusion_model *, const char *, char * buf, size_t buf_size) {
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return 0;
}
int32_t fusion_model_model_meta_val_str_by_index(const fusion_model *, int32_t, char * buf, size_t buf_size) {
    if (buf != nullptr && buf_size > 0) {
        buf[0] = '\0';
    }
    return 0;
}
const char * fusion_model_model_chat_template(const fusion_model *, const char *) { return ""; }
const char * fusion_model_model_decision_label(const fusion_model *, uint32_t) { return nullptr; }

bool fusion_model_memory_seq_rm(fusion_model_memory_t, fusion_model_seq_id, fusion_model_pos, fusion_model_pos) { return false; }
void fusion_model_memory_seq_add(fusion_model_memory_t, fusion_model_seq_id, fusion_model_pos, fusion_model_pos, fusion_model_pos) {}
fusion_model_pos fusion_model_memory_seq_pos_min(fusion_model_memory_t, fusion_model_seq_id) { return -1; }
fusion_model_pos fusion_model_memory_seq_pos_max(fusion_model_memory_t, fusion_model_seq_id) { return -1; }
bool fusion_model_memory_can_shift(fusion_model_memory_t) { return false; }

size_t fusion_model_state_seq_get_data_ext(fusion_model_context *, uint8_t *, size_t, fusion_model_seq_id, fusion_model_state_seq_flags) { return 0; }
size_t fusion_model_state_seq_get_size_ext(fusion_model_context *, fusion_model_seq_id, fusion_model_state_seq_flags) { return 0; }
size_t fusion_model_state_seq_set_data_ext(fusion_model_context *, const uint8_t *, size_t, fusion_model_seq_id, fusion_model_state_seq_flags) { return 0; }
size_t fusion_model_state_seq_load_file(fusion_model_context *, const char *, fusion_model_seq_id, fusion_model_token *, size_t, size_t * n_token_count_out) {
    if (n_token_count_out) {
        *n_token_count_out = 0;
    }
    return 0;
}
size_t fusion_model_state_seq_save_file(fusion_model_context *, const char *, fusion_model_seq_id, const fusion_model_token *, size_t) { return 0; }

const fusion_model_token * fusion_model_adapter_get_alora_invocation_tokens(const fusion_model_adapter_lora *) { return nullptr; }
uint64_t fusion_model_adapter_get_alora_n_invocation_tokens(const fusion_model_adapter_lora *) { return 0; }
