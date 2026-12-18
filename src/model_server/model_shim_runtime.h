#pragma once

// FUSION-SERVER-RUNTIME: the model-runtime surface consumed by the model
// server (opaque model/context/vocab/memory types, batch/token data, and
// the fusion_model_* query/decode functions).
//
// Generation wiring (slice/server-generation + slice/server-loader):
// this surface is backed by a real model runtime with two containers.
// fusion_model_load_tiny() (legacy entry name) dispatches on magic to
// the FTINY001 tiny loader (layout documented above the loader
// declaration) or to fusion_model_load_gguf(), the general GGUF text
// loader: wire-reader parse (src/adapters/src/model_wire.cpp), arch
// resolution through the catalog/registry, quant::Vocab built from
// GGUF tokenizer metadata, tensor payloads decoded to F32/I32 at load,
// and the landed arch builder's graph recorded single-position
// (n_tokens=1) per context. fusion_model_process() executes the
// recorded graph on quant::FusionExecutor (src/model/arch_executor.cpp)
// for each output token, feeds the resulting logits into the seam
// context through fusion_context_set_logits()
// (include/context/fusion_context.h, defined in
// src/common/fusion_core_seam_bindings.cpp), and the vocab queries are
// served by quant::Vocab (src/tokenizer/vocab.cpp) wrapped for the seam
// ops tables. Unsupported containers/archs/tokenizer types/tensor wire
// types fail loudly by name in the loader (see
// docs/fusion-model-server-generation.md for scope and blockers).
// Signatures mirror the pinned upstream runtime header at 4f96610.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

// ---- tensor-library basics (fusion_tensor_*) ----

#define FUSION_TENSOR_ASSERT(x) \
    do { \
        if (!(x)) { \
            std::fprintf(stderr, "fusion_tensor assertion failed: %s:%d: %s\n", __FILE__, __LINE__, #x); \
            std::abort(); \
        } \
    } while (0)

#define FUSION_TENSOR_ABORT(...) \
    do { \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        std::abort(); \
    } while (0)

#define FUSION_TENSOR_UNUSED(x) ((void) (x))

#define FUSION_TENSOR_MAX_N_THREADS 64
#define FUSION_TENSOR_MROPE_SECTIONS 4

int64_t fusion_tensor_time_us();
int64_t fusion_tensor_time_ms();

enum fusion_tensor_type {
    FUSION_TENSOR_TYPE_F32     = 0,
    FUSION_TENSOR_TYPE_F16     = 1,
    FUSION_TENSOR_TYPE_Q4_0    = 2,
    FUSION_TENSOR_TYPE_Q4_1    = 3,
    FUSION_TENSOR_TYPE_Q5_0    = 4,
    FUSION_TENSOR_TYPE_Q5_1    = 5,
    FUSION_TENSOR_TYPE_Q8_0    = 6,
    FUSION_TENSOR_TYPE_Q8_1    = 7,
    FUSION_TENSOR_TYPE_Q2_K    = 8,
    FUSION_TENSOR_TYPE_Q3_K    = 9,
    FUSION_TENSOR_TYPE_Q4_K    = 10,
    FUSION_TENSOR_TYPE_Q5_K    = 11,
    FUSION_TENSOR_TYPE_Q6_K    = 12,
    FUSION_TENSOR_TYPE_IQ2_XXS = 13,
    FUSION_TENSOR_TYPE_IQ2_XS  = 14,
    FUSION_TENSOR_TYPE_IQ3_XXS = 15,
    FUSION_TENSOR_TYPE_IQ1_S   = 16,
    FUSION_TENSOR_TYPE_IQ4_NL  = 17,
    FUSION_TENSOR_TYPE_IQ3_S   = 18,
    FUSION_TENSOR_TYPE_IQ2_S   = 19,
    FUSION_TENSOR_TYPE_IQ4_XS  = 20,
    FUSION_TENSOR_TYPE_I8      = 21,
    FUSION_TENSOR_TYPE_I16     = 22,
    FUSION_TENSOR_TYPE_I32     = 23,
    FUSION_TENSOR_TYPE_I64     = 24,
    FUSION_TENSOR_TYPE_F64     = 25,
    FUSION_TENSOR_TYPE_IQ1_M   = 26,
    FUSION_TENSOR_TYPE_BF16    = 27,
    FUSION_TENSOR_TYPE_COUNT,
};

struct fusion_tensor_backend_dev;
using fusion_tensor_backend_dev_t = fusion_tensor_backend_dev *;
struct fusion_tensor_backend_buffer_type;
using fusion_tensor_backend_buffer_type_t = fusion_tensor_backend_buffer_type *;
struct fusion_tensor_backend_buffer;
using fusion_tensor_backend_buffer_t = fusion_tensor_backend_buffer *;
struct fusion_tensor;
using fusion_tensor_backend_sched_eval_callback = bool (*)(bool, void *, bool, void *);

enum fusion_tensor_numa_strategy {
    FUSION_TENSOR_NUMA_STRATEGY_DISABLED = 0,
    FUSION_TENSOR_NUMA_STRATEGY_DISTRIBUTE = 1,
    FUSION_TENSOR_NUMA_STRATEGY_ISOLATE = 2,
};

enum fusion_tensor_sched_priority {
    FUSION_TENSOR_SCHED_PRIO_NORMAL = 0,
    FUSION_TENSOR_SCHED_PRIO_LOW = 1,
    FUSION_TENSOR_SCHED_PRIO_MEDIUM = 2,
    FUSION_TENSOR_SCHED_PRIO_HIGH = 3,
    FUSION_TENSOR_SCHED_PRIO_REALTIME = 4,
};

size_t fusion_tensor_backend_dev_count();
fusion_tensor_backend_dev_t fusion_tensor_backend_dev_get(size_t index);
const char * fusion_tensor_backend_dev_name(fusion_tensor_backend_dev_t dev);

// ---- model runtime basics (fusion_model_*) ----

using fusion_model_token = int32_t;
using fusion_model_pos = int32_t;
using fusion_model_seq_id = int32_t;
using fusion_model_tokens = std::vector<fusion_model_token>;

static constexpr fusion_model_token FUSION_MODEL_TOKEN_NULL = -1;

#define FUSION_MODEL_DRY_MAX_SEQ_BREAKERS 64
static constexpr uint32_t FUSION_MODEL_DEFAULT_SEED = 0xFFFFFFFFu;

struct fusion_model;
struct fusion_model_context;
struct fusion_model_vocab;
struct fusion_model_sampler;
// Seam-side twin types (include/fusion/common/fusion_core_seam.h and
// include/context/fusion_context.h). Forward-declared here so server
// translation units that only need the accessors below do not have to
// include the seam headers; the layouts are owned by src/common.
struct fusion_context;
struct fusion_vocab;
struct fusion_model_adapter_lora {
    // Minimal LoRA adapter reference: `path` names a GGUF or (minimal)
    // safetensors adapter file carrying per-target `<target>.lora_a`
    // (rank x in) / `<target>.lora_b` (out x rank) F32 matrices;
    // `scale` multiplies the merged contribution W' = W + scale * B@A.
    std::string path;
    float scale = 1.0f;
};
struct fusion_model_memory;
using fusion_model_memory_t = fusion_model_memory *;

struct fusion_model_batch_ext {
    int32_t n_tokens = 0;
    fusion_model_token * token = nullptr;
    float * embd = nullptr;
    fusion_model_pos * pos = nullptr;
    int32_t * n_seq_id = nullptr;
    fusion_model_seq_id ** seq_id = nullptr;
    int8_t * logits = nullptr;

    // Owned backing stores. fusion_common_batch::get_sub_batch() renders
    // the token/pos/logits/seq arrays into these and repoints the raw
    // fields above at them; the raw pointers are invalidated by the next
    // render, never by unrelated mutation while a batch is being decoded.
    std::vector<fusion_model_token> token_store;
    std::vector<float> embd_store; // rendered per-position embd rows (n_embd each) when present
    std::vector<fusion_model_pos> pos_store;
    std::vector<int8_t> logits_store;
    std::vector<int32_t> n_seq_id_store;
    std::vector<fusion_model_seq_id> seq_id_flat_store;
    std::vector<fusion_model_seq_id *> seq_id_ptr_store;
    // Per-position span/scope annotations written through the
    // fusion_model_batch_ext_set_* setters below.
    std::vector<int32_t> attn_scope_store;
    std::vector<int32_t> pool_span_store;
};
struct fusion_model_batch_ext_deleter {
    void operator()(fusion_model_batch_ext * val);
};
using fusion_model_batch_ext_ptr = std::unique_ptr<fusion_model_batch_ext, fusion_model_batch_ext_deleter>;

struct fusion_model_batch {
    int32_t n_tokens = 0;
    fusion_model_token * token = nullptr;
    float * embd = nullptr;
    fusion_model_pos * pos = nullptr;
    int32_t * n_seq_id = nullptr;
    fusion_model_seq_id ** seq_id = nullptr;
    int8_t * logits = nullptr;
};

struct fusion_model_token_data {
    fusion_model_token id = 0;
    float logit = 0.0f;
    float p = 0.0f;
};

struct fusion_model_token_data_array {
    fusion_model_token_data * data = nullptr;
    size_t size = 0;
    int64_t selected = -1;
    bool sorted = false;
};

struct fusion_model_logit_bias {
    fusion_model_token token = 0;
    float bias = 0.0f;
};

struct fusion_model_embd {
    const float * data = nullptr;
    size_t n_rows = 0;
    size_t n_embd = 0;
};

struct fusion_model_perf_context_data {
    double t_start_ms = 0.0;
    double t_load_ms = 0.0;
    double t_p_eval_ms = 0.0;
    double t_eval_ms = 0.0;
    int32_t n_p_eval = 0;
    int32_t n_eval = 0;
    int32_t n_reused = 0;
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;
};

struct fusion_model_memory_breakdown_data {
    size_t model = 0;
    size_t context = 0;
    size_t compute = 0;
    size_t total() const { return model + context + compute; }
};
using fusion_model_memory_breakdown = std::map<fusion_tensor_backend_buffer_type_t, fusion_model_memory_breakdown_data>;

enum fusion_model_vocab_type {
    FUSION_MODEL_VOCAB_TYPE_NONE = 0,
    FUSION_MODEL_VOCAB_TYPE_SPM = 1,
    FUSION_MODEL_VOCAB_TYPE_BPE = 2,
    FUSION_MODEL_VOCAB_TYPE_WPM = 3,
    FUSION_MODEL_VOCAB_TYPE_UGM = 4,
    FUSION_MODEL_VOCAB_TYPE_RWKV = 5,
    FUSION_MODEL_VOCAB_TYPE_PLAMO2 = 6,
    FUSION_MODEL_VOCAB_TYPE_TEST = 7,
    FUSION_MODEL_VOCAB_TYPE_PLAMO3 = 8,
};

enum fusion_model_token_attr {
    FUSION_MODEL_TOKEN_ATTR_UNDEFINED = 0,
    FUSION_MODEL_TOKEN_ATTR_UNKNOWN = 1 << 0,
    FUSION_MODEL_TOKEN_ATTR_UNUSED = 1 << 1,
    FUSION_MODEL_TOKEN_ATTR_NORMAL = 1 << 2,
    FUSION_MODEL_TOKEN_ATTR_CONTROL = 1 << 3,
    FUSION_MODEL_TOKEN_ATTR_USER_DEFINED = 1 << 4,
    FUSION_MODEL_TOKEN_ATTR_BYTE = 1 << 5,
    FUSION_MODEL_TOKEN_ATTR_NORMALIZED = 1 << 6,
    FUSION_MODEL_TOKEN_ATTR_LSTRIP = 1 << 7,
    FUSION_MODEL_TOKEN_ATTR_RSTRIP = 1 << 8,
    FUSION_MODEL_TOKEN_ATTR_SINGLE_WORD = 1 << 9,
};

enum fusion_model_ftype {
    FUSION_MODEL_FTYPE_ALL_F32 = 0,
    FUSION_MODEL_FTYPE_MOSTLY_F16 = 1,
    FUSION_MODEL_FTYPE_MOSTLY_Q4_0 = 2,
    FUSION_MODEL_FTYPE_MOSTLY_Q4_1 = 3,
    FUSION_MODEL_FTYPE_MOSTLY_Q5_0 = 8,
    FUSION_MODEL_FTYPE_MOSTLY_Q5_1 = 9,
    FUSION_MODEL_FTYPE_MOSTLY_Q8_0 = 7,
};

enum fusion_model_pooling_type {
    FUSION_MODEL_POOLING_TYPE_UNSPECIFIED = -1,
    FUSION_MODEL_POOLING_TYPE_NONE = 0,
    FUSION_MODEL_POOLING_TYPE_MEAN = 1,
    FUSION_MODEL_POOLING_TYPE_CLS = 2,
    FUSION_MODEL_POOLING_TYPE_LAST = 3,
    FUSION_MODEL_POOLING_TYPE_RANK = 4,
};

enum fusion_model_split_mode {
    FUSION_MODEL_SPLIT_MODE_NONE = 0,
    FUSION_MODEL_SPLIT_MODE_LAYER = 1,
    FUSION_MODEL_SPLIT_MODE_ROW = 2,
    FUSION_MODEL_SPLIT_MODE_TENSOR = 3,
};

enum fusion_model_load_mode {
    FUSION_MODEL_LOAD_MODE_AUTO = -1,
    FUSION_MODEL_LOAD_MODE_NONE = 0,
    FUSION_MODEL_LOAD_MODE_MMAP = 1,
    FUSION_MODEL_LOAD_MODE_MLOCK = 2,
    FUSION_MODEL_LOAD_MODE_MMAP_MLOCK = 3,
    FUSION_MODEL_LOAD_MODE_DIO = 4,
};

enum fusion_model_lazy_mode {
    FUSION_MODEL_LAZY_MODE_OFF = 0,
    FUSION_MODEL_LAZY_MODE_AUTO = 1,
    FUSION_MODEL_LAZY_MODE_ON = 2,
};

enum fusion_model_rope_scaling_type {
    FUSION_MODEL_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
    FUSION_MODEL_ROPE_SCALING_TYPE_NONE = 0,
    FUSION_MODEL_ROPE_SCALING_TYPE_LINEAR = 1,
    FUSION_MODEL_ROPE_SCALING_TYPE_YARN = 2,
    FUSION_MODEL_ROPE_SCALING_TYPE_LONGROPE = 3,
};

enum fusion_model_attention_type {
    FUSION_MODEL_ATTENTION_TYPE_UNSPECIFIED = -1,
    FUSION_MODEL_ATTENTION_TYPE_CAUSAL = 0,
    FUSION_MODEL_ATTENTION_TYPE_NON_CAUSAL = 1,
};

enum fusion_model_flash_attn_type {
    FUSION_MODEL_FLASH_ATTN_TYPE_AUTO = -1,
    FUSION_MODEL_FLASH_ATTN_TYPE_DISABLED = 0,
    FUSION_MODEL_FLASH_ATTN_TYPE_ENABLED = 1,
};

enum fusion_model_pool_span_type {
    FUSION_MODEL_POOL_SPAN_TYPE_DEFAULT = 0,
    FUSION_MODEL_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL = 1,
    FUSION_MODEL_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    FUSION_MODEL_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE = 3,
    FUSION_MODEL_POOL_SPAN_TYPE_DECISION_OPTION = 4,
};

enum fusion_model_process_type {
    FUSION_MODEL_PROCESS_TYPE_DECODE = 0,
    FUSION_MODEL_PROCESS_TYPE_ENCODE = 1,
};

using fusion_model_state_seq_flags = uint32_t;
static constexpr fusion_model_state_seq_flags FUSION_MODEL_STATE_SEQ_FLAGS_NONE = 0;
static constexpr fusion_model_state_seq_flags FUSION_MODEL_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1u << 0;

using fusion_model_progress_callback = bool (*)(float progress, void * user_data);

struct fusion_model_model_tensor_buft_override {
    const char * pattern = nullptr;
    fusion_tensor_backend_buffer_type_t buft = nullptr;
};

enum fusion_model_kv_override_type {
    FUSION_MODEL_KV_OVERRIDE_TYPE_INT,
    FUSION_MODEL_KV_OVERRIDE_TYPE_FLOAT,
    FUSION_MODEL_KV_OVERRIDE_TYPE_BOOL,
    FUSION_MODEL_KV_OVERRIDE_TYPE_STR,
};

struct fusion_model_model_kv_override {
    const char * key = nullptr;
    fusion_model_kv_override_type tag = FUSION_MODEL_KV_OVERRIDE_TYPE_INT;
    int64_t value_i64 = 0;
    double value_f64 = 0.0;
    bool value_bool = false;
    const char * value_str = nullptr;
};

// ---- tiny-model lifecycle (real loader + context factory) ----
//
// FTINY001 container (all integers/floats little-endian, as written by
// tests/model_server_generation_smoke.py):
//   char[8]  magic "FTINY001"
//   uint32   n_vocab, n_embd, n_ctx_train
//   uint32   bos_id, eos_id, eot_id (0xFFFFFFFF = none)
//   float    norm_eps, logits_scale
//   per token: uint32 text_len, text bytes, uint32 attr_bits
//   float[n_vocab * n_embd] tok_embd (row per token)
//   float[n_vocab * n_embd] out_w    (row per output token)
// The recorded tiny graph is: x = tok_embd[last_token];
// y = mul_mat(out_w, x); z = rms_norm(y, norm_eps);
// logits = scale(silu(z), logits_scale). It is executed by
// quant::FusionExecutor, whose unsupported ops fail loudly by name.
//
// GGUF text containers (magic "GGUF", versions 2/3) load through
// fusion_model_load_gguf(): metadata + tensor table via the landed
// wire reader, arch resolved via the arch catalog (unsupported archs
// fail with registry status/wave/test-tag), vocab via
// quant::Vocab::from_metadata (unsupported tokenizer models /
// pre-tokenizer families fail by name), payloads decoded to F32/I32
// through quant::dequantize_wire_tensor (its layout-table kernels
// cover F32/F16/BF16/I32/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K/Q6_K and
// the MXFP4/NVFP4/F8_E4M3 family; anything else fails by tensor name
// + wire type code). Decode is
// single-position: the recorded graph has no KV-cache inputs, so
// attention in one run sees only the current token (rope receives the
// absolute position); multi-sequence batches fail loudly by name.
fusion_model * fusion_model_load_tiny(const char * path, std::string * error);
fusion_model * fusion_model_load_gguf(const char * path, std::string * error);
// Native .quant containers (magic "QUA1"): accepted with EITHER the
// FQM1 metadata envelope in the config blob (arch/tokenizer KV +
// per-tensor wire dims, tensors via quant::QuantReader) OR a
// converter-written QW01 wire section (read_model_wire_file QUA1
// sniff -> ModelWireFile via the GGUF arch path). Bare flat .quant
// files carrying neither section fail loudly naming both.
fusion_model * fusion_model_load_quant(const char * path, std::string * error);
fusion_model_context * fusion_model_create_context(fusion_model * model, uint32_t n_ctx_total,
                                                   uint32_t n_ctx_seq, uint32_t n_batch, uint32_t n_ubatch);
void fusion_model_destroy(fusion_model * model);
void fusion_model_context_destroy(fusion_model_context * ctx);
// Seam bridges used by the sampling/common shims.
fusion_context * fusion_model_context_seam(fusion_model_context * ctx);
const fusion_vocab * fusion_model_vocab_seam(const fusion_model_vocab * vocab);
void fusion_model_context_record_sampled(fusion_model_context * ctx, int32_t idx, fusion_model_token token);
fusion_model_token fusion_model_context_sampled_at(const fusion_model_context * ctx, int32_t idx);
// Header-only peek for router listings (legacy name kept): true when
// path is an FTINY001 file whose header parsed, or a GGUF file whose
// KV section parsed; n_ctx_train_out receives the stored/probed value.
// When non-null, arch_wire_out receives general.architecture and
// has_chat_tmpl_out receives whether tokenizer.chat_template is present
// (GGUF KV section, .quant FQM1 envelope or QW01 wire section;
// FTINY reports false/empty). has_vision_out/has_audio_out receive the
// clip.has_vision_encoder/clip.has_audio_encoder bool metadata when
// present (same containers; absent keys read false — accurate default).
bool fusion_model_tiny_peek_info(const char * path, uint32_t * n_ctx_train_out,
                                 std::string * arch_wire_out = nullptr, bool * has_chat_tmpl_out = nullptr,
                                 bool * has_vision_out = nullptr, bool * has_audio_out = nullptr);

// ---- runtime functions ----

void fusion_model_backend_init();
void fusion_model_backend_free();
void fusion_model_numa_init(fusion_tensor_numa_strategy numa);
size_t fusion_model_max_devices();

int32_t fusion_model_decode(fusion_model_context * ctx, fusion_model_batch batch);
int32_t fusion_model_process(fusion_model_context * ctx, fusion_model_process_type type, fusion_model_batch_ext * batch);
void fusion_model_synchronize(fusion_model_context * ctx);

uint32_t fusion_model_n_ctx(const fusion_model_context * ctx);
uint32_t fusion_model_n_ctx_seq(const fusion_model_context * ctx);
uint32_t fusion_model_n_batch(const fusion_model_context * ctx);
uint32_t fusion_model_n_ubatch(const fusion_model_context * ctx);
uint32_t fusion_model_n_rs_seq(const fusion_model_context * ctx);
const fusion_model * fusion_model_get_model(const fusion_model_context * ctx);
// Load path of the model file ("" when unknown); used by the MTMD
// shim boundary to construct the real-lib text model.
const char * fusion_model_model_path(const fusion_model * model);
float * fusion_model_get_logits_ith(fusion_model_context * ctx, int32_t i);
float * fusion_model_get_embeddings_ith(fusion_model_context * ctx, int32_t i);
float * fusion_model_get_embeddings_seq(fusion_model_context * ctx, fusion_model_seq_id seq_id);
float * fusion_model_get_embeddings_pool_span(fusion_model_context * ctx, int32_t span);
fusion_model_token * fusion_model_get_sampled_candidates_ith(fusion_model_context * ctx, int32_t i);
uint32_t fusion_model_get_sampled_logits_count_ith(fusion_model_context * ctx, int32_t i);
void fusion_model_set_embeddings(fusion_model_context * ctx, bool embeddings);
bool fusion_model_set_sampler(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_sampler * smpl);
bool fusion_model_get_causal_attn(const fusion_model_context * ctx);
// ADAPT-L3-POOLING: the pinned upstream getter shares its name with the enum
// type; the Fusion shim spells it fusion_model_get_pooling_type.
fusion_model_pooling_type fusion_model_get_pooling_type(const fusion_model_context * ctx);
// Returns the number of chars/bytes written (or required when text is null or
// text_len_max <= 0); returns INT32_MIN when the detokenized size exceeds the
// int32_t limit (oversized token pieces), and -1 on invalid arguments.
int32_t fusion_model_detokenize(const fusion_model_vocab * vocab, const fusion_model_token * tokens, int32_t n_tokens,
                                char * text, int32_t text_len_max, bool remove_special, bool unparse_special);
fusion_model_perf_context_data fusion_model_perf_context(const fusion_model_context * ctx);
fusion_model_memory_t fusion_model_get_memory(const fusion_model_context * ctx);
fusion_model_memory_breakdown fusion_model_get_memory_breakdown(const fusion_model_context * ctx);

bool fusion_model_batch_ext_set_attn_scope(fusion_model_batch_ext * batch, int32_t idx, int32_t scope);
bool fusion_model_batch_ext_set_pool_span(fusion_model_batch_ext * batch, int32_t idx, int32_t span);
bool fusion_model_batch_ext_set_pool_span_type(fusion_model_batch_ext * batch, int32_t span, fusion_model_pool_span_type type);

fusion_model_token fusion_model_vocab_bos(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_eos(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_sep(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_mask(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_fim_pre(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_fim_suf(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_fim_mid(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_fim_pad(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_fim_rep(const fusion_model_vocab * vocab);
fusion_model_token fusion_model_vocab_fim_sep(const fusion_model_vocab * vocab);
const char * fusion_model_vocab_get_text(const fusion_model_vocab * vocab, fusion_model_token token);
fusion_model_token_attr fusion_model_vocab_get_attr(const fusion_model_vocab * vocab, fusion_model_token token);
bool fusion_model_vocab_is_control(const fusion_model_vocab * vocab, fusion_model_token token);
bool fusion_model_vocab_is_eog(const fusion_model_vocab * vocab, fusion_model_token token);
int32_t fusion_model_vocab_n_tokens(const fusion_model_vocab * vocab);
enum fusion_model_vocab_type fusion_model_vocab_type(const fusion_model_vocab * vocab);
bool fusion_model_vocab_get_add_bos(const fusion_model_vocab * vocab);
bool fusion_model_vocab_get_add_eos(const fusion_model_vocab * vocab);
bool fusion_model_vocab_get_add_sep(const fusion_model_vocab * vocab);

const fusion_model_vocab * fusion_model_model_get_vocab(const fusion_model * model);
int32_t fusion_model_model_n_ctx_train(const fusion_model * model);
int32_t fusion_model_model_n_embd(const fusion_model * model);
int32_t fusion_model_model_n_embd_inp(const fusion_model * model);
int32_t fusion_model_model_n_embd_out(const fusion_model * model);
uint64_t fusion_model_model_n_params(const fusion_model * model);
uint32_t fusion_model_model_n_cls_out(const fusion_model * model);
int32_t fusion_model_model_n_swa(const fusion_model * model);
uint64_t fusion_model_model_size(const fusion_model * model);
fusion_model_ftype fusion_model_model_ftype(const fusion_model * model);
const char * fusion_model_ftype_name(fusion_model_ftype ftype);
bool fusion_model_model_is_hybrid(const fusion_model * model);
bool fusion_model_model_is_recurrent(const fusion_model * model);
int32_t fusion_model_model_meta_count(const fusion_model * model);
int32_t fusion_model_model_meta_key_by_index(const fusion_model * model, int32_t i, char * buf, size_t buf_size);
int32_t fusion_model_model_meta_val_str(const fusion_model * model, const char * key, char * buf, size_t buf_size);
int32_t fusion_model_model_meta_val_str_by_index(const fusion_model * model, int32_t i, char * buf, size_t buf_size);
const char * fusion_model_model_chat_template(const fusion_model * model, const char * name);
const char * fusion_model_model_decision_label(const fusion_model * model, uint32_t i);

bool fusion_model_memory_seq_rm(fusion_model_memory_t mem, fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1);
void fusion_model_memory_seq_add(fusion_model_memory_t mem, fusion_model_seq_id seq_id, fusion_model_pos p0, fusion_model_pos p1, fusion_model_pos delta);
bool fusion_model_memory_seq_cp(fusion_model_memory_t mem, fusion_model_seq_id seq_id_src, fusion_model_seq_id seq_id_dst, fusion_model_pos p0, fusion_model_pos p1);
fusion_model_pos fusion_model_memory_seq_pos_min(fusion_model_memory_t mem, fusion_model_seq_id seq_id);
fusion_model_pos fusion_model_memory_seq_pos_max(fusion_model_memory_t mem, fusion_model_seq_id seq_id);
bool fusion_model_memory_can_shift(fusion_model_memory_t mem);

// LoRA adapters (slice/runtime-blockers): replace any currently applied
// adapters with `adapters` (empty clears). Per-context patched weight
// copies implement W' = W + scale * B@A; adapters accumulate across
// listed adapters on the original base weights. Clears per-seq KV /
// recurrent state on any adapter change. Returns false with *error
// (when non-null) on unreadable/unsupported adapters, unknown targets,
// shape mismatches, or non-F32 payloads; nothing is applied then.
bool fusion_model_set_lora_adapters(fusion_model_context * ctx, const std::vector<fusion_model_adapter_lora> & adapters,
                                   std::string * error = nullptr);
// True when per-context LoRA patched weights are currently applied.
bool fusion_model_context_has_lora_patched(const fusion_model_context * ctx);

size_t fusion_model_state_seq_get_data_ext(fusion_model_context * ctx, uint8_t * dst, size_t size, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags);
size_t fusion_model_state_seq_get_size_ext(fusion_model_context * ctx, fusion_model_seq_id seq_id, fusion_model_state_seq_flags flags);
size_t fusion_model_state_seq_set_data_ext(fusion_model_context * ctx, const uint8_t * src, size_t size, fusion_model_seq_id dest_seq_id, fusion_model_state_seq_flags flags);
size_t fusion_model_state_seq_load_file(fusion_model_context * ctx, const char * filepath, fusion_model_seq_id dest_seq_id, fusion_model_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out);
size_t fusion_model_state_seq_save_file(fusion_model_context * ctx, const char * filepath, fusion_model_seq_id seq_id, const fusion_model_token * tokens, size_t n_token_count);

const fusion_model_token * fusion_model_adapter_get_alora_invocation_tokens(const fusion_model_adapter_lora * adapter);
uint64_t fusion_model_adapter_get_alora_n_invocation_tokens(const fusion_model_adapter_lora * adapter);
