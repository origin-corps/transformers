// Adapted from the pinned upstream model-server sources (tools/server/server-common.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_shim_common.h"
#include "model_shim_log.h"
#include "model_shim_runtime.h"
#include "model_shim_chat.h"
#include "model_shim_mtmd.h"
#include "model_shim_mtmd.h"
#include "model_shim_misc.h"

#include "model_shim_json.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <mutex>
#include <thread>
#include <queue>
#include <string>
#include <vector>

using fusion_server_json = fusion_common_json;

#define FUSION_SLT_DBG(slot, fmt, ...) FUSION_LOG_DBG("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define FUSION_SLT_TRC(slot, fmt, ...) FUSION_LOG_TRC("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define FUSION_SLT_INF(slot, fmt, ...) FUSION_LOG_INF("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define FUSION_SLT_WRN(slot, fmt, ...) FUSION_LOG_WRN("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define FUSION_SLT_ERR(slot, fmt, ...) FUSION_LOG_ERR("slot %12.*s: id %2d | task %d | " fmt, 12, __func__, (slot).id, ((slot).task ? (slot).task->id : -1), __VA_ARGS__)
#define FUSION_SLT_CNT(slot, fmt, ...) FUSION_LOG_CNT(""                                 fmt,                                                                __VA_ARGS__)

#define FUSION_SRV_DBG(fmt, ...) FUSION_LOG_DBG("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define FUSION_SRV_TRC(fmt, ...) FUSION_LOG_TRC("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define FUSION_SRV_INF(fmt, ...) FUSION_LOG_INF("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define FUSION_SRV_WRN(fmt, ...) FUSION_LOG_WRN("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define FUSION_SRV_ERR(fmt, ...) FUSION_LOG_ERR("srv  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define FUSION_SRV_CNT(fmt, ...) FUSION_LOG_CNT(""              fmt,               __VA_ARGS__)

using fusion_server_raw_buffer = std::vector<uint8_t>;

// base64-decodes a request payload (media data URLs / raw strings); throws
// fusion_base64_error on invalid characters. Defined in model_common.cpp.
fusion_server_raw_buffer fusion_server_base64_decode_impl(const std::string & encoded_string);

template <typename T>
static T fusion_server_json_value(const fusion_server_json & body, const std::string & key, const T & default_value) {
    // Fallback null to default value
    if (body.contains(key) && !body.at(key).is_null()) {
        try {
            return body.at(key).get<T>();
        } catch (const fusion_common_json_error & err) {
            FUSION_LOG_WRN("Wrong type supplied for parameter '%s', using default value: %s\n", key.c_str(), err.what());
            return default_value;
        }
    } else {
        return default_value;
    }
}

// https://community.openai.com/t/openai-chat-list-of-error-codes-and-types/357791/11
enum fusion_server_error_type {
    FUSION_SERVER_ERROR_TYPE_INVALID_REQUEST,
    FUSION_SERVER_ERROR_TYPE_AUTHENTICATION,
    FUSION_SERVER_ERROR_TYPE_SERVER,
    FUSION_SERVER_ERROR_TYPE_NOT_FOUND,
    FUSION_SERVER_ERROR_TYPE_PERMISSION,
    FUSION_SERVER_ERROR_TYPE_UNAVAILABLE, // custom error
    FUSION_SERVER_ERROR_TYPE_NOT_SUPPORTED, // custom error
    FUSION_SERVER_ERROR_TYPE_EXCEED_CONTEXT_SIZE, // custom error
};

// thin wrapper around common_grammar_trigger with (de)serialization functions
struct fusion_server_grammar_trigger {
    fusion_common_grammar_trigger value;

    fusion_server_grammar_trigger() = default;
    fusion_server_grammar_trigger(const fusion_common_grammar_trigger & value) : value(value) {}
    fusion_server_grammar_trigger(const fusion_server_json & in) {
        value.type = (fusion_common_grammar_trigger_type) in.at("type").get<int>();
        value.value = in.at("value").get<std::string>();
        if (value.type == FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            value.token = (fusion_model_token) in.at("token").get<int>();
        }
    }

    fusion_server_json fusion_server_to_json() const {
        fusion_server_json out {
            {"type", (int) value.type},
            {"value", value.value},
        };
        if (value.type == FUSION_COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
            out["token"] = (int) value.token;
        }
        return out;
    }
};

fusion_server_json fusion_server_format_error_response(const std::string & message, const enum fusion_server_error_type type);

// path of the running fusion model-server binary, used to spawn siblings. throws on failure
std::filesystem::path fusion_server_get_server_exec_path();

//
// random string / id
//

std::string fusion_server_random_string();
std::string fusion_server_gen_chatcmplid();
std::string fusion_server_gen_tool_call_id();

// use_global = true: random marker shared by the whole process, it changes each time the server restarts
// use_global = false: new random marker on each call, use it when user text must not be able to fake the marker
std::string fusion_server_get_media_marker(bool use_global = true);

//
// audio utils
//

// float samples to signed 16-bit PCM bytes, clamped to [-1, 1]
std::string fusion_server_pcm_f32_to_s16(const float * samples, size_t n);

//
// model output modalities
//

// output modalities for architecture.output_modalities in GET /models
// has_cap_chat: false for a tts-only model, has_cap_tts: the model can generate audio
std::vector<std::string> fusion_server_model_output_modalities(fusion_common_decision_type decision_type, bool has_cap_chat, bool has_cap_tts);
// same, with the decision type read from a loaded model
std::vector<std::string> fusion_server_model_output_modalities(const fusion_model * model, bool has_cap_chat, bool has_cap_tts);

// architecture object of GET /models; shared by the direct server and the router
fusion_server_json fusion_server_model_architecture_json(
        bool inp_image,
        bool inp_audio,
        bool inp_video,
        const std::vector<std::string> & output_modalities);

//
// lora utils
//

// check whether the given lora set has only aloras activated (empty => false)
bool fusion_server_lora_all_alora(const std::vector<fusion_common_adapter_lora_info> & loras);

// if the two sets of loras are different, they require a cache clear unless the
// change is only from aloras to aloras. equal sets never require a clear.
bool fusion_server_lora_should_clear_cache(
        const std::vector<fusion_common_adapter_lora_info> & current,
        const std::vector<fusion_common_adapter_lora_info> & fusion_server_next);

std::map<int, float> fusion_server_parse_lora_request(const fusion_server_json & data);

bool fusion_server_are_lora_equal(
        const std::vector<fusion_common_adapter_lora_info> & l1,
        const std::vector<fusion_common_adapter_lora_info> & l2);

// get the ids of all enabled loras
std::vector<size_t> fusion_server_lora_get_enabled_ids(const std::vector<fusion_common_adapter_lora_info> & loras);

//
// server_tokens
//

/**
 * server_tokens is a helper to manage the input tokens and image for the server.
 * it is made this way to simplify the logic of KV cache management.
 */
struct fusion_server_tokens {
    bool has_mtmd = false;

    static constexpr size_t hash_block_size = 64;

    using fusion_server_prefix_hash = std::array<uint8_t, 32>; // SHA-256

private: // disallow accessing these members directly, risking out-of-sync

    // map a **start** index in tokens to the image chunk
    // note: the order need to be in-sync with tokens
    std::map<size_t, fusion_mtmd::input_chunk_ptr> map_idx_to_media;

    // list of tokens
    //   if the token is FUSION_MODEL_TOKEN_NULL, it indicates that this position is occupied by media chunk
    //   otherwise, it is a normal text token
    // note: a non-text chunk can occupy multiple tokens (aka memory cells) in the token list
    // note(2): for M-RoPE, an image can occupy different number of pos; do not assume 1-to-1 mapping tokens <-> pos
    fusion_model_tokens tokens;

    // for ex. with input of 5 text tokens and 2 images (each image occupies 3 tokens and 2 pos):
    //      [0] [1] [2] [3] [4] [img0] [img0] [img0] [img1] [img1] [img1]
    // idx  0   1   2   3   4   5      6      7      8      9      10
    // pos  0   1   2   3   4   5      5      5      7      7      7
    // map_idx_to_media will contain: {5, img0}, {8, img1}

    // chained hashes: entry k covers the first (k + 1) * hash_block_size tokens
    // set_token() drops the entries after the change, the next append brings them back
    std::vector<fusion_server_prefix_hash> hashes;

    void fusion_server_update_hashes();

public:
    fusion_server_tokens() = default;
    ~fusion_server_tokens() = default;

    // Copyable via deep clone (media chunks are unique_ptr-owned, so a copy
    // clones each chunk; see model_common.cpp). Moves stay defaulted.
    fusion_server_tokens(const fusion_server_tokens & other);
    fusion_server_tokens& operator=(const fusion_server_tokens & other);

    // Allow moving (usually implicitly generated if members are movable)
    fusion_server_tokens(fusion_server_tokens&&) = default;
    fusion_server_tokens& operator=(fusion_server_tokens&&) = default;

    // Allow accessing elements using [] operator
    fusion_model_token operator[](size_t index) { return tokens[index]; }
    const fusion_model_token& operator[](size_t index) const { return tokens[index]; }

    fusion_server_tokens(fusion_mtmd::input_chunks & fusion_mtmd_chunks, bool has_mtmd);
    fusion_server_tokens(const fusion_model_tokens & tokens, bool has_mtmd);

    // for debugging
    std::string str() const;

    // the next position after n_tokens. if n_tokens < 0, return the next position after all tokens.
    fusion_model_pos fusion_server_pos_next(int64_t n_tokens = -1) const;

    // number of tokens with position < max_pos
    size_t fusion_server_size_up_to_pos(fusion_model_pos max_pos) const;

    const fusion_mtmd::input_chunk_ptr & fusion_server_find_chunk(size_t idx) const;

    // find next media chunk after idx
    // returns a pair of pointer to the chunk (nullptr if not found) and its start index in tokens
    std::pair<const fusion_mtmd::input_chunk_ptr *, size_t> fusion_server_find_next_media_chunk(size_t idx) const;

    void push_back(fusion_model_token tok);

    // will create a copy of the chunk if it contains non-text data
    void push_back(const fusion_mtmd_input_chunk * chunk);

    // same as push_back, but media chunks are stored as placeholders (no image/audio data)
    // only use this if the chunk will never be encoded again (e.g. it is already in the KV cache)
    void fusion_server_push_back_placeholder(const fusion_mtmd_input_chunk * chunk);

    // appends server tokens, updates the media map. copies media chunks.
    void push_back(fusion_server_tokens & tokens);

    // for compatibility with context shift and prompt truncation
    void insert(const fusion_model_tokens & inp_tokens);

    // for compatibility with speculative decoding, ctx shift
    const fusion_model_tokens & fusion_server_get_tokens() const;

    fusion_model_tokens fusion_server_get_text_tokens() const;

    // raw token ids incl. FUSION_MODEL_TOKEN_NULL media placeholders;
    // media chunks themselves are not serialized. Valid for has_mtmd and
    // plain-text sequences alike.
    const fusion_model_tokens & fusion_server_get_tokens_raw() const { return tokens; }

    std::vector<char> fusion_server_serialize() const;
    static fusion_server_tokens fusion_server_deserialize(const fusion_model_tokens & packed, bool has_mtmd);

    // for compatibility with speculative decoding
    void fusion_server_set_token(fusion_model_pos pos, fusion_model_token id);

    size_t size() const { return tokens.size(); }

    bool empty() const { return tokens.empty(); }

    void clear() {
        map_idx_to_media.clear();
        tokens.clear();
        hashes.clear();
    }

    void fusion_server_keep_first(size_t n);

    std::string fusion_server_detokenize(const fusion_model_context * ctx, bool special) const;

    size_t fusion_server_get_common_prefix(const fusion_server_tokens & b) const;

    const std::vector<fusion_server_prefix_hash> & fusion_server_get_prefix_hashes() const { return hashes; }

    // lower bound of get_common_prefix(), b is known only by its prefix hashes
    // the result is less than one block plus one media chunk below the exact value
    size_t fusion_server_get_common_prefix_lower(const std::vector<fusion_server_prefix_hash> & b_hashes) const;

    // split the tokens into message spans, skipping over media chunks
    fusion_common_chat_msg_spans fusion_server_find_message_spans(const fusion_common_chat_msg_delimiters & delims) const;

    // check text token IDs and the mapping between media chunks and token ranges
    bool fusion_server_validate(const struct fusion_model_context * ctx) const;

    fusion_server_tokens clone() const;
};


//
// tokenizer and input processing utils
//

bool fusion_server_json_is_array_of_numbers(const fusion_server_json & data);

// is array having BOTH numbers & strings?
bool fusion_server_json_is_array_of_mixed_numbers_strings(const fusion_server_json & data);

// does array have any individual integers/tokens?
bool fusion_server_json_is_array_and_contains_numbers(const fusion_server_json & data);

// get value by path(key1 / key2)
fusion_server_json fusion_server_json_get_nested_values(const std::vector<std::string> & paths, const fusion_server_json & js);

/**
 * this handles 2 cases:
 * - only string, example: "string"
 * - mixed string and tokens, example: [12, 34, "string", 56, 78]
 */
fusion_model_tokens fusion_server_tokenize_mixed(const fusion_model_vocab * vocab, const fusion_server_json & json_prompt, bool add_special, bool parse_special);

// return the last index of character that can form a valid string
// if the last character is potentially cut in half, return the index before the cut
// if validate_utf8(text) == text.size(), then the whole text is valid utf8
size_t fusion_server_validate_utf8(const std::string& text);

// true if the address is publicly routable
bool fusion_server_addr_is_public(const std::string & addr);

// resolve host to an address to connect to; throws if not resolvable or not public (unless allow_private)
std::string fusion_server_resolve_public_addr(const std::string & host, bool allow_private);

// load a media file from an URL (http, file, data) or from raw base64 data
// http(s) URLs must resolve to public addresses unless allow_private_urls
void fusion_server_handle_media(
        std::vector<fusion_server_raw_buffer> & out_files,
        const std::string & url,
        const std::string & media_path,
        bool allow_private_urls = false);

// process mtmd prompt, return the server_tokens containing both text tokens and media chunks
// if is_placeholder is true, the media chunk will be treated as placeholder for counting tokens; the output tokens are not usable for actual inference (e.g. for submitting a task to server_queue)
fusion_server_tokens fusion_server_process_mtmd_prompt(
                                        fusion_mtmd_context * mctx,
                                        const std::string & prompt,
                                        const std::vector<fusion_server_raw_buffer> & files,
                                         const fusion_mtmd_helper_init_opt & init_opt,
                                          bool is_placeholder = false);

// same as process_mtmd_prompt(), but takes the prompt of the chat session
// only the session's media marker is replaced by files, other markers are normal text
fusion_server_tokens fusion_server_process_mtmd_chat_prompt(
        fusion_mtmd_context * mctx,
        const fusion_common_chat_session & session,
        const std::vector<fusion_server_raw_buffer> & files,
        const fusion_mtmd_helper_init_opt & init_opt,
        bool is_placeholder = false);

// decode one media url (http/file/data-uri) into out_files; throws on failure
void fusion_server_handle_media(std::vector<fusion_server_raw_buffer> & out_files, const std::string & url, const std::string & media_path, bool allow_private_urls);

// count the tokens of a chat prompt (placeholder media when mctx is set;
// plain mixed tokenization otherwise) - shared by the count-token endpoints
size_t fusion_server_count_chat_tokens(fusion_mtmd_context * mctx, const fusion_model_vocab * vocab,
                                       const fusion_common_chat_session & session, const fusion_server_json & prompt,
                                       const std::vector<fusion_server_raw_buffer> & files,
                                       const fusion_mtmd_helper_init_opt & init_opt);

/**
 * break the input "prompt" object into multiple prompt if needed, then tokenize them
 * this supports these cases:
 * - "prompt": "string"
 * - "prompt": [12, 34, 56]
 * - "prompt": [12, 34, "string", 56, 78]
 * - "prompt": { "prompt_string": "string", "multimodal_data": [ "base64" ] }
 * and multiple prompts (multi-tasks):
 * - "prompt": ["string1", "string2"]
 * - "prompt": ["string1", [12, 34, 56]]
 * - "prompt": [[12, 34, 56], [78, 90, 12]]
 * - "prompt": [[12, 34, "string", 56, 78], [12, 34, 56], { "prompt_string": "string", "multimodal_data": [ "base64" ]}]
 */
std::vector<fusion_server_tokens> fusion_server_tokenize_input_prompts(
                                        const fusion_model_vocab * vocab,
                                        fusion_mtmd_context * mctx,
                                        const fusion_server_json & json_prompt,
                                        bool add_special,
                                        bool parse_special,
                                        const fusion_mtmd_helper_init_opt & init_opt);

// tokenize a single prompt, see tokenize_input_prompts() for the supported shapes
fusion_server_tokens fusion_server_tokenize_input_subprompt(
                                        const fusion_model_vocab * vocab,
                                        fusion_mtmd_context * mctx,
                                        const fusion_server_json & json_prompt,
                                        bool add_special,
                                        bool parse_special,
                                        const fusion_mtmd_helper_init_opt & init_opt);

//
// OAI utils
//

// global server parameters for chat formatting / parsing
struct fusion_server_chat_params {
    bool use_jinja;
    bool prefill_assistant;
    fusion_common_reasoning_format reasoning_format;
    std::map<std::string, std::string> chat_template_kwargs; // mapping key --> json value
    fusion_common_chat_templates_ptr tmpls;
    bool allow_image;
    bool allow_audio;
    bool allow_video;
    bool enable_thinking = true;
    int  reasoning_budget = -1;
    std::string reasoning_budget_message;
    std::string media_path;
    bool media_allow_private_urls = false;
    bool force_pure_content = false;
    std::string json_schema;
};

// used by /completions endpoint
fusion_server_json fusion_server_oaicompat_completion_params_parse(const fusion_server_json & body);

// used by /chat/completions endpoint
fusion_server_json fusion_server_oaicompat_chat_params_parse(
    const fusion_model_vocab * vocab,
    fusion_server_json & body, /* openai api json semantics */
    const fusion_server_chat_params & opt,
    std::vector<fusion_server_raw_buffer> & out_files,
    fusion_common_chat_session & out_session,
    bool allow_media_marker_parts = false); // only for messages built by the server, never from the request

// used by /embeddings endpoint, content has the same format as a chat message content array
fusion_server_tokens fusion_server_tokenize_oai_content_array(
    const fusion_model_vocab * vocab,
    fusion_mtmd_context * mctx,
    const fusion_server_chat_params & opt,
    fusion_server_json content,
    bool add_special,
    bool parse_special,
    const fusion_mtmd_helper_init_opt & init_opt);

fusion_server_json fusion_server_format_embeddings_response_oaicompat(
    const fusion_server_json & request,
    const std::string & model_name,
    const fusion_server_json & embeddings,
    bool use_base64 = false);

fusion_server_json fusion_server_format_response_rerank(
        const fusion_server_json & request,
        const std::string & model_name,
        const fusion_server_json & ranks,
        bool is_tei_format,
        std::vector<std::string> & texts,
        int top_n);

//
// stats and metrics
//

// shared between server_slot and server_task_result_*
struct fusion_server_slot_stats {
    uint64_t n_prompt_cached    = 0;
    uint64_t n_prompt_processed = 0;
    uint64_t n_gen              = 0;

    // speculative decoding stats
    // note: the per-position breakdown lives in server_slot, it is not needed in a task result
    uint64_t n_draft_tokens      = 0;
    uint64_t n_draft_accepted    = 0;
    uint64_t n_draft_verif_steps = 0;

    // these are absolute timestamps (in us)
    // note: must be signed - they are subtracted before the later ones are set
    int64_t t_start       = 0;
    int64_t t_prompt_last = 0;
    int64_t t_gen_last    = 0;

    // can only move one direction: start -> prompt -> gen
    void fusion_server_update_prompt_start() {
        FUSION_TENSOR_ASSERT(t_start == 0);
        t_start = fusion_tensor_time_us();
    }
    void fusion_server_set_prompt_last(int64_t t_us) {
        FUSION_TENSOR_ASSERT(t_start > 0);
        t_prompt_last = t_us;
    }
    void fusion_server_update_prompt_last() {
        fusion_server_set_prompt_last(fusion_tensor_time_us());
    }
    void fusion_server_update_gen_last() {
        FUSION_TENSOR_ASSERT(t_prompt_last > 0);
        t_gen_last = fusion_tensor_time_us();
    }

    // these are time durations
    int64_t fusion_server_t_elapsed_us() const {
        return fusion_tensor_time_us() - t_start;
    }
    double fusion_server_t_prompt_ms() const {
        if (t_prompt_last == 0) {
            return 0.0; // the prompt is not processed yet
        }
        return (t_prompt_last - t_start) / 1000.0;
    }
    int64_t fusion_server_t_gen_us() const {
        if (t_gen_last == 0) {
            return 0; // the generation is not started yet
        }
        // clamp to 1 us, the first token can land in the same us as t_prompt_last
        return std::max<int64_t>(1, t_gen_last - t_prompt_last);
    }
    double fusion_server_t_gen_ms() const {
        return fusion_server_t_gen_us() / 1000.0;
    }

    // number of decode steps spent on generation
    // the first token is free, it comes from the logits of the last prompt batch
    uint64_t fusion_server_n_gen_steps() const {
        return n_gen > 0 ? n_gen - 1 : 0;
    }

    // other derived metrics
    // note: all of them return 0.0 if the divisor is not known yet
    double fusion_server_t_prompt_per_token_ms() const {
        return n_prompt_processed > 0 ? fusion_server_t_prompt_ms() / n_prompt_processed : 0.0;
    }
    double fusion_server_t_gen_per_token_ms() const {
        return fusion_server_n_gen_steps() > 0 ? fusion_server_t_gen_ms() / fusion_server_n_gen_steps() : 0.0;
    }
    double fusion_server_n_prompt_tps() const {
        const double t_ms = fusion_server_t_prompt_ms();
        return t_ms > 0.0 ? 1e3 / t_ms * n_prompt_processed : 0.0;
    }
    double fusion_server_n_gen_tps() const {
        const double t_ms = fusion_server_t_gen_ms();
        return t_ms > 0.0 ? 1e3 / t_ms * fusion_server_n_gen_steps() : 0.0;
    }

    // false if the slot never started, i.e. the task result carries no stats
    bool fusion_server_is_set() const {
        return t_start > 0;
    }

    fusion_server_json fusion_server_to_json() const;
};

// shared between server_context_impl and server_task_result_*
// unlike server_slot_stats, server_metrics is server-global and cumulative, not tied to a slot
struct fusion_server_metrics {
    int64_t t_start = 0;

    struct fusion_server_bucket {
        uint64_t count = 0; // number of tokens
        uint64_t steps = 0; // number of decode steps,
                            // this excludes first generated token (logits from prompt batch)
        uint64_t time  = 0; // in microseconds

        // the rate uses the decode steps, so that "free" tokens do not inflate it
        double fusion_server_n_per_second() const {
            return time > 0 ? (double) steps / (double) time * 1e6 : 0.0;
        }

        void add(uint64_t n, uint64_t n_steps, uint64_t t_us) {
            count += n;
            steps += n_steps;
            time  += t_us;
        }
    };

    // these are reset by reset_bucket(), only the rate is read from them
    fusion_server_bucket prompt_bucket;
    fusion_server_bucket predict_bucket;

    // metrics below are cumulative since the server started
    fusion_server_bucket prompt; // only processed tokens, cached ones are counted separately below
    fusion_server_bucket predict;

    // tokens reused from the cache need no decode, so they only have a count
    uint64_t n_prompt_cached = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_decode     = 0;
    uint64_t n_busy_slots = 0;

    uint64_t n_draft_tokens      = 0; // Total draft tokens generated
    uint64_t n_draft_accepted    = 0; // Draft tokens actually accepted
    uint64_t n_draft_verif_steps = 0; // Total draft token verification steps by the target model
    std::vector<uint64_t> n_accepted_per_pos; // Accepted tokens per draft position

    void init() {
        t_start = fusion_tensor_time_us();
    }

    void fusion_server_reset_bucket() {
        prompt_bucket  = {};
        predict_bucket = {};
    }

    void fusion_server_add_prompt(uint64_t n_tokens, uint64_t t_us) {
        prompt       .add(n_tokens, n_tokens, t_us);
        prompt_bucket.add(n_tokens, n_tokens, t_us);
    }

    void fusion_server_add_prompt_cached(uint64_t n_tokens) {
        n_prompt_cached += n_tokens;
    }
};

//
// other utils
//

std::vector<fusion_model_token_data> fusion_server_get_token_probabilities(fusion_model_context * ctx, int idx, size_t n_top);

std::string fusion_server_safe_json_to_str(const fusion_server_json & data);

std::string fusion_server_tokens_to_str(fusion_model_context * ctx, const fusion_model_tokens & tokens);
std::string fusion_server_tokens_to_str(const fusion_model_vocab * vocab, const fusion_model_tokens & tokens);

// format incomplete utf-8 multibyte character for output
std::string fusion_server_tokens_to_output_formatted_string(const fusion_model_context * ctx, const fusion_model_token token);

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string fusion_server_format_oai_sse(const fusion_server_json & data);

std::string fusion_server_format_oai_resp_sse(const fusion_server_json & data);

// format Anthropic-style SSE with event types
std::string fusion_server_format_anthropic_sse(const fusion_server_json & data);

bool fusion_server_is_valid_utf8(const std::string & str);

//
// formatting output responses (definitions in model_task.cpp)
//

fusion_model_tokens fusion_server_format_prompt_infill(
        const fusion_model_vocab * vocab,
        const fusion_server_json & input_prefix,
        const fusion_server_json & input_suffix,
        const fusion_server_json & input_extra,
        const int n_batch,
        const int n_predict,
        const int n_ctx,
        const bool spm_infill,
        const fusion_model_tokens & tokens_prompt,
        const std::string & project_name = "myproject",
        const std::string & current_filename = "filename",
        const int fim_prefix_ratio = 3);

std::string fusion_server_format_rerank_template(
        const std::string & tmpl,
        const std::string & query,
        const std::string & doc);

// format rerank task: [BOS]query[EOS][SEP]doc[EOS].
// query_files/doc_files carry decoded media for multimodal (Qwen) inputs; when non-empty the
// prompt is built with get_media_marker() sentinels and spliced via process_mtmd_prompt.
fusion_server_tokens fusion_server_format_prompt_rerank(
        const struct fusion_model * model,
        const struct fusion_model_vocab * vocab,
        fusion_mtmd_context * mctx,
        const std::string & query,
        const std::string & doc,
        const std::vector<fusion_server_raw_buffer> & query_files,
        const std::vector<fusion_server_raw_buffer> & doc_files,
        const fusion_mtmd_helper_init_opt & init_opt);

// simple implementation of a pipe
// used for streaming data between threads
template<typename T>
struct fusion_server_pipe {
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<T> queue;
    std::atomic<bool> writer_closed{false};
    std::atomic<bool> reader_closed{false};

    // 0 = unbounded (default)
    // > 0, write() drops the oldest item once the queue is full
    size_t max_size = 0;

    void fusion_server_close_write() {
        writer_closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
    }

    void fusion_server_close_read() {
        reader_closed.store(true, std::memory_order_relaxed);
        cv.notify_all();
    }

    // close_on_stop = true: should_stop means the reader is gone for good, so the writer is told the pipe is broken.
    // close_on_stop = false: should_stop is a per-read deadline and further reads still come, so the pipe stays usable.
    bool read(T & output, const std::function<bool()> & fusion_server_should_stop, bool close_on_stop = true) {
        std::unique_lock<std::mutex> lk(mutex);
        constexpr auto poll_interval = std::chrono::milliseconds(500);
        while (true) {
            if (!queue.empty()) {
                output = std::move(queue.front());
                queue.pop();
                return true;
            }
            if (writer_closed.load()) {
                return false; // clean EOF
            }
            if (fusion_server_should_stop && fusion_server_should_stop()) { // a null should_stop means "never stop"
                if (close_on_stop) {
                    fusion_server_close_read(); // signal broken pipe to writer
                }
                return false; // cancelled / deadline reached
            }
            cv.wait_for(lk, poll_interval);
        }
    }

    bool write(T && data) {
        std::lock_guard<std::mutex> lk(mutex);
        if (reader_closed.load()) {
            return false; // broken pipe
        }
        if (max_size > 0) {
            while (queue.size() >= max_size) {
                queue.pop(); // drop oldest to stay bounded
            }
        }
        queue.push(std::move(data));
        cv.notify_one();
        return true;
    }
};

// a child server writes its state commands to stdout and its logs to stderr
enum fusion_server_subproc_stream {
    FUSION_SERVER_SUBPROC_STDOUT,
    FUSION_SERVER_SUBPROC_STDERR,
    FUSION_SERVER_SUBPROC_STREAMS,
};

// gives the current stdout to the caller as a stream of its own, and sends everything else written to stdout to stderr
FILE * fusion_server_reserve_stdout();

struct fusion_server_subproc;

// wait until one of a set of children has output, wake() is called, or a timeout passes
struct fusion_server_fd_waiter {
    fusion_server_fd_waiter();
    ~fusion_server_fd_waiter();

    // thread-safe and async-signal-safe; on Windows this is a no-op, wait() returns within 50 ms anyway
    void wake();

    // timeout_ms < 0 waits until data or wake(); ready[i] is set for each child with data on an open pipe (or a broken pipe)
    void wait(const std::vector<fusion_server_subproc *> & procs, std::vector<bool> & ready, int64_t timeout_ms);

private:
#ifndef _WIN32
    intptr_t wake_fd[2] = { -1, -1 }; // POSIX self-pipe
#endif
};

// async-signal-safe helpers, to be used inside a signal handler

// store sig to received, then wake up the waiter
void fusion_server_signal_notify(fusion_server_fd_waiter & fusion_server_waiter, std::atomic<int> & received, int sig);

// print msg to stderr, then exit without running the exit handlers
[[noreturn]] void fusion_server_signal_exit(const char * msg);

// wrapper around common_subproc to manage a child server process
// mainly used by router mode
struct fusion_server_subproc {
    fusion_common_subproc sproc;
    std::atomic<bool> stopped{false}; // set by the monitor once the process exited and was reaped

    bool fusion_server_is_alive() { return sproc.alive(); }
    void terminate() { sproc.terminate(); }
    int  join() { return sproc.join(); }

    // true if both output pipes of the child are available (call after create())
    bool fusion_server_has_output();

    // true once both output pipes are closed
    bool fusion_server_output_closed() const;

    // non-blocking read from one output pipe
    // returns the number of bytes read, 0 when nothing is available, -1 when the pipe is closed or broken
    int fusion_server_read_output(fusion_server_subproc_stream stream, char * buf, size_t len);

    using fusion_server_waiter = fusion_server_fd_waiter;

private:
    friend struct fusion_server_fd_waiter;

    intptr_t out_handles[FUSION_SERVER_SUBPROC_STREAMS] = { -1, -1 }; // fd on POSIX, HANDLE on Windows; taken lazily from sproc
    bool     out_closed [FUSION_SERVER_SUBPROC_STREAMS] = { false, false };
};

//
// router <-> child protocol
//

// what this fusion model-server process does. a router spawns the other roles as child processes
// and talks to them over their stdin/stdout
enum fusion_server_role_type {
    FUSION_SERVER_ROLE_ROUTER,   // no model: lists the models, spawns instances on demand and proxies requests to them
    FUSION_SERVER_ROLE_INSTANCE, // serves one model, standalone or as a child of a router
    FUSION_SERVER_ROLE_DOWNLOAD, // child of a router: download a model, report the progress, exit
    FUSION_SERVER_ROLE_MEASURE,  // child of a router: report the memory the model needs without loading it, exit
};

static inline const char * fusion_server_role_type_to_str(fusion_server_role_type role) {
    switch (role) {
        case FUSION_SERVER_ROLE_ROUTER:   return "router";
        case FUSION_SERVER_ROLE_INSTANCE: return "instance";
        case FUSION_SERVER_ROLE_DOWNLOAD: return "download";
        case FUSION_SERVER_ROLE_MEASURE:  return "measure";
        default: FUSION_TENSOR_ASSERT(false && "invalid server_role_type");
    }
}

// the role a router asks of a child; anything it does not name is an instance
static inline fusion_server_role_type fusion_server_role_type_from_str(const std::string & str) {
    if (str == "download") {
        return FUSION_SERVER_ROLE_DOWNLOAD;
    }
    if (str == "measure") {
        return FUSION_SERVER_ROLE_MEASURE;
    }
    return FUSION_SERVER_ROLE_INSTANCE;
}

// set by the router in the environment of every child
#define FUSION_SERVER_ENV_ROUTER_PORT "LLAMA_SERVER_ROUTER_PORT" // its presence makes the process a child
#define FUSION_SERVER_ENV_CHILD_ROLE  "LLAMA_SERVER_CHILD_ROLE"  // server_role_type_to_str(), an instance when unset

// lines on the child's stdin (router -> child) and stdout (child -> router),
// see server_role::setup() and server_role::notify_to_router()
#define FUSION_SERVER_CMD_ROUTER_TO_CHILD_EXIT  "cmd_router_to_child:exit"
#define FUSION_SERVER_CMD_CHILD_TO_ROUTER_STATE "cmd_child_to_router:state:" // followed by json string

// address a child binds to: the router may listen on 0.0.0.0, but reaches its children locally
// ref: (pinned upstream reference)
#define FUSION_SERVER_CHILD_ADDR "127.0.0.1"

// the states a child reports to the router
enum fusion_server_state {
    FUSION_SERVER_STATE_DOWNLOADING,
    FUSION_SERVER_STATE_MEASURING, // sent by a measure child, see server_run_measure
    FUSION_SERVER_STATE_LOADING,
    FUSION_SERVER_STATE_READY,
    FUSION_SERVER_STATE_SLEEPING,
};

static inline std::string fusion_server_state_to_str(fusion_server_state state) {
    switch (state) {
        case FUSION_SERVER_STATE_DOWNLOADING: return "downloading";
        case FUSION_SERVER_STATE_MEASURING:   return "measuring";
        case FUSION_SERVER_STATE_LOADING:     return "loading";
        case FUSION_SERVER_STATE_READY:       return "ready";
        case FUSION_SERVER_STATE_SLEEPING:    return "sleeping";
        default: FUSION_TENSOR_ASSERT(false && "invalid server_state");
    }
}

static inline fusion_server_state fusion_server_state_from_str(const std::string & str) {
    if (str == "downloading") return FUSION_SERVER_STATE_DOWNLOADING;
    if (str == "measuring")   return FUSION_SERVER_STATE_MEASURING;
    if (str == "loading")     return FUSION_SERVER_STATE_LOADING;
    if (str == "ready")       return FUSION_SERVER_STATE_READY;
    if (str == "sleeping")    return FUSION_SERVER_STATE_SLEEPING;
    FUSION_TENSOR_ASSERT(false && "invalid server_state string");
}

// the model name reported by the server: the first alias, else the model's repo or path
std::string fusion_server_get_model_name(const fusion_common_params & params);

// the role of this process and, when it is a child of a router, its side of the protocol
struct fusion_server_role {
    // serializes the notify_to_router writes
    std::mutex mtx_stdout;

    // in a child, keeps stdout for the commands to the router, so it is created before anything is written;
    // everything else written to stdout goes to stderr with the logs
    fusion_server_role();
    ~fusion_server_role();

    // true if the current process was spawned by a router
    bool fusion_server_is_managed_by_router();
    fusion_server_role_type fusion_server_get_role();

    // register the shutdown_handler to be called by the router
    // return the monitoring thread (to be joined by the caller)
    std::thread fusion_server_setup(const std::function<void(int)> & shutdown_handler);

    // notify router server for status changes (e.g. loading, downloading, sleeping, etc.)
    // message will be handled by server_models::handle_child_state() on the router side
    void fusion_server_notify_to_router(const std::string & state_name, const fusion_server_json & payload);

private:
    FILE * cmd_out = nullptr; // the stdout the router reads the commands from
};
