// Adapted from the pinned upstream model-server sources (tools/server/server-task.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_shim_common.h"
#include "model_shim_runtime.h"

#include <string>
#include <unordered_set>
#include <list>
#include <map>

// NOT-IMPLEMENTED-TRACKED[E-114]: prevent including the whole server-common.h as we only use server_tokens
#include "model_common.h"
#include "model_shim_mtmd.h"


enum fusion_server_task_type {
    FUSION_SERVER_TASK_TYPE_COMPLETION,
    FUSION_SERVER_TASK_TYPE_EMBEDDING,
    FUSION_SERVER_TASK_TYPE_RERANK,
    FUSION_SERVER_TASK_TYPE_DECISION,
    FUSION_SERVER_TASK_TYPE_INFILL,
    FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT,
    FUSION_SERVER_TASK_TYPE_REALTIME, // a conversation over /v1/realtime, see server-realtime.cpp
    FUSION_SERVER_TASK_TYPE_CANCEL,
    FUSION_SERVER_TASK_TYPE_CONTROL,
    FUSION_SERVER_TASK_TYPE_NEXT_RESPONSE,
    FUSION_SERVER_TASK_TYPE_METRICS,
    FUSION_SERVER_TASK_TYPE_SLOT_GET,
    FUSION_SERVER_TASK_TYPE_SLOT_SAVE,
    FUSION_SERVER_TASK_TYPE_SLOT_RESTORE,
    FUSION_SERVER_TASK_TYPE_SLOT_ERASE,
    FUSION_SERVER_TASK_TYPE_GET_LORA,
    FUSION_SERVER_TASK_TYPE_SET_LORA,
    FUSION_SERVER_TASK_TYPE_TTS,
};

// NOT-IMPLEMENTED-TRACKED[E-115]: renaming this enum to a generic
// "response_format" needs renaming every res_type consumer + the
// format_response_* helpers together; blocked on that coordinated rename
// (no behavior change intended).
enum fusion_server_task_response_type {
    FUSION_SERVER_TASK_RESPONSE_TYPE_NONE, // the pinned upstream server native format
    FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CHAT,
    FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_CMPL,
    FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_RESP,
    FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_ASR, // transcriptions API
    FUSION_SERVER_TASK_RESPONSE_TYPE_OAI_EMBD,
    FUSION_SERVER_TASK_RESPONSE_TYPE_ANTHROPIC,
};

enum fusion_server_stop_type {
    FUSION_SERVER_STOP_TYPE_NONE,
    FUSION_SERVER_STOP_TYPE_EOS,
    FUSION_SERVER_STOP_TYPE_WORD,
    FUSION_SERVER_STOP_TYPE_LIMIT,
};

enum fusion_server_control_action {
    FUSION_SERVER_CONTROL_ACTION_NONE,
    FUSION_SERVER_CONTROL_ACTION_REASONING_END,
    FUSION_SERVER_CONTROL_ACTION_AUDIO_APPEND, // push control_audio into the slot's audio stream
    FUSION_SERVER_CONTROL_ACTION_AUDIO_COMMIT, // flush the audio stream, more audio can follow
    FUSION_SERVER_CONTROL_ACTION_AUDIO_END,    // flush the audio stream and end it
    // realtime conversations (SERVER_TASK_TYPE_REALTIME), applied in order with the audio actions
    FUSION_SERVER_CONTROL_ACTION_TEXT_APPEND,     // append control_text to the conversation
    FUSION_SERVER_CONTROL_ACTION_RESPONSE_CREATE, // generate after control_text, see control_response
    FUSION_SERVER_CONTROL_ACTION_RESPONSE_CANCEL, // stop the response being generated
    FUSION_SERVER_CONTROL_ACTION_CLEAR,           // drop the conversation
};

// a response of a realtime conversation
struct fusion_server_control_response {
    fusion_mtmd_helper_gen_audio_out_mode out_mode  = FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    fusion_common_params_sampling         sampling;       // of the text tokens: tool call grammar and preserved tokens
    int32_t                        n_predict = -1; // text tokens and audio frames, -1: until the context is full
    std::string                    lang;           // empty: model default
    std::string                    voice;          // empty: model default
};

struct fusion_server_task_params {
    bool stream          = false;
    bool include_usage   = false;
    bool cache_prompt    = true; // remember the prompt to avoid reprocessing all prompt
    bool return_tokens   = false;
    bool return_progress = false;

    int32_t sse_ping_interval = 30; // seconds between SSE comment pings while the stream stays silent, -1 disables

    int32_t n_keep    =  0; // number of tokens to keep from initial prompt
    int32_t n_discard =  0; // number of tokens after n_keep that may be discarded when shifting context, 0 defaults to half
    int32_t n_predict = -1; // new tokens to predict
    int32_t n_indent  =  0; // minimum line indentation for the generated text in number of whitespace characters
    int32_t n_cmpl    =  1; // number of completions to generate from this prompt

    int32_t n_cache_reuse = 0; // min chunk size to attempt reusing from the cache via KV shifting (0 = disabled)

    int64_t t_max_prompt_ms  = -1; // if positive, limit the prompt-processing phase to this time limit
    int64_t t_max_predict_ms = -1; // if positive, limit the generation phase to this time limit

    std::map<int, float> fusion_server_lora; // mapping adapter ID -> scale

    std::vector<std::string> antiprompt;
    std::vector<std::string> response_fields;

    bool timings_per_token   = false;
    bool post_sampling_probs = false;

    struct fusion_common_params_sampling sampling;
    struct fusion_common_params_speculative speculative;

    // response formatting
    bool               verbose  = false;
    fusion_server_task_response_type res_type = FUSION_SERVER_TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;

    // realtime control (SERVER_TASK_TYPE_CONTROL)
    fusion_server_control_action control_action = FUSION_SERVER_CONTROL_ACTION_NONE;
    std::string           control_cmpl_id;
    std::vector<float>    control_audio; // PCM F32 samples for SERVER_CONTROL_ACTION_AUDIO_APPEND
    std::string           control_text;  // raw text, special tokens are parsed
    fusion_server_control_response control_response;

    // reported in generation_settings, parsing itself is owned by the chat session
    fusion_common_chat_format      chat_format      = FUSION_COMMON_CHAT_FORMAT_CONTENT_ONLY;
    fusion_common_reasoning_format reasoning_format = FUSION_COMMON_REASONING_FORMAT_NONE;

    // message spans for checkpointing
    fusion_common_chat_msg_spans message_spans;

    // Embeddings
    int32_t embd_normalize = 2; // (-1=none, 0=max absolute int16, 1=taxicab, 2=Euclidean/L2, >2=p-norm)

    fusion_server_json fusion_server_format_logit_bias(const std::vector<fusion_model_logit_bias> & logit_bias) const;
    fusion_server_json fusion_server_to_json(bool only_metrics = false) const;
};

// struct for tracking the state of a task (e.g., for streaming)
struct fusion_server_task_result_state {
    // tracking diffs for partial tool calls
    std::vector<fusion_common_chat_msg_diff> diffs;
    fusion_common_chat_session chat_session; // owns all parsing for this generation
    fusion_common_chat_msg chat_msg;
    std::vector<std::string> generated_tool_call_ids;
    std::unordered_set<size_t> sent_tool_call_names;

    // for OpenAI Responses and Anthropic streaming API:
    // track output item / content block state across chunks
    bool thinking_block_started = false;
    bool text_block_started = false;

    // for OpenAI Responses streaming API
    bool oai_resp_created = false;
    const std::string oai_resp_id;
    const std::string oai_resp_reasoning_id;
    const std::string oai_resp_message_id;
    std::string oai_resp_fc_id; // function call ID for current args delta

    fusion_server_task_result_state(fusion_common_chat_session session = {});

    // parse partial tool calls and update the internal state
    fusion_common_chat_msg fusion_server_update_chat_msg(
        const fusion_common_chat_input & added,
        bool is_partial,
        std::vector<fusion_common_chat_msg_diff> & diffs,
        bool filter_tool_calls = false);
};

struct fusion_server_task {
    int id = -1; // to be filled by server_queue

    // Batch position lives only in the response reader's task_id -> idx map
    // (E-116); tasks themselves no longer carry an index field.

    // used by SERVER_TASK_TYPE_CANCEL
    int id_target = -1;
    int id_slot   = -1;

    // used by parallel sampling (multiple completions from same prompt)
    int id_parent  = -1;
    // temporary store of child tasks for scheduling
    // note: accessing to elements is invalid after the task is moved to server_slot
    std::vector<fusion_server_task> child_tasks;
    // if set on a parent, the children have their own prompt and only share its first n_tokens_shared tokens
    int32_t n_tokens_shared = 0;

    // used by SERVER_TASK_TYPE_INFERENCE
    fusion_server_task_params   params;
    fusion_server_tokens tokens;

    // only used by CLI, this allow tokenizing CLI inputs on server side
    // we need this because mtmd_context and vocab are not accessible outside of server_context
    bool                    cli = false;
    std::string             cli_prompt;
    std::vector<fusion_server_raw_buffer> cli_files;

    fusion_server_task_type type;

    // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
    struct fusion_server_slot_action {
        int id_slot;
        std::string filename;
        std::string filepath;
    };
    fusion_server_slot_action fusion_server_slot_action;

    // used by SERVER_TASK_TYPE_METRICS
    bool metrics_reset_bucket = false;

    // used by SERVER_TASK_TYPE_DECISION
    // where to read the model output of each option, exactly one of the two lists is used
    struct fusion_server_decision {
        std::vector<fusion_model_token> labels;       // logits of these tokens, at the last prompt token
        std::vector<int32_t>     label_groups; // if set, number of labels per output, the output is their max
        std::vector<int32_t>     label_pos;    // if set, prompt position of each output, else the last token
        std::vector<int32_t>     markers;      // embeddings[column] at these prompt positions
        int32_t                  column = 0;
        // if set, embeddings is [q | k], and the output is instead the scaled dot product of q[pointer] and k[marker]
        int32_t                  pointer = -1;
        // if set, the prompt must be the only sequence of its batch
        bool                     no_batching = false;

        // if set, the outputs are the pooled embeddings of the sequence, one score per class
        bool                     pooled = false;

        // first prompt position that is read, -1 if none
        int32_t fusion_server_pos_first() const {
            int32_t pos = pointer;
            for (const int32_t marker : markers) {
                pos = pos < 0 ? marker : std::min(pos, marker);
            }
            for (size_t i = 0; i < span.size(); i++) {
                if (span[i] != 0) {
                    return pos < 0 ? (int32_t) i : std::min(pos, (int32_t) i);
                }
            }
            return pos;
        }

        // joint head: span id of each prompt token, see fusion_model_batch_ext_set_pool_span()
        std::vector<int32_t> span;
        // fusion_model_pool_span_type of span k at index k - 1
        std::vector<int32_t> span_types;

        // one value per prompt token, see fusion_model_batch_ext_set_attn_scope()
        std::vector<int32_t> attn_scope;
    };
    fusion_server_decision fusion_server_decision;

    // used by SERVER_TASK_TYPE_SET_LORA
    std::map<int, float> set_lora; // mapping adapter ID -> scale

    // used by SERVER_TASK_TYPE_TTS
    fusion_mtmd_helper::gen_audio::inp tts_inp;

    fusion_server_task() = default;

    fusion_server_task(fusion_server_task_type type) : type(type) {}

    int32_t n_tokens() const {
        return tokens.size();
    }

    bool fusion_server_need_embd() const {
        switch (type) {
            case FUSION_SERVER_TASK_TYPE_EMBEDDING:
            case FUSION_SERVER_TASK_TYPE_RERANK:
                return true;
            case FUSION_SERVER_TASK_TYPE_DECISION:
                return !fusion_server_decision.markers.empty() || !fusion_server_decision.span.empty() || fusion_server_decision.pooled;
            default:
                return false;
        }
    }

    bool fusion_server_need_logits() const {
        switch (type) {
            case FUSION_SERVER_TASK_TYPE_COMPLETION:
            case FUSION_SERVER_TASK_TYPE_INFILL:
            case FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            case FUSION_SERVER_TASK_TYPE_DECISION:
                return !fusion_server_decision.labels.empty();
            default:
                return false;
        }
    }

    bool fusion_server_need_sampling() const {
        switch (type) {
            case FUSION_SERVER_TASK_TYPE_COMPLETION:
            case FUSION_SERVER_TASK_TYPE_INFILL:
            case FUSION_SERVER_TASK_TYPE_TTS:
            case FUSION_SERVER_TASK_TYPE_TRANSCRIBE_RT:
                return true;
            default:
                return false;
        }
    }

    // utility function
    static std::unordered_set<int> fusion_server_get_list_id(const std::vector<fusion_server_task> & tasks) {
        std::unordered_set<int> fusion_server_ids(tasks.size());
        for (size_t i = 0; i < tasks.size(); i++) {
            fusion_server_ids.insert(tasks[i].id);
            for (auto & child : tasks[i].child_tasks) {
                fusion_server_ids.insert(child.id);
            }
        }
        return fusion_server_ids;
    }

    void fusion_server_apply_chat_session(const fusion_common_chat_session & session) {
        if (!session.has_template()) {
            return;
        }

        session.apply_sampling(params.sampling);
        params.chat_format = session.format();
        params.antiprompt.insert(params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
        params.message_spans = tokens.fusion_server_find_message_spans(session.message_delimiters());
    }

    void fusion_server_add_child(int id_parent, int id_child) {
        fusion_server_task copy;

        copy.id        = id_child;
        copy.id_parent = id_parent;
        copy.params    = params;
        copy.type      = type;
        copy.tokens    = tokens.clone();
        copy.id_slot   = -1; // child tasks cannot specify slot

        // use different sampling seed for each child
        // note: (pinned upstream reference)
        if (copy.params.sampling.seed != FUSION_MODEL_DEFAULT_SEED) {
            copy.params.sampling.seed += (uint32_t)child_tasks.size() + 1;
        }

        child_tasks.push_back(std::move(copy));
    }

    bool fusion_server_is_parent() const {
        return child_tasks.size() > 0;
    }

    bool fusion_server_is_child() const {
        return id_parent != -1;
    }

    // embedding and rerank tasks always process their whole prompt, their state is never reused
    bool fusion_server_is_stateless() const {
        return type == FUSION_SERVER_TASK_TYPE_EMBEDDING || type == FUSION_SERVER_TASK_TYPE_RERANK;
    }
};

struct fusion_server_result_prompt_progress {
    int32_t total = 0;
    int32_t cache = 0;
    int32_t processed = 0;
    int64_t time_ms = 0;

    fusion_server_json fusion_server_to_json() const;
};

struct fusion_server_task_result {
    int id           = -1;
    int id_slot      = -1;

    // Batch position (E-117): stamped by the response reader from its
    // task_id -> idx map at receipt time; producers never set it.
    size_t index = 0; // to be used for batched tasks

    virtual bool fusion_server_is_error() {
        // only used by server_task_result_error
        return false;
    }
    virtual bool fusion_server_is_stop() {
        // only used by server_task_result_cmpl_*
        return true;
    }
    virtual void update(fusion_server_task_result_state &) {
        // only used by server_task_result_cmpl_*
    }
    virtual fusion_server_json fusion_server_to_json() = 0;
    virtual ~fusion_server_task_result() = default;
    virtual fusion_server_task_result * clone() const {
        FUSION_TENSOR_ABORT("not implemented for this task type");
    }
};

// using shared_ptr for polymorphism of server_task_result
using fusion_server_task_result_ptr = std::unique_ptr<fusion_server_task_result>;

struct fusion_server_completion_token_output {
    fusion_model_token tok;
    float prob;
    std::string text_to_send;
    struct fusion_server_prob_info {
        fusion_model_token tok;
        std::string txt;
        float prob;
    };
    std::vector<fusion_server_prob_info> probs;

    fusion_server_json fusion_server_to_json(bool post_sampling_probs) const;

    static fusion_server_json fusion_server_probs_vector_to_json(const std::vector<fusion_server_completion_token_output> & probs, bool post_sampling_probs);

    static float fusion_server_logarithm(float x);

    static std::vector<unsigned char> fusion_server_str_to_bytes(const std::string & str);

};

struct fusion_server_task_result_cmpl_final : fusion_server_task_result {
    fusion_common_chat_input content;
    fusion_model_tokens tokens;

    bool stream;
    bool include_usage;
    fusion_server_slot_stats stats;
    std::string prompt;

    bool truncated;
    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;
    int32_t n_tokens_cached;
    bool has_new_line;
    std::string stopping_word;
    fusion_server_stop_type stop = FUSION_SERVER_STOP_TYPE_NONE;

    bool post_sampling_probs;
    std::vector<fusion_server_completion_token_output> probs_output;
    std::vector<std::string>  response_fields;

    fusion_server_task_params generation_params;

    // response formatting
    bool               verbose  = false;
    fusion_server_task_response_type res_type = FUSION_SERVER_TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    fusion_common_chat_msg    oaicompat_msg; // to be populated by update()

    std::vector<fusion_common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // for OpenAI Responses API
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;

    virtual bool fusion_server_is_stop() override {
        return true; // in stream mode, final responses are considered stop
    }

    virtual fusion_server_json fusion_server_to_json() override;

    virtual void update(fusion_server_task_result_state & state) override {
        is_updated = true;
        oaicompat_msg = state.fusion_server_update_chat_msg(content, false, oaicompat_msg_diffs);

        oai_resp_id = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id = state.oai_resp_message_id;
    }

    fusion_server_json fusion_server_to_json_non_oaicompat();

    fusion_server_json fusion_server_usage_json_oaicompat();

    fusion_server_json to_json_oaicompat();

    fusion_server_json fusion_server_to_json_oaicompat_chat();

    fusion_server_json fusion_server_to_json_oaicompat_chat_stream();

    fusion_server_json fusion_server_to_json_oaicompat_resp();

    fusion_server_json fusion_server_to_json_oaicompat_resp_stream();

    fusion_server_json fusion_server_to_json_oaicompat_asr();

    fusion_server_json fusion_server_to_json_anthropic();

    fusion_server_json fusion_server_to_json_anthropic_stream();
};

struct fusion_server_task_result_cmpl_partial : fusion_server_task_result {
    fusion_common_chat_input content;
    fusion_model_tokens      tokens;

    int32_t n_decoded;
    int32_t n_prompt_tokens;
    int32_t n_prompt_tokens_cache;

    bool post_sampling_probs;
    bool is_progress = false;
    bool is_begin = false; // whether to send 200 status to HTTP client (begin of SSE stream)
                           // ref: (pinned upstream reference)
    bool audio_commit_drained = false; // realtime: non-final commit has fully decoded
    fusion_server_completion_token_output prob_output;
    fusion_server_slot_stats stats;
    fusion_server_result_prompt_progress progress;

    // response formatting
    bool               verbose  = false;
    fusion_server_task_response_type res_type = FUSION_SERVER_TASK_RESPONSE_TYPE_NONE;
    std::string        oaicompat_model;
    std::string        oaicompat_cmpl_id;
    std::vector<fusion_common_chat_msg_diff> oaicompat_msg_diffs; // to be populated by update()
    bool is_updated = false;

    // Streaming state copied from task_result_state for this chunk
    bool thinking_block_started = false;
    bool text_block_started     = false;

    // for OpenAI Responses API
    bool oai_resp_created = false;
    std::string oai_resp_id;
    std::string oai_resp_reasoning_id;
    std::string oai_resp_message_id;
    std::string oai_resp_fc_id;

    // for Anthropic API: track if any reasoning content has been generated
    bool anthropic_has_reasoning = false;

    virtual bool fusion_server_is_stop() override {
        return false; // in stream mode, partial responses are not considered stop
    }

    virtual void update(fusion_server_task_result_state & state) override;

    virtual fusion_server_json fusion_server_to_json() override;

    fusion_server_json fusion_server_to_json_non_oaicompat();

    fusion_server_json to_json_oaicompat();

    fusion_server_json fusion_server_to_json_oaicompat_chat();

    fusion_server_json fusion_server_to_json_oaicompat_resp();

    fusion_server_json fusion_server_to_json_oaicompat_asr();

    fusion_server_json fusion_server_to_json_anthropic();
};

struct fusion_server_task_result_embd : fusion_server_task_result {
    std::vector<std::vector<float>> embedding;

    int32_t n_tokens;

    // response formatting
    fusion_server_task_response_type res_type = FUSION_SERVER_TASK_RESPONSE_TYPE_NONE;

    virtual fusion_server_json fusion_server_to_json() override;

    fusion_server_json fusion_server_to_json_non_oaicompat();

    fusion_server_json to_json_oaicompat();
};

// one event of a realtime conversation: text and audio of the response being generated, or its end
struct fusion_server_task_result_realtime : fusion_server_task_result {
    fusion_common_chat_input  content;             // the text with its token
    std::vector<float> audio;               // PCM F32 at the sample rate of mtmd_gen_audio_get_info()
    bool               response_done = false;
    bool               cancelled     = false;
    int32_t            n_decoded     = 0;

    virtual bool fusion_server_is_stop() override {
        return false; // the session ends when the client leaves, the task is cancelled then
    }

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_tts : fusion_server_task_result {
    std::string audio; // raw bytes for this chunk (WAV or PCM, per request's out_type)
    int32_t     sample_rate = 0;
    bool        final = false; // true for the last chunk of a request

    virtual bool fusion_server_is_stop() override { return final; }

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_rerank : fusion_server_task_result {
    float score = -1e6;

    int32_t n_tokens;

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_decision : fusion_server_task_result {
    std::vector<float> scores; // one raw model output per option

    int32_t n_tokens;

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_error : fusion_server_task_result {
    fusion_server_error_type err_type = FUSION_SERVER_ERROR_TYPE_SERVER;
    std::string err_msg;

    // for ERROR_TYPE_EXCEED_CONTEXT_SIZE
    int32_t n_prompt_tokens = 0;
    int32_t n_ctx           = 0;

    virtual bool fusion_server_is_error() override {
        return true;
    }

    virtual fusion_server_json fusion_server_to_json() override;
};

// used by /metrics API
struct fusion_server_task_result_metrics : fusion_server_task_result {
    // these are immediate stats, not accumulated (server_metrics is cumulative)
    int n_processing_slots = 0;
    int n_tasks_deferred = 0;

    fusion_server_metrics metrics;

    virtual fusion_server_json fusion_server_to_json() override;

    struct fusion_server_metric_item {
        std::string name;
        std::string description;
        double value; // prometheus values are always float64
    };
    std::string fusion_server_to_metrics();
};

// used by /slots API
struct fusion_server_task_result_slots : fusion_server_task_result {
    int n_idle_slots = 0;

    // while we can also use std::vector<server_slot> this requires copying the slot object which can be quite messy
    // therefore, we use json to temporarily store the slot.to_json() result
    fusion_server_json slots_data = fusion_server_json::array();

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_slot_save_load : fusion_server_task_result {
    std::string filename;
    bool is_save; // true = save, false = load

    size_t n_tokens;
    size_t n_bytes;
    double t_ms;

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_slot_erase : fusion_server_task_result {
    size_t n_erased;

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_control : fusion_server_task_result {
    bool        success = false;
    std::string message; // optional detail when success is false

    virtual fusion_server_json fusion_server_to_json() override {
        fusion_server_json out = fusion_server_json { { "success", success } };
        if (!message.empty()) {
            out["message"] = message;
        }
        return out;
    }
};

struct fusion_server_task_result_get_lora : fusion_server_task_result {
    struct fusion_server_lora {
        fusion_common_adapter_lora_info info;
        std::string  alora_invocation_string;
        fusion_model_tokens alora_invocation_tokens;
    };
    std::vector<fusion_server_lora> loras;

    virtual fusion_server_json fusion_server_to_json() override;
};

struct fusion_server_task_result_apply_lora : fusion_server_task_result {
    virtual fusion_server_json fusion_server_to_json() override;
};

// used exclusively by router mode
struct fusion_server_task_result_router : fusion_server_task_result {
    fusion_server_json data;
    virtual fusion_server_json fusion_server_to_json() override { return data; }
    virtual fusion_server_task_result * clone() const override {
        return new fusion_server_task_result_router(*this);
    }
};
