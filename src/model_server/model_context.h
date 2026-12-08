// Adapted from the pinned upstream model-server sources (tools/server/server-context.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_http.h"
#include "model_task.h"
#include "model_queue.h"

#include "model_shim_json.h"

#include <cstddef>
#include <memory>
#include <mutex>
#include <set>

struct fusion_server_context_impl; // private implementation
struct fusion_mtmd_helper_video_decoder; // see mtmd-helper.h

struct fusion_server_context_meta {
    std::string build_info;
    std::string model_name;
    std::set<std::string> model_aliases;
    std::set<std::string> model_tags;
    std::string model_path;
    std::vector<std::string> model_output_modalities; // output modalities for GET /models
    bool has_mtmd;
    bool has_inp_image;
    bool has_inp_audio;
    bool has_inp_video;
    bool has_cap_chat;
    bool has_cap_tts;
    bool has_audio_stream; // realtime transcription, see mtmd_support_audio_stream()
    std::vector<std::string> tts_voices; // predefined voices of the audio generation model
    fusion_server_json json_ui_settings;
    int slot_n_ctx;
    enum fusion_model_pooling_type pooling_type;

    // chat params
    fusion_server_chat_params & chat_params;
    fusion_server_json chat_template_caps;

    // tokens
    std::string bos_token_str;
    std::string eos_token_str;
    fusion_model_token fim_pre_token;
    fusion_model_token fim_sub_token;
    fusion_model_token fim_mid_token;
    fusion_model_token fim_pad_token;
    fusion_model_token fim_rep_token;
    fusion_model_token fim_sep_token;

    // sampling
    std::vector<fusion_model_logit_bias> logit_bias_eog;

    // model meta
    enum fusion_model_vocab_type model_vocab_type;
    int32_t model_vocab_n_tokens;
    int32_t model_n_ctx_train;
    int32_t model_n_embd_inp;
    uint64_t model_n_params;
    uint64_t model_size;
    std::string model_ftype;
};

using fusion_server_state_callback_t = std::function<void(fusion_server_state, fusion_server_json /* payload */)>;

struct fusion_server_context {
    std::unique_ptr<fusion_server_context_impl> impl;

    fusion_server_context();
    ~fusion_server_context();

    // load the model and initialize fusion_model_context
    // returns true on success
    bool fusion_server_load_model(fusion_common_params & params);

    // this function will block main thread until termination
    void fusion_server_start_loop();

    // terminate main loop (will unblock start_loop), readers waiting for a result get an error
    void terminate();

    // get the underlaying fusion_model_context, can return nullptr if sleeping
    // not thread-safe, should only be used from the main thread
    fusion_model_context * fusion_server_get_model_context() const;

    // get a new response reader, used by CLI application
    fusion_server_response_reader fusion_server_get_response_reader();

    // get server metadata (read-only), can only be called after load_model()
    // not thread-safe, should only be used from the main thread
    fusion_server_context_meta fusion_server_get_meta() const;

    // note: must be set before load_model() is called
    void fusion_server_set_state_callback(fusion_server_state_callback_t callback);

    // decode video with a custom decoder instead of ffmpeg, the decoder must outlive the server
    // note: must be set before load_model() is called
    void fusion_server_set_video_decoder(const fusion_mtmd_helper_video_decoder * decoder);
};


// forward declarations
struct fusion_server_res_generator;

struct fusion_server_routes {
    fusion_server_routes(const fusion_common_params & params, fusion_server_context & ctx_server);

    void fusion_server_init_routes();

    // note: this is not thread-safe and can only when ctx_http.is_ready is false
    void fusion_server_update_meta(const fusion_server_context & ctx_server) {
        this->meta = std::make_unique<fusion_server_context_meta>(ctx_server.fusion_server_get_meta());
    }

    // handlers using lambda function, so that they can capture `this` without `std::bind`
    // they won't be called until ctx_http.is_ready is set to true
    fusion_server_http_context::fusion_server_handler_t get_health;
    fusion_server_http_context::fusion_server_handler_t get_metrics;
    fusion_server_http_context::fusion_server_handler_t get_slots;
    fusion_server_http_context::fusion_server_handler_t post_slots;
    fusion_server_http_context::fusion_server_handler_t get_props;
    fusion_server_http_context::fusion_server_handler_t post_props;
    fusion_server_http_context::fusion_server_handler_t post_infill;
    fusion_server_http_context::fusion_server_handler_t post_completions;
    fusion_server_http_context::fusion_server_handler_t post_completions_oai;
    fusion_server_http_context::fusion_server_handler_t post_chat_completions;
    fusion_server_http_context::fusion_server_handler_t post_chat_completions_tok;
    fusion_server_http_context::fusion_server_handler_t post_control;
    fusion_server_http_context::fusion_server_handler_t post_responses_oai;
    fusion_server_http_context::fusion_server_handler_t post_responses_tok_oai;
    fusion_server_http_context::fusion_server_handler_t post_transcriptions_oai;
    fusion_server_http_context::fusion_server_ws_handler_t ws_realtime;
    fusion_server_http_context::fusion_server_handler_t post_anthropic_messages;
    fusion_server_http_context::fusion_server_handler_t post_anthropic_count_tokens;
    fusion_server_http_context::fusion_server_handler_t post_apply_template;
    fusion_server_http_context::fusion_server_handler_t get_models;
    fusion_server_http_context::fusion_server_handler_t post_tokenize;
    fusion_server_http_context::fusion_server_handler_t post_detokenize;
    fusion_server_http_context::fusion_server_handler_t post_embeddings;
    fusion_server_http_context::fusion_server_handler_t post_embeddings_oai;
    fusion_server_http_context::fusion_server_handler_t post_rerank;
    fusion_server_http_context::fusion_server_handler_t post_tts;
    fusion_server_http_context::fusion_server_handler_t post_speech_oai;
    fusion_server_http_context::fusion_server_handler_t post_systemone;
    fusion_server_http_context::fusion_server_handler_t get_lora_adapters;
    fusion_server_http_context::fusion_server_handler_t post_lora_adapters;

    // to be used in router mode
    fusion_server_json fusion_server_get_model_info() const;

    // read-only access to server params for additive routes
    const fusion_common_params & fusion_server_get_params() const;

private:
    std::unique_ptr<fusion_server_res_generator> handle_completions_impl(
            const fusion_server_http_req & req,
            fusion_server_task_type type,
            const fusion_server_json & data,
            const std::vector<fusion_server_raw_buffer> & files,
            fusion_server_task_response_type res_type,
            const fusion_common_chat_session & chat_session = {});
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_slots_save(const fusion_server_http_req & req, int id_slot);
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_slots_restore(const fusion_server_http_req & req, int id_slot);
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_slots_erase(const fusion_server_http_req &, int id_slot);
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_embeddings_impl(const fusion_server_http_req & req, fusion_server_task_response_type res_type);
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_rerank_impl(const fusion_server_http_req & req);
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_tts_impl(const fusion_server_http_req & req, fusion_server_json body);
    std::unique_ptr<fusion_server_res_generator> fusion_server_handle_count_tokens(const fusion_server_http_req & req, fusion_server_task_response_type res_type);

    // using unique_ptr to allow late initialization of const
    std::unique_ptr<const fusion_server_context_meta> meta;

    const fusion_common_params & params;
    fusion_server_context_impl & ctx_server;

    fusion_server_queue & queue_tasks;
    fusion_server_response & queue_results;
    std::unique_ptr<fusion_server_res_generator> fusion_server_create_response(bool bypass_sleep = false);

    // cached responses, to be used during sleep
    std::mutex     mutex_cache;
    fusion_server_json           cached_models  = nullptr;
    fusion_server_json           cached_props   = nullptr;
    fusion_server_metrics cached_metrics;
    // set when a scrape during sleep already reported the throughput buckets
    bool           should_reset_buckets = false;
    // call right before sleep to update the cached responses
    void fusion_server_update_cached_responses(bool fusion_server_is_sleeping);
};
