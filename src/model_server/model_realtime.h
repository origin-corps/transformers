// Adapted from the pinned upstream model-server sources (tools/server/server-realtime.h @ 4f96610)
// for Transformers-Fusion: renamed to Fusion layout and fusion_server_* symbols,
// built as C++20, no bundled frontend (UI severance), and common/runtime calls
// routed through the declared fusion_common surface (see model_shim_*.h).
// Licensed under the project MIT license; see LICENSE and THIRD_PARTY_NOTICES.md.

#pragma once

#include "model_http.h"
#include "model_queue.h"
#include "model_task.h"

#include "model_shim_runtime.h"
#include "model_shim_mtmd.h"
#include "model_shim_mtmd.h"
#include "model_shim_sampling.h"

#include <deque>
#include <set>
#include <string>
#include <vector>

struct fusion_server_context_meta;
struct fusion_common_params;
struct fusion_mtmd_context;
struct fusion_mtmd_helper_cap;
struct fusion_model_vocab;

struct fusion_server_realtime_deps {
    fusion_server_queue &                 queue_tasks;
    fusion_server_response &              queue_results;
    const fusion_server_context_meta &    meta;
    const fusion_common_params &          params;
    fusion_mtmd_context *                 mctx;
    const fusion_mtmd_helper_cap &        cap;
    const fusion_model_vocab *            vocab;
};

// a realtime conversation over websocket, for models that answer after the audio (e.g. LFM3-Audio):
// the audio is prefilled as it arrives, responses follow output_modalities or the model's own switching
// full duplex models (e.g. Hibiki) answer while they listen: the first audio opens a response that runs until it is cancelled
void fusion_server_realtime_conversation(const fusion_server_realtime_deps & deps, fusion_server_http_context::fusion_server_ws_conn & conn);

// one control of a realtime conversation
struct fusion_server_realtime_op {
    fusion_server_control_action   action;
    std::string             text;
    std::vector<float>      audio;
    fusion_server_control_response response;
};

// the conversation of a slot that holds a realtime session (SERVER_TASK_TYPE_REALTIME), it runs on the server thread
// the controls run in order; the sequence is decoded by its own calls, not in the shared batch
struct fusion_server_realtime_slot {
    fusion_server_realtime_slot(fusion_model_context * ctx, fusion_mtmd_context * mctx, fusion_model_seq_id seq_id, int32_t n_ctx,
                         const fusion_common_params_sampling & sampling, fusion_server_response & queue_results, int id_task, int index);

    void push(fusion_server_realtime_op && op);
    void fusion_server_cancel(); // stops the response being generated

    // runs the queued controls, or one step of the response; false on error, see error and error_type
    bool update();

    // nothing to run until the next control
    bool fusion_server_is_idle() const;

    std::string error;
    enum fusion_server_error_type fusion_server_error_type = FUSION_SERVER_ERROR_TYPE_SERVER;

private:
    fusion_model_context *        ctx;
    const fusion_model *    model;
    const fusion_model_vocab *    vocab;
    fusion_mtmd_context *         mctx;
    fusion_model_seq_id           seq_id;
    int32_t                n_ctx;
    fusion_common_params_sampling sampling;
    fusion_server_response &      queue_results;
    int                    id_task;
    int                    index;

    std::deque<fusion_server_realtime_op> ops;
    fusion_model_pos   n_past     = 0;     // positions of the conversation in the sequence
    bool        responding = false;
    bool        cancelled  = false;
    int32_t     n_predict  = 0;
    int32_t     n_decoded  = 0;
    fusion_model_token sampled    = FUSION_MODEL_TOKEN_NULL; // next text token of the response, sampled right after the slot's own decode

    fusion_mtmd::audio_stream_ptr stream;   // the audio of the open turn, or of the whole response of a full duplex model
    fusion_mtmd_helper::gen_audio gen;      // set if the model generates audio
    std::vector<float>     h_state;  // hidden state that the gen-audio pipeline steps from
    fusion_common_sampler_ptr     smpl;
    std::set<fusion_model_token>  preserved; // special tokens of the response that go out as text (tool calls)

    // full duplex: one frame per update(), h_state holds the embedding of the generated audio for the next row
    bool duplex         = false;
    bool duplex_pending = false; // the stream may have a row ready
    // past the attention window: the first rows of the stream stay, 1/duplex_discard_div of the window goes at once
    static constexpr int32_t duplex_n_keep      = 3;
    static constexpr int32_t duplex_discard_div = 6;

    bool fail(const std::string & msg, enum fusion_server_error_type type = FUSION_SERVER_ERROR_TYPE_SERVER);
    void fusion_server_send_result(fusion_common_chat_input content, std::vector<float> audio, bool response_done = false);
    bool decode(const fusion_model_token * tokens, const float * rows, int32_t n, bool logits_last);
    bool fusion_server_audio_rows();
    void fusion_server_sample_next();
    std::string fusion_server_piece(fusion_model_token tok) const;
    bool fusion_server_response_start(const fusion_server_realtime_op & op);
    bool fusion_server_response_step();
    void fusion_server_response_end();

    bool fusion_server_duplex_update();
    bool fusion_server_duplex_start();
    bool fusion_server_duplex_frame();
};
