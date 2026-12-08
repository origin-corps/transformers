/*
 * Ported from tools/mtmd/mtmd-subcontext.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "quant_tensor_cpp.h"
#include "fusion_mtmd_impl.h"
#include "fusion_mtmd_model.h"

#include <stddef.h>
#include <stdint.h>

#include <map>
#include <memory>
#include <random>
#include <functional>
#include <vector>

// !!! Internal header, to be used by fusion_mtmd only !!!

// runs the graphs of one fusion_mtmd_model on the shared backends and scheduler

enum fusion_mtmd_flash_attn_type {
    FUSION_MTMD_FLASH_ATTN_TYPE_AUTO     = -1,
    FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED = 0,
    FUSION_MTMD_FLASH_ATTN_TYPE_ENABLED  = 1,
};

struct fusion_mtmd_subctx_params {
    enum fusion_mtmd_flash_attn_type flash_attn_type;
    bool warmup;
};

// the device the weights and the graphs are placed on, nullptr means CPU
quant_tensor_backend_dev_t fusion_mtmd_select_device(bool use_gpu, quant_tensor_backend_dev_t device);

// shared by the subcontexts, not thread-safe
struct fusion_mtmd_backends {
    quant_tensor_backend_t backend     = nullptr; // backend_cpu if no accelerator
    quant_tensor_backend_t backend_cpu = nullptr;

    // for quant_tensor_backend_sched_new(), backend_cpu last
    std::vector<quant_tensor_backend_t>             ptrs;
    std::vector<quant_tensor_backend_buffer_type_t> bufts;

    std::shared_ptr<quant_tensor_threadpool> threadpool; // can be nullptr

    // its buffers fit the largest graph reserved by the subcontexts
    quant_tensor_backend_sched_ptr sched;

    // reallocations of a graph with the same size as the previous one, the QUANT_TENSOR_SCHED_NO_REALLOC builds abort on them
    int32_t n_reallocs_unexpected = 0;

    // shapes of the last allocated graph, see alloc_graph()
    uint64_t last_graph_sig = 0;

    // build a graph and allocate it in the buffers reserved by the warmup
    // the graphs change shape with the input, so a graph can need another layout than the last graph with the same size:
    // in that case its layout is planned first, the buffers only grow if the graph is bigger than the warmup graphs
    // the reserve splits the graph in place, so the graph to allocate is built again after it
    quant_tensor_cgraph * alloc_graph(const std::function<quant_tensor_cgraph * ()> & build);

    // device nullptr means CPU
    fusion_mtmd_backends(quant_tensor_backend_dev_t device, int n_threads, int max_nodes,
                  quant_tensor_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);
    ~fusion_mtmd_backends();

    std::map<quant_tensor_backend_dev_t, size_t> get_mem_compute() const;

    fusion_mtmd_backends(const fusion_mtmd_backends &) = delete;
    fusion_mtmd_backends & operator=(const fusion_mtmd_backends &) = delete;
};

// compute the log-mel of n_frames frames, the waveform must already be padded and window must hold one whole frame
// out has the layout [n_frames, n_mel]; must not run at the same time as another pass
struct fusion_mtmd_audio_mel_config;
bool fusion_mtmd_audio_log_mel(const fusion_mtmd_audio_mel_config & config, const float * samples, const float * window, int64_t n_frames, float * out);

// reserve the compute buffer of the log-mel graph, call it during the warmup
void fusion_mtmd_audio_log_mel_reserve(const fusion_mtmd_audio_mel_config & config);

enum fusion_mtmd_subctx_gen_process {
    FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_UNKNOWN,
    FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE, // h_state to codes
    FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV,  // codes to raw PCM audio
    FUSION_MTMD_SUBCTX_GEN_PROCESS_TTS,        // full utterance of codes to raw PCM audio
    FUSION_MTMD_SUBCTX_GEN_PROCESS_TTS_VOCODE, // internal: mel + source stft to istft input
    FUSION_MTMD_SUBCTX_GEN_PROCESS_TOKENIZE,   // raw PCM audio to semantic speech tokens
    FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN,  // internal: flow latent rows to backbone embd rows (tiny-voca: token states to durations)
    FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, // internal: backbone hidden rows to flow velocity rows (tiny-voca: to source-filter params)
    FUSION_MTMD_SUBCTX_GEN_PROCESS_RES_INP,    // internal: backbone row to residual LM input row (voxcpm2)
    FUSION_MTMD_SUBCTX_GEN_PROCESS_FLOW_COND,  // internal: frame rows to flow condition rows
    FUSION_MTMD_SUBCTX_GEN_PROCESS_FLOW_STEP,  // internal: one velocity pass of the flow transformer
};

// persistent state of a causal audio encoder, for streaming input (one per stream)
// it holds the sliding window of past keys/values, so each encode() call only takes the new frames
struct fusion_mtmd_subctx_enc_state {
    int32_t n_ctx  = 0; // ring slots: attention window + frames per call
    int32_t n_past = 0; // absolute position of the next frame

    std::vector<int32_t> slot_pos;  // absolute position held by each slot, -1 if empty
    std::vector<float>   stem_tail; // last conv stem output frame, empty on a cold start

    quant_tensor_context_ptr        ctx_data;
    quant_tensor_backend_buffer_ptr buf;
    std::vector<quant_tensor_tensor *> k; // per layer [n_embd_kv, n_ctx]
    std::vector<quant_tensor_tensor *> v;

    // lfm3a: same order as list_lfm3a_state_slots(), F32 [ne0, ne1], updated in place
    std::vector<quant_tensor_tensor *> slots;

    // nemotron transcribe: the window's normalized log-mel, cache and FIFO rows in; its speaker rows and predictions out
    std::vector<float> mel_norm;
    std::vector<float> spk_prev;
    std::vector<float> spk_chunk, spk_preds;
};

// per-sequence state of audio generation: RNG and the slots kept between GEN_WAV calls
struct fusion_mtmd_subctx_gen_state {
    std::mt19937 rng;

    quant_tensor_context_ptr        ctx_data;
    quant_tensor_backend_buffer_ptr buf;
    std::vector<quant_tensor_tensor *> slots; // same order as list_gen_state_slots(), F32 [ne0, ne1]

    // clears the slots and keeps the RNG stream
    void reset() {
        if (buf) {
            quant_tensor_backend_buffer_clear(buf.get(), 0);
        }
    }
};

// kokoro: inputs and outputs of one graph stage, see fusion_mtmd_graph_kokoro
struct fusion_mtmd_subctx_kokoro_io {
    int stage    = 0;
    int n_tok    = 0;
    int n_frames = 0;
    int n_har    = 0;
    const std::vector<int32_t> * tokens = nullptr; // STAGE_TEXT
    const std::vector<float> *   x      = nullptr; // STAGE_F0N: shared LSTM output, STAGE_DEC: aligned text features
    const std::vector<float> *   style  = nullptr; // predictor or decoder half of the voice row
    const std::vector<float> *   f0     = nullptr; // STAGE_DEC
    const std::vector<float> *   en     = nullptr;
    const std::vector<float> *   har    = nullptr;
    std::vector<float> * out0 = nullptr; // text features, F0, or STFT coefficients
    std::vector<float> * out1 = nullptr; // STAGE_F0N: energy
};

struct fusion_mtmd_subctx_encode_params {
    int n_threads = 1;
    const fusion_mtmd_image_f32_batch * imgs = nullptr;
    std::vector<float> * out_embd = nullptr;

    // for audio gen, imgs has exactly one entry: hidden state from backbone (GEN_CODE) or unused (GEN_WAV)
    fusion_mtmd_subctx_gen_process gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_UNKNOWN;

    // GEN_CODE: out_embd receives the embd to feed back to the backbone
    int32_t code0 = 0; // semantic code sampled by the backbone
    int32_t top_k = 50;
    float   top_p = 1.0f;
    std::vector<int32_t> * out_codes = nullptr; // this frame's 16 sampled codes
    std::vector<float> * out_feats = nullptr; // continuous counterpart of out_codes
    float   temp = 0.0f;                      // sampling temperature, noise scale for flow-matching decoders
    float   cfg_scale = 1.0f;                 // classifier-free guidance, 1.0 = off
    float   flow_t = 0.0f;                    // FLOW_STEP: flow-matching time, 0 = noise
    int     n_steps   = 0;                    // steps of the flow-matching ODE solver (voxcpm2)
    bool * out_is_eos = nullptr;

    // TOKENIZE: speech embedding rows of the produced codes
    std::vector<float> * out_code_embd = nullptr;

    // GEN_WAV
    const std::vector<int32_t> * codes = nullptr;     // this frame's 16 RVQ codes
    const std::vector<float> *   feats = nullptr;     // continuous counterpart of codes
    std::vector<float> * out_audio = nullptr;         // decoded PCM samples, F32
    const fusion_mtmd_gen_ref * ref = nullptr; // TTS reference conditioning of the voice
    // TTS_VOCODE internal stage inputs
    const std::vector<float> * mel_in   = nullptr;
    const std::vector<float> * sstft_in = nullptr;
    int vocode_n_mel  = 0;
    int vocode_n_stft = 0;
    std::vector<float> * out_spec = nullptr;

    // kokoro: set by encode_kokoro() for each of its graph stages
    const fusion_mtmd_subctx_kokoro_io * kokoro = nullptr;
    float speed = 1.0f; // kokoro: the predicted durations are divided by it

    // audio gen: state of one sequence, encode() updates it in place
    struct fusion_mtmd_subctx_gen_state * gen_state = nullptr;

    // streaming audio input, updated in place by encode()
    struct fusion_mtmd_subctx_enc_state * enc_state = nullptr;
};

struct fusion_mtmd_subcontext {
    const fusion_mtmd_model & model;
    fusion_mtmd_backends & backends;

    std::vector<uint8_t> buf_compute_meta;

    int max_nodes = 8192;
    fusion_mtmd_flash_attn_type flash_attn_type = FUSION_MTMD_FLASH_ATTN_TYPE_AUTO;
    bool is_allocated = false;

    bool debug_output_embeddings = false;

    bool support_batch = false;

    // model and backends must outlive the subcontext
    fusion_mtmd_subcontext(const fusion_mtmd_model & model, fusion_mtmd_backends & backends, const fusion_mtmd_subctx_params & params);

    bool encode(fusion_mtmd_subctx_encode_params * params);

    // reserve the compute buffers for the given batch
    void warmup(const fusion_mtmd_image_f32_batch & batch);

    // NOT-IMPLEMENTED-TRACKED[E-050]: remove encode_image() and always use batched version
    bool encode_image(int n_threads, const fusion_mtmd_image_f32 * img, std::vector<float> & out_vec);
    bool encode_batch(int n_threads, const fusion_mtmd_image_f32_batch * imgs, std::vector<float> & out_batch_embd);

    // n_frames_max is the maximum number of encoder frames per encode() call, free the result with delete
    fusion_mtmd_subctx_enc_state * enc_state_init(int32_t n_frames_max);

    // seed UINT32_MAX means random, free the result with delete
    fusion_mtmd_subctx_gen_state * gen_state_init(uint32_t seed);

private:
    struct support_info_op {
        quant_tensor_tensor * op;

        // true if the op runs on the accelerated backend
        bool is_accel = true;
    };

    struct support_info_graph {
        // whether the backend supports flash attention
        bool fattn = true;
        quant_tensor_tensor * fattn_op = nullptr; // for debugging

        std::vector<support_info_op> ops;
    };

    fusion_mtmd_image_f32_batch get_dummy_batch() const;

    // kokoro GEN_WAV: codes are the phoneme tokens, feats the voice row followed by the backbone state of each token
    bool encode_kokoro(fusion_mtmd_subctx_encode_params * params);

    // GEN_WAV input longer than the reserved graph: n_piece input values per graph
    bool encode_gen_wav_pieces(fusion_mtmd_subctx_encode_params * params, size_t n_piece);

    // only initialize backend buffers, but do not allocate them yet
    support_info_graph reserve_compute_meta(const fusion_mtmd_image_f32_batch & batch);

    // reserve the worst-case graph of every step the model can run, besides the one of get_dummy_batch()
    // each step is reserved with reserve_step(), so that no encode() needs a bigger compute buffer than the warmup
    void warmup_steps();
    void reserve_step(const fusion_mtmd_image_f32_batch & imgs, const fusion_mtmd_subctx_encode_params & params);
};
