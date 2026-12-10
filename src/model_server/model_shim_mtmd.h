#pragma once

// FUSION-SERVER-SHIM: multimodal surface consumed by the model server.
//
// Two configurations (G-SHM-MTMD):
// - Default (QUANT_FUSION_MTMD=OFF): this header declares the shim's
//   own mirror types and the stub TU (model_shim_mtmd.cpp) implements
//   them loudly (init -> nullptr, caps -> {}, decode -> -1, tokenize
//   is a minimal marker split). No media is decoded.
// - QUANT_FUSION_MTMD=ON (FUSION_SERVER_HAS_REAL_MTMD defined by the
//   build): this header includes the REAL lib headers
//   (quant/fusion_mtmd.h, quant/fusion_mtmd_helper.h,
//   quant/fusion_mtmd_text.h) so every shared type/function is the
//   landed API, and model_shim_mtmd_real.cpp implements ONLY the
//   server-specific overloads (fusion_model* / fusion_model_context*
//   signatures) and the shim decode contract on top of the real lib.
//   The stub TU is excluded from the build in this configuration.

#include "model_shim_log.h"
#include "model_shim_runtime.h"

#ifdef FUSION_SERVER_HAS_REAL_MTMD
#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"
#include "quant/fusion_mtmd_text.h"

// Server-specific overloads (no real-lib counterpart): the server
// holds fusion_model* / fusion_model_context*; the real lib holds
// fusion_mtmd_text_model* / fusion_mtmd_text_context*. The real TU
// bridges them via the glue text model built from the server
// model's file path (GGUF or QW01 .quant; FQM1 loud-fails in glue).
fusion_mtmd_context * fusion_mtmd_init_from_file(const char * mmproj_fname, const fusion_model * text_model, fusion_mtmd_context_params ctx_params);
int32_t fusion_mtmd_helper_decode_image_chunk(fusion_mtmd_context * ctx, fusion_model_context * lctx, const fusion_mtmd_input_chunk * chunk, float * encoded_embd, fusion_model_pos n_past, fusion_model_seq_id seq_id, int32_t n_batch, fusion_model_pos * new_n_past, fusion_mtmd_helper_post_decode_callback callback, void * user_data);
fusion_mtmd_helper_cap fusion_mtmd_helper_get_capabilities(const fusion_model * model, const fusion_mtmd_context * mctx);
int32_t fusion_mtmd_batch_max_tokens(const fusion_mtmd_batch * batch);
int32_t fusion_mtmd_helper_audio_stream_get_logit_bias(const fusion_mtmd_context * mctx, const fusion_model * model, fusion_model_logit_bias * out, int32_t n_max);
// Real-lib log callback bridge (maps quant_tensor levels onto the
// server logger); defined in the real TU.
quant_tensor_log_callback fusion_shim_mtmd_log_bridge();

// Shim audio-stream logit bias (server fusion_model* overloads),
// defined in the real TU over the glue text model.
namespace fusion_mtmd_helper {
std::vector<fusion_model_logit_bias> audio_stream_logit_bias_shim(const fusion_mtmd_context * mctx, const fusion_model * model);
} // namespace fusion_mtmd_helper

// Shim-only wrapper alias the server code names (real lib provides
// the fusion_mtmd:: C++ wrappers; only the gen-audio deleter alias is
// missing there since gen-audio stays a shim stub).
namespace fusion_mtmd_helper {
struct fusion_mtmd_helper_gen_audio_deleter;
using gen_audio_ptr = std::unique_ptr<fusion_mtmd_helper_gen_audio, fusion_mtmd_helper_gen_audio_deleter>;
} // namespace fusion_mtmd_helper

#else // !FUSION_SERVER_HAS_REAL_MTMD (stub declarations below)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

using fusion_mtmd_progress_callback = bool (*)(float progress, void * user_data);
using fusion_tensor_log_callback = void (*)(fusion_tensor_log_level level, const char * text, void * user_data);

enum fusion_mtmd_input_chunk_type {
    FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT,
    FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE,
    FUSION_MTMD_INPUT_CHUNK_TYPE_AUDIO,
    FUSION_MTMD_INPUT_CHUNK_TYPE_COUNT,
};

enum fusion_mtmd_video_template {
    FUSION_MTMD_VIDEO_TEMPLATE_DEFAULT,
    FUSION_MTMD_VIDEO_TEMPLATE_LFM3,
    FUSION_MTMD_VIDEO_TEMPLATE_LFM3_OMNI,
    FUSION_MTMD_VIDEO_TEMPLATE_QWEN3VL,
};

struct fusion_mtmd_context;
struct fusion_mtmd_bitmap;
struct fusion_mtmd_image_tokens;
struct fusion_mtmd_input_chunk;
struct fusion_mtmd_input_chunks;
struct fusion_mtmd_batch;
struct fusion_mtmd_gen_state;
struct fusion_mtmd_audio_stream;
struct fusion_mtmd_helper_resampler;
struct fusion_mtmd_helper_video;

struct fusion_mtmd_input_text {
    const char * text = nullptr;
    size_t text_len = 0;
    bool add_special = false;
    bool parse_special = false;
};

struct fusion_mtmd_input_part {
    const fusion_mtmd_input_text * text = nullptr;
    const fusion_mtmd_bitmap * bitmap = nullptr;
};

struct fusion_mtmd_context_params {
    bool use_gpu = true;
    fusion_tensor_backend_dev_t device = nullptr;
    bool print_timings = false;
    int n_threads = 0;
    const char * image_marker = nullptr;
    const char * media_marker = nullptr;
    fusion_model_flash_attn_type flash_attn_type = FUSION_MODEL_FLASH_ATTN_TYPE_AUTO;
    bool warmup = false;
    int image_min_tokens = -1;
    int image_max_tokens = -1;
    fusion_tensor_backend_sched_eval_callback cb_eval = nullptr;
    void * cb_eval_user_data = nullptr;
    int32_t batch_max_tokens = 1024;
    fusion_mtmd_progress_callback progress_callback = nullptr;
    void * progress_callback_user_data = nullptr;
};

struct fusion_mtmd_caps {
    bool inp_vision = false;
    bool inp_audio = false;
    bool gen_audio = false;
};

struct fusion_mtmd_memory_usage {
    std::map<fusion_tensor_backend_dev_t, size_t> backend_mem_usage;
    int image_max_tokens = -1;
    bool use_non_causal = false;
};

struct fusion_mtmd_decoder_pos {
    uint32_t t = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};

struct fusion_mtmd_video_config {
    fusion_mtmd_video_template tmpl = FUSION_MTMD_VIDEO_TEMPLATE_DEFAULT;
    float fps = 0.0f;
    int32_t n_frames = 0;
    int32_t frame_width = 0;
    int32_t frame_height = 0;
};

struct fusion_mtmd_audio_stream_params {
    int32_t step_ms = 320;
    const fusion_model_token * prompt = nullptr;
    size_t n_prompt = 0;
};

enum fusion_mtmd_gen_audio_type {
    FUSION_MTMD_GEN_AUDIO_TYPE_NONE,
    FUSION_MTMD_GEN_AUDIO_TYPE_QWEN3TTS,
    FUSION_MTMD_GEN_AUDIO_TYPE_POCKETTTS,
    FUSION_MTMD_GEN_AUDIO_TYPE_SOPRANO,
    FUSION_MTMD_GEN_AUDIO_TYPE_LFM3A,
    FUSION_MTMD_GEN_AUDIO_TYPE_CHATTERBOX,
    FUSION_MTMD_GEN_AUDIO_TYPE_DRAMA3,
    FUSION_MTMD_GEN_AUDIO_TYPE_ZONOS3,
    FUSION_MTMD_GEN_AUDIO_TYPE_YUE2,
    FUSION_MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3,
    FUSION_MTMD_GEN_AUDIO_TYPE_FISH_S2,
    FUSION_MTMD_GEN_AUDIO_TYPE_MOSHI,
    FUSION_MTMD_GEN_AUDIO_TYPE_KOKORO,
    FUSION_MTMD_GEN_AUDIO_TYPE_TINY_VOCA,
    FUSION_MTMD_GEN_AUDIO_TYPE_VOXCPM2,
};

struct fusion_mtmd_gen_audio_info {
    fusion_mtmd_gen_audio_type type = FUSION_MTMD_GEN_AUDIO_TYPE_NONE;
    int32_t sample_rate = 0;
    int32_t n_channels = 0;
    const char * model_variant = nullptr;
    int32_t n_voices = 0;
};

// ---- helper types ----

struct fusion_mtmd_helper_video_stream_info {
    uint32_t width = 0;
    uint32_t height = 0;
    float fps = 0.0f;
    int32_t n_frames = -1;
    float duration = -1.0f;
};

struct fusion_mtmd_helper_video_decoder {
    void * (*open)(void *, const char *, const unsigned char *, size_t, fusion_mtmd_helper_video_stream_info *) = nullptr;
    bool (*start)(void *, uint32_t, uint32_t, float, bool *) = nullptr;
    bool (*read_frame)(void *, unsigned char *, uint32_t, uint32_t) = nullptr;
    const float * (*read_audio)(void *, int, size_t *) = nullptr;
    void (*close)(void *) = nullptr;
    void * user_data = nullptr;
};

struct fusion_mtmd_helper_video_init_params {
    float fps_target = 4.0f;
    const char * ffmpeg_bin_dir = nullptr;
    int64_t timestamp_interval_ms = 5000;
    bool no_soundtrack = false;
    const fusion_mtmd_helper_video_decoder * decoder = nullptr;
    bool placeholder = false;
};

struct fusion_mtmd_helper_init_opt {
    fusion_mtmd_helper_video_init_params video_params;
};

struct fusion_mtmd_helper_bitmap_wrapper {
    fusion_mtmd_bitmap * bitmap = nullptr;
    fusion_mtmd_helper_video * video_ctx = nullptr;
};

enum fusion_mtmd_helper_media_type {
    FUSION_MTMD_HELPER_MEDIA_TYPE_UNKNOWN,
    FUSION_MTMD_HELPER_MEDIA_TYPE_IMAGE,
    FUSION_MTMD_HELPER_MEDIA_TYPE_AUDIO,
    FUSION_MTMD_HELPER_MEDIA_TYPE_VIDEO,
};

struct fusion_mtmd_helper_media_meta {
    fusion_mtmd_helper_media_type type = FUSION_MTMD_HELPER_MEDIA_TYPE_UNKNOWN;
    uint32_t width = 0;
    uint32_t height = 0;
    int32_t sample_rate = 0;
    float duration = -1.0f;
    int32_t n_frames = -1;
};

struct fusion_mtmd_helper_embd_batch {
    int32_t n_tokens = 0;
    const float * embd = nullptr;
    int32_t n_embd = 0;
    const fusion_model_pos * pos = nullptr;
    int32_t n_pos = 0;
    fusion_model_seq_id seq_id = -1;
};
using fusion_mtmd_helper_post_decode_callback = int32_t (*)(const fusion_mtmd_helper_embd_batch *, void *);

struct fusion_mtmd_helper_cap {
    bool chat = false;
    bool vision = false;
    bool audio = false;
    bool video = false;
    bool audio_stream = false;
    bool audio_duplex = false;
    bool text_gen = false;
    bool audio_gen = false;
    bool audio_gen_spk_ref = false;
};

struct fusion_mtmd_helper_gen_audio;

enum fusion_mtmd_helper_gen_audio_outtype {
    FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM,
    FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV,
};

enum fusion_mtmd_helper_gen_audio_out_mode {
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO,
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_TEXT,
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUDIO,
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_MIXED,
};

struct fusion_mtmd_helper_gen_audio_inp {
    bool stream = false;
    fusion_model_seq_id seq_id = 0;
    const char * prompt = nullptr;
    size_t prompt_len = 0;
    int32_t n_past = 0;
    fusion_mtmd_helper_gen_audio_out_mode out_mode = FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    fusion_mtmd_bitmap * speaker_ref = nullptr;
    const char * speaker_ref_text = nullptr;
    const char * lang = nullptr;
    int32_t top_k = 0;
    float top_p = 0.0f;
    float temp = -1.0f;
    uint32_t seed = 0xFFFFFFFFu;
    float speed = 1.0f;
    float loudness = -1.0f;
    float cfg_scale = 0.0f;
    int32_t flow_steps = 0;
    fusion_mtmd_helper_gen_audio_outtype out_type = FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
};

fusion_mtmd_helper_gen_audio_inp fusion_mtmd_helper_gen_audio_inp_default();
fusion_mtmd_helper_gen_audio * fusion_mtmd_helper_gen_audio_init(fusion_model_context * lctx, fusion_mtmd_context * mctx);
void fusion_mtmd_helper_gen_audio_free(fusion_mtmd_helper_gen_audio * ctx);
void fusion_mtmd_helper_gen_audio_reset(fusion_mtmd_helper_gen_audio * ctx);
int32_t fusion_mtmd_helper_gen_audio_max_frames(const fusion_mtmd_helper_gen_audio * ctx);
int32_t fusion_mtmd_helper_gen_audio_set_input(fusion_mtmd_helper_gen_audio * ctx, const fusion_mtmd_helper_gen_audio_inp * inp);
int32_t fusion_mtmd_helper_gen_audio_step_prompt(fusion_mtmd_helper_gen_audio * ctx, int32_t n_batch);
int32_t fusion_mtmd_helper_gen_audio_step_gen(fusion_mtmd_helper_gen_audio * ctx, fusion_model_token sampled, const float * h_state_in, const float ** h_state_out, bool * out_stop);
bool fusion_mtmd_helper_gen_audio_next_is_text(fusion_mtmd_helper_gen_audio * ctx);
const fusion_model_logit_bias * fusion_mtmd_helper_gen_audio_get_logit_bias(fusion_mtmd_helper_gen_audio * ctx, size_t * n_bias);
int32_t fusion_mtmd_helper_audio_stream_get_logit_bias(const fusion_mtmd_context * mctx, const fusion_model * model, fusion_model_logit_bias * out, int32_t n_max);
int32_t fusion_mtmd_helper_gen_audio_get_output(fusion_mtmd_helper_gen_audio * ctx, int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples);
int32_t fusion_mtmd_helper_gen_audio_flush(fusion_mtmd_helper_gen_audio * ctx);
void fusion_mtmd_helper_video_free(fusion_mtmd_helper_video * video);
void fusion_mtmd_helper_resampler_free(fusion_mtmd_helper_resampler * ctx);

// ---- C++ wrappers (namespace renamed from the pinned upstream by the
// translation script: mtmd:: -> fusion_mtmd::) ----

namespace fusion_mtmd {

struct fusion_mtmd_context_deleter {
    void operator()(fusion_mtmd_context * val);
};
using context_ptr = std::unique_ptr<fusion_mtmd_context, fusion_mtmd_context_deleter>;

struct fusion_mtmd_bitmap_deleter {
    void operator()(fusion_mtmd_bitmap * val);
};
using bitmap_ptr = std::unique_ptr<fusion_mtmd_bitmap, fusion_mtmd_bitmap_deleter>;

struct fusion_mtmd_input_chunks_deleter {
    void operator()(fusion_mtmd_input_chunks * val);
};
using input_chunks_ptr = std::unique_ptr<fusion_mtmd_input_chunks, fusion_mtmd_input_chunks_deleter>;

struct fusion_mtmd_input_chunk_deleter {
    void operator()(fusion_mtmd_input_chunk * val);
};
using input_chunk_ptr = std::unique_ptr<fusion_mtmd_input_chunk, fusion_mtmd_input_chunk_deleter>;

struct fusion_mtmd_batch_deleter {
    void operator()(fusion_mtmd_batch * val);
};
using batch_ptr = std::unique_ptr<fusion_mtmd_batch, fusion_mtmd_batch_deleter>;

struct fusion_mtmd_audio_stream_deleter {
    void operator()(fusion_mtmd_audio_stream * val);
};
using audio_stream_ptr = std::unique_ptr<fusion_mtmd_audio_stream, fusion_mtmd_audio_stream_deleter>;

struct fusion_mtmd_gen_state_deleter {
    void operator()(fusion_mtmd_gen_state * val);
};
using gen_state_ptr = std::unique_ptr<fusion_mtmd_gen_state, fusion_mtmd_gen_state_deleter>;

struct bitmap {
    bitmap_ptr ptr;
    bitmap() : ptr(nullptr) {}
    bitmap(fusion_mtmd_bitmap * bitmap_) : ptr(bitmap_) {}
    bitmap(bitmap && other) noexcept : ptr(std::move(other.ptr)) {}
    bitmap(uint32_t nx, uint32_t ny, const unsigned char * data);
    ~bitmap() = default;
    uint32_t nx() const;
    uint32_t ny() const;
    const unsigned char * data() const;
    size_t n_bytes() const;
    std::string id() const;
    void set_id(const char * id) const;
};

struct bitmaps {
    std::vector<bitmap> entries;
    ~bitmaps() = default;
    std::vector<const fusion_mtmd_bitmap *> c_ptr() {
        std::vector<const fusion_mtmd_bitmap *> res(entries.size());
        for (size_t i = 0; i < entries.size(); i++) {
            res[i] = entries[i].ptr.get();
        }
        return res;
    }
};

struct input_chunks {
    input_chunks_ptr ptr;
    input_chunks() = default;
    input_chunks(fusion_mtmd_input_chunks * chunks) : ptr(chunks) {}
    ~input_chunks() = default;
    size_t size() const;
    const fusion_mtmd_input_chunk * operator[](size_t idx) const;
};

} // namespace fusion_mtmd

namespace fusion_mtmd_helper {

struct fusion_mtmd_helper_video_deleter {
    void operator()(fusion_mtmd_helper_video * val) { fusion_mtmd_helper_video_free(val); }
};
using video_ptr = std::unique_ptr<fusion_mtmd_helper_video, fusion_mtmd_helper_video_deleter>;

struct fusion_mtmd_helper_resampler_deleter {
    void operator()(fusion_mtmd_helper_resampler * val) { fusion_mtmd_helper_resampler_free(val); }
};
using resampler_ptr = std::unique_ptr<fusion_mtmd_helper_resampler, fusion_mtmd_helper_resampler_deleter>;

struct fusion_mtmd_helper_gen_audio_deleter {
    void operator()(fusion_mtmd_helper_gen_audio * val) { fusion_mtmd_helper_gen_audio_free(val); }
};
using gen_audio_ptr = std::unique_ptr<fusion_mtmd_helper_gen_audio, fusion_mtmd_helper_gen_audio_deleter>;

struct gen_audio {
    struct inp {
        fusion_mtmd_helper_gen_audio_inp data = fusion_mtmd_helper_gen_audio_inp_default();
        std::string prompt_str;
        std::string lang_str;
        std::string speaker_ref_text_str;
        fusion_mtmd::bitmap_ptr speaker_ref_ptr;

        inp() = default;
        inp(inp &&) = default;
        inp & operator=(inp &&) = default;
        inp(const inp &) = delete;
        inp & operator=(const inp &) = delete;

        void set_prompt(std::string p) { prompt_str = std::move(p); }
        void set_lang(std::string l) { lang_str = std::move(l); }
        void set_speaker_ref(fusion_mtmd::bitmap_ptr bmp) { speaker_ref_ptr = std::move(bmp); }
        void set_speaker_ref_text(std::string t) { speaker_ref_text_str = std::move(t); }

        const fusion_mtmd_helper_gen_audio_inp * get() {
            data.prompt = prompt_str.c_str();
            data.prompt_len = prompt_str.size();
            data.lang = lang_str.empty() ? nullptr : lang_str.c_str();
            data.speaker_ref = speaker_ref_ptr.get();
            data.speaker_ref_text = speaker_ref_text_str.empty() ? nullptr : speaker_ref_text_str.c_str();
            return &data;
        }
    };

    gen_audio_ptr ctx;
    void init(fusion_model_context * lctx, fusion_mtmd_context * mctx) {
        ctx.reset(fusion_mtmd_helper_gen_audio_init(lctx, mctx));
    }
    bool valid() const { return ctx.get() != nullptr; }
    int32_t max_frames(int32_t n_predict) const {
        const int32_t n_model = fusion_mtmd_helper_gen_audio_max_frames(ctx.get());
        return n_predict > 0 ? n_predict : n_model > 0 ? n_model : INT32_MAX;
    }
    void reset() { fusion_mtmd_helper_gen_audio_reset(ctx.get()); }
    int32_t set_input(const fusion_mtmd_helper_gen_audio_inp * inp) {
        return fusion_mtmd_helper_gen_audio_set_input(ctx.get(), inp);
    }
    int32_t step_prompt(int32_t n_batch) {
        return fusion_mtmd_helper_gen_audio_step_prompt(ctx.get(), n_batch);
    }
    int32_t step_gen(fusion_model_token sampled, const float * h_state, const float ** h_state_out, bool * out_stop = nullptr) {
        return fusion_mtmd_helper_gen_audio_step_gen(ctx.get(), sampled, h_state, h_state_out, out_stop);
    }
    bool next_is_text() { return fusion_mtmd_helper_gen_audio_next_is_text(ctx.get()); }
    std::vector<fusion_model_logit_bias> logit_bias() {
#ifndef FUSION_SERVER_HAS_REAL_MTMD
        size_t n = 0;
        const fusion_model_logit_bias * bias = fusion_mtmd_helper_gen_audio_get_logit_bias(ctx.get(), &n);
        return bias != nullptr && n > 0 ? std::vector<fusion_model_logit_bias>(bias, bias + n) : std::vector<fusion_model_logit_bias>();
#else
        size_t n = 0;
        const fusion_mtmd_text_logit_bias * bias = fusion_mtmd_helper_gen_audio_get_logit_bias(ctx.get(), &n);
        std::vector<fusion_model_logit_bias> out;
        if (bias != nullptr) {
            out.reserve(n);
            for (size_t i = 0; i < n; i++) {
                fusion_model_logit_bias lb;
                lb.token = (fusion_model_token) bias[i].token;
                lb.bias = bias[i].bias;
                out.push_back(lb);
            }
        }
        return out;
#endif
    }
    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples = nullptr) {
        return fusion_mtmd_helper_gen_audio_get_output(ctx.get(), out_sample_rate, out_data, out_data_len, out_n_samples);
    }
    int32_t flush() { return fusion_mtmd_helper_gen_audio_flush(ctx.get()); }
};

inline std::vector<fusion_model_logit_bias> audio_stream_logit_bias(const fusion_mtmd_context * mctx, const fusion_model * model) {
    std::vector<fusion_model_logit_bias> bias((size_t) std::max(0, fusion_mtmd_helper_audio_stream_get_logit_bias(mctx, model, nullptr, 0)));
    if (!bias.empty()) {
        fusion_mtmd_helper_audio_stream_get_logit_bias(mctx, model, bias.data(), (int32_t) bias.size());
    }
    return bias;
}

} // namespace fusion_mtmd_helper

// ---- C API (stubbed) ----

const char * fusion_mtmd_default_marker();
fusion_mtmd_context_params fusion_mtmd_context_params_default();
fusion_mtmd_context * fusion_mtmd_init_from_file(const char * mmproj_fname, const fusion_model * text_model, fusion_mtmd_context_params ctx_params);
void fusion_mtmd_free(fusion_mtmd_context * ctx);
bool fusion_mtmd_decode_use_non_causal(const fusion_mtmd_context * ctx, const fusion_mtmd_input_chunk * chunk);
bool fusion_mtmd_decode_use_mrope(const fusion_mtmd_context * ctx);
bool fusion_mtmd_support_vision(const fusion_mtmd_context * ctx);
bool fusion_mtmd_support_audio(const fusion_mtmd_context * ctx);
bool fusion_mtmd_support_audio_stream(const fusion_mtmd_context * ctx);
int fusion_mtmd_get_audio_sample_rate(const fusion_mtmd_context * ctx);
fusion_mtmd_video_config fusion_mtmd_get_video_config(const fusion_mtmd_context * ctx, int32_t src_width, int32_t src_height, int32_t src_n_frames, float src_fps);
const char * fusion_mtmd_get_marker(const fusion_mtmd_context * ctx);

fusion_mtmd_bitmap * fusion_mtmd_bitmap_init(uint32_t nx, uint32_t ny, const unsigned char * data);
fusion_mtmd_bitmap * fusion_mtmd_bitmap_init_from_audio(size_t n_samples, const float * data);
uint32_t fusion_mtmd_bitmap_get_nx(const fusion_mtmd_bitmap * bitmap);
uint32_t fusion_mtmd_bitmap_get_ny(const fusion_mtmd_bitmap * bitmap);
const unsigned char * fusion_mtmd_bitmap_get_data(const fusion_mtmd_bitmap * bitmap);
size_t fusion_mtmd_bitmap_get_n_bytes(const fusion_mtmd_bitmap * bitmap);
bool fusion_mtmd_bitmap_is_audio(const fusion_mtmd_bitmap * bitmap);
bool fusion_mtmd_bitmap_is_voice(const fusion_mtmd_bitmap * bitmap);
void fusion_mtmd_bitmap_free(fusion_mtmd_bitmap * bitmap);
const char * fusion_mtmd_bitmap_get_id(const fusion_mtmd_bitmap * bitmap);
void fusion_mtmd_bitmap_set_id(fusion_mtmd_bitmap * bitmap, const char * id);
void fusion_mtmd_bitmap_set_mergeable(fusion_mtmd_bitmap * bitmap, bool mergeable);
void fusion_mtmd_bitmap_set_is_video(fusion_mtmd_bitmap * bitmap, bool is_video);
void fusion_mtmd_bitmap_set_transcript(fusion_mtmd_bitmap * bitmap, const char * transcript);

fusion_mtmd_input_chunks * fusion_mtmd_input_chunks_init();
size_t fusion_mtmd_input_chunks_size(const fusion_mtmd_input_chunks * chunks);
const fusion_mtmd_input_chunk * fusion_mtmd_input_chunks_get(const fusion_mtmd_input_chunks * chunks, size_t idx);
void fusion_mtmd_input_chunks_free(fusion_mtmd_input_chunks * chunks);

fusion_mtmd_input_chunk_type fusion_mtmd_input_chunk_get_type(const fusion_mtmd_input_chunk * chunk);
const fusion_model_token * fusion_mtmd_input_chunk_get_tokens_text(const fusion_mtmd_input_chunk * chunk, size_t * n_tokens_output);
const fusion_mtmd_image_tokens * fusion_mtmd_input_chunk_get_tokens_image(const fusion_mtmd_input_chunk * chunk);
size_t fusion_mtmd_input_chunk_get_n_tokens(const fusion_mtmd_input_chunk * chunk);
const char * fusion_mtmd_input_chunk_get_id(const fusion_mtmd_input_chunk * chunk);
fusion_model_pos fusion_mtmd_input_chunk_get_n_pos(const fusion_mtmd_input_chunk * chunk);
fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_copy(const fusion_mtmd_input_chunk * chunk);
void fusion_mtmd_input_chunk_free(fusion_mtmd_input_chunk * chunk);
fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_get_placeholder(const fusion_mtmd_input_chunk * chunk);
int32_t fusion_mtmd_input_chunk_save(const fusion_mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len);
fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_load(const char * buf, size_t len);

size_t fusion_mtmd_image_tokens_get_n_tokens(const fusion_mtmd_image_tokens * image_tokens);
const char * fusion_mtmd_image_tokens_get_id(const fusion_mtmd_image_tokens * image_tokens);
fusion_model_pos fusion_mtmd_image_tokens_get_n_pos(const fusion_mtmd_image_tokens * image_tokens);
fusion_mtmd_decoder_pos fusion_mtmd_image_tokens_get_decoder_pos(const fusion_mtmd_image_tokens * image_tokens, fusion_model_pos pos_0, size_t i);

int32_t fusion_mtmd_tokenize(const fusion_mtmd_context * ctx, fusion_mtmd_input_chunks * output, const fusion_mtmd_input_text * text, const fusion_mtmd_bitmap * const * bitmaps, size_t n_bitmaps);
int32_t fusion_mtmd_tokenize_from_parts(const fusion_mtmd_context * ctx, fusion_mtmd_input_chunks * output, const fusion_mtmd_input_part * const * parts, size_t n_parts, bool add_special);

int32_t fusion_mtmd_encode_chunk(fusion_mtmd_context * ctx, const fusion_mtmd_input_chunk * chunk);
float * fusion_mtmd_get_output_embd(fusion_mtmd_context * ctx);
fusion_mtmd_batch * fusion_mtmd_batch_init(fusion_mtmd_context * ctx);
void fusion_mtmd_batch_free(fusion_mtmd_batch * batch);
int32_t fusion_mtmd_batch_add_chunk(fusion_mtmd_batch * batch, const fusion_mtmd_input_chunk * chunk);
int32_t fusion_mtmd_batch_encode(fusion_mtmd_batch * batch);
float * fusion_mtmd_batch_get_output_embd(fusion_mtmd_batch * batch, const fusion_mtmd_input_chunk * chunk);
int32_t fusion_mtmd_batch_max_tokens(const fusion_mtmd_batch * batch);

void fusion_mtmd_log_set(fusion_tensor_log_callback log_callback, void * user_data);
fusion_mtmd_caps fusion_mtmd_get_cap_from_file(const char * mmproj_fname);
fusion_mtmd_memory_usage fusion_mtmd_get_memory_usage(const char * mmproj_fname, fusion_mtmd_context_params ctx_params);

fusion_mtmd_audio_stream_params fusion_mtmd_audio_stream_params_default();
fusion_mtmd_audio_stream * fusion_mtmd_audio_stream_init(fusion_mtmd_context * ctx, fusion_mtmd_audio_stream_params params);
void fusion_mtmd_audio_stream_free(fusion_mtmd_audio_stream * stream);
int32_t fusion_mtmd_audio_stream_push(fusion_mtmd_audio_stream * stream, const float * samples, size_t n_samples);
int32_t fusion_mtmd_audio_stream_flush(fusion_mtmd_audio_stream * stream, bool end);
int32_t fusion_mtmd_audio_stream_step(fusion_mtmd_audio_stream * stream, fusion_model_token last_token);
const float * fusion_mtmd_audio_stream_get_output_embd(const fusion_mtmd_audio_stream * stream);
bool fusion_mtmd_audio_stream_is_seq_start(const fusion_mtmd_audio_stream * stream);
int64_t fusion_mtmd_audio_stream_get_n_rows(const fusion_mtmd_audio_stream * stream);
int64_t fusion_mtmd_audio_stream_get_n_rows_flushed(const fusion_mtmd_audio_stream * stream);

fusion_mtmd_gen_audio_info fusion_mtmd_gen_audio_get_info(const fusion_mtmd_context * ctx);
const char * fusion_mtmd_gen_audio_voice_name(const fusion_mtmd_context * ctx, int32_t idx);
int32_t fusion_mtmd_gen_audio_g2p(const fusion_mtmd_context * ctx, const char * word, char * buf, size_t buf_size);
fusion_mtmd_bitmap * fusion_mtmd_gen_audio_get_voice(const fusion_mtmd_context * ctx, const char * name);

// ---- helper API (stubbed) ----

fusion_mtmd_helper_video_init_params fusion_mtmd_helper_video_init_params_default();
fusion_mtmd_helper_init_opt fusion_mtmd_helper_init_opt_default();
void fusion_mtmd_helper_log_set(fusion_tensor_log_callback log_callback, void * user_data);
fusion_mtmd_helper_bitmap_wrapper fusion_mtmd_helper_bitmap_init_from_file(const fusion_mtmd_context * ctx, const char * fname, bool placeholder, fusion_mtmd_helper_init_opt opt);
fusion_mtmd_helper_bitmap_wrapper fusion_mtmd_helper_bitmap_init_from_buf(const fusion_mtmd_context * ctx, const unsigned char * buf, size_t len, bool placeholder, fusion_mtmd_helper_init_opt opt);
int32_t fusion_mtmd_helper_get_media_meta(const unsigned char * buf, size_t len, fusion_mtmd_helper_init_opt opt, fusion_mtmd_helper_media_meta * out);
fusion_mtmd_helper_resampler * fusion_mtmd_helper_resampler_init(int32_t rate_in, int32_t rate_out);
void fusion_mtmd_helper_resampler_free(fusion_mtmd_helper_resampler * ctx);
int64_t fusion_mtmd_helper_resampler_process(fusion_mtmd_helper_resampler * ctx, const float * in, size_t n_in, const float ** out);
size_t fusion_mtmd_helper_get_n_tokens(const fusion_mtmd_input_chunks * chunks);
fusion_model_pos fusion_mtmd_helper_get_n_pos(const fusion_mtmd_input_chunks * chunks);
int32_t fusion_mtmd_helper_decode_image_chunk(fusion_mtmd_context * ctx, fusion_model_context * lctx, const fusion_mtmd_input_chunk * chunk, float * encoded_embd, fusion_model_pos n_past, fusion_model_seq_id seq_id, int32_t n_batch, fusion_model_pos * new_n_past, fusion_mtmd_helper_post_decode_callback callback, void * user_data);
fusion_mtmd_helper_cap fusion_mtmd_helper_get_capabilities(const fusion_model * model, const fusion_mtmd_context * mctx);

#endif // !FUSION_SERVER_HAS_REAL_MTMD
