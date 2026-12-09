/*
 * Ported from tools/mtmd/mtmd-helper.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#ifndef FUSION_MTMD_HELPER_H
#define FUSION_MTMD_HELPER_H

#include "quant_tensor.h"
#include "quant/fusion_mtmd_text.h"
#include "quant/fusion_mtmd.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// libfusion_mtmd helper functions
//
// Please note that these helpers are not guaranteed to be stable.
// BREAKING CHANGES are expected.
//

struct fusion_mtmd_helper_video;
typedef struct fusion_mtmd_helper_video fusion_mtmd_helper_video;

struct fusion_mtmd_helper_video_stream_info {
    uint32_t width;    // as displayed (rotation and pixel aspect ratio applied)
    uint32_t height;
    float    fps;
    int32_t  n_frames; // -1 if unknown
    float    duration; // in seconds, -1 if unknown
};

// Video decoder: the built-in one runs ffmpeg/ffprobe (FUSION_MTMD_VIDEO), an application can provide its own.
// Call order: open, start, read_audio, read_frame..., close
struct fusion_mtmd_helper_video_decoder {
    // path and/or buf is set; buf is only valid during the call
    // returns the decoder state, NULL on failure
    void * (*open)(void * user_data, const char * path, const unsigned char * buf, size_t len,
                   struct fusion_mtmd_helper_video_stream_info * info);
    // optional: called once with the size read_frame() will ask for
    // if fps > 0, a decoder that resamples to fps itself sets *fps_picked; otherwise the helper picks frames by index
    bool (*start)(void * state, uint32_t width, uint32_t height, float fps, bool * fps_picked);
    // next frame in presentation order, as RGB24 scaled to width x height (same on every call)
    // rgb == NULL skips the frame; returns false at the end of the stream or on error
    bool (*read_frame)(void * state, unsigned char * rgb, uint32_t width, uint32_t height);
    // optional: the soundtrack as mono F32 PCM at sample_rate, starting at the first video frame
    // the samples are valid until the next call to the decoder; NULL if there is no soundtrack
    const float * (*read_audio)(void * state, int sample_rate, size_t * n_samples);
    void (*close)(void * state);
    void * user_data;
};

struct fusion_mtmd_helper_video_init_params {
    float fps_target;            // desired output fps; <= 0 means use the video's native fps, defaulted to 4.0f
    const char * ffmpeg_bin_dir; // directory containing ffmpeg/ffprobe binaries; NULL means search PATH
    int64_t timestamp_interval_ms; // interval for adding timestamp as text chunk (example: "[10m50.5s]"); <= 0 means no timestamp, defaulted to 5000ms
    bool no_soundtrack;          // frames only, also for models that hear the soundtrack of a video (LFM3-Omni)
    const struct fusion_mtmd_helper_video_decoder * decoder; // NULL means ffmpeg (requires FUSION_MTMD_VIDEO)
    bool placeholder;            // true: frames are placeholder bitmaps (dims only) for token counting
};

FUSION_MTMD_API struct fusion_mtmd_helper_video_init_params fusion_mtmd_helper_video_init_params_default(void);

// opt for fusion_mtmd_helper_bitmap_init_from_*()
struct fusion_mtmd_helper_init_opt {
    struct fusion_mtmd_helper_video_init_params video_params;
};
typedef struct fusion_mtmd_helper_init_opt fusion_mtmd_helper_init_opt;

FUSION_MTMD_API struct fusion_mtmd_helper_init_opt fusion_mtmd_helper_init_opt_default(void);

// Set callback for all future logging events.
// If this is not called, or NULL is supplied, everything is output on stderr.
// Note: this also call fusion_mtmd_log_set() internally
FUSION_MTMD_API void fusion_mtmd_helper_log_set(quant_tensor_log_callback log_callback, void * user_data);

struct fusion_mtmd_helper_bitmap_wrapper {
    fusion_mtmd_bitmap * bitmap;
    fusion_mtmd_helper_video * video_ctx;
};

// helper function to construct a fusion_mtmd_bitmap from a file
// it calls fusion_mtmd_helper_bitmap_init_from_buf() internally
// returns nullptr on failure
// this function is thread-safe
FUSION_MTMD_API struct fusion_mtmd_helper_bitmap_wrapper fusion_mtmd_helper_bitmap_init_from_file(
                    const fusion_mtmd_context * ctx,
                    const char * fname,
                    bool placeholder,
                    struct fusion_mtmd_helper_init_opt opt);

// helper function to construct a fusion_mtmd_bitmap from a buffer containing a file
// supported formats:
//     image: formats supported by stb_image: jpg, png, bmp, gif, etc.
//            webp is decoded via ffmpeg (FUSION_MTMD_VIDEO build with ffmpeg in PATH), or via opt.video_params.decoder if ffmpeg is not built in
//     audio: formats supported by miniaudio: wav, mp3, flac
// note:
//   - for now, video input is only supported via C++ helper functions
//   - audio files will be auto-detected based on magic bytes
//   - output bitmap will have SHA-256 hash (hex string) as the ID
// returns nullptr on failure
// this function is thread-safe
FUSION_MTMD_API struct fusion_mtmd_helper_bitmap_wrapper fusion_mtmd_helper_bitmap_init_from_buf(
                    const fusion_mtmd_context * ctx,
                    const unsigned char * buf, size_t len,
                    bool placeholder,
                    struct fusion_mtmd_helper_init_opt opt);

enum fusion_mtmd_helper_media_type {
    FUSION_MTMD_HELPER_MEDIA_TYPE_UNKNOWN,
    FUSION_MTMD_HELPER_MEDIA_TYPE_IMAGE,
    FUSION_MTMD_HELPER_MEDIA_TYPE_AUDIO,
    FUSION_MTMD_HELPER_MEDIA_TYPE_VIDEO,
};

struct fusion_mtmd_helper_media_meta {
    enum fusion_mtmd_helper_media_type type;
    uint32_t width;       // image, video (frame size)
    uint32_t height;
    int32_t  sample_rate; // audio, at the source rate
    float    duration;    // audio, video: in seconds, -1 if unknown
    int32_t  n_frames;    // video: -1 if unknown
};
typedef struct fusion_mtmd_helper_media_meta fusion_mtmd_helper_media_meta;

// metadata of a media file in a buffer, the same formats as fusion_mtmd_helper_bitmap_init_from_buf()
// only the headers are read (ffprobe or opt.video_params.decoder for video), nothing is decoded
// returns 0 on success, 1 if the format is not recognized
// this function is thread-safe
FUSION_MTMD_API int32_t fusion_mtmd_helper_get_media_meta(
                    const unsigned char * buf, size_t len,
                    struct fusion_mtmd_helper_init_opt opt,
                    struct fusion_mtmd_helper_media_meta * out);

// streaming resampler for raw mono F32 PCM (e.g. realtime input), to match fusion_mtmd_get_audio_sample_rate()
// it keeps state between calls, use one per stream
struct fusion_mtmd_helper_resampler;
typedef struct fusion_mtmd_helper_resampler fusion_mtmd_helper_resampler;

// returns NULL on failure
FUSION_MTMD_API fusion_mtmd_helper_resampler * fusion_mtmd_helper_resampler_init(int32_t rate_in, int32_t rate_out);
FUSION_MTMD_API void                    fusion_mtmd_helper_resampler_free(fusion_mtmd_helper_resampler * ctx);

// *out is valid until the next call
// returns the number of output samples (can be 0), < 0 on error
FUSION_MTMD_API int64_t fusion_mtmd_helper_resampler_process(fusion_mtmd_helper_resampler * ctx, const float * in, size_t n_in, const float ** out);

// helper to count the total number of tokens from a list of chunks, useful to keep track of KV cache
FUSION_MTMD_API size_t fusion_mtmd_helper_get_n_tokens(const fusion_mtmd_input_chunks * chunks);

// helper to count the total position of tokens from a list of chunks, useful to keep track of n_past
// normally, n_pos is equal to n_tokens, but for M-RoPE it is different
FUSION_MTMD_API fusion_mtmd_text_pos fusion_mtmd_helper_get_n_pos(const fusion_mtmd_input_chunks * chunks);

// helper to get the list of relative positions corresponding to the embedding tokens, to be used by M-RoPE
// out_pos must have length == fusion_mtmd_helper_get_n_tokens(image)
FUSION_MTMD_API void fusion_mtmd_helper_image_get_decoder_pos(const fusion_mtmd_image_tokens * image, fusion_mtmd_text_pos pos_0, struct fusion_mtmd_decoder_pos * out_pos);

// helper function that automatically:
// 1. decode text chunks
// 2. run fusion_mtmd_encode_chunk() on image chunks, then fusion_mtmd_get_output_embd() and then decode the embeddings
// if any of the fusion_mtmd_encode_chunk() or decode calls return non-zero, stop and forward the error
// otherwise, returns 0 on success
// this function is NOT thread-safe
FUSION_MTMD_API int32_t fusion_mtmd_helper_eval_chunks(fusion_mtmd_context * ctx,
                                         struct fusion_mtmd_text_context * lctx,
                                         const fusion_mtmd_input_chunks * chunks,
                                         fusion_mtmd_text_pos n_past,
                                         fusion_mtmd_text_seq_id seq_id,
                                         int32_t n_batch,
                                         bool logits_last,
                                         fusion_mtmd_text_pos * new_n_past);

// works like fusion_mtmd_helper_eval_chunks(), but only for a single chunk
// this function is NOT thread-safe
FUSION_MTMD_API int32_t fusion_mtmd_helper_eval_chunk_single(fusion_mtmd_context * ctx,
                                               struct fusion_mtmd_text_context * lctx,
                                               const fusion_mtmd_input_chunk * chunk,
                                               fusion_mtmd_text_pos n_past,
                                               fusion_mtmd_text_seq_id seq_id,
                                               int32_t n_batch,
                                               bool logits_last,
                                               fusion_mtmd_text_pos * new_n_past);

// one decoded sub-batch of embeddings, passed to fusion_mtmd_helper_post_decode_callback
struct fusion_mtmd_helper_embd_batch {
    int32_t n_tokens;
    const float     * embd;   // [n_tokens, n_embd]
    int32_t           n_embd;
    const fusion_mtmd_text_pos * pos;    // [n_pos, n_tokens], section-major
    int32_t           n_pos;  // 4 for M-RoPE models, 1 otherwise
    fusion_mtmd_text_seq_id      seq_id;
};

typedef int32_t (*fusion_mtmd_helper_post_decode_callback)(const struct fusion_mtmd_helper_embd_batch * batch, void * user_data);

// helper function to decode an image whose embeddings have already been calculated
// this helper will handle batching and pre/post decoding setup (for ex. gemma 3 requires non-causal attention)
// ret 0 on success, -1 on chunk not being a valid image chunk, 1 on decode failure
FUSION_MTMD_API int32_t fusion_mtmd_helper_decode_image_chunk(fusion_mtmd_context * ctx,
                                                struct fusion_mtmd_text_context * lctx,
                                                const fusion_mtmd_input_chunk * chunk,
                                                float * encoded_embd,
                                                fusion_mtmd_text_pos n_past,
                                                fusion_mtmd_text_seq_id seq_id,
                                                int32_t n_batch,
                                                fusion_mtmd_text_pos * new_n_past,
                                                fusion_mtmd_helper_post_decode_callback callback,
                                                void * user_data);

//
// video input helpers (requires ffmpeg/ffprobe installed on the system, or a fusion_mtmd_helper_video_decoder)
// the notion of video only exists at the helper level, it is not visible to the core fusion_mtmd library
//
// NOTE: this implementation is model-agnostic, it can be used with any vision-capable model
//       however, it may not be accurate for some specific models
//       (this is expected for now, to keep the implementation simple)
//

struct fusion_mtmd_helper_video_info {
    uint32_t width;
    uint32_t height;
    float    fps;      // effective fps (fps_target if set, else original video fps)
    int32_t  n_frames; // estimated total frames at effective fps (-1 if unknown)
};

// note: fusion_mtmd_helper_video_init_params is defined at the top, as it is part of fusion_mtmd_helper_init_opt

// returns NULL on failure (no decoder, ffprobe not found, file unreadable, etc.)
FUSION_MTMD_API fusion_mtmd_helper_video * fusion_mtmd_helper_video_init(
                    const struct fusion_mtmd_context * mctx,
                    const char * path,
                    struct fusion_mtmd_helper_video_init_params params);

// Same as fusion_mtmd_helper_video_init(), but reads from an in-memory buffer.
// The caller does not need to keep the buffer alive.
FUSION_MTMD_API fusion_mtmd_helper_video * fusion_mtmd_helper_video_init_from_buf(
                    const struct fusion_mtmd_context * mctx,
                    const unsigned char * buf, size_t len,
                    struct fusion_mtmd_helper_video_init_params params);
FUSION_MTMD_API void fusion_mtmd_helper_video_free(fusion_mtmd_helper_video * ctx);
FUSION_MTMD_API struct fusion_mtmd_helper_video_info fusion_mtmd_helper_video_get_info(const fusion_mtmd_helper_video * ctx);

// Read the next item from the video stream; exactly one of out_bitmap or out_text is set per call.
// *out_bitmap - heap-allocated; caller must free with fusion_mtmd_bitmap_free()
// *out_text   - heap-allocated (always via strdup/malloc); caller must free with free()
// returns 0 on success, -1 on EOF, -2 on error
FUSION_MTMD_API int32_t fusion_mtmd_helper_video_read_next(fusion_mtmd_helper_video * ctx,
            fusion_mtmd_bitmap ** out_bitmap,
            char ** out_text);

struct fusion_mtmd_helper_cap {
    bool chat; // false for tts-only models (no chat template) and realtime transcription models (token delay)

    // input capabilities
    bool vision;
    bool audio;
    bool video; // built-in decoder only (FUSION_MTMD_VIDEO), a custom decoder is not counted

    // realtime capabilities
    bool audio_stream; // realtime transcription, see fusion_mtmd_audio_stream_init()
    bool audio_duplex; // full duplex (e.g. Hibiki): the model speaks while it listens, see the moshi pipeline of fusion_mtmd_helper_gen_audio

    // output capabilities
    bool text_gen; // false for an audio-only model (tts-only, no chat template)
    bool audio_gen;
    bool audio_gen_spk_ref; // accepts a speaker reference audio for voice cloning
};
typedef struct fusion_mtmd_helper_cap fusion_mtmd_helper_cap;

// mctx can be NULL (text-only model)
FUSION_MTMD_API struct fusion_mtmd_helper_cap fusion_mtmd_helper_get_capabilities(const struct fusion_mtmd_text_model * model, const struct fusion_mtmd_context * mctx);

DEPRECATED(FUSION_MTMD_API bool fusion_mtmd_helper_model_can_chat(const struct fusion_mtmd_text_context * lctx, const struct fusion_mtmd_context * mctx),
           "use fusion_mtmd_helper_get_capabilities() instead");
DEPRECATED(FUSION_MTMD_API bool fusion_mtmd_helper_support_video(const struct fusion_mtmd_context * ctx),
           "use fusion_mtmd_helper_get_capabilities() instead");

//
// Audio generation helpers
// (early-stage experimental, subjected to breaking changes)
//

// audio generation helper context
// contains accumulator for generated audio features and PCM audio
struct fusion_mtmd_helper_gen_audio;
typedef struct fusion_mtmd_helper_gen_audio fusion_mtmd_helper_gen_audio;

enum fusion_mtmd_helper_gen_audio_outtype {
    FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM, // raw F32 PCM, channels interleaved
    FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV, // WAV PCM 16-bit LE
};
// what a response that continues a sequence (n_past > 0) outputs
enum fusion_mtmd_helper_gen_audio_out_mode {
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUTO,  // the model switches between text and audio itself
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_TEXT,
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_AUDIO,
    FUSION_MTMD_HELPER_GEN_AUDIO_OUT_MIXED, // interleaved text and audio
};
struct fusion_mtmd_helper_gen_audio_inp {
    bool stream; // if true, output() must be called after each step_gen()
    fusion_mtmd_text_seq_id seq_id;

    // the text to speak; for a model with a "tts" chat template (e.g. LFM3-Audio), the prompt rendered from it
    const char * prompt;
    size_t       prompt_len;

    // > 0: continue a sequence of n_past positions with raw text (LFM3-Audio only)
    int32_t n_past;
    enum fusion_mtmd_helper_gen_audio_out_mode out_mode; // n_past > 0 only (default: auto)

    fusion_mtmd_bitmap * speaker_ref; // optional, can be NULL: audio to clone, or a voice bitmap
    const char * speaker_ref_text; // optional, can be NULL: transcript of speaker_ref, for models that use it to clone the voice (e.g. Fish S2, Qwen3-TTS)
    const char * lang; // optional, can be NULL

    int32_t  top_k;
    float    top_p;
    float    temp; // audio frame temperature if the model supports it, < 0 = model default, 0 = greedy
    uint32_t seed; // UINT32_MAX for random (default: random)

    // delivery (only for models that support it); other models reject non-default values
    float speed;    // speaking speed relative to a typical pace, > 0 (default: 1.0 = the model's own pace)
    float loudness; // target loudness in LUFS, < 0 (default: 0.0 = the model's own loudness)

    // classifier-free guidance scale of the audio codes, > 0, 1.0 = no guidance (only for models that support it)
    // default: 0.0 = the model's own; other models reject non-default values
    float cfg_scale;

    // steps of the flow-matching ODE solver, fewer is faster with less accurate audio (only for models that support it)
    // default: 0 = the model's own; other models reject non-default values
    int32_t flow_steps;

    enum fusion_mtmd_helper_gen_audio_outtype out_type;
};

FUSION_MTMD_API struct fusion_mtmd_helper_gen_audio_inp fusion_mtmd_helper_gen_audio_inp_default(void);

// returns nullptr if the context cannot run the pipeline of the model (e.g. a context too small)
FUSION_MTMD_API fusion_mtmd_helper_gen_audio * fusion_mtmd_helper_gen_audio_init(
                                    struct fusion_mtmd_text_context * lctx,
                                    struct fusion_mtmd_context * mctx);

FUSION_MTMD_API void fusion_mtmd_helper_gen_audio_free(fusion_mtmd_helper_gen_audio * ctx);

FUSION_MTMD_API void fusion_mtmd_helper_gen_audio_reset(fusion_mtmd_helper_gen_audio * ctx);

// frame limit for a caller that has none of its own (e.g. no -n); 0 = step_gen() stops by itself
FUSION_MTMD_API int32_t fusion_mtmd_helper_gen_audio_max_frames(const fusion_mtmd_helper_gen_audio * ctx);

// returns 0 on success, 2 if the input is invalid for the model (e.g. unsupported speed or loudness), 1 on other errors
FUSION_MTMD_API int32_t fusion_mtmd_helper_gen_audio_set_input(
                        fusion_mtmd_helper_gen_audio * ctx,
                        const struct fusion_mtmd_helper_gen_audio_inp * inp);

// processes at most n_batch prompt tokens per call, n_batch must not exceed fusion_mtmd_text_n_batch() of the context
// returns: >0 = number of prompt tokens remaining, 0 = done, <0 = error
FUSION_MTMD_API int32_t fusion_mtmd_helper_gen_audio_step_prompt(
                        fusion_mtmd_helper_gen_audio * ctx,
                        int32_t n_batch);

// generates one frame; must only be called after step_prompt() has returned 0
// sampled can be FUSION_MTMD_TEXT_TOKEN_NULL for pipelines with no discrete backbone token
// out_stop (optional) is set on end-of-speech, the caller must then stop the loop
// h_state_out is valid until next step_gen() or reset() call, null if no frame is generated
FUSION_MTMD_API int32_t fusion_mtmd_helper_gen_audio_step_gen(
                        fusion_mtmd_helper_gen_audio * ctx,
                        fusion_mtmd_text_token sampled,
                        const float *  h_state_in,
                        const float ** h_state_out,
                        bool * out_stop);

// true if the next step_gen() takes a text token: the caller samples it from the logits and passes it as sampled
// false if the next step generates an audio frame from h_state_in
FUSION_MTMD_API bool fusion_mtmd_helper_gen_audio_next_is_text(fusion_mtmd_helper_gen_audio * ctx);

// bias for the text tokens the caller samples (e.g. no switch to audio in a text-only response), n_bias is set to its size
FUSION_MTMD_API const fusion_mtmd_text_logit_bias * fusion_mtmd_helper_gen_audio_get_logit_bias(fusion_mtmd_helper_gen_audio * ctx, size_t * n_bias);

// bias for the text the caller samples while it transcribes an audio stream opened with a prompt (see fusion_mtmd_audio_stream_params)
// writes up to n_max entries to out, returns the size of the bias
FUSION_MTMD_API int32_t fusion_mtmd_helper_audio_stream_get_logit_bias(const fusion_mtmd_context * mctx, const struct fusion_mtmd_text_model * model,
                                                         fusion_mtmd_text_logit_bias * out, int32_t n_max);

// out_data valid until next get_output() or reset() call
// out_n_samples (optional, can be NULL) receives the number of generated PCM samples per channel (see fusion_mtmd_gen_audio_info::n_channels)
// if inp->stream is true: returns only audio produced since the previous call, and
// *out_data_len == 0 whenever a full window_frames batch hasn't accumulated yet
FUSION_MTMD_API int32_t fusion_mtmd_helper_gen_audio_get_output(
                        fusion_mtmd_helper_gen_audio * ctx,
                        int32_t * out_sample_rate,
                        const char ** out_data,
                        size_t * out_data_len,
                        int64_t * out_n_samples);

// forces any buffered codes through code2wav now, regardless of window_frames;
// call once when generation has ended, before the last get_output() in stream mode
FUSION_MTMD_API int32_t fusion_mtmd_helper_gen_audio_flush(fusion_mtmd_helper_gen_audio * ctx);

#ifdef __cplusplus
} // extern "C"
#endif

#ifdef __cplusplus
#include <set>
#include <memory>
#include <string>
#include <vector>

namespace fusion_mtmd_helper {

//
// C++ wrappers
//

// video-related C++ wrappers
struct fusion_mtmd_helper_video_deleter {
    void operator()(fusion_mtmd_helper_video * val) { fusion_mtmd_helper_video_free(val); }
};
using video_ptr = std::unique_ptr<fusion_mtmd_helper_video, fusion_mtmd_helper_video_deleter>;

// audio input-related C++ wrappers
struct fusion_mtmd_helper_resampler_deleter {
    void operator()(fusion_mtmd_helper_resampler * val) { fusion_mtmd_helper_resampler_free(val); }
};
using resampler_ptr = std::unique_ptr<fusion_mtmd_helper_resampler, fusion_mtmd_helper_resampler_deleter>;

// audio generation-related C++ wrappers
struct fusion_mtmd_helper_gen_audio_deleter {
    void operator()(fusion_mtmd_helper_gen_audio * val) { fusion_mtmd_helper_gen_audio_free(val); }
};
using gen_audio_ptr = std::unique_ptr<fusion_mtmd_helper_gen_audio, fusion_mtmd_helper_gen_audio_deleter>;
struct gen_audio {

    // sub-struct, RAII wrapper for fusion_mtmd_helper_gen_audio_inp
    struct inp {
        fusion_mtmd_helper_gen_audio_inp data = fusion_mtmd_helper_gen_audio_inp_default();
        std::string prompt_str;
        std::string lang_str;
        std::string speaker_ref_text_str;
        fusion_mtmd::bitmap_ptr speaker_ref_ptr;

        inp()                             = default;
        inp(inp &&)                       = default;
        inp & operator=(inp &&)           = default;
        inp(const inp &)                  = delete;
        inp & operator=(const inp &)      = delete;

        void set_prompt     (std::string p)        { prompt_str = std::move(p); }
        void set_lang       (std::string l)        { lang_str   = std::move(l); }
        void set_speaker_ref(fusion_mtmd::bitmap_ptr bmp) { speaker_ref_ptr = std::move(bmp); }
        void set_speaker_ref_text(std::string t)   { speaker_ref_text_str = std::move(t); }

        // pointers are only valid as long as *this is alive
        const fusion_mtmd_helper_gen_audio_inp * get() {
            data.prompt      = prompt_str.c_str();
            data.prompt_len  = prompt_str.size();
            data.lang        = lang_str.empty() ? nullptr : lang_str.c_str();
            data.speaker_ref = speaker_ref_ptr.get();
            data.speaker_ref_text = speaker_ref_text_str.empty() ? nullptr : speaker_ref_text_str.c_str();
            return &data;
        }
    };

    gen_audio_ptr ctx;
    void init(struct fusion_mtmd_text_context * lctx, struct fusion_mtmd_context * mctx) {
        ctx.reset(fusion_mtmd_helper_gen_audio_init(lctx, mctx));
    }
    bool valid() const {
        return ctx.get() != nullptr;
    }
    // caller's limit if > 0, else the limit of the model
    int32_t max_frames(int32_t n_predict) const {
        const int32_t n_model = fusion_mtmd_helper_gen_audio_max_frames(ctx.get());
        return n_predict > 0 ? n_predict : n_model > 0 ? n_model : INT32_MAX;
    }
    void reset() {
        fusion_mtmd_helper_gen_audio_reset(ctx.get());
    }
    int32_t set_input(const struct fusion_mtmd_helper_gen_audio_inp * inp) {
        return fusion_mtmd_helper_gen_audio_set_input(ctx.get(), inp);
    }
    int32_t step_prompt(int32_t n_batch) {
        return fusion_mtmd_helper_gen_audio_step_prompt(ctx.get(), n_batch);
    }
    int32_t step_gen(fusion_mtmd_text_token sampled, const float * h_state, const float ** h_state_out, bool * out_stop = nullptr) {
        return fusion_mtmd_helper_gen_audio_step_gen(ctx.get(), sampled, h_state, h_state_out, out_stop);
    }
    bool next_is_text() {
        return fusion_mtmd_helper_gen_audio_next_is_text(ctx.get());
    }
    std::vector<fusion_mtmd_text_logit_bias> logit_bias() {
        size_t n = 0;
        const fusion_mtmd_text_logit_bias * bias = fusion_mtmd_helper_gen_audio_get_logit_bias(ctx.get(), &n);
        return std::vector<fusion_mtmd_text_logit_bias>(bias, bias + n);
    }
    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples = nullptr) {
        return fusion_mtmd_helper_gen_audio_get_output(ctx.get(), out_sample_rate, out_data, out_data_len, out_n_samples);
    }
    int32_t flush() {
        return fusion_mtmd_helper_gen_audio_flush(ctx.get());
    }
};

inline std::vector<fusion_mtmd_text_logit_bias> audio_stream_logit_bias(const fusion_mtmd_context * mctx, const fusion_mtmd_text_model * model) {
    std::vector<fusion_mtmd_text_logit_bias> bias(fusion_mtmd_helper_audio_stream_get_logit_bias(mctx, model, nullptr, 0));
    fusion_mtmd_helper_audio_stream_get_logit_bias(mctx, model, bias.data(), (int32_t) bias.size());
    return bias;
}

} // namespace fusion_mtmd_helper

//
// test API (C++ only)
// internals of fusion_mtmd_helper_video, do not use in applications
//

struct fusion_mtmd_helper_video_seq {
    float fps_target = 0.0f;
    fusion_mtmd_helper_video_info info = {};
    std::string id;

    bool    src_alive     = false;
    bool    placeholder   = false; // frames carry dims only (token counting)
    int32_t current_frame = 0;

    std::string prompt_start         = "Video:";
    int32_t     timestamp_interval_ms = 5000;
    float       next_timestamp_ms     = 0.0f;

    fusion_mtmd_video_template tmpl = FUSION_MTMD_VIDEO_TEMPLATE_DEFAULT;

    int32_t     target_frames = 0;
    int32_t     out_width     = 0;
    int32_t     out_height    = 0;

    std::vector<int32_t> frame_indices;
    size_t      next_index = 0;
    int32_t     src_frame  = 0;
    double      src_fps    = 0.0;

    std::vector<uint8_t> frame_buf;
    std::string   pending_text;
    fusion_mtmd_bitmap * pending_frame = nullptr;

    int32_t            n_src_frames = 0;
    int                audio_rate   = 0;
    std::vector<float> soundtrack;
    fusion_mtmd_bitmap *      pending_audio = nullptr;
    bool          start_emitted = false;

    fusion_mtmd_helper_video_seq() = default;
    fusion_mtmd_helper_video_seq(const fusion_mtmd_helper_video_seq &) = delete;
    fusion_mtmd_helper_video_seq & operator=(const fusion_mtmd_helper_video_seq &) = delete;
    virtual ~fusion_mtmd_helper_video_seq();

    virtual bool read_raw_frame() = 0;
    virtual bool skip_raw_frame() { return read_raw_frame(); }

    void configure(const fusion_mtmd_video_config & cfg, const fusion_mtmd_helper_video_stream_info & src, float fps_target_arg);

    // pick the frames of fps_target by index, for a source that yields every frame
    void sample_by_index(const fusion_mtmd_helper_video_stream_info & src);
    // pcm: mono, starting at the first video frame
    void set_soundtrack(const float * pcm, size_t n, int rate);

    int32_t ts_per_n_frames() const;

    fusion_mtmd_bitmap * soundtrack_slice(int32_t idx) const;
    fusion_mtmd_bitmap * read_next_frame();
    int32_t read_next(fusion_mtmd_bitmap ** out_bitmap, char ** out_text);
};
#endif

#endif
