/*
 * Ported from tools/mtmd/mtmd.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#ifndef FUSION_MTMD_H
#define FUSION_MTMD_H

#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "quant/fusion_mtmd_text.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
#include <map>
#include <string>
#include <vector>
#include <cinttypes>
#include <memory>
#endif

/**
 * libfusion_mtmd: A library for multimodal support in Transformers-Fusion.
 *
 * WARNING: This API is experimental and subject to many BREAKING CHANGES.
 *          Issues related to API usage may receive lower priority support.
 *
 * For usage, see the example in the fusion_mtmd_cli tool
 * (src/fusion_mtmd/fusion_mtmd_cli.cpp).
 *
 * For contributors:
 * - Make sure the C API is aligned with the text-model C API
 *   (as in fusion_mtmd_text.h)
 * - Do not include model name (e.g., qwen, gemma) in the API, use generic terms instead
 * - Keep the API minimal, do not expose internal details unless necessary
 */

#ifdef FUSION_MTMD_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef FUSION_MTMD_BUILD
#            define FUSION_MTMD_API __declspec(dllexport)
#        else
#            define FUSION_MTMD_API __declspec(dllimport)
#        endif
#    else
#        define FUSION_MTMD_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define FUSION_MTMD_API
#endif

#ifndef DEPRECATED
#    if defined(__GNUC__) || defined(__clang__)
#        define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#    elif defined(_MSC_VER)
#        define DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#    else
#        define DEPRECATED(func, hint) func
#    endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum fusion_mtmd_input_chunk_type {
    FUSION_MTMD_INPUT_CHUNK_TYPE_TEXT,
    FUSION_MTMD_INPUT_CHUNK_TYPE_IMAGE,
    FUSION_MTMD_INPUT_CHUNK_TYPE_AUDIO,
    FUSION_MTMD_INPUT_CHUNK_TYPE_COUNT, // for validation
};

// how the frames and timestamps of a video are laid out in the prompt
enum fusion_mtmd_video_template {
    FUSION_MTMD_VIDEO_TEMPLATE_DEFAULT,   // "Video:" prefix, then a "[XmY.YYs]" timestamp every N ms
    FUSION_MTMD_VIDEO_TEMPLATE_LFM3,      // "<X.X seconds>" before every group of 2 frames
    FUSION_MTMD_VIDEO_TEMPLATE_LFM3_OMNI, // same as LFM3, then the soundtrack of each group, as an audio bitmap after its frames
    FUSION_MTMD_VIDEO_TEMPLATE_QWEN3VL,   // "<X.X seconds>" before every group of 2 frames, no markers around the whole video
};

// opaque types
struct fusion_mtmd_context;
struct fusion_mtmd_bitmap;
struct fusion_mtmd_image_tokens;
struct fusion_mtmd_input_chunk;
struct fusion_mtmd_input_chunks;
struct fusion_mtmd_batch;
struct fusion_mtmd_gen_state;

struct fusion_mtmd_input_text {
    const char * text;
    size_t text_len;
    bool add_special;
    bool parse_special;
};

struct fusion_mtmd_input_part {
    // only text or bitmap can be set, not both
    const struct fusion_mtmd_input_text * text;
    const struct fusion_mtmd_bitmap * bitmap;
};


//
// C API
//

typedef struct fusion_mtmd_context      fusion_mtmd_context;
typedef struct fusion_mtmd_bitmap       fusion_mtmd_bitmap;
typedef struct fusion_mtmd_image_tokens fusion_mtmd_image_tokens;
typedef struct fusion_mtmd_input_chunk  fusion_mtmd_input_chunk;
typedef struct fusion_mtmd_input_chunks fusion_mtmd_input_chunks;
typedef struct fusion_mtmd_input_text   fusion_mtmd_input_text;
typedef struct fusion_mtmd_input_part   fusion_mtmd_input_part;
typedef struct fusion_mtmd_batch        fusion_mtmd_batch;
typedef struct fusion_mtmd_gen_state    fusion_mtmd_gen_state;

typedef bool (*fusion_mtmd_progress_callback)(float progress, void * user_data);

struct fusion_mtmd_context_params {
    bool use_gpu;
    quant_tensor_backend_dev_t device;
    bool print_timings;
    int n_threads;
    const char * image_marker; // deprecated, use media_marker instead
    const char * media_marker;
    enum fusion_mtmd_text_flash_attn_type flash_attn_type;
    bool warmup; // whether to run a warmup encode pass after initialization

    // limit number of image tokens, only for vision models with dynamic resolution
    int image_min_tokens; // minimum number of tokens for image input (default: read from metadata)
    int image_max_tokens; // maximum number of tokens for image input (default: read from metadata)

    // callback function passed over to fusion_mtmd proper
    quant_tensor_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    // batching params
    int32_t batch_max_tokens; // maximum number of output tokens in a batch
                              // (note: this is not a hard-limit, the first image will always be added even if it exceeds this limit)
                              // (default: 1024)

    // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
    // If the provided progress_callback returns true, model loading continues.
    // If it returns false, model loading is immediately aborted.
    fusion_mtmd_progress_callback progress_callback;
    void * progress_callback_user_data;
};

FUSION_MTMD_API const char * fusion_mtmd_default_marker(void);

FUSION_MTMD_API struct fusion_mtmd_context_params fusion_mtmd_context_params_default(void);

// initialize the fusion_mtmd context
// return nullptr on failure
FUSION_MTMD_API fusion_mtmd_context * fusion_mtmd_init_from_file(const char * mmproj_fname,
                                            const struct fusion_mtmd_text_model * text_model,
                                            const struct fusion_mtmd_context_params ctx_params);

FUSION_MTMD_API void fusion_mtmd_free(fusion_mtmd_context * ctx);

// whether we need to set non-causal mask before fusion_mtmd_text_decode
// if chunk is nullptr, we assume the default case where chunk is an image chunk
FUSION_MTMD_API bool fusion_mtmd_decode_use_non_causal(const fusion_mtmd_context * ctx, const fusion_mtmd_input_chunk * chunk);

// whether the current model use M-RoPE for fusion_mtmd_text_decode
FUSION_MTMD_API bool fusion_mtmd_decode_use_mrope(const fusion_mtmd_context * ctx);

// whether the current model supports vision input
FUSION_MTMD_API bool fusion_mtmd_support_vision(const fusion_mtmd_context * ctx);

// whether the current model supports audio input
FUSION_MTMD_API bool fusion_mtmd_support_audio(const fusion_mtmd_context * ctx);

// get audio sample rate in Hz, for example 16000 for Whisper
// return -1 if audio is not supported
FUSION_MTMD_API int fusion_mtmd_get_audio_sample_rate(const fusion_mtmd_context * ctx);

// recommended video input for the current model, given the source video
// fields set to 0 mean "no preference, use the caller's default"
struct fusion_mtmd_video_config {
    enum fusion_mtmd_video_template tmpl;
    float   fps;          // frame sampling rate
    int32_t n_frames;     // number of frames to sample
    int32_t frame_width;  // size to resize the frames to
    int32_t frame_height;
};
// src_n_frames and src_fps can be <= 0 if unknown
FUSION_MTMD_API struct fusion_mtmd_video_config fusion_mtmd_get_video_config(const fusion_mtmd_context * ctx,
                                                        int32_t src_width, int32_t src_height,
                                                        int32_t src_n_frames, float src_fps);

// get the current marker string
FUSION_MTMD_API const char * fusion_mtmd_get_marker(const fusion_mtmd_context * ctx);

// fusion_mtmd_bitmap
//
// if bitmap is image:
//     length of data must be nx * ny * 3
//     the data is in RGBRGBRGB... format
//     note: some video-capable models (i.e. qwen-vl) can merge consecutive bitmaps
//           into one chunk; fusion_mtmd_tokenize() handles this, but remember to set
//           fusion_mtmd_bitmap_set_mergeable(true) and fusion_mtmd_bitmap_set_is_video(true) for every frame
// if bitmap is audio:
//     length of data must be n_samples * sizeof(float)
//     the data is in float format (PCM F32)
// if bitmap is voice (see fusion_mtmd_gen_audio_get_voice()):
//     nx = n_embd, ny = number of rows, data is F32 rows (can be empty), id is the voice name
//
// if data == nullptr:
//     the bitmap is considered "empty", and will be treated as a placeholder for counting tokens
//     you can pass the bitmap via fusion_mtmd_tokenize(), then call fusion_mtmd_*_get_n_tokens() to count the tokens
//     note: passing a placeholder bitmap to fusion_mtmd_encode() will return an error
FUSION_MTMD_API fusion_mtmd_bitmap *         fusion_mtmd_bitmap_init           (uint32_t nx, uint32_t ny, const unsigned char * data);
FUSION_MTMD_API fusion_mtmd_bitmap *         fusion_mtmd_bitmap_init_from_audio(size_t n_samples,         const float         * data);
FUSION_MTMD_API uint32_t              fusion_mtmd_bitmap_get_nx     (const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API uint32_t              fusion_mtmd_bitmap_get_ny     (const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API const unsigned char * fusion_mtmd_bitmap_get_data   (const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API size_t                fusion_mtmd_bitmap_get_n_bytes(const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API bool                  fusion_mtmd_bitmap_is_audio   (const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API bool                  fusion_mtmd_bitmap_is_voice   (const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API void                  fusion_mtmd_bitmap_free       (fusion_mtmd_bitmap * bitmap);
// bitmap ID is optional, but useful for KV cache tracking
// these getters/setters are dedicated functions, so you can for example calculate the hash of the image based on fusion_mtmd_bitmap_get_data()
FUSION_MTMD_API const char * fusion_mtmd_bitmap_get_id(const fusion_mtmd_bitmap * bitmap);
FUSION_MTMD_API void         fusion_mtmd_bitmap_set_id(fusion_mtmd_bitmap * bitmap, const char * id);
// if true, this bitmap can be merged (temporal merge) with an adjacent mergeable bitmap by certain video input models
FUSION_MTMD_API void         fusion_mtmd_bitmap_set_mergeable(fusion_mtmd_bitmap * bitmap, bool mergeable);
// on a frame: video frames must be both mergeable and is_video
// on a lazy bitmap: the expanded chunks are one video, wrapped by the model's video begin/end tokens
//                   with FUSION_MTMD_VIDEO_TEMPLATE_LFM3_OMNI, its audio bitmaps are the pieces of one soundtrack, in order
FUSION_MTMD_API void         fusion_mtmd_bitmap_set_is_video(fusion_mtmd_bitmap * bitmap, bool is_video);
// transcript of an audio bitmap is optional, some TTS models use it to clone the speaker voice more closely (--tts-speaker-text)
FUSION_MTMD_API void         fusion_mtmd_bitmap_set_transcript(fusion_mtmd_bitmap * bitmap, const char * transcript);

// fusion_mtmd_bitmap lazy
//
// this is a special bitmap that:
// - does not hold the actual data
// - can be expanded into one or more chunks (either media to text chunks)
// user must provide a callback to fill in the data when fusion_mtmd_tokenize() is called
// this is useful for large video inputs:
// - allow reading video frame by frame, without loading the entire video into memory
// - allow tracking the whole video with a single ID (for example, the file hash)

// set (*out_bitmap) to non-nullptr to emit a bitmap chunk; it will be freed automatically
// set (*out_text) to non-nullptr to emit a text chunk; it must be heap-allocated, null-terminated and will be freed automatically
// either out_bitmap or out_text can be set, but not both
// out_bitmap cannot be another lazy bitmap (no nested lazy allowed)
// return value:
//    0 on success
//   -1 on EOF (signal to fusion_mtmd_tokenize to move on)
//   -2 on error (signal to fusion_mtmd_tokenize to abort)
typedef int(* fusion_mtmd_bitmap_lazy_callback)(
    size_t chunk_idx,
    void * user_data,
    fusion_mtmd_bitmap ** out_bitmap,
    char ** out_text);

FUSION_MTMD_API fusion_mtmd_bitmap * fusion_mtmd_bitmap_init_lazy(const fusion_mtmd_context * ctx,
                                             const char * id, // usually set to file hash
                                             void * user_data,
                                             fusion_mtmd_bitmap_lazy_callback callback);

// fusion_mtmd_input_chunks
//
// this is simply a list of fusion_mtmd_input_chunk
// the elements can only be populated via fusion_mtmd_tokenize()
FUSION_MTMD_API fusion_mtmd_input_chunks *      fusion_mtmd_input_chunks_init(void);
FUSION_MTMD_API size_t                   fusion_mtmd_input_chunks_size(const fusion_mtmd_input_chunks * chunks);
FUSION_MTMD_API const fusion_mtmd_input_chunk * fusion_mtmd_input_chunks_get (const fusion_mtmd_input_chunks * chunks, size_t idx);
FUSION_MTMD_API void                     fusion_mtmd_input_chunks_free(fusion_mtmd_input_chunks * chunks);

// fusion_mtmd_input_chunk
//
// the instance will be constructed via fusion_mtmd_tokenize()
// it will be freed along with fusion_mtmd_input_chunks
FUSION_MTMD_API enum fusion_mtmd_input_chunk_type fusion_mtmd_input_chunk_get_type        (const fusion_mtmd_input_chunk * chunk);
FUSION_MTMD_API const fusion_mtmd_text_token *        fusion_mtmd_input_chunk_get_tokens_text (const fusion_mtmd_input_chunk * chunk, size_t * n_tokens_output);
FUSION_MTMD_API const fusion_mtmd_image_tokens *  fusion_mtmd_input_chunk_get_tokens_image(const fusion_mtmd_input_chunk * chunk);
FUSION_MTMD_API size_t                     fusion_mtmd_input_chunk_get_n_tokens    (const fusion_mtmd_input_chunk * chunk);
// returns nullptr for ID on text chunk
FUSION_MTMD_API const char *               fusion_mtmd_input_chunk_get_id          (const fusion_mtmd_input_chunk * chunk);
// number of temporal positions (equals to max(t,h,w) for M-RoPE; equals to n_tokens otherwise)
FUSION_MTMD_API fusion_mtmd_text_pos                  fusion_mtmd_input_chunk_get_n_pos       (const fusion_mtmd_input_chunk * chunk);

// in case you want to use custom logic to handle the chunk (i.e. KV cache management)
// you can move the chunk ownership to your own code by copying it
// remember to free the chunk when you are done with it
FUSION_MTMD_API fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_copy(const fusion_mtmd_input_chunk * chunk);
FUSION_MTMD_API void               fusion_mtmd_input_chunk_free(fusion_mtmd_input_chunk * chunk);

// similar to fusion_mtmd_input_chunk_copy, but returns a placeholder chunk
FUSION_MTMD_API fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_get_placeholder(const fusion_mtmd_input_chunk * chunk);

// save/load an input chunk to/from a buffer (useful for KV save/load)
// important: only chunk's metadata will be saved, the actual image/audio data will not be saved
// the loaded chunk will always be a placeholder, cannot be used for fusion_mtmd_encode() or fusion_mtmd_batch_encode()
// out_buf can be nullptr (to query expected_out_len)
// returns 0 on success, non-zero on failure
FUSION_MTMD_API int32_t            fusion_mtmd_input_chunk_save(const fusion_mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len);
// returns nullptr on failure
FUSION_MTMD_API fusion_mtmd_input_chunk * fusion_mtmd_input_chunk_load(const char * buf, size_t len);


// fusion_mtmd_image_tokens
//
// the instance will be constructed via fusion_mtmd_tokenize()
// it will be freed along with fusion_mtmd_input_chunk
DEPRECATED(FUSION_MTMD_API size_t fusion_mtmd_image_tokens_get_n_tokens(const fusion_mtmd_image_tokens * image_tokens),
           "use fusion_mtmd_input_chunk_get_n_tokens() instead");
DEPRECATED(FUSION_MTMD_API const char * fusion_mtmd_image_tokens_get_id(const fusion_mtmd_image_tokens * image_tokens),
           "use fusion_mtmd_input_chunk_get_id() instead");
// number of temporal positions (equals to max(t,h,w) for M-RoPE; equals to n_tokens otherwise)
DEPRECATED(FUSION_MTMD_API fusion_mtmd_text_pos fusion_mtmd_image_tokens_get_n_pos(const fusion_mtmd_image_tokens * image_tokens),
           "use fusion_mtmd_input_chunk_get_n_pos() instead");

DEPRECATED(FUSION_MTMD_API size_t fusion_mtmd_image_tokens_get_nx(const fusion_mtmd_image_tokens * image_tokens),
           "use fusion_mtmd_image_tokens_get_decoder_pos() instead");
DEPRECATED(FUSION_MTMD_API size_t fusion_mtmd_image_tokens_get_ny(const fusion_mtmd_image_tokens * image_tokens),
           "use fusion_mtmd_image_tokens_get_decoder_pos() instead");

struct fusion_mtmd_decoder_pos {
    uint32_t t;
    uint32_t x;
    uint32_t y;
    uint32_t z; // unused for now, reserved for future use
};
// get position for decoder attention, to be used by M-RoPE models
// i is the index of the embedding token, ranging from 0 to fusion_mtmd_image_tokens_get_n_tokens() - 1
// pos_0 is the absolute position of the first token
// return relative position (for example, embedding 0 will have position (0, 0, 0); remember to adjust it to the current absolute position)
FUSION_MTMD_API struct fusion_mtmd_decoder_pos fusion_mtmd_image_tokens_get_decoder_pos(const fusion_mtmd_image_tokens * image_tokens, fusion_mtmd_text_pos pos_0, size_t i);

// tokenize an input text prompt and a list of bitmaps (image/audio)
// the prompt must have the input media marker (default: "<__media__>") in it
// the default marker is defined by fusion_mtmd_default_marker()
// the marker will be replaced with the media chunk
// for example:
//   "here is an image: <__media__>\ndescribe it in detail."
//   this will gives 3 chunks:
//   1. "here is an image: <start_of_image>"
//   2. (image/audio tokens)
//   3. "<end_of_image>\ndescribe it in detail."
// number of bitmaps must be equal to the number of markers in the prompt
// this function is thread-safe (shared ctx)
// return values:
//   0 on success
//   1 on number of bitmaps not matching the number of markers
//   2 on media preprocessing error
FUSION_MTMD_API int32_t fusion_mtmd_tokenize(const fusion_mtmd_context * ctx,
                               fusion_mtmd_input_chunks * output,
                               const fusion_mtmd_input_text * text,
                               const fusion_mtmd_bitmap * const * bitmaps,
                               size_t n_bitmaps);

// same as fusion_mtmd_tokenize(), but takes an array of fusion_mtmd_input_part
// use cases:
// - when you don't want to use media markers (they will be tokenized as normal text)
// - when you want to control parse_special for each text part
// note: per-part add_special will be ignored
// return 1 if a part has both text and bitmap set (or neither)
FUSION_MTMD_API int32_t fusion_mtmd_tokenize_from_parts(const fusion_mtmd_context * ctx,
                                          fusion_mtmd_input_chunks * output,
                                          const fusion_mtmd_input_part * const * parts,
                                          size_t n_parts,
                                          bool add_special);

DEPRECATED(FUSION_MTMD_API int32_t fusion_mtmd_encode(fusion_mtmd_context * ctx, const fusion_mtmd_image_tokens * image_tokens),
           "use fusion_mtmd_encode_chunk() instead");

// text chunk will be ignored silently, only media chunk will be encoded
// the output is stored in ctx: do not call it from several threads at once
// returns 0 on success
// returns 1 on generic error
FUSION_MTMD_API int32_t fusion_mtmd_encode_chunk(fusion_mtmd_context * ctx,
                                   const fusion_mtmd_input_chunk * chunk);

// get output embeddings from the last encode pass
// the reading size (in bytes) is equal to:
// fusion_mtmd_text_model_n_embd_inp(model) * fusion_mtmd_input_chunk_get_n_tokens(chunk) * sizeof(float)
FUSION_MTMD_API float * fusion_mtmd_get_output_embd(fusion_mtmd_context * ctx);


// batch encoding API
// chunks are not owned by the batch, they will not be freed by fusion_mtmd_batch_free()
// batch is valid for a given context, cannot be shared across contexts
FUSION_MTMD_API fusion_mtmd_batch * fusion_mtmd_batch_init(fusion_mtmd_context * ctx);
FUSION_MTMD_API void         fusion_mtmd_batch_free(fusion_mtmd_batch * batch);

// only media chunks are allowed, text chunks will be rejected
// returns 0 on success
// returns 1 on generic error
// returns 2 if the batch is too large (chunk won't be added)
// returns 3 if it cannot be batched with the existing chunks in the batch
FUSION_MTMD_API int32_t fusion_mtmd_batch_add_chunk(fusion_mtmd_batch * batch, const fusion_mtmd_input_chunk * chunk);

// thread-safe, the output is stored in the batch
// returns 0 on success
// returns 1 on generic error
FUSION_MTMD_API int32_t fusion_mtmd_batch_encode(fusion_mtmd_batch * batch);
FUSION_MTMD_API float * fusion_mtmd_batch_get_output_embd(fusion_mtmd_batch * batch, const fusion_mtmd_input_chunk * chunk);


// Set callback for all future logging events.
// If this is not called, or NULL is supplied, everything is output on stderr.
FUSION_MTMD_API void fusion_mtmd_log_set(quant_tensor_log_callback log_callback, void * user_data);

// EXPERIMENTAL API to get mmproj's capabilities without initializing the full context
// This is only intended to be used by fusion_mtmd_text-server, breaking changes is expected
struct fusion_mtmd_caps {
    bool inp_vision;
    bool inp_audio;
    bool gen_audio;
};
FUSION_MTMD_API struct fusion_mtmd_caps fusion_mtmd_get_cap_from_file(const char * mmproj_fname);

/////////////////////////////////////////
// EXPERIMENTAL API for realtime audio input, subjected to breaking changes
//
// a stream turns incoming PCM into decoder-ready embedding rows, one row per decoder position
// it keeps the encoder state between calls, so audio can be fed as it arrives
// how text tokens are mixed into the rows is a model detail hidden inside the stream
// the text model given to fusion_mtmd_init_from_file() is required

// whether the current model supports fusion_mtmd_audio_stream
FUSION_MTMD_API bool fusion_mtmd_support_audio_stream(const fusion_mtmd_context * ctx);

struct fusion_mtmd_audio_stream;
typedef struct fusion_mtmd_audio_stream fusion_mtmd_audio_stream;

struct fusion_mtmd_audio_stream_params {
    int32_t step_ms; // audio encoded per encoder call, rounded up to the model step (default: 320)

    // tokens that open the stream, they go out with the first rows (default: none)
    // with the prompt of its "asr" chat template, LFM3-Audio transcribes live
    const fusion_mtmd_text_token * prompt;
    size_t              n_prompt;
};
FUSION_MTMD_API struct fusion_mtmd_audio_stream_params fusion_mtmd_audio_stream_params_default(void);

// returns nullptr on failure
FUSION_MTMD_API fusion_mtmd_audio_stream * fusion_mtmd_audio_stream_init(fusion_mtmd_context * ctx, struct fusion_mtmd_audio_stream_params params);
FUSION_MTMD_API void                fusion_mtmd_audio_stream_free(fusion_mtmd_audio_stream * stream);

// samples are PCM F32 at fusion_mtmd_get_audio_sample_rate()
// returns 0 on success, 1 if the stream has ended
FUSION_MTMD_API int32_t fusion_mtmd_audio_stream_push(fusion_mtmd_audio_stream * stream, const float * samples, size_t n_samples);

// pad the stream so that all pending rows can be produced
// end = false: the stream stays open (use it on a pause, to get a partial transcript)
// end = true:  no more push() is accepted
// thread-safe across streams
// returns 0 on success, 1 if the stream has ended
FUSION_MTMD_API int32_t fusion_mtmd_audio_stream_flush(fusion_mtmd_audio_stream * stream, bool end);

// produce the next decoder rows
// last_token is the token sampled from the previous row, FUSION_MTMD_TEXT_TOKEN_NULL before the first sample
// thread-safe across streams
// return value:
//   > 0 number of rows ready, read them with fusion_mtmd_audio_stream_get_output_embd()
//   0   more audio is needed
//   -1  end of stream, nothing more will be produced
//   -2  error
FUSION_MTMD_API int32_t fusion_mtmd_audio_stream_step(fusion_mtmd_audio_stream * stream, fusion_mtmd_text_token last_token);

// rows of the last step, the reading size (in bytes) is n_rows * fusion_mtmd_text_model_n_embd_inp(model) * sizeof(float)
FUSION_MTMD_API const float * fusion_mtmd_audio_stream_get_output_embd(const fusion_mtmd_audio_stream * stream);

// true if the rows of the last step start a new sequence: the caller drops its sequence before decoding them
FUSION_MTMD_API bool fusion_mtmd_audio_stream_is_seq_start(const fusion_mtmd_audio_stream * stream);

// audio rows whose text has been sampled (prefix rows included), step() updates it from last_token
FUSION_MTMD_API int64_t fusion_mtmd_audio_stream_get_n_rows(const fusion_mtmd_audio_stream * stream);

// audio rows up to the end of the last flush
// once get_n_rows() reaches it, the text of the flushed audio has been sampled
FUSION_MTMD_API int64_t fusion_mtmd_audio_stream_get_n_rows_flushed(const fusion_mtmd_audio_stream * stream);

/////////////////////////////////////////
// EXPERIMENTAL API for audio generation, subjected to breaking changes

// represent the pipeline type
enum fusion_mtmd_gen_audio_type {
    FUSION_MTMD_GEN_AUDIO_TYPE_NONE, // not supported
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
    enum fusion_mtmd_gen_audio_type type;
    int32_t sample_rate; // in Hz, for example 24000 for qwen3tts
    int32_t n_channels;  // 1 = mono, 2 = stereo (fusion_mtmd_gen_out::audio is interleaved)
    const char * model_variant; // name of the weight variant, can be nullptr if not applicable
    int32_t n_voices; // predefined voices, see fusion_mtmd_gen_audio_voice_name()
};

FUSION_MTMD_API struct fusion_mtmd_gen_audio_info fusion_mtmd_gen_audio_get_info(const fusion_mtmd_context * ctx);

// read a named tensor of the gen audio model as F32, returns the element count (0 if not found), out may be null to query the size
FUSION_MTMD_API size_t fusion_mtmd_gen_audio_read_tensor(fusion_mtmd_context * ctx, const char * name, float * out, size_t n_max);
// name of the idx-th predefined voice, nullptr when idx is out of range; idx 0 is the default voice
FUSION_MTMD_API const char * fusion_mtmd_gen_audio_voice_name(const fusion_mtmd_context * ctx, int32_t idx);

// pronunciation of a word by the letter-to-sound model of the mmproj, for the tts_g2p() of the "tts" chat template
// (see common_chat_get_tts_prompt()); the phonemes are separated by spaces, in the notation of the model (tiny-voca: CMUdict)
// returns the length written to buf (NUL terminated), 0 if the model has no letter-to-sound model or no pronunciation,
// -1 if buf is too small; does not run a graph, can be called from any thread
FUSION_MTMD_API int32_t fusion_mtmd_gen_audio_g2p(const fusion_mtmd_context * ctx, const char * word, char * buf, size_t buf_size);

// predefined voice with this name as a voice bitmap, to pass as speaker reference
// returns nullptr if there is no such voice, the caller must free it
FUSION_MTMD_API fusion_mtmd_bitmap * fusion_mtmd_gen_audio_get_voice(const fusion_mtmd_context * ctx, const char * name);


enum fusion_mtmd_gen_process_type {
    FUSION_MTMD_GEN_PROCESS_TYPE_GEN_CODE, // h_state to semantic (codes, mel-spectrogram, etc.)
    FUSION_MTMD_GEN_PROCESS_TYPE_GEN_WAV,  // convert semantic to PCM audio
                                    // for qwen3tts, this is code2wav
                                    // for pocket-tts, this is mimi decoder
                                    // for lfm3a, this is the codec decoder + ISTFT, n_codes == 0 flushes the tail
                                    // for yue2, this is one VAE pass, the caller splits a long song into tiles
                                    // for minimax_music3, this is one window: flow matching + vocoder
};

struct fusion_mtmd_gen_inp {
    enum fusion_mtmd_gen_process_type type;

    // for FUSION_MTMD_GEN_PROCESS_TYPE_GEN_CODE
    int32_t code0;  // the sampled codebook 0 entry from backbone
    float * embd;   // the hidden state from backbone, must have n_text_embd elements
    int32_t top_k;
    float   top_p;
    float   temp; // sampling temperature, or noise scale for flow-matching decoders (0 = no noise)
    float   penalty_repeat; // repetition penalty of the sampled codes, <= 1 is off
    int32_t penalty_last_n; // frames the repetition penalty looks back on

    // for FUSION_MTMD_GEN_PROCESS_TYPE_GEN_WAV
    // pass either codes (discrete) or feats (continuous), depending on the pipeline
    // lfm3a GEN_CODE also takes codes: the codes revealed so far, -1 for a masked codebook
    // moshi GEN_CODE: code0 is the sampled text token; with codes (all of the frame), only their backbone embedding is built
    // zonos3 GEN_WAV: -1 for a residual code not known yet, the frame is decoded without it
    // kokoro GEN_WAV takes both: codes are the phoneme tokens, feats is the voice row (256 values) then the backbone state of each token
    int32_t * codes;
    size_t    n_codes;
    const float * feats;
    size_t        n_feats;
    float speed; // kokoro: speaking speed, > 0 (default: 1.0)

    // voxcpm2 GEN_CODE: embd is the hidden state of a backbone row and feats its input row (n_text_embd elements, null for a text row)
    //                   code0 >= 0 makes the next frame; code0 < 0 for prompt rows, the residual LM only reads them,
    //                   n_codes of them (1 if 0) in embd and feats, all text rows or all audio rows
    // yue2 GEN_CODE: n_codes is the frame count, codes is not read (the backbone state holds them)
    // backbone_state: fusion_mtmd_text_state_seq_get_data() of the backbone_n_past positions (prompt, codes, end token)
    const uint8_t * backbone_state;
    size_t          backbone_state_size;
    int32_t         backbone_n_past;

    // flow matching: steps of the ODE solver, <= 0 = model default (yue2 GEN_CODE: 32, minimax_music3 GEN_WAV: 30, voxcpm2 GEN_CODE: 10)
    int32_t n_steps;

    // minimax_music3 GEN_CODE: feats holds the backbone hidden rows, cond then uncond with guidance
    // classifier-free guidance scale, <= 0 = model default (minimax_music3 residual codes: 1.5, voxcpm2 GEN_CODE: 2.0)
    float cfg_scale;
};

struct fusion_mtmd_gen_out {
    // note: output memory is owned by the state, valid until the next process() call with this state

    // for FUSION_MTMD_GEN_PROCESS_TYPE_GEN_CODE
    const int32_t * codes;
    size_t          n_codes;
    const float * feats; // continuous counterpart of codes
    size_t        n_feats;
    const float * embd; // the generated hidden state, to be fed back to backbone
                        // it must have n_text_embd elements
    bool is_eos; // only set by pipelines having the EOS head inside mmproj

    // for FUSION_MTMD_GEN_PROCESS_TYPE_GEN_WAV
    const float * audio;
    size_t        n_samples; // total over all channels
};

struct fusion_mtmd_gen_state_params {
    uint32_t seed; // UINT32_MAX for random
};

FUSION_MTMD_API struct fusion_mtmd_gen_state_params fusion_mtmd_gen_state_params_default(void);

// returns nullptr if the model does not support audio generation
FUSION_MTMD_API fusion_mtmd_gen_state * fusion_mtmd_gen_state_init(fusion_mtmd_context * ctx, struct fusion_mtmd_gen_state_params params);
FUSION_MTMD_API void             fusion_mtmd_gen_state_free(fusion_mtmd_gen_state * state);

// clear the decoder state (cold start), keep the RNG stream
FUSION_MTMD_API void             fusion_mtmd_gen_state_reset(fusion_mtmd_gen_state * state);

// copy the gen-side reference data of the last fusion_mtmd_encode_chunk() call into the state (speaker clip or predefined voice)
// returns non-zero if the last encode produced no such data
FUSION_MTMD_API int32_t          fusion_mtmd_gen_state_set_ref(fusion_mtmd_context * ctx, fusion_mtmd_gen_state * state);

// codes of the reference held by the state (frame-major, e.g. drama3: 10 per frame), NULL if it has none
// valid until the next fusion_mtmd_gen_state_set_ref() / fusion_mtmd_gen_state_free() on this state
FUSION_MTMD_API const int32_t *  fusion_mtmd_gen_state_get_ref_codes(const fusion_mtmd_gen_state * state, size_t * n_codes);

// defaults tuned for the loaded pipeline, callers override only what they care about
FUSION_MTMD_API struct fusion_mtmd_gen_inp fusion_mtmd_gen_inp_default(const fusion_mtmd_context * ctx);

// run one step and update the state in place
// the caller drives the backbone and collects the audio frames
// thread-safe across gen states
FUSION_MTMD_API int32_t fusion_mtmd_gen_audio_process(fusion_mtmd_context * ctx,
                                fusion_mtmd_gen_state * state,
                                const struct fusion_mtmd_gen_inp * inp,
                                struct fusion_mtmd_gen_out * out);

/////////////////////////////////////////

// test function, to be used in test-fusion_mtmd-c-api.c
FUSION_MTMD_API fusion_mtmd_input_chunks * fusion_mtmd_test_create_input_chunks(void);

#ifdef __cplusplus
} // extern "C"
#endif

// Get memory usage of the current model in bytes, per backend device
// Note: this is an unstable API, used internally by fit_params; it WILL be removed or changed without deprecation
#ifdef __cplusplus
struct fusion_mtmd_memory_usage {
    std::map<quant_tensor_backend_dev_t, size_t> backend_mem_usage;
    // for models that use non-causal attention, max_tokens must not exceed n_ubatch of fusion_mtmd_text_context
    int image_max_tokens;
    bool use_non_causal;
};
FUSION_MTMD_API struct fusion_mtmd_memory_usage fusion_mtmd_get_memory_usage(
    const char * mmproj_fname,
    struct fusion_mtmd_context_params ctx_params);
#endif

//
// C++ wrappers
//

#ifdef __cplusplus

namespace fusion_mtmd {

struct fusion_mtmd_context_deleter {
    void operator()(fusion_mtmd_context * val) { fusion_mtmd_free(val); }
};
using context_ptr = std::unique_ptr<fusion_mtmd_context, fusion_mtmd_context_deleter>;

struct fusion_mtmd_bitmap_deleter {
    void operator()(fusion_mtmd_bitmap * val) { fusion_mtmd_bitmap_free(val); }
};
using bitmap_ptr = std::unique_ptr<fusion_mtmd_bitmap, fusion_mtmd_bitmap_deleter>;

struct fusion_mtmd_input_chunks_deleter {
    void operator()(fusion_mtmd_input_chunks * val) { fusion_mtmd_input_chunks_free(val); }
};
using input_chunks_ptr = std::unique_ptr<fusion_mtmd_input_chunks, fusion_mtmd_input_chunks_deleter>;

struct fusion_mtmd_input_chunk_deleter {
    void operator()(fusion_mtmd_input_chunk * val) { fusion_mtmd_input_chunk_free(val); }
};
using input_chunk_ptr = std::unique_ptr<fusion_mtmd_input_chunk, fusion_mtmd_input_chunk_deleter>;

struct fusion_mtmd_batch_deleter {
    void operator()(fusion_mtmd_batch * val) { fusion_mtmd_batch_free(val); }
};
using batch_ptr = std::unique_ptr<fusion_mtmd_batch, fusion_mtmd_batch_deleter>;

struct fusion_mtmd_audio_stream_deleter {
    void operator()(fusion_mtmd_audio_stream * val) { fusion_mtmd_audio_stream_free(val); }
};
using audio_stream_ptr = std::unique_ptr<fusion_mtmd_audio_stream, fusion_mtmd_audio_stream_deleter>;

struct fusion_mtmd_gen_state_deleter {
    void operator()(fusion_mtmd_gen_state * val) { fusion_mtmd_gen_state_free(val); }
};
using gen_state_ptr = std::unique_ptr<fusion_mtmd_gen_state, fusion_mtmd_gen_state_deleter>;

struct bitmap {
    bitmap_ptr ptr;
    bitmap() : ptr(nullptr) {}
    bitmap(fusion_mtmd_bitmap * bitmap) : ptr(bitmap) {}
    bitmap(bitmap && other) noexcept : ptr(std::move(other.ptr)) {}
    bitmap(uint32_t nx, uint32_t ny, const unsigned char * data) {
        ptr.reset(fusion_mtmd_bitmap_init(nx, ny, data));
    }
    ~bitmap() = default;
    uint32_t nx() const { return fusion_mtmd_bitmap_get_nx(ptr.get()); }
    uint32_t ny() const { return fusion_mtmd_bitmap_get_ny(ptr.get()); }
    const unsigned char * data() const { return fusion_mtmd_bitmap_get_data(ptr.get()); }
    size_t n_bytes() const { return fusion_mtmd_bitmap_get_n_bytes(ptr.get()); }
    std::string id() const { return fusion_mtmd_bitmap_get_id(ptr.get()); }
    void set_id(const char * id) const { fusion_mtmd_bitmap_set_id(ptr.get(), id); }
};

struct bitmaps {
    std::vector<bitmap> entries;
    ~bitmaps() = default;
    // return list of pointers to fusion_mtmd_bitmap
    // example:
    //   auto bitmaps_c_ptr = bitmaps.c_ptr();
    //   int32_t res = fusion_mtmd_tokenize(... bitmaps_c_ptr.data(), bitmaps_c_ptr.size());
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
    size_t size() const { return fusion_mtmd_input_chunks_size(ptr.get()); }
    const fusion_mtmd_input_chunk * operator[](size_t idx) const {
        return fusion_mtmd_input_chunks_get(ptr.get(), idx);
    }
};

} // namespace fusion_mtmd

#endif

#endif
