/*
 * Ported from tools/mtmd/mtmd-audio.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "fusion_mtmd_model.h"

#include <cstdint>
#include <vector>
#include <string>

#define FUSION_MTMD_INTERNAL_HEADER

// zero-pad each row of embd from n_embd_row to n_embd_out values. No-op when equal.
// e.g. the audio rows of Qwen3-Omni are padded to the deepstack vision width.
void fusion_mtmd_audio_embd_pad_rows(std::vector<float> & embd, size_t n_tokens, size_t n_embd_row, size_t n_embd_out);

struct fusion_mtmd_audio_mel {
    int64_t n_len;
    int64_t n_len_org;
    int64_t n_mel;
    int64_t n_ctx = 0; // see fusion_mtmd_image_f32::audio_n_ctx

    std::vector<float> data;
};

struct fusion_mtmd_audio_mel_filters {
    int64_t n_mel;
    int64_t n_fft;

    std::vector<float> data;
};

// cache for audio processing, each processor instance owns its own cache
struct fusion_mtmd_audio_cache {
    std::vector<float> sin_vals;
    std::vector<float> cos_vals;

    std::vector<float> hann_window;

    // hann_window zero-padded (centered) to a frame size at init time, so
    // log_mel_spectrogram does not rebuild it on every call; empty when not
    // precomputed (callers fall back to padding locally).
    std::vector<float> hann_window_padded;

    fusion_mtmd_audio_mel_filters filters;

    void fill_sin_cos_table(uint32_t n);

    void fill_hann_window(uint32_t length, bool periodic);

    void fill_hann_window_padded(uint32_t frame_size);

    // Build mel filterbank matrix [n_mel × n_fft_bins] at runtime.
    // n_fft_bins must be (N_fft / 2 + 1). Example: if N_fft=512 -> n_fft_bins=257.
    void fill_mel_filterbank_matrix(int64_t n_mel,
                                    int64_t n_fft,
                                    int   sample_rate,               // e.g. 16000
                                    float fmin             = 0.0f,   // e.g. 0.0
                                    float fmax             = -1.0f,  // e.g. sr/2; pass -1 for auto
                                    bool  slaney_area_norm = true,
                                    float scale            = 1.0f,
                                    bool  use_htk          = false
    );
};

// FFT of N real samples -> N complex values (interleaved), in holds N floats, out needs 8 * N floats (scratch)
void fusion_mtmd_audio_fft(const fusion_mtmd_audio_cache & cache, const float * in, int N, float * out);
// inverse FFT of N complex values (interleaved), scaled by 1 / N; in holds 2 * N floats, out needs 8 * N floats (scratch)
void fusion_mtmd_audio_ifft(const fusion_mtmd_audio_cache & cache, const float * in, int N, float * out);

// compute one log10-mel frame from n_fft windowed samples, cache must be initialized for n_fft
void fusion_mtmd_audio_log_mel_frame(const fusion_mtmd_audio_cache & cache, const float * samples, int n_fft, int n_mel, float * out);

struct fusion_mtmd_audio_mel_config {
    int64_t n_mel            = 0;
    int64_t n_fft_bins       = 0;
    int32_t hann_window_size = 0;
    int32_t hop_length       = 0;
    int32_t sample_rate      = 0;
    bool    no_padding       = false;
    bool    center_padding   = false;
    float   preemph          = 0.f;
    bool    use_natural_log  = false;
    bool    norm_per_feature = false;
    bool    use_magnitude    = false;  // |X| instead of |X|^2
    float   mel_floor        = 5.960464477539063e-08f;
    bool    mel_floor_add    = false;  // log(x + floor) instead of log(max(x, floor))
    bool    std_eps_after_sqrt = false;  // std + eps instead of sqrt(var + eps)
    int     n_threads        = 1;

    const fusion_mtmd_audio_cache * cache = nullptr;
    quant_tensor_backend_sched_t     sched = nullptr;
};

struct fusion_mtmd_audio_preproc_out {
    std::vector<fusion_mtmd_image_f32> entries; // one per chunk, empty on failure
    std::vector<float> samples;          // input of compute(), empty if entries already hold the data

    bool needs_compute() const {
        return !samples.empty() && (entries.empty() || entries[0].is_placeholder());
    }
};

struct fusion_mtmd_audio_preprocessor {
    const fusion_mtmd_hparams & hparams;
    fusion_mtmd_audio_mel_config mel_config; // filled by initialize() of the preprocessors that use the log-mel graph

    // mel_config.sched must be set before the first compute(), see fusion_mtmd_context::init_audio()
    fusion_mtmd_audio_preprocessor(const fusion_mtmd_model * model): hparams(model->hparams) {}
    fusion_mtmd_audio_preprocessor(const fusion_mtmd_hparams & hparams, quant_tensor_backend_sched_t sched): hparams(hparams) {
        mel_config.sched = sched;
    }

    // mel_config points to the cache of this instance
    fusion_mtmd_audio_preprocessor(const fusion_mtmd_audio_preprocessor &) = delete;
    fusion_mtmd_audio_preprocessor & operator=(const fusion_mtmd_audio_preprocessor &) = delete;

    virtual ~fusion_mtmd_audio_preprocessor() = default;
    virtual void initialize() = 0; // NOT thread-safe

    // entries have the final shapes, but no data if needs_compute()
    fusion_mtmd_audio_preproc_out preprocess(const float * samples, size_t n_samples) const;

    // run it on the thread that encodes, it uses mel_config.sched
    bool compute(fusion_mtmd_audio_preproc_out & out) const;

  protected:
    // shape_only skips the log-mel graph: the shapes are right, the data is zero-filled
    virtual bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const = 0;
};

struct fusion_mtmd_audio_preprocessor_whisper : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_whisper(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    fusion_mtmd_audio_preprocessor_whisper(const fusion_mtmd_hparams & hparams, quant_tensor_backend_sched_t sched) : fusion_mtmd_audio_preprocessor(hparams, sched) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_muse_spark_audio : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_muse_spark_audio(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override {}
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

// speaker reference (fish_s2, voxcpm2): same as muse spark (raw waveform, whole frames), truncated to max_seconds
struct fusion_mtmd_audio_preprocessor_spk_ref : fusion_mtmd_audio_preprocessor_muse_spark_audio {
    fusion_mtmd_audio_preprocessor_spk_ref(const fusion_mtmd_model * model, int32_t max_seconds)
        : fusion_mtmd_audio_preprocessor_muse_spark_audio(model), max_seconds(max_seconds) {}
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

    const int32_t max_seconds;
};

// vibevoice: gain to -25 dBFS RMS, without clipping the peak
// the RMS is floored at -50 dBFS, so that silence or noise alone is not boosted to full scale
double fusion_mtmd_audio_vibevoice_gain(double sum_sq, int64_t n_samples, double peak);

// raw 24 kHz waveform, cut in chunks that carry their causal context, see fusion_mtmd_hparams::audio_n_ctx
struct fusion_mtmd_audio_preprocessor_vibevoice_asr : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_vibevoice_asr(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override {}
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

struct fusion_mtmd_audio_preprocessor_conformer : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_conformer(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    fusion_mtmd_audio_preprocessor_conformer(const fusion_mtmd_hparams & hparams, quant_tensor_backend_sched_t sched) : fusion_mtmd_audio_preprocessor(hparams, sched) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

// same as conformer, the audio is cut to 30 s and padded to 0.5 s (d1-omni audio.py)
struct fusion_mtmd_audio_preprocessor_d1omni : fusion_mtmd_audio_preprocessor_conformer {
    using fusion_mtmd_audio_preprocessor_conformer::fusion_mtmd_audio_preprocessor_conformer;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

struct fusion_mtmd_audio_preprocessor_lfm3a : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_lfm3a(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_granite_speech : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_granite_speech(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_gemma4a : fusion_mtmd_audio_preprocessor {
    // each segment is padded and encoded on its own
    static constexpr int segment_seconds = 30;

    fusion_mtmd_audio_preprocessor_gemma4a(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_gemma4ua : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_gemma4ua(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

struct fusion_mtmd_audio_preprocessor_qwen3a : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_qwen3a(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    fusion_mtmd_audio_preprocessor_qwen3a(const fusion_mtmd_hparams & hparams, quant_tensor_backend_sched_t sched) : fusion_mtmd_audio_preprocessor(hparams, sched) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_dots3note : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_dots3note(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

// same per-chunk log-mel as dots3note, with 4s chunks
struct fusion_mtmd_audio_preprocessor_higgs_audio : fusion_mtmd_audio_preprocessor_dots3note {
    fusion_mtmd_audio_preprocessor_higgs_audio(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor_dots3note(model) {}
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

struct fusion_mtmd_audio_preprocessor_mimo_audio : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_mimo_audio(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_qwen3tts_spk : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_qwen3tts_spk(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

// mimi convolves the waveform directly, so this only pads it to a whole number of frames
struct fusion_mtmd_audio_preprocessor_pockettts : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_pockettts(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override {}
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

// chatterbox reference front-end: one clip gives five entries, used by position in fusion_mtmd.cpp
//   0: CAMPPlus kaldi fbank, flow cap  [80 x n_frames]  (mel major)
//   1: s3 tokenizer log-mel, flow cap  [n_mel x n_frames] (mel major)
//   2: s3 tokenizer log-mel, t3 cap    [n_mel x n_frames] (mel major)
//   3: s3gen prompt features           [n_frames x 80]  (frame major, 24 kHz mel rate)
//   4: voice encoder power mel         [n_frames x 40]  (frame major, trimmed, partial grid)
// turbo loudness-normalizes the clip to -27 LUFS and caps the t3 clip at 15 s instead of 6 s
struct fusion_mtmd_audio_preprocessor_chatterbox_ref : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_chatterbox_ref(const fusion_mtmd_model * model, bool is_mtl) : fusion_mtmd_audio_preprocessor(model), is_mtl(is_mtl) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    bool             is_mtl;
    fusion_mtmd_audio_cache fbank_cache;  // entry 0, the window slot holds the povey window
    fusion_mtmd_audio_cache s3tok_cache;  // entries 1 and 2
    fusion_mtmd_audio_cache matcha_cache; // entry 3
    fusion_mtmd_audio_cache ve_cache;     // entry 4
};

// zonos3 speaker encoder front-end: kaldi fbank with a hamming window [80 x n_frames] (mel major)
struct fusion_mtmd_audio_preprocessor_zonos3_spk : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_zonos3_spk(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) {}
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  private:
    fusion_mtmd_audio_cache cache;
};

struct fusion_mtmd_audio_preprocessor_parakeet : fusion_mtmd_audio_preprocessor {
    fusion_mtmd_audio_preprocessor_parakeet(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor(model) { }
    void initialize() override;
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;

  protected:
    bool log_mel(const float * samples, size_t n_samples, fusion_mtmd_audio_mel & out, bool shape_only) const;

  private:
    fusion_mtmd_audio_cache cache;
};

// one chunk per recording: the raw log-mel of its valid frames
struct fusion_mtmd_audio_preprocessor_nemotron_transcribe : fusion_mtmd_audio_preprocessor_parakeet {
    fusion_mtmd_audio_preprocessor_nemotron_transcribe(const fusion_mtmd_model * model) : fusion_mtmd_audio_preprocessor_parakeet(model) { }
    bool process(const float * samples, size_t n_samples, std::vector<fusion_mtmd_audio_mel> & output, bool shape_only) const override;
};

//
// zonos3 iSTFT head, streaming: 2 iSTFT branches, FIR mixer, 44160 -> 44100 Hz resampler
// ported from the reference quant_tensor runtime (zac.cpp)
//
struct fusion_mtmd_audio_zonos3_synth {
    // mixer [2, fir_kernel], resample [rs_new, rs_orig + 2 * width]
    fusion_mtmd_audio_zonos3_synth(const std::vector<float> & mixer, const std::vector<float> & resample,
                            int n_fft0, int n_fft1, int hop, int rs_orig, int rs_new);

    // spec: n_cols frames of [log magnitude, phase] of each branch
    void push(const float * spec, int64_t n_cols, std::vector<float> & out);
    void flush(std::vector<float> & out);

  private:
    struct branch {
        int n_fft;
        fusion_mtmd_audio_cache   cache;
        std::vector<float> ola, env; // from ola_base on
        int64_t ola_base = 0;
        std::vector<float> mix_in;   // from mix_base on
        int64_t mix_avail = 0;
        std::vector<float> ifft_in, ifft_out;
    };

    void ola_finalize(branch & b, int64_t pf);
    void mix_emit(std::vector<float> & out);
    void resample(bool flush, std::vector<float> & out);

    branch br[2];
    std::vector<float> mixer;
    int     fir_kernel;
    int     hop;
    int64_t n_frames = 0;
    int64_t mix_base = 0;
    int64_t mix_next = 0;
    bool    done     = false;

    std::vector<float> rs_kernel;
    int     rs_orig, rs_new, rs_width;
    std::vector<float> rs_buf; // from rs_base on
    int64_t rs_base  = 0;
    int64_t rs_in    = 0;
    int64_t rs_block = 0;
};

//
// streaming ISTFT - converts spectrogram frames back to audio one frame at a time
//
struct fusion_mtmd_audio_streaming_istft {
    fusion_mtmd_audio_streaming_istft(int n_fft, int hop_length);

    // reset streaming state
    void reset();

    // process a single STFT frame (streaming)
    // frame_spectrum: [n_fft_bins x 2] interleaved real/imag
    // returns: up to hop_length samples
    std::vector<float> process_frame(const float * frame_spectrum);

    // flush remaining samples at end of stream
    std::vector<float> flush();

  private:
    int n_fft;
    int hop_length;
    int n_fft_bins;

    // Own cache for output processing
    fusion_mtmd_audio_cache cache;

    // Streaming state
    std::vector<float> overlap_buffer;
    std::vector<float> window_sum_buffer;
    int                padding_to_remove;

    // Working buffers for IFFT
    std::vector<float> ifft_in;
    std::vector<float> ifft_out;
};
