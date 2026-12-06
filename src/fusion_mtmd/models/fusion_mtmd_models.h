/*
 * Ported from tools/mtmd/models/models.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "../fusion_mtmd_graph.h"

#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

/*
 * IMPORTANT: The fusion_mtmd module does NOT accept pull requests that are fully or predominantly AI-generated.
 * We encourage human contributors to ensure the quality and reliability of the codebase.
 */

struct fusion_mtmd_graph_siglip : fusion_mtmd_graph {
    fusion_mtmd_graph_siglip(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_gemma4v : fusion_mtmd_graph {
    fusion_mtmd_graph_gemma4v(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    quant_tensor_tensor * build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const override;
    bool support_batch() const override { return true; }
};

struct fusion_mtmd_graph_gemma4uv : fusion_mtmd_graph {
    fusion_mtmd_graph_gemma4uv(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_nemotron_transcribe : fusion_mtmd_graph {
    const fusion_mtmd_subctx_enc_state * state; // nullptr during warmup
    fusion_mtmd_graph_nemotron_transcribe(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, const fusion_mtmd_subctx_enc_state * state)
        : fusion_mtmd_graph(ctx, img), state(state) {}
    quant_tensor_cgraph * build() override;
    quant_tensor_tensor * build_spk_encoder(quant_tensor_tensor * cur, quant_tensor_tensor * pos);

    // one recording: encodes its windows in turn, carrying the speaker state between them
    static bool encode_windows(fusion_mtmd_subcontext * ctx, const fusion_mtmd_model & model, fusion_mtmd_subctx_encode_params * params);

    // NeMo ParallelExpertEncoder online defaults, in output frames: 40 s windows with 4 s of context on each side
    static constexpr int window_core  = 500;
    static constexpr int window_left  = 50;
    static constexpr int window_right = 50;
};

struct fusion_mtmd_graph_pixtral : fusion_mtmd_graph {
    fusion_mtmd_graph_pixtral(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_deepseek4v : fusion_mtmd_graph {
    fusion_mtmd_graph_deepseek4v(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_qwen2vl : fusion_mtmd_graph {
    fusion_mtmd_graph_qwen2vl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_qwen3vl : fusion_mtmd_graph_qwen2vl {
    fusion_mtmd_graph_qwen3vl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph_qwen2vl(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_magevl : fusion_mtmd_graph {
    fusion_mtmd_graph_magevl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_sensenova_u1 : fusion_mtmd_graph {
    fusion_mtmd_graph_sensenova_u1(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_lfm3vl : fusion_mtmd_graph {
    fusion_mtmd_graph_lfm3vl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_ling3vl : fusion_mtmd_graph_qwen3vl {
    fusion_mtmd_graph_ling3vl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph_qwen3vl(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_minimax_m3 : fusion_mtmd_graph {
    fusion_mtmd_graph_minimax_m3(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    quant_tensor_tensor * apply_rope(quant_tensor_tensor * x, quant_tensor_tensor * pos_h, quant_tensor_tensor * pos_w);
};

struct fusion_mtmd_graph_mimovl : fusion_mtmd_graph {
    fusion_mtmd_graph_mimovl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    // Force F32 mat-mul accumulation to avoid F16 overflow in the FFN down-proj
    // when the mmproj is stored in F16 (the source weights are BF16; downcasting
    // to F16 reduces dynamic range below the SwiGLU output magnitude on the last few layers).
    quant_tensor_tensor * build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const override;
};

struct fusion_mtmd_graph_step3vl : fusion_mtmd_graph {
    fusion_mtmd_graph_step3vl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_youtuvl : fusion_mtmd_graph {
    fusion_mtmd_graph_youtuvl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_yasa2 : fusion_mtmd_graph {
    fusion_mtmd_graph_yasa2(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    quant_tensor_tensor * layer_norm_channels(quant_tensor_tensor * inp, quant_tensor_tensor * w, quant_tensor_tensor * b, float eps = 1e-6f);
    quant_tensor_tensor * convnext_grn(quant_tensor_tensor * inp, quant_tensor_tensor * w, quant_tensor_tensor * b);
};

struct fusion_mtmd_graph_minicpmv : fusion_mtmd_graph {
    fusion_mtmd_graph_minicpmv(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_minicpmv4_6 : fusion_mtmd_graph {
    fusion_mtmd_graph_minicpmv4_6(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_internvl : fusion_mtmd_graph {
    fusion_mtmd_graph_internvl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    bool support_batch() const override { return true; }
};

struct fusion_mtmd_graph_nemotron_v2_vl : fusion_mtmd_graph {
    fusion_mtmd_graph_nemotron_v2_vl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_nemotron_omni : fusion_mtmd_graph {
    fusion_mtmd_graph_nemotron_omni(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    quant_tensor_tensor * build_inp_with_temporal_merge();
};

struct fusion_mtmd_graph_meta4 : fusion_mtmd_graph {
    fusion_mtmd_graph_meta4(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_kimivl : fusion_mtmd_graph {
    fusion_mtmd_graph_kimivl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_paddleocr : fusion_mtmd_graph {
    fusion_mtmd_graph_paddleocr(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_dotsocr : fusion_mtmd_graph {
    fusion_mtmd_graph_dotsocr(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_dots3note_a : fusion_mtmd_graph {
    fusion_mtmd_graph_dots3note_a(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_cogvlm : fusion_mtmd_graph {
    fusion_mtmd_graph_cogvlm(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_llava : fusion_mtmd_graph {
    fusion_mtmd_graph_llava(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_whisper_enc : fusion_mtmd_graph {
    fusion_mtmd_graph_whisper_enc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

// causal whisper-like encoder with a sliding window KV cache (voxtral realtime)
struct fusion_mtmd_graph_voxtral_rt : fusion_mtmd_graph {
    fusion_mtmd_subctx_enc_state * state; // nullptr during warmup, the cache is then a graph input
    fusion_mtmd_graph_voxtral_rt(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_enc_state * state) : fusion_mtmd_graph(ctx, img), state(state) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_deepseekocr : fusion_mtmd_graph {
    fusion_mtmd_graph_deepseekocr(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    quant_tensor_tensor * build_sam(quant_tensor_tensor * inp); // build the SAM model
    bool support_batch() const override { return true; }
};

struct fusion_mtmd_graph_deepseekocr2 : fusion_mtmd_graph_deepseekocr {
    fusion_mtmd_graph_deepseekocr2(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph_deepseekocr(ctx, img) {}
    quant_tensor_cgraph * build() override; // reuses build_sam() from base
    bool support_batch() const override { return true; }
};

struct fusion_mtmd_graph_conformer : fusion_mtmd_graph {
    // full attention over the clip, longer audio is cut in chunks of at most this length
    static constexpr int max_chunk_seconds = 30;

    fusion_mtmd_graph_conformer(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

// builders shared by the chatterbox gen and spkenc graphs, defined in chatterbox-gen.cpp
struct fusion_mtmd_graph_chatterbox_base : fusion_mtmd_graph {
    using fusion_mtmd_graph::fusion_mtmd_graph;

  protected:
    quant_tensor_tensor * cbx_linear(quant_tensor_tensor * w, quant_tensor_tensor * b, quant_tensor_tensor * x) const;
    quant_tensor_tensor * cbx_conv1d(quant_tensor_tensor * k, quant_tensor_tensor * b, quant_tensor_tensor * x,
                             int stride, int pad_l, int pad_r) const;
    quant_tensor_tensor * cbx_conv1d_dil(quant_tensor_tensor * k, quant_tensor_tensor * b, quant_tensor_tensor * x,
                                 int pad, int dil) const;
};

struct fusion_mtmd_graph_chatterbox_spkenc : fusion_mtmd_graph_chatterbox_base {
    fusion_mtmd_graph_chatterbox_spkenc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph_chatterbox_base(ctx, img) {}
    quant_tensor_cgraph * build() override;

  private:
    quant_tensor_tensor * bn1d(const fusion_mtmd_chatterbox::bn & n, quant_tensor_tensor * x);
    quant_tensor_tensor * bn2d_relu(const fusion_mtmd_chatterbox::bn & n, quant_tensor_tensor * x);
    quant_tensor_tensor * res2d(const fusion_mtmd_chatterbox::spk_res2d & r, quant_tensor_tensor * x, int stride);
    quant_tensor_tensor * cam_layer(const fusion_mtmd_chatterbox::spk_cam_layer & l, quant_tensor_tensor * x, int dil, quant_tensor_tensor * segfix);
};

struct fusion_mtmd_graph_chatterbox : fusion_mtmd_graph_chatterbox_base {
    // reference clip caps in seconds: flow tokens and x-vector (DEC_COND_LEN), then the t3 tokens
    static constexpr int ref_sec_max          = 10;
    static constexpr int t3_ref_sec_max_turbo = 15;
    static constexpr int t3_ref_sec_max_mtl   = 6;
    static constexpr int s3tok_frames_per_sec = 100; // 16 kHz log-mel, hop 160
    static constexpr int s3tok_tokens_per_sec = 25;
    static constexpr int n_ref_tokens_max     = ref_sec_max * s3tok_tokens_per_sec;
    // max_new_tokens of the reference t3, plus the 3 silence tokens that turbo appends
    static constexpr int n_gen_tokens_max     = 1000 + 3;
    static constexpr int vocode_stft_per_mel  = 120; // 480 samples per mel frame, stft hop 4

    fusion_mtmd_subctx_gen_process gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
    int n_tokens = 0;
    int n_prompt_mel  = 0;
    int vocode_n_mel  = 0;
    int vocode_n_stft = 0;
    fusion_mtmd_graph_chatterbox(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, int n_tokens,
                          int n_prompt_mel, int vocode_n_mel, int vocode_n_stft)
        : fusion_mtmd_graph_chatterbox_base(ctx, img), gen_process(gen_process), n_tokens(n_tokens), n_prompt_mel(n_prompt_mel),
          vocode_n_mel(vocode_n_mel), vocode_n_stft(vocode_n_stft) {}
    quant_tensor_cgraph * build() override;

  private:
    quant_tensor_tensor * enc_layer(const fusion_mtmd_chatterbox::enc_layer & l, quant_tensor_tensor * x, quant_tensor_tensor * pos, int T);
    quant_tensor_tensor * causal_block(const fusion_mtmd_chatterbox::causal_block & b, quant_tensor_tensor * x);
    quant_tensor_tensor * resnet(const fusion_mtmd_chatterbox::resnet & r, quant_tensor_tensor * x, quant_tensor_tensor * temb);
    quant_tensor_tensor * tfm_block(const fusion_mtmd_chatterbox::tfm_block & b, quant_tensor_tensor * x);
    quant_tensor_tensor * estimator(quant_tensor_tensor * x_noise, quant_tensor_tensor * mu, quant_tensor_tensor * spks,
                            quant_tensor_tensor * cond, quant_tensor_tensor * temb, int T);
    quant_tensor_tensor * hift_resblock(const fusion_mtmd_chatterbox::hift_res & r, quant_tensor_tensor * x);
    quant_tensor_cgraph * build_s3tok(int T);
    quant_tensor_cgraph * build_vocoder(int n_mel, int n_stft);
};

struct fusion_mtmd_graph_kokoro : fusion_mtmd_graph {
    enum stage_type {
        STAGE_TEXT, // tokens -> text encoder CNN
        STAGE_F0N,  // shared LSTM output -> F0 and energy curves
        STAGE_DEC,  // aligned features + source STFT -> STFT coefficients
    };
    static constexpr int n_style = 128; // a voice row is the decoder style, then the predictor style
    // AdaIN normalizes over the whole utterance, so it cannot be split: one call holds at most this
    static constexpr int n_tok_max    = 512; // context_length of the reference
    static constexpr int n_frames_max = 2048;

    stage_type stage;
    int n_tok    = 0;
    int n_frames = 0;
    int n_har    = 0;
    fusion_mtmd_graph_kokoro(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, stage_type stage, int n_tok, int n_frames, int n_har)
        : fusion_mtmd_graph(ctx, img), stage(stage), n_tok(n_tok), n_frames(n_frames), n_har(n_har) {}
    quant_tensor_cgraph * build() override;

    // host side, between the graphs
    // bert [n_tok, n_embd], text_cnn [n_tok, 512], style is the predictor style
    // fills shared and asr as [n_frames, 512], returns n_frames
    static int prosody(const fusion_mtmd_model & model, const float * bert, int n_embd, const float * text_cnn, int n_tok,
                       const float * style, float speed, std::vector<float> & shared, std::vector<float> & asr);
    // fills har as [n_har, 22], returns n_har
    static int har_source(const fusion_mtmd_model & model, const std::vector<float> & f0, std::mt19937 & rng, std::vector<float> & har);
    static int n_har_of(int n_frames);
    static void istft(const std::vector<float> & spec, std::vector<float> & audio);

  private:
    quant_tensor_tensor * tensor(const std::string & name) const;
    bool          has_tensor(const std::string & name) const;
    quant_tensor_tensor * conv(const std::string & name, quant_tensor_tensor * x, int stride, int pad, int dil) const;
    quant_tensor_tensor * adain(const std::string & name, quant_tensor_tensor * x, quant_tensor_tensor * style) const;
    quant_tensor_tensor * snake(const std::string & name, quant_tensor_tensor * x) const;
    quant_tensor_tensor * interleave(quant_tensor_tensor * a, quant_tensor_tensor * b) const;
    quant_tensor_tensor * adain_resblk(const std::string & name, quant_tensor_tensor * x, quant_tensor_tensor * style, bool upsample) const;
    quant_tensor_tensor * gen_resblock(const std::string & name, quant_tensor_tensor * x, quant_tensor_tensor * style) const;
    quant_tensor_tensor * input(const char * name, quant_tensor_type type, int64_t ne0, int64_t ne1) const;
    quant_tensor_cgraph * output(const char * name, quant_tensor_tensor * t) const;
    quant_tensor_cgraph * build_text();
    quant_tensor_cgraph * build_f0n();
    quant_tensor_cgraph * build_dec();
};

struct fusion_mtmd_graph_lfm3a : fusion_mtmd_graph {
    // 30 s, a multiple of the 8x downsampling so that the pieces of a clip join without a seam
    static constexpr int max_frames = 3000;

    fusion_mtmd_graph_lfm3a(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    // a clip longer than max_frames is encoded in pieces, the streaming state carried between them
    static bool encode_pieces(fusion_mtmd_subcontext * ctx, fusion_mtmd_subctx_encode_params * params);
};

struct fusion_mtmd_graph_granite_speech : fusion_mtmd_graph {
    fusion_mtmd_graph_granite_speech(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_vibevoice_asr : fusion_mtmd_graph {
    fusion_mtmd_graph_vibevoice_asr(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    std::map<std::string, quant_tensor_tensor *> state_in;
    mutable std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;

    quant_tensor_tensor * with_left_ctx(quant_tensor_tensor * x, const std::string & name) const;
    quant_tensor_tensor * causal_conv(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, const std::string & name) const;
    quant_tensor_tensor * encode(int e, quant_tensor_tensor * x) const;
};

struct fusion_mtmd_graph_muse_spark_audio : fusion_mtmd_graph {
    // new samples per chunk, each chunk also re-reads its causal context, see fusion_mtmd_hparams::audio_n_ctx
    static constexpr int chunk_seconds = 30;

    fusion_mtmd_graph_muse_spark_audio(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_gemma4a : fusion_mtmd_graph {
    // attention_chunk_size, attention_context_left - 1
    static constexpr int64_t chunk_size = 12;
    static constexpr int64_t max_past   = 12;

    fusion_mtmd_graph_gemma4a(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
    quant_tensor_tensor * build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const override;
};

struct fusion_mtmd_graph_gemma4ua : fusion_mtmd_graph {
    fusion_mtmd_graph_gemma4ua(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_glm4v : fusion_mtmd_graph {
    fusion_mtmd_graph_glm4v(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_hunyuanvl : fusion_mtmd_graph {
    fusion_mtmd_graph_hunyuanvl(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_hy_v4 : fusion_mtmd_graph {
    fusion_mtmd_graph_hy_v4(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_mobilenetv5 : fusion_mtmd_graph {
    fusion_mtmd_graph_mobilenetv5(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    quant_tensor_tensor * rms_norm_2d(
        quant_tensor_tensor * inp,
        quant_tensor_tensor * weight,
        float eps = 1e-6f);

    quant_tensor_tensor* pad_same_2d(
        quant_tensor_tensor* inp,
        int kernel_h,
        int kernel_w,
        int stride_h,
        int stride_w,
        int dilation_h = 1,
        int dilation_w = 1);

    quant_tensor_tensor * build_edge_residual(
        quant_tensor_tensor * inp,
        const mobilenetv5_block & block,
        int stride);

    quant_tensor_tensor * build_inverted_residual(
        quant_tensor_tensor * inp,
        const mobilenetv5_block & block,
        int stride);

    quant_tensor_tensor * build_mobilenet_attn(
        quant_tensor_tensor * inp,
        const mobilenetv5_block & block);
};

struct fusion_mtmd_graph_qwen3a : fusion_mtmd_graph {
    fusion_mtmd_graph_qwen3a(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    // audio tokens from n_frames mel frames: 13 per 100-frame chunk, ceil^3(tail) otherwise.
    // shared with fusion_mtmd_model::n_output_tokens so they cannot drift
    static int64_t qwen3a_tokens_for_frames(int64_t n_frames);
};

struct fusion_mtmd_graph_mimo_audio : fusion_mtmd_graph {
    // the reference encodes the mel in segments of 6000 frames (60 s)
    static constexpr int segment_seconds = 60;

    fusion_mtmd_graph_mimo_audio(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

// zonos3 speaker encoder: MECT-B2 + ASTP, then the speaker projection of the backbone
struct fusion_mtmd_graph_zonos3_spkenc : fusion_mtmd_graph {
    fusion_mtmd_graph_zonos3_spkenc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    quant_tensor_tensor * W(const std::string & name) const;
    bool          has(const std::string & name) const;
    quant_tensor_tensor * chan(quant_tensor_tensor * v) const;
    quant_tensor_tensor * bn(quant_tensor_tensor * x, const std::string & p) const;
    quant_tensor_tensor * conv(quant_tensor_tensor * x, const std::string & p, int s_t, int s_f, bool bias, int pad) const;
    quant_tensor_tensor * grouped3x3(quant_tensor_tensor * x, const std::string & p, int s_t, int s_f) const;
    quant_tensor_tensor * res_block(quant_tensor_tensor * x, const std::string & q, int s_f, int s_t) const;
    quant_tensor_tensor * linear(quant_tensor_tensor * x, const std::string & p) const;
    quant_tensor_tensor * layer_norm(quant_tensor_tensor * x, const std::string & p) const;
    quant_tensor_tensor * flatten(quant_tensor_tensor * x) const;
    quant_tensor_tensor * unflatten(quant_tensor_tensor * x, int64_t F, int64_t C) const;
    quant_tensor_tensor * attention(quant_tensor_tensor * h, const std::string & p) const;
    quant_tensor_tensor * moe_ffn(quant_tensor_tensor * h, const std::string & p) const;
    quant_tensor_tensor * pos_conv(quant_tensor_tensor * h, const std::string & p) const;
};

struct fusion_mtmd_graph_qwen3tts_spkenc : fusion_mtmd_graph {
    fusion_mtmd_graph_qwen3tts_spkenc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    quant_tensor_tensor * conv1d_same(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int dilation) const;
    quant_tensor_tensor * res2net(quant_tensor_tensor * x, const fusion_mtmd_layer & layer, int dilation, int scale) const;
    quant_tensor_tensor * se_block(quant_tensor_tensor * x, const fusion_mtmd_layer & layer) const;
    quant_tensor_tensor * se_res2net_block(quant_tensor_tensor * x, const fusion_mtmd_layer & layer, int dilation, int scale) const;
    quant_tensor_tensor * attentive_stats_pool(quant_tensor_tensor * x) const;
};

struct fusion_mtmd_graph_qwen3tts_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_qwen3tts_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, int top_k, float top_p)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), top_k(top_k), top_p(top_p) {}
    quant_tensor_cgraph * build() override;

    // FUSION_MTMD_SUBCTX_GEN_PROCESS_TOKENIZE: reference clip -> codes and their talker input rows
    quant_tensor_cgraph * build_ref_encoder();
    static quant_tensor_tensor * nearest_code(quant_tensor_context * ctx0, quant_tensor_tensor * x, quant_tensor_tensor * codebook);
    // split RVQ (mimi): the first codebook on x_first, the residual ones on x_rest, cb_rest is stacked on dim 2
    // x_first, x_rest: [dim, T] -> one [T] code tensor per codebook; also used by the moshi encoder
    static std::vector<quant_tensor_tensor *> rvq_encode(quant_tensor_context * ctx0, quant_tensor_tensor * x_first, quant_tensor_tensor * cb_first,
                                                 quant_tensor_tensor * x_rest, quant_tensor_tensor * cb_rest);

    // reference encoder transformer, see encoder_config in speech_tokenizer/config.json
    static constexpr int   ref_enc_n_head     = 8;
    static constexpr float ref_enc_eps        = 1e-5f;
    static constexpr float ref_enc_rope_theta = 10000.0f;

    // which sub-graph build() constructs, fixed at graph-build time
    fusion_mtmd_subctx_gen_process gen_process;

    // sampling params, fixed at graph-build time (GEN_CODE only)
    int   top_k;
    float top_p;

    //
    // code_gen: backbone hidden state + sampled code0 -> 16 RVQ codes
    // MTP-style code predictor, one token per codebook
    //
    struct code_gen : fusion_mtmd_graph {
        code_gen(const fusion_mtmd_graph & parent, int top_k, float top_p)
            : fusion_mtmd_graph(parent), top_k(top_k), top_p(top_p) {}
        quant_tensor_cgraph * build() override { QUANT_TENSOR_ABORT("call prefill()/step() instead"); }

        int   top_k;
        float top_p;

        quant_tensor_tensor * cache_set(quant_tensor_tensor * cache, int row_idx, quant_tensor_tensor * value) const;
        quant_tensor_tensor * do_sampling(quant_tensor_tensor * logits, quant_tensor_tensor * inp_rand) const;

        quant_tensor_tensor * const_i32(quant_tensor_tensor * anchor, float value) const;
        quant_tensor_tensor * causal_mask_row(int64_t n_kv_pad, int pos) const;
        quant_tensor_tensor * project_in(quant_tensor_tensor * cur) const;

        quant_tensor_tensor * layer_forward(
                quant_tensor_tensor * cur,
                const fusion_mtmd_layer & layer,
                quant_tensor_tensor * inp_pos,
                quant_tensor_tensor * kq_mask,
                quant_tensor_tensor *& k_cache_layer,
                quant_tensor_tensor *& v_cache_layer,
                int64_t n_kv_pad,
                int pos,
                int il) const;

        void prefill(
                std::vector<quant_tensor_tensor *> & k_cache,
                std::vector<quant_tensor_tensor *> & v_cache,
                quant_tensor_tensor *& out_code_cache,
                quant_tensor_tensor * h_state,
                quant_tensor_tensor * code0_embd,
                quant_tensor_tensor * inp_rand) const;

        quant_tensor_tensor * step(
                std::vector<quant_tensor_tensor *> & k_cache,
                std::vector<quant_tensor_tensor *> & v_cache,
                quant_tensor_tensor * out_code_cache,
                quant_tensor_tensor * inp_rand,
                int step_idx) const;
    };

    //
    // code2wav: RVQ codes -> raw PCM (quantizer + pre_conv + pre_transformer + upsample + DAC).
    //
    struct code2wav : fusion_mtmd_graph {
        code2wav(const fusion_mtmd_graph & parent) : fusion_mtmd_graph(parent) {}
        quant_tensor_cgraph * build() override { QUANT_TENSOR_ABORT("call decode() instead"); }

        // state_in: previous call's persisted state, by slot name (see list_c2w_state_slots())
        std::map<std::string, quant_tensor_tensor *> state_in;
        // state_out: this call's state to persist, added to the graph outputs by build()
        mutable std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;

        // stateful conv ops: read/update their state via state_in/state_out[state_name]
        quant_tensor_tensor * causal_conv1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int dilation, const std::string & state_name) const;
        quant_tensor_tensor * causal_conv1d_dw(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, const std::string & state_name, int dilation = 1) const;
        quant_tensor_tensor * causal_conv_transpose1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, const std::string & state_name) const;
        quant_tensor_tensor * snake(quant_tensor_tensor * x, quant_tensor_tensor * alpha, quant_tensor_tensor * beta) const;

        quant_tensor_tensor * quant_decode(quant_tensor_tensor * inp_codes) const;
        // window <= 0 uses hparams.wav_tfm_swa
        quant_tensor_tensor * tfm_layer_forward(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, int il, int64_t window = 0) const;
        quant_tensor_tensor * convnext_block(quant_tensor_tensor * x, const fusion_mtmd_code2wav::upsample_block & blk, const std::string & state_prefix) const;
        quant_tensor_tensor * dac_res_unit(quant_tensor_tensor * x, const fusion_mtmd_code2wav::dac_res & res, int dilation, const std::string & state_name) const;

        // drama3: erf GELU in ConvNeXt, not the tanh approximation
        bool gelu_erf = false;

        // inp_codes [1, n_codes] I32 -> this frame's audio samples [n_samples] F32, clamped to [-1, 1]
        quant_tensor_tensor * decode(quant_tensor_tensor * inp_codes) const;
    };
};

//
// pocket-tts: SEANet convolution stack, shared by the voice encoder and the mimi decoder.
// stateless unless state_in is populated: convs then pad instead of carrying left-context.
//
struct c2w_state_slot;

struct fusion_mtmd_graph_pockettts_seanet : fusion_mtmd_graph {
    fusion_mtmd_graph_pockettts_seanet(const fusion_mtmd_graph & parent) : fusion_mtmd_graph(parent) {}
    quant_tensor_cgraph * build() override { QUANT_TENSOR_ABORT("call encode()/decode() instead"); }

    // qwen3tts reference codes: the output is quantized, so the im2col is F32 (the kernels must be F32 too)
    bool f32_im2col = false;
    // qwen3tts reference codes: pad_replicate also repeats the last frame on the right, like MimiConv1d
    bool pad_replicate_end = false;

    // per-call streaming state, keyed by slot name (see list_pockettts_state_slots)
    std::map<std::string, quant_tensor_tensor *> state_in;
    mutable std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;

    // the "state_in_<slot>" inputs of the slots, then the "state_out_<slot>" outputs written by the graph
    void state_inputs(const std::vector<c2w_state_slot> & slots);
    void state_outputs(quant_tensor_cgraph * graph) const;

    quant_tensor_tensor * conv1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, int dilation,
                         bool pad_replicate = false, const std::string & state_name = "") const;
    quant_tensor_tensor * conv_transpose1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride,
                                   const std::string & state_name = "") const;
    quant_tensor_tensor * res_unit(quant_tensor_tensor * x, const fusion_mtmd_seanet::stage & stage, int dilation,
                           const std::string & state_prefix = "") const;

    // x: [T, C] -> [T / hop, dim], streams when state_in is populated
    quant_tensor_tensor * encode(quant_tensor_tensor * x) const;
    // x: [T, dim] -> [T * hop, 1], streams when state_in is populated
    quant_tensor_tensor * decode(quant_tensor_tensor * x) const;

    // mimi transformer, always streams (see list_pockettts_state_slots): x: [dim, n_pos] -> [dim, n_pos]
    quant_tensor_tensor * transformer(quant_tensor_tensor * x, const std::vector<fusion_mtmd_layer> & layers, int n_head, float eps) const;
    // mimi decoder: upsample, transformer, SEANet decoder; x: [dim, n_frames] -> [n_samples, 1]
    quant_tensor_tensor * mimi_decode(quant_tensor_tensor * x, int n_head, float eps) const;
};

// mimi encoder + speaker_proj: reference waveform -> voice conditioning rows
// the qwen3tts reference encoder reuses encode() with its own transformer options
struct fusion_mtmd_graph_pockettts_spkenc : fusion_mtmd_graph {
    fusion_mtmd_graph_pockettts_spkenc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    fusion_mtmd_graph_pockettts_spkenc(const fusion_mtmd_graph & parent) : fusion_mtmd_graph(parent) {}
    quant_tensor_cgraph * build() override;

    int         tfm_n_head     = n_head;
    float       tfm_eps        = eps;
    float       tfm_rope_theta = hparams.rope_theta;
    int         tfm_rope_type  = QUANT_TENSOR_ROPE_TYPE_NORMAL;
    ffn_op_type tfm_ffn_type   = FFN_GELU;

    quant_tensor_tensor * tfm_layer_forward(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, quant_tensor_tensor * inp_pos, quant_tensor_tensor * kq_mask, int il) const;

    // waveform [n_samples, 1] -> [n_frames, C], at the frame rate after model.downsample_w
    quant_tensor_tensor * encode(const fusion_mtmd_graph_pockettts_seanet & seanet, quant_tensor_tensor * x, const std::vector<fusion_mtmd_layer> & layers);
};

//
// pocket-tts generation:
// GEN_CODE = flow-matching decoder + end-of-speech head, one latent per call
// GEN_WAV  = mimi decoder, a window of latents -> PCM
//
struct fusion_mtmd_graph_pockettts_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_pockettts_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, int n_step, int n_frames)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), n_step(n_step), n_frames(n_frames) {}
    quant_tensor_cgraph * build() override;

    // GEN_WAV: latents per graph, a longer input is decoded in pieces
    static constexpr int n_frames_max = 8;

    fusion_mtmd_subctx_gen_process gen_process;
    int n_step;   // lsd_decode steps, fixed at graph-build time
    int n_frames; // GEN_WAV only: number of latents to decode

    // AdaLN modulation: x * (1 + scale) + shift
    quant_tensor_tensor * modulate(quant_tensor_tensor * x, quant_tensor_tensor * shift, quant_tensor_tensor * scale) const;
    quant_tensor_tensor * time_embed(const fusion_mtmd_flow_net::time_embd & te, float t) const;
    quant_tensor_tensor * flow_forward(quant_tensor_tensor * cond, quant_tensor_tensor * x, float s, float t) const;
};

//
// moshi family (e.g. Hibiki): streaming mimi encoder + RVQ, rows of the input audio codes
// output: [n_embd, n_q * (n_frames + 1)], the embedding of each code of each frame, then of the initial codes
//
struct fusion_mtmd_graph_moshi : fusion_mtmd_graph {
    fusion_mtmd_graph_moshi(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    static constexpr int n_samples_per_frame = 1920; // 80 ms at 24 kHz
};

//
// moshi generation:
// GEN_CODE = depformer, the codes of one frame + their backbone embedding; with all codes known, only the embedding
// GEN_WAV  = RVQ decode + mimi decoder
//
struct fusion_mtmd_graph_moshi_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_moshi_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, bool fb_only,
                         int n_frames, int top_k, float temp)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), fb_only(fb_only), n_frames(n_frames), top_k(top_k), temp(temp) {}
    quant_tensor_cgraph * build() override;

    static constexpr int   mimi_n_layer = 8;
    static constexpr int   mimi_n_head  = 8;
    static constexpr float mimi_eps     = 1e-5f;
    static constexpr int   n_q_max      = 32;
    // GEN_WAV: frames per graph, a longer input is decoded in pieces
    static constexpr int   n_frames_max = 1;

    fusion_mtmd_subctx_gen_process gen_process;
    bool  fb_only;
    int   n_frames;
    int   top_k;
    float temp;

    quant_tensor_tensor * dep_step(quant_tensor_tensor * x, int64_t iw, std::vector<quant_tensor_tensor *> & k_all, std::vector<quant_tensor_tensor *> & v_all);
    quant_tensor_tensor * feedback(const std::vector<quant_tensor_tensor *> & codes);
};

// one persisted state buffer used by code2wav, see qwen3tts-gen.cpp
struct c2w_state_slot {
    std::string name;
    int64_t     ne0;
    int64_t     ne1;
    bool        in_place = false; // graph writes the slot directly, no state_in/state_out copy
};
std::vector<c2w_state_slot> list_c2w_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// drama3: tower KV slots, then list_c2w_state_slots()
std::vector<c2w_state_slot> list_drama3_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// same, for the streaming mimi decoder (pocket-tts GEN_WAV)
std::vector<c2w_state_slot> list_pockettts_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// streaming mimi encoder of moshi, "pos" leads
std::vector<c2w_state_slot> list_moshi_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

//
// drama3 generation:
// GEN_CODE = one codebook tower row, each layer attends over the whole sequence (KV in gen state)
// GEN_WAV  = Fish DAC decoder, frames -> PCM
//
struct fusion_mtmd_graph_drama3_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_drama3_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, fusion_mtmd_subctx_gen_state * gen_state,
                          int n_frames, int top_k, float top_p, float temp)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), gen_state(gen_state), n_frames(n_frames), top_k(top_k), top_p(top_p), temp(temp) {}
    quant_tensor_cgraph * build() override;

    // tower KV rows, shared by the prompt and the generated frames
    static constexpr int n_pos_max = 4096;
    // the attention reads the first rows of the slot, rounded up to a bucket; the reserve (pos < 0) reads all rows
    static constexpr int n_kv_bucket = 256;
    static int n_kv_read(int pos) { return pos < 0 ? n_pos_max : std::min(n_pos_max, (pos / n_kv_bucket + 1) * n_kv_bucket); }
    // GEN_WAV frames per graph, a longer input is decoded in pieces (the decoder is stateful)
    static constexpr int n_wav_frames_max = 64;

    fusion_mtmd_subctx_gen_process gen_process;
    fusion_mtmd_subctx_gen_state * gen_state; // nullptr on buffer reserve
    int   n_frames;             // GEN_WAV: frames to decode; GEN_CODE: 2 when the caller gives the codes of the frame (teacher forcing)
    int   top_k;
    float top_p;
    float temp;

    quant_tensor_cgraph * build_tower();
    quant_tensor_cgraph * build_codec();
    quant_tensor_tensor * tower_layer(quant_tensor_tensor * x, int il, quant_tensor_tensor * code, quant_tensor_tensor * mask, quant_tensor_tensor * extra,
                              quant_tensor_tensor * inp_pos, quant_tensor_tensor * kq_mask, quant_tensor_tensor * k_slot, quant_tensor_tensor * v_slot, int pos);
};

//
// fish_s2 generation:
// GEN_CODE = fast AR, backbone hidden + semantic code -> other codes of the frame + next backbone input
// GEN_WAV  = Fish DAC decoder, same as drama3
//
struct fusion_mtmd_graph_fish_s2_gen : fusion_mtmd_graph_drama3_gen {
    using fusion_mtmd_graph_drama3_gen::fusion_mtmd_graph_drama3_gen;
    quant_tensor_cgraph * build() override;

    // GEN_WAV frames of one pass, a longer input is decoded in pieces
    static constexpr int n_wav_frames_max = 64;

    quant_tensor_cgraph * build_fast_ar();
};

// fish_s2 voice cloning: raw 44.1 kHz clip -> codec encoder + RVQ -> one backbone input row per frame
struct fusion_mtmd_graph_fish_s2_spkenc : fusion_mtmd_graph {
    fusion_mtmd_graph_fish_s2_spkenc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    // codec encoder transformer layers, the rest of model.layers is the quantizer pre_module
    static constexpr int n_enc_tfm_layer = 4;
    static constexpr int n_tfm_layer     = 12;

    quant_tensor_tensor * conv(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, int dilation) const;
    quant_tensor_tensor * snake(quant_tensor_tensor * x, quant_tensor_tensor * alpha, quant_tensor_tensor * beta) const;
    quant_tensor_tensor * convnext(quant_tensor_tensor * x, const fusion_mtmd_code2wav::upsample_block & blk) const;
};

//
// zonos3 generation:
// GEN_CODE = 10 codebook heads, or the backbone row of a sampled frame
// GEN_WAV  = ZAC codec decoder up to the iSTFT spectra
//
struct fusion_mtmd_graph_zonos3_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_zonos3_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, bool all_known, int n_frames)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), all_known(all_known), n_frames(n_frames) {}
    quant_tensor_cgraph * build() override;

    static constexpr int   n_codebooks = 10;
    static constexpr int   n_cb_vocab  = 4096;
    static constexpr float softcap     = 15.0f;

    // ZAC decoder, fixed by the codec config
    static constexpr int   n_stages              = 5;
    static constexpr int   stage_ctx[n_stages]   = { 150, 300, 480, 480, 480 }; // attention window
    static constexpr int   head_dim              = 64;
    static constexpr float ln_eps                = 1e-5f;
    static constexpr float convnext_eps          = 1e-6f;
    static constexpr int   hop                   = 184;  // at 44160 Hz
    static constexpr int   n_fft[2]              = { 736, 2208 };
    static constexpr int   rs_orig               = 736;  // 44160 -> 44100 Hz
    static constexpr int   rs_new                = 735;
    static constexpr int   samples_per_frame     = 2940;
    static constexpr int   n_wav_frames_max      = 64;   // GEN_WAV frames of one pass, a longer input is decoded in pieces

    fusion_mtmd_subctx_gen_process gen_process;
    bool all_known; // GEN_CODE: only the backbone row
    int  n_frames;  // GEN_WAV

    std::map<std::string, quant_tensor_tensor *> state_in;
    std::vector<std::pair<std::string, quant_tensor_tensor *>> state_out;

    quant_tensor_cgraph * build_gen_code();
    quant_tensor_cgraph * build_gen_wav();
    quant_tensor_tensor * convnext(quant_tensor_tensor * x, const fusion_mtmd_zonos3_wav::convnext & b, const std::string & state_name);
    quant_tensor_tensor * moss_layer(quant_tensor_tensor * x, const fusion_mtmd_zonos3_wav::layer & l, int s, int il, quant_tensor_tensor * base);
};

std::vector<c2w_state_slot> list_zonos3_gen_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// graphs that decode with a fusion_mtmd_snake_vae (yue2, minimax_music3), see snake-vae.cpp
struct fusion_mtmd_graph_snake_vae : fusion_mtmd_graph {
    using fusion_mtmd_graph::fusion_mtmd_graph;

    // x: [T, C]
    quant_tensor_tensor * snake(quant_tensor_tensor * x, const fusion_mtmd_snake_vae::snake & s) const;
    quant_tensor_tensor * conv1d(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int dilation) const;
    // x: [T, n_latent] -> [T * ratio, n_out]
    quant_tensor_tensor * build_snake_vae(quant_tensor_tensor * x, const fusion_mtmd_snake_vae & vae) const;
};

//
// YuE2 generation, the NAR transformer itself runs on a fusion_mtmd_text_context, see fusion_mtmd_gen_flow_yue2():
// LATENT_IN  = latent rows -> backbone embd rows
// LATENT_OUT = backbone hidden rows -> velocity rows
// GEN_WAV    = Oobleck VAE decoder, latent rows -> interleaved stereo PCM
//
struct fusion_mtmd_graph_yue2_gen : fusion_mtmd_graph_snake_vae {
    fusion_mtmd_graph_yue2_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, int n_rows)
        : fusion_mtmd_graph_snake_vae(ctx, img), gen_process(gen_process), n_rows(n_rows) {}
    quant_tensor_cgraph * build() override;

    static constexpr int   n_latent   = 64;
    static constexpr int   n_freq     = 256;   // time embedder input
    static constexpr int   n_channels = 2;
    static constexpr int   vae_ratio  = 1920;  // output samples per latent frame
    static constexpr int   vae_trim   = 64;    // a decode of n frames has vae_ratio * n - vae_trim samples
    static constexpr float rope_theta = 1000000.0f;
    static constexpr int   n_ctx_max  = 24576; // the AR prefix and the NAR rows of one chunk
    static constexpr int   ode_steps  = 32;    // midpoint solver
    static constexpr int   n_proj_rows_max = 512; // rows per LATENT_IN / LATENT_OUT pass, longer inputs are split
    static constexpr int   n_vae_rows_max  = 128 + 2 * 16; // one tile of decode_tiled() in the reference: core + halo on both sides

    fusion_mtmd_subctx_gen_process gen_process;
    int n_rows;
};

//
// MiniMax Music 3 generation, see fusion_mtmd_gen_wav_music3() for the flow-matching loop:
// GEN_CODE  = depth decoder of one frame: backbone hidden rows (cond, then uncond with guidance) + semantic code -> the 8 codes, the next backbone input and the condition row (mix of the 8 hidden states of the frame)
// FLOW_COND = condition rows of a window -> DiT condition, resampled to the latent rate
// FLOW_STEP = one DiT pass, cond and uncond rows as a batch of 2
// GEN_WAV   = DAC decoder, latent rows -> interleaved stereo PCM
//
struct fusion_mtmd_graph_music3_gen : fusion_mtmd_graph_snake_vae {
    fusion_mtmd_graph_music3_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process,
                          int n_rows, int n_out, float cfg_scale, float temp)
        : fusion_mtmd_graph_snake_vae(ctx, img), gen_process(gen_process), n_rows(n_rows), n_out(n_out), cfg_scale(cfg_scale), temp(temp) {}
    quant_tensor_cgraph * build() override;

    static constexpr int   n_latent   = 128;  // two channels of 64
    static constexpr int   n_channels = 2;
    static constexpr int   vae_ratio  = 512;  // output samples per latent frame
    static constexpr int   dit_d_head = 64;
    static constexpr int   dit_n_rot  = 32;   // partial rotary
    static constexpr float dit_theta  = 10000.0f;
    static constexpr float dit_eps    = 1e-5f;
    static constexpr int   top_k      = 50;

    // sampling and flow matching of the reference (encoders.py, denoise.py)
    static constexpr float depth_cfg  = 1.5f;
    static constexpr float dit_cfg    = 1.7f;
    static constexpr int   flow_steps = 30;
    static constexpr int   n_overlap  = 172; // latent frames shared by neighboring windows
    static constexpr int   n_win_frames_max = 200; // condition rows of one GEN_WAV window (before_denoise.py)

    fusion_mtmd_subctx_gen_process gen_process;
    int   n_rows; // GEN_CODE: backbone rows, FLOW_COND: frames, FLOW_STEP and GEN_WAV: latent frames
    int   n_out;  // FLOW_COND: latent frames
    float cfg_scale;
    float temp;

    static int64_t latent_frames(int64_t n_frames);

    quant_tensor_cgraph * build_depth();
    quant_tensor_cgraph * build_cond();
    quant_tensor_cgraph * build_dit();
    quant_tensor_cgraph * build_vocoder();
};

//
// VoxCPM2 generation, the residual LM runs on a fusion_mtmd_text_context of the gen state, see fusion_mtmd_gen_code_voxcpm2():
// RES_INP   = backbone row -> FSQ'd hidden state, residual LM input row, stop score
// GEN_CODE  = LocDiT flow matching with CFG-Zero* -> next patch, then LocEnc -> next backbone input row
// LATENT_IN = LocEnc, latent patches -> backbone input rows (voice reference)
// GEN_WAV   = causal AudioVAE decoder, latent patches -> PCM
//
struct fusion_mtmd_graph_voxcpm2_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_voxcpm2_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process,
                           int n_rows, bool audio_row, int n_steps, float cfg_scale)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), n_rows(n_rows), audio_row(audio_row), n_steps(n_steps), cfg_scale(cfg_scale) {}
    quant_tensor_cgraph * build() override;

    static constexpr int   n_latent        = 64;     // feat_dim
    static constexpr int   n_patch         = 4;      // latents per backbone row
    static constexpr int   n_dit_tok       = 3 + 2 * n_patch; // lm, res, time, cond patch, noisy patch
    static constexpr int   head_dim        = 128;    // kv_channels
    static constexpr float rope_theta      = 10000.0f;
    static constexpr int   rope_n_ctx_orig = 32768;
    static constexpr float fsq_scale       = 9.0f;
    static constexpr int   n_steps_default = 10;     // inference_timesteps
    static constexpr int   n_steps_max     = 32;
    static constexpr float cfg_default     = 2.0f;   // cfg_value
    static constexpr int   n_ctx_res       = 8192;   // residual LM positions of one sequence, max_length of the reference
    static constexpr int   dec_ratio       = 1920;   // decoder samples per latent
    static constexpr int   n_wav_frames_max = 16;    // GEN_WAV patches of one pass, a longer input is decoded in pieces
    static constexpr int   n_rows_max      = 64;     // RES_INP and LATENT_IN rows of one pass, the rows are independent
    static constexpr int   res_dilations[3] = { 1, 3, 9 };

    // t of the Euler steps with sway sampling, n_steps + 1 values from 1 to 0
    static std::vector<float> t_span(int n_steps);
    // SinusoidalPosEmb(t * 1000) of the steps, [n_embd, n_steps]
    static std::vector<float> time_embd(int n_steps, int n_embd);

    fusion_mtmd_subctx_gen_process gen_process;
    int   n_rows;
    bool  audio_row;
    int   n_steps;
    float cfg_scale;

    // bidirectional MiniCPM layers, x: [n_embd, n_tok, n_seq]
    quant_tensor_tensor * tfm(quant_tensor_tensor * x, const std::vector<fusion_mtmd_layer> & layers, quant_tensor_tensor * norm_w, quant_tensor_tensor * pos) const;
    // [n_latent, n_patch * n] -> [n_text_embd, n]
    quant_tensor_tensor * loc_enc(quant_tensor_tensor * latents, int n) const;
    quant_tensor_tensor * inp_pos(const char * name, int n) const;
    void build_res_inp();
    void build_flow();
    void build_latent_in();
    void build_dec();
};

std::vector<c2w_state_slot> list_voxcpm2_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// AudioVAE encoder: raw waveform -> latent patches, LocEnc then runs on the gen model (LATENT_IN)
struct fusion_mtmd_graph_voxcpm2_spkenc : fusion_mtmd_graph {
    fusion_mtmd_graph_voxcpm2_spkenc(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    // x: [T, IC], causal: pad zeros on the left
    quant_tensor_tensor * conv(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b, int stride, int dilation, int pad, bool depthwise) const;
};

// tiny-voca: small graphs around the stacks, the stacks run on the text-model library (see fusion_mtmd_gen_wav_tiny_voca())
// LATENT_IN:  token states [n_embd, n_rows] -> duration outputs [2, n_rows]
// LATENT_OUT: acoustic states [n_embd, n_rows] -> source-filter params [n_voc, n_rows]
struct fusion_mtmd_graph_tiny_voca : fusion_mtmd_graph {
    fusion_mtmd_graph_tiny_voca(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, int n_rows)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), n_rows(n_rows) {}
    quant_tensor_cgraph * build() override;

    static constexpr int   n_prosody_layer  = 2;
    static constexpr int   n_acoustic_layer = 5;
    static constexpr int   n_max_tokens     = 512;
    static constexpr int   n_max_frames     = 3000;
    static constexpr int   hop              = 256;  // samples per frame
    static constexpr int   n_cep_causal     = 80;
    static constexpr int   n_cep_anti       = 16;
    static constexpr int   n_noise_cep      = 32;
    static constexpr int   harm_fft         = 512;
    static constexpr int   harm_hop         = 128;
    static constexpr int   harm_steps       = hop / harm_hop;
    static constexpr int   noise_fft        = 256;
    static constexpr int   noise_hop        = 64;
    static constexpr int   noise_steps      = hop / noise_hop;
    static constexpr int   n_voc            = n_cep_causal + n_cep_anti + harm_steps + n_noise_cep + noise_steps;
    static constexpr float rope_theta       = 10000.0f;
    static constexpr float sample_rate      = 24000.0f;
    static constexpr float harmonic_limit   = 0.47f;  // highest harmonic, relative to the sample rate
    static constexpr float f0_ref           = 200.0f; // Hz, log F0 is predicted relative to it
    static constexpr float f0_min           = 50.0f;
    static constexpr float f0_max           = 600.0f;
    static constexpr float max_dur          = 400.0f; // frames per token before the speed

    fusion_mtmd_subctx_gen_process gen_process;
    int n_rows;

    // host: frame params [n_frames, n_voc] and F0 [n_frames] in Hz -> waveform [n_frames * hop]
    static void synth(const std::vector<float> & voc, const std::vector<float> & f0, std::mt19937 & rng, std::vector<float> & audio);

    // unknown-word model: letters (a-z and ') -> CMUdict phonemes separated by spaces, other characters are skipped
    static constexpr int n_g2p_slot   = 2;  // positions per letter
    static constexpr int n_g2p_letter = 27;
    static constexpr int n_g2p_symbol = 69;
    static std::string g2p(const fusion_mtmd_tiny_voca & tv, const std::string & word);

  private:
    quant_tensor_tensor * conv3(quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b) const;
};

struct fusion_mtmd_graph_soprano : fusion_mtmd_graph {
    fusion_mtmd_graph_soprano(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, int n_frames) : fusion_mtmd_graph(ctx, img), n_frames(n_frames) {}
    quant_tensor_cgraph * build() override;
    static void decode_spectrum(const fusion_mtmd_model & model, const std::vector<float> & spectrum, std::vector<float> & pcm);
    // SopranoDecoder default
    static constexpr int upscale = 4;
    // frames per graph, a longer input is decoded in overlapping pieces
    static constexpr int n_frames_max = 128;
    int n_frames;
};

//
// LFM3-Audio generation:
// GEN_CODE = one MaskGIT pass of the depthformer, or only the feedback embedding once all codes are known
// GEN_WAV  = liquid-codec decoder, a window of frames -> polar STFT frames
//
struct fusion_mtmd_graph_lfm3a_gen : fusion_mtmd_graph {
    fusion_mtmd_graph_lfm3a_gen(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img, fusion_mtmd_subctx_gen_process gen_process, bool all_known, int n_frames)
        : fusion_mtmd_graph(ctx, img), gen_process(gen_process), all_known(all_known), n_frames(n_frames) {}
    quant_tensor_cgraph * build() override;

    // GEN_WAV: frames per graph, a longer input is decoded in pieces
    static constexpr int n_frames_max = 1;

    fusion_mtmd_subctx_gen_process gen_process;
    bool all_known; // GEN_CODE only
    int  n_frames;  // GEN_WAV only

    quant_tensor_tensor * build_gen_code();
    quant_tensor_tensor * build_gen_wav();

    quant_tensor_tensor * build_lfm_layer(quant_tensor_tensor * inpL, const fusion_mtmd_layer & layer, float eps, int il,
                                  const std::function<quant_tensor_tensor *(quant_tensor_tensor *)> & op);
    quant_tensor_tensor * build_lfm_attn(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, int n_head, int n_head_kv,
                                 float eps, float rope_theta, int il, quant_tensor_tensor * inp_pos,
                                 quant_tensor_tensor * kq_mask, quant_tensor_tensor * k_cache, quant_tensor_tensor * v_cache,
                                 quant_tensor_tensor ** k_all, quant_tensor_tensor ** v_all);
    quant_tensor_tensor * build_lfm_conv(quant_tensor_tensor * cur, const fusion_mtmd_layer & layer, int il,
                                 quant_tensor_tensor * conv_state, quant_tensor_tensor ** conv_state_out);
};

// state slots of the streaming codec decoder (lfm3a_gen GEN_WAV)
std::vector<c2w_state_slot> list_lfm3a_gen_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// state slots of the streaming LFM3-Audio encoder (lfm3a)
std::vector<c2w_state_slot> list_lfm3a_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// state slots of the streaming Gemma 4 audio encoder (gemma4a)
std::vector<c2w_state_slot> list_gemma4a_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

// vibevoice-asr: the left context of every causal conv, a zero state is the causal zero padding
std::vector<c2w_state_slot> list_vibevoice_asr_state_slots(const fusion_mtmd_hparams & hparams, const fusion_mtmd_model & model);

struct fusion_mtmd_graph_kimik25 : fusion_mtmd_graph {
    fusion_mtmd_graph_kimik25(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;

    quant_tensor_tensor * resize_position_embeddings_3d(uint32_t interpolation_mode);
};

struct fusion_mtmd_graph_parakeet : fusion_mtmd_graph {
    // full attention over the clip, longer audio is cut in chunks of at most this length
    static constexpr int max_chunk_seconds = 30;

    fusion_mtmd_graph_parakeet(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_exaone4_5 : fusion_mtmd_graph {
    fusion_mtmd_graph_exaone4_5(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_granite4_vision : fusion_mtmd_graph {
    fusion_mtmd_graph_granite4_vision(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img)
        : fusion_mtmd_graph(ctx, img),
          anyres(img.anyres),
          n_tiles(img.ny() / img.nx()),
          tile_side(img.nx() / patch_size) {}

    quant_tensor_cgraph * build() override;

private:
    // the input image is a stack of tiles on the Y axis: [overview, tile(0,0), tile(0,1), ...]
    const fusion_mtmd_image_f32::anyres_info anyres;
    const int n_tiles;
    const int tile_side; // patches per tile side

    quant_tensor_tensor * build_tile_inp();
    quant_tensor_tensor * gather(quant_tensor_tensor * src, const std::string & name, int idx_len);
    quant_tensor_tensor * interp_down(quant_tensor_tensor * src, int side, int new_side);
    quant_tensor_tensor * build_block(const qf_block & blk, quant_tensor_tensor * h, int bid,
                              int spatial_offset, int image_side, int window_side,
                              int query_side, float qformer_eps);

    quant_tensor_tensor * build_newline_row(quant_tensor_context * ctx0);
    quant_tensor_tensor * build_anyres_assembly(quant_tensor_tensor * cur, int out_side);
};

struct fusion_mtmd_graph_muse_glimmer : fusion_mtmd_graph {
    fusion_mtmd_graph_muse_glimmer(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img) : fusion_mtmd_graph(ctx, img) {}
    quant_tensor_cgraph * build() override;
};

struct fusion_mtmd_graph_inkling2v : fusion_mtmd_graph {
    using fusion_mtmd_graph::fusion_mtmd_graph;
    quant_tensor_cgraph * build() override;
};
