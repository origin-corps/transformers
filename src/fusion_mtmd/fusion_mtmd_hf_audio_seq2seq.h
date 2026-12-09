/*
 * Fusion-authored module (FINAL WAVE hf-audio slice): bounded HF audio +
 * seq2seq support built only on ops the tensor core already executes.
 *
 * Scope (see docs/hf-audio-seq2seq.md for the per-family evidence table):
 *   - a registry classifying every GAP-AUDIO (36) and GAP-SEQ2SEQ (18)
 *     family from docs/hf-transformers-inventory.md as verified through a
 *     real graph builder, formula/name-map only, or blocked on an exact
 *     missing op (named per row, never silently dropped);
 *   - token-shape formulas for the audio front-ends (conv strides) and
 *     seq2seq passthrough, mirroring the derivations already encoded in
 *     the whisper-enc.cpp / conformer.cpp graph builders;
 *   - an HF safetensors name -> canonical role map (pure strings);
 *   - a generic bidirectional encoder + causal decoder + cross-attention
 *     graph builder on existing quant_tensor ops (mul_mat, soft_max_ext
 *     with an optional caller-owned mask/score-bias tensor, rms_norm /
 *     norm, gelu_erf / relu / silu). Bidirectional attention is the
 *     mask==nullptr case; cross-attention is q from the decoder stream
 *     with k/v from the encoder stream. No new tensor op is introduced:
 *     anything needing one (sparse/block attention, attention-logit
 *     softcap, RVQ codebook lookup, T5 relative-position bucketing) is a
 *     proven-blocker row in the registry, flagged for the integrator /
 *     executor-gaps territory.
 *
 * This module does not register a projector type and does not touch the
 * GGUF wire: wire provisioning (tensor names in a model file) stays with
 * the integrator. Synthetic verification lives in
 * tests/test_fusion_mtmd_hf_audio_seq2seq.cpp.
 */
#pragma once

#include "quant_tensor.h"

#include <cstdint>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Family registry
// ---------------------------------------------------------------------------

enum fusion_mtmd_hf_family_status {
    // A real graph builder in this tree was executed synthetically with a
    // config matching this family's architecture (finite / deterministic /
    // perturbation-checked in the hf-audio seq2seq test).
    FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER = 0,
    // An already-landed graph builder executes this family's trunk and is
    // synthetically verified by the existing fusion_mtmd_runtime_verify /
    // fusion_mtmd_media_smoke harnesses.
    FUSION_MTMD_HF_VERIFIED_EXISTING_GRAPH = 1,
    // Token-shape formula + name map verified; the graph itself needs a
    // wire/provisioning step (or a trunk case) that is not claimed here.
    FUSION_MTMD_HF_FORMULA_NAME_ONLY = 2,
    // Blocked on an exact missing op; `blocker` names it precisely.
    FUSION_MTMD_HF_BLOCKED_OP = 3,
};

struct fusion_mtmd_hf_family_info {
    const char * hf_name;      // HF transformers model dir / model_type
    const char * category;     // "GAP-AUDIO" or "GAP-SEQ2SEQ"
    const char * fusion_path;  // builder/trunk that covers (or would cover) it
    int          status;       // fusion_mtmd_hf_family_status
    const char * blocker;      // exact missing op/step; "" when none
    const char * wire;         // provisioning spec: tensors/inputs a GGUF wire
                               // for this family must supply (loader/graph names)
};

const fusion_mtmd_hf_family_info * fusion_mtmd_hf_family_table(size_t * count);
const fusion_mtmd_hf_family_info * fusion_mtmd_hf_family_lookup(const char * hf_name);

// ---------------------------------------------------------------------------
// Token-shape formulas (pure; -1 on invalid input)
// ---------------------------------------------------------------------------

// One conv1d length step: floor((in + 2*pad - kernel) / stride) + 1.
int64_t fusion_mtmd_hf_conv1d_out_len(int64_t in, int64_t kernel, int64_t stride, int64_t pad);

// Whisper encoder tokens after the stride-2 conv1d (kernel 3, pad 1):
// (n_frames + 1) / 2 -- identical to whisper-enc.cpp build().
int64_t fusion_mtmd_hf_whisper_tokens(int64_t n_mel_frames);

// Wav2Vec2/HuBERT/WavLM feature-extractor frames from raw samples: the 7
// conv layers kernel [10,3,3,3,3,2,2], stride [5,2,2,2,2,2,2], pad 0.
int64_t fusion_mtmd_hf_wav2vec2_frames(int64_t n_samples);

// Conformer tokens per conformer.cpp build(): n_pos = n_frames / 2.
int64_t fusion_mtmd_hf_conformer_tokens(int64_t n_frames);

// Audio Spectrogram Transformer patch tokens (no cls token counted here):
// (n_mel / patch) * (n_frames / patch), integer-truncated like patch conv.
int64_t fusion_mtmd_hf_ast_tokens(int64_t n_mel, int64_t n_frames, int64_t patch);

// Seq2seq token counts are passthrough (source tokens -> encoder tokens,
// target tokens -> decoder tokens); kept as a named formula so tests pin it.
int64_t fusion_mtmd_hf_seq2seq_src_tokens(int64_t n_src_ids);
int64_t fusion_mtmd_hf_seq2seq_tgt_tokens(int64_t n_tgt_ids);

// ---------------------------------------------------------------------------
// HF safetensors name -> canonical role map (pure strings)
// ---------------------------------------------------------------------------
// Returns a canonical role such as "encoder.layer.self_attn.q",
// "decoder.layer.cross_attn.k", "encoder.layer.ffn.up", "embed.shared",
// "lm_head", "relative_bias", or "unknown" (empty input -> "unknown").
std::string fusion_mtmd_hf_tensor_role(const std::string & hf_name);

// ---------------------------------------------------------------------------
// Generic seq2seq graph builder (existing tensor ops only)
// ---------------------------------------------------------------------------

enum fusion_mtmd_hf_ffn_act {
    FUSION_MTMD_HF_ACT_RELU = 0,
    FUSION_MTMD_HF_ACT_GELU_ERF = 1,
    FUSION_MTMD_HF_ACT_SILU = 2,
};

// RMS_PRE: pre-norm with RMSNorm (T5/mT5 style, bias-free);
// LN_PRE:  pre-norm LayerNorm; LN_POST: post-norm LayerNorm (BART style).
enum fusion_mtmd_hf_norm_kind {
    FUSION_MTMD_HF_NORM_RMS_PRE = 0,
    FUSION_MTMD_HF_NORM_LN_PRE = 1,
    FUSION_MTMD_HF_NORM_LN_POST = 2,
};

struct fusion_mtmd_hf_seq2seq_config {
    int64_t n_embd   = 0;
    int64_t n_head   = 0;  // head count must equal kv head count (MHA; see .cpp)
    int64_t eps_exp2 = 0;  // unused padding guard for ABI stability of tests
    float   eps      = 1e-5f;
    int     norm_kind = FUSION_MTMD_HF_NORM_RMS_PRE;
    int     act       = FUSION_MTMD_HF_ACT_RELU;
    // Attention-logit softcap (T5Gemma style): when > 0, scores are mapped
    // through cap * tanh(scale * scores / cap) before softmax (scale folded
    // in, soft_max_ext scale = 1). 0 disables. Existing tanh op only.
    float   softcap   = 0.0f;
};

struct fusion_mtmd_hf_attn_weights {
    quant_tensor_tensor * q_w = nullptr;
    quant_tensor_tensor * q_b = nullptr;
    quant_tensor_tensor * k_w = nullptr;
    quant_tensor_tensor * k_b = nullptr;
    quant_tensor_tensor * v_w = nullptr;
    quant_tensor_tensor * v_b = nullptr;
    quant_tensor_tensor * o_w = nullptr;
    quant_tensor_tensor * o_b = nullptr;
    // Optional per-head Q/K RMSNorm weights [d_head] (Gemma/T5Gemma style),
    // applied after reshape to [d_head, n_head, n_pos] when non-null.
    quant_tensor_tensor * q_norm_w = nullptr;
    quant_tensor_tensor * k_norm_w = nullptr;
    // Optional caller-owned additive score bias / mask, layout matching the
    // kq tensor [n_kv, n_q, n_head] (broadcast rules of soft_max_ext apply).
    // nullptr -> bidirectional (encoder) / unmasked cross-attention.
    quant_tensor_tensor * score_bias = nullptr;
};

struct fusion_mtmd_hf_ffn_weights {
    quant_tensor_tensor * up_w = nullptr;
    quant_tensor_tensor * up_b = nullptr;
    quant_tensor_tensor * gate_w = nullptr;  // non-null -> gated FFN
    quant_tensor_tensor * gate_b = nullptr;
    quant_tensor_tensor * down_w = nullptr;
    quant_tensor_tensor * down_b = nullptr;
};

struct fusion_mtmd_hf_encoder_layer_weights {
    quant_tensor_tensor * norm1_w = nullptr;
    quant_tensor_tensor * norm1_b = nullptr;
    fusion_mtmd_hf_attn_weights attn;
    quant_tensor_tensor * norm2_w = nullptr;
    quant_tensor_tensor * norm2_b = nullptr;
    fusion_mtmd_hf_ffn_weights ffn;
};

struct fusion_mtmd_hf_decoder_layer_weights {
    quant_tensor_tensor * norm1_w = nullptr;
    quant_tensor_tensor * norm1_b = nullptr;
    fusion_mtmd_hf_attn_weights self_attn;
    quant_tensor_tensor * norm2_w = nullptr;
    quant_tensor_tensor * norm2_b = nullptr;
    fusion_mtmd_hf_attn_weights cross_attn;
    quant_tensor_tensor * norm3_w = nullptr;
    quant_tensor_tensor * norm3_b = nullptr;
    fusion_mtmd_hf_ffn_weights ffn;
};

// Attention over [n_embd, n_q] queries against [n_embd, n_kv] kv.
// mask/score_bias comes from attn.score_bias (nullptr = no mask).
quant_tensor_tensor * fusion_mtmd_hf_build_attention(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const fusion_mtmd_hf_attn_weights & w,
        quant_tensor_tensor * q_in, quant_tensor_tensor * kv_in);

// Bidirectional encoder layer: self-attention with no causal mask.
quant_tensor_tensor * fusion_mtmd_hf_build_encoder_layer(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const fusion_mtmd_hf_encoder_layer_weights & w,
        quant_tensor_tensor * inp);

// Decoder layer: causal self-attention (mask via self_attn.score_bias),
// then cross-attention to enc_out, then FFN.
quant_tensor_tensor * fusion_mtmd_hf_build_decoder_layer(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const fusion_mtmd_hf_decoder_layer_weights & w,
        quant_tensor_tensor * inp, quant_tensor_tensor * enc_out);

// Stacks. pos_embd (nullable) is added to inp[ne1] positions at entry;
// final_norm_w (nullable) applies a last norm of cfg's kind.
quant_tensor_tensor * fusion_mtmd_hf_build_encoder_stack(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const std::vector<fusion_mtmd_hf_encoder_layer_weights> & layers,
        quant_tensor_tensor * inp, quant_tensor_tensor * pos_embd,
        quant_tensor_tensor * final_norm_w, quant_tensor_tensor * final_norm_b);

quant_tensor_tensor * fusion_mtmd_hf_build_decoder_stack(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const std::vector<fusion_mtmd_hf_decoder_layer_weights> & layers,
        quant_tensor_tensor * inp, quant_tensor_tensor * enc_out,
        quant_tensor_tensor * pos_embd,
        quant_tensor_tensor * final_norm_w, quant_tensor_tensor * final_norm_b);

// ---------------------------------------------------------------------------
// RVQ + length-regulator helpers (existing ops only: mul_mat, sub, argmax,
// get_rows). These close the *lookup/expand* part of the RVQ-codec and
// FastSpeech2 rows; the surrounding codec/variance stacks stay blocked
// (see the registry), and no sparse/graph-dynamic op is introduced.
// ---------------------------------------------------------------------------

// Nearest-codebook lookup for one RVQ stage.
//   x:        [d, n] vectors to quantize (quant_tensor layout, ne0 = d)
//   codebook: [d, C] code vectors as columns
//   code_bias: optional [C, 1] caller tensor of -0.5*||c||^2 (broadcast
//              over n); nullptr assumes unit-norm codes. Nearest neighbour
//              argmin ||x-c||^2 == argmax (x.c - 0.5||c||^2).
// Returns the selected code vectors [d, n] (get_rows on argmax indices).
// Residual for the next stage is caller-side: sub(x, selected).
quant_tensor_tensor * fusion_mtmd_hf_rvq_lookup(
        quant_tensor_context * ctx,
        quant_tensor_tensor * x, quant_tensor_tensor * codebook,
        quant_tensor_tensor * code_bias);

// Length-regulator expand with caller-supplied indices:
// idx is an I32 1-D tensor of source-token indices (host-side durations
// expanded to indices; in-graph duration->index expansion remains the
// FastSpeech2 blocker). Returns get_rows(x, idx): [d, len(idx)].
quant_tensor_tensor * fusion_mtmd_hf_expand_by_indices(
        quant_tensor_context * ctx,
        quant_tensor_tensor * x, quant_tensor_tensor * idx_i32);

// ---------------------------------------------------------------------------
// Batch-2 bounded builders (existing ops only; see registry for what part
// of each family they do and do not cover)
// ---------------------------------------------------------------------------

struct fusion_mtmd_hf_wav2vec_layer {
    quant_tensor_tensor * conv_w = nullptr;  // [kernel, in_ch, out_ch]
    quant_tensor_tensor * conv_b = nullptr;  // [out_ch, 1] or nullptr
    quant_tensor_tensor * norm_w = nullptr;  // [out_ch, 1] or nullptr
    quant_tensor_tensor * norm_b = nullptr;
    int64_t stride   = 1;
    int64_t n_groups = 0;  // 0 -> skip group-norm
    float   eps      = 1e-5f;
};

// Wav2Vec2/HuBERT/WavLM/UniSpeech/SEW feature extractor: per layer
// conv1d(pad 0, stride) [+ bias] -> group-norm(n_groups) [+ affine] ->
// GELU-erf. Input [n_samples, in_ch] -> [n_frames, out_ch] with
// n_frames == fusion_mtmd_hf_wav2vec2_frames(n_samples) for the HF
// 7-layer kernel/stride stack. eps per layer from the layer struct.
quant_tensor_tensor * fusion_mtmd_hf_build_wav2vec_frontend(
        quant_tensor_context * ctx,
        const std::vector<fusion_mtmd_hf_wav2vec_layer> & layers,
        quant_tensor_tensor * waveform);

// AST patch embedding: mel [n_frames, n_mel] (2-D, ne0 = frames) ->
// conv2d(patch x patch, stride = patch, pad 0) -> [out_ch, n_tokens].
// Optional cls/distill tokens [out_ch, 1] are concat-prefixed in that
// order. Token count (excl. cls/distill) matches
// fusion_mtmd_hf_ast_tokens(n_mel, n_frames, patch).
quant_tensor_tensor * fusion_mtmd_hf_build_ast_patch(
        quant_tensor_context * ctx,
        quant_tensor_tensor * mel, quant_tensor_tensor * conv_w,
        int64_t patch, quant_tensor_tensor * cls_token,
        quant_tensor_tensor * distill_token);

// ProphetNet future-ngram shift head primitive: gather hidden states at
// caller I32 indices (shift s: idx[t] = min(t + s, T - 1), host-built),
// then project with lm_w. Returns [vocab_or_d, T].
quant_tensor_tensor * fusion_mtmd_hf_ngram_shift_head(
        quant_tensor_context * ctx,
        quant_tensor_tensor * hidden, quant_tensor_tensor * lm_w,
        quant_tensor_tensor * idx_i32);

// HiFiGAN upsample primitive: conv_transpose_1d(stride, pad, dilation 1)
// [+ bias [1, out_ch]] + leaky-relu(negative_slope). Data layout
// [len, in_ch], kernel [k, out_ch, in_ch] (tensor-core conv layout).
// NOTE: tensor-core conv_transpose_1d asserts pad == 0 (no padding crop
// support), so callers must pass pad 0 — a named limitation vs HF
// HiFiGAN ConvTranspose1d(padding=...). One primitive of a vocoder stack;
// ResBlock/MRF/weight-norm provisioning remains blocked.
quant_tensor_tensor * fusion_mtmd_hf_conv_transpose1d(
        quant_tensor_context * ctx,
        quant_tensor_tensor * x, quant_tensor_tensor * conv_w,
        quant_tensor_tensor * bias, int stride, int pad, float negative_slope);

// ---------------------------------------------------------------------------
// Native .quant audio loading (.quant-first slice)
// ---------------------------------------------------------------------------
// Audio mmproj files in native .quant form (QUA1, quant::QuantReader) are
// bridged to an in-memory GGUF v3 image (all tensors F32) so the landed
// GGUF loader path executes unchanged: outputs are bitwise equal to the
// GGUF path when the .quant payloads decode to the same F32 values.
// Config blob convention ("HQNT1") inside the .quant header config:
//   magic "HQNT" | u32 version=1 | u64 n_kv | u32 kv_len + GGUF KV bytes
//   (verbatim) | u32 alignment | u32 n_shapes | per shape:
//   u32 name_len + name + u32 ndims + u64 dims[ndims] (GGUF wire order).
// .quant tensor payloads are flat (QuantReader::read_tensor); shapes come
// from this table and are checked by name. Only F32 tensors are bridged;
// any other tensor type fails loudly by tensor name. All failures return
// false with `error` naming the file (and tensor where relevant) —
// callers must not fall back silently.

// True when the file at `path` starts with the QUA1 magic (false when
// unreadable / not .quant).
bool fusion_mtmd_hf_quant_detect(const char * path);

// True when `path` ends in ".quant" (case-insensitive).
bool fusion_mtmd_hf_quant_has_suffix(const char * path);

// Build an in-memory GGUF v3 image from a native .quant audio file.
bool fusion_mtmd_hf_quant_build_gguf_buffer(const char * quant_path,
                                             std::vector<uint8_t> & gguf_out,
                                             std::string & error);

// Converter (integrator/test use): GGUF (F32 tensors) -> native .quant
// with an HQNT1 config blob carrying the verbatim KV section + shapes.
bool fusion_mtmd_hf_quant_write_from_gguf(const char * gguf_path,
                                          const char * quant_path,
                                          std::string & error);
