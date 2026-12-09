/*
 * Fusion-authored module (FINAL WAVE hf-audio slice) -- see the header for
 * scope. Lineage note: the tensor-op layout conventions below (Q/K/V
 * permute order in attention, soft_max_ext mask semantics) follow the
 * already-landed fusion_mtmd_graph::build_attn / build_vit in
 * fusion_mtmd_graph.cpp; no existing file is modified by this slice except
 * the fusion_mtmd CMake source list and test registration.
 */
#include "fusion_mtmd_hf_audio_seq2seq.h"

#include "quant/quant_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

// ---------------------------------------------------------------------------
// Registry: every GAP-AUDIO / GAP-SEQ2SEQ row of
// docs/hf-transformers-inventory.md, classified with evidence. Statuses are
// pinned by tests/test_fusion_mtmd_hf_audio_seq2seq.cpp (counts per status,
// blocker non-empty exactly where the row is blocked or carries a caller
//sub-step), so this table cannot silently drift.
// ---------------------------------------------------------------------------

namespace {

const fusion_mtmd_hf_family_info kFamilies[] = {
    // ---- GAP-AUDIO (36) ---------------------------------------------------
    {"audio_spectrogram_transformer", "GAP-AUDIO", "fusion_mtmd_graph::build_vit (mel patch ViT)",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "patch helper provided (fusion_mtmd_hf_build_ast_patch, cls/distill concat, synthetic); remaining: build_vit trunk wiring + projector registration + cls/distill checkpoint tensors",
     "patch conv2d [patch*patch x 1] + cls/distill tokens + ViT layers via build_vit; mel [n_mel x n_frames] input"},
    {"audioflamingo3", "GAP-AUDIO", "generic seq2seq decoder stack (encoder side pending)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "AF3 audio encoder variant: FastConformer-family subsampling + adapter synthetic provisioning absent",
     "FastConformer subsampling convs + adapter linear + LLM token embd; mel input"},
    {"bark", "GAP-AUDIO", "fusion_mtmd_audio_streaming_istft (vocoder primitive only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "RVQ/semantic-token lookup helper provided; remaining: bark coarse/fine autoregressive conditioning graph + spectrogram decoder head (vocoder stack); no bark wire",
     "semantic embd + coarse embd + speaker embd; GPT trunk; spectrogram decoder convs + ISTFT head"},
    {"canary", "GAP-AUDIO", "conformer.cpp (parakeet layout) + generic decoder stack",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "remaining: NeMo FastConformer Conv2dSubsampling (8x) provisioning for the Canary wire + T5 decoder wiring; conformer.cpp covers parakeet layout only",
     "FastConformer conv subsample 8x + conformer layers + T5 decoder stack via role map; mel input"},
    {"encodec", "GAP-AUDIO", "none",
     FUSION_MTMD_HF_BLOCKED_OP,
     "RVQ lookup op now provided (fusion_mtmd_hf_rvq_lookup); remaining: SEANet encoder/decoder provisioning + multi-stage RVQ wiring + ISTFT",
     "SEANet encoder convs + RVQ codebooks [n_q][d][C] + SEANet decoder conv_transpose + ISTFT"},
    {"fastspeech2_conformer", "GAP-AUDIO", "generic encoder stack (frontend only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "expand_by_indices helper provided (host indices); remaining: in-graph duration -> indices expansion op + variance adaptor (pitch/energy) ops",
     "phoneme embd + conformer encoder + variance adaptor (dur/pitch/energy) + expand_by_indices + decoder convs"},
    {"gradium_phonon_tts", "GAP-AUDIO", "none",
     FUSION_MTMD_HF_BLOCKED_OP,
     "phoneme-input TTS decoder + vocoder head graph",
     "phoneme input embd + TTS decoder + vocoder head"},
    {"granite_speech", "GAP-AUDIO", "models/granite-speech.cpp (FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH registered, name 'granite_speech')",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "synthetic provisioning case absent (Shaw-RPE Conformer + QFormer provisioning, attn_dists/attn_mask inputs, inventory name-norm miss in docs); wire pending",
     "TN_INP_PROJ w/b; per-layer TN_FFN_NORM(_1) TN_NORM_CONV TN_CONV_PW1/DW/NORM/PW2 TN_ATTN_REL_POS_EMB + generic q/k/v/o+ff; TN_CTC_OUT(_MID) w/b; TN_QF_PROJ query/norm/linear + 2 QFormer layers (self+cross attn); run inputs attn_dists I32 + attn_mask"},
    {"granite_speech5", "GAP-AUDIO", "models/granite-speech.cpp",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "synthetic provisioning case for granite-speech.cpp absent from fusion_mtmd_runtime_verify (graph file exists)",
     "same granite-speech loader tensor set (TN_INP_PROJ/TN_CTC_OUT/TN_QF_PROJ_*); checkpoint hparams differ"},
    {"granite_speech_plus", "GAP-AUDIO", "models/granite-speech.cpp",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "synthetic provisioning case for granite-speech.cpp absent from fusion_mtmd_runtime_verify (graph file exists)",
     "same granite-speech loader tensor set (TN_INP_PROJ/TN_CTC_OUT/TN_QF_PROJ_*); checkpoint hparams differ"},
    {"higgs_audio_v2", "GAP-AUDIO", "whisper-enc.cpp HIGGS_AUDIO projector head",
     FUSION_MTMD_HF_VERIFIED_EXISTING_GRAPH,
     "audio tokenizer codec (DAC-style RVQ) not covered by the projector head verification",
     "whisper trunk conv1d_1/2 w/b + position_embeddings + layers; HIGGS_AUDIO projector downsample_conv_w/b + mm_1/2 w/b"},
    {"higgs_audio_v2_tokenizer", "GAP-AUDIO", "none",
     FUSION_MTMD_HF_BLOCKED_OP,
     "RVQ lookup op now provided (fusion_mtmd_hf_rvq_lookup); remaining: DAC-style conv codec provisioning",
     "DAC conv encoder/decoder + RVQ codebooks [n_q][d][C]"},
    {"hubert", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend, conv1d stride stack + group-norm, synthetic); remaining: wire provisioning + pos-conv emb encoder wiring",
     "7 conv1d feature extractor k[10,3,3,3,3,2,2] s[5,2,2,2,2,2,2] + groupnorm/gelu + encoder layers; waveform input"},
    {"kyutai_speech_to_text", "GAP-AUDIO", "models/moshi.cpp (streaming trunk exists)",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "RVQ lookup helper provided; remaining: Mimi SEANet+RVQ + Depformer synthetic provisioning (models/moshi.cpp trunk exists, streaming case absent)",
     "Mimi SEANet + RVQ codebooks + Depformer (models/moshi.cpp); streaming frame inputs"},
    {"musicgen", "GAP-AUDIO", "generic seq2seq stack (T5 encoder side only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "RVQ lookup provided; remaining: EnCodec provisioning + delay-pattern autoregressive embedding/sampling (per-codebook delay) op",
     "EnCodec RVQ codes + T5 encoder via role map + delay-pattern decoder embd per codebook"},
    {"musicgen_melody", "GAP-AUDIO", "generic seq2seq stack (T5 encoder side only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "RVQ lookup provided; remaining: EnCodec provisioning + delay-pattern decoder + chroma conditioning input",
     "EnCodec codes + chroma [12 x T] conditioning + T5 encoder + delay decoder"},
    {"pe_audio", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "AST-style patch helper applicable (fusion_mtmd_hf_build_ast_patch); remaining: PE audio wire provisioning (patch frontend + encoder names)",
     "PE patch conv frontend + ViT encoder layers; mel [n_mel x T] input"},
    {"pe_audio_video", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "AST-style patch helper applicable; remaining: PE audio-video wire provisioning",
     "PE audio+video patch frontends + shared encoder"},
    {"pocket_tts_audio_tokenizer", "GAP-AUDIO", "models/pockettts-seanet.cpp",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "Mimi/SEANet synthetic provisioning absent from fusion_mtmd_runtime_verify (graph file exists); RVQ lookup stays host-side",
     "Mimi/SEANet per models/pockettts-seanet.cpp; RVQ codebooks"},
    {"qwen2_audio", "GAP-AUDIO", "whisper-enc.cpp QWEN2A projector head",
     FUSION_MTMD_HF_VERIFIED_EXISTING_GRAPH,
     "",
     "whisper trunk + mm_fc_w/b projection + Qwen2 LLM text glue"},
    {"sew", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided with reduced-stride config support (fusion_mtmd_hf_build_wav2vec_frontend); remaining: SEW wire provisioning",
     "squeezed conv feature extractor (reduced strides) + encoder layers; waveform input"},
    {"sew_d", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided with SEW-D stride config support; remaining: sliced-frontend wire provisioning",
     "SEW-D sliced frontend convs + encoder layers; waveform input"},
    {"speech_encoder_decoder", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend + generic enc/dec builders provided; remaining: concrete frontend wire provisioning",
     "frontend (mel or wav2vec2 conv) + encoder/decoder stacks via role map"},
    {"speech_to_text", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (wav2vec frontend); remaining: concrete checkpoint wire provisioning",
     "wav2vec2 CNN frontend + encoder/decoder stacks via role map"},
    {"speecht5", "GAP-AUDIO", "generic seq2seq stack (encoder side only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "conv_transpose upsample primitive provided (fusion_mtmd_hf_conv_transpose1d); remaining: full HiFiGAN vocoder stack (ResBlocks/MRF/weight-norm) + speaker conditioning",
     "encoder + speaker embd + decoder + HiFiGAN conv_transpose vocoder stack"},
    {"unispeech", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend); remaining: wire provisioning (+ CTC head)",
     "conv feature extractor + encoder + CTC head; waveform input"},
    {"unispeech_sat", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend); remaining: wire provisioning (+ speaker adapter)",
     "conv feature extractor + encoder + speaker adapter; waveform input"},
    {"vits", "GAP-AUDIO", "none",
     FUSION_MTMD_HF_BLOCKED_OP,
     "conv_transpose upsample primitive provided; remaining: flow decoder + stochastic duration posterior + full HiFiGAN vocoder stack",
     "posterior encoder + WN flow + HiFiGAN decoder + text encoder"},
    {"wav2vec2", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend == wav2vec2_frames); remaining: wire provisioning + relative conv positional emb + CTC head",
     "conv feature extractor + groupnorm/gelu + encoder + CTC head; waveform input"},
    {"wav2vec2_bert", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + shared CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (shared CNN frontend); remaining: wire provisioning + BERT encoder wiring",
     "shared wav2vec2 CNN frontend + BERT-style encoder"},
    {"wav2vec2_conformer", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack (bidirectional) + conformer.cpp layout reference",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided; remaining: conformer wire provisioning (rel-pos attention per conformer.cpp) + pos-conv emb",
     "CNN frontend + conformer layers (rel-pos attn per conformer.cpp)"},
    {"wav2vec2_phoneme", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided; remaining: wire provisioning + phoneme CTC head",
     "CNN frontend + encoder + phoneme CTC head"},
    {"wav2vec2_with_lm", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided; remaining: wire provisioning + host-side CTC/n-gram LM beam search (not a graph op)",
     "CNN frontend + encoder + CTC head; LM beam search host-side"},
    {"wavlm", "GAP-AUDIO", "fusion_mtmd_hf_build_encoder_stack + wav2vec2-style CNN frontend formula",
     FUSION_MTMD_HF_FORMULA_NAME_ONLY,
     "frontend builder provided (fusion_mtmd_hf_build_wav2vec_frontend); remaining: wire provisioning + rel-pos encoder wiring",
     "CNN feature extractor + encoder; rel-pos weights caller; waveform input"},
    {"wavtokenizer", "GAP-AUDIO", "none",
     FUSION_MTMD_HF_BLOCKED_OP,
     "RVQ lookup provided; remaining: ISTFT decoder conditioning provisioning",
     "conv encoder + RVQ codebooks + ISTFT decoder conditioning"},
    {"whisper", "GAP-AUDIO", "whisper-enc.cpp encoder trunk (VERIFIED_EXISTING_GRAPH) + fusion_mtmd_hf_build_decoder_stack",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "clip-whisper wire provisioning (tensor-name mapping into GGUF) pending at integrator; both graph halves synthetic-verified",
     "conv1d_1_w/b conv1d_2_w/b position_embeddings; enc layers ln_1/ln_2 q(no k bias)v/o; dec embed+self/cross attn+ffn via role map"},

    // ---- GAP-SEQ2SEQ (18) -------------------------------------------------
    {"bart", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator (learned positional embeddings are caller-added inputs)",
     "shared embed_tokens + learned pos embd enc/dec + per-layer self_attn+fc1/fc2+layer norms via role map"},
    {"barthez", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator (learned positional embeddings are caller-added inputs)",
     "shared embed_tokens + learned pos embd enc/dec + per-layer self_attn+fc1/fc2+layer norms via role map"},
    {"bartpho", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator (learned positional embeddings are caller-added inputs)",
     "shared embed_tokens + learned pos embd enc/dec + per-layer self_attn+fc1/fc2+layer norms via role map"},
    {"bigbird_pegasus", "GAP-SEQ2SEQ", "generic seq2seq stack (dense-attention approximation only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "dense-mask semantics verified (band cases E/F); remaining: block-sparse attention op (block/random/sliding/first-last block index routing) -- executor-gaps territory, flagged to integrator",
     "T5-style stacks via role map + BigBird block indices (block size, landmark/global blocks) as mask/index inputs"},
    {"byt5", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/ReLU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); wire provisioning pending",
     "shared embed + SelfAttention q/k/v/o + DenseReluDense wi_0/wo + EncDecAttention + relative_attention_bias -> score_bias"},
    {"led", "GAP-SEQ2SEQ", "generic seq2seq stack (dense-attention approximation only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "dense-mask semantics verified (band cases E/F); remaining: sparse local+global attention op (index routing, no dense K/V materialization) -- executor-gaps territory, flagged to integrator",
     "BART-style stacks via role map + Longformer window/global score_bias inputs per layer"},
    {"longt5", "GAP-SEQ2SEQ", "generic seq2seq stack (dense-attention approximation only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "dense-mask semantics verified (band cases E/F); remaining: transient local+global attention op -- executor-gaps territory, flagged to integrator",
     "T5 stacks via role map + transient-global score_bias inputs per layer"},
    {"mbart", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator (learned positional embeddings are caller-added inputs)",
     "shared embed_tokens + learned pos embd enc/dec + per-layer self_attn+fc1/fc2+layer norms via role map"},
    {"mbart50", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator (learned positional embeddings are caller-added inputs)",
     "shared embed_tokens + learned pos embd enc/dec + per-layer self_attn+fc1/fc2+layer norms via role map"},
    {"mt5", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/ReLU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); wire provisioning pending",
     "shared embed + SelfAttention q/k/v/o + DenseReluDense wi_0/wo + EncDecAttention + shared layer0 relative_attention_bias -> score_bias"},
    {"myt5", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/ReLU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); wire provisioning pending",
     "shared embed + SelfAttention q/k/v/o + DenseReluDense wi_0/wo + EncDecAttention + relative_attention_bias -> score_bias"},
    {"pegasus", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_PRE/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "learned-position provisioning pending at integrator; pos_embd caller-added input",
     "BART-style stacks LN_PRE + learned pos embd caller + fc1/fc2; final_layer_norms via role map"},
    {"pegasus_x", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_PRE/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "learned-position provisioning pending at integrator; pos_embd caller-added input; extra attention blocks per checkpoint",
     "BART-style stacks LN_PRE + learned pos embd caller + extra attention blocks per checkpoint"},
    {"plbart", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (LN_POST/GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator (learned positional embeddings are caller-added inputs)",
     "shared embed_tokens + learned pos embd enc/dec + per-layer self_attn+fc1/fc2+layer norms via role map"},
    {"prophetnet", "GAP-SEQ2SEQ", "generic seq2seq stack (decoder core only)",
     FUSION_MTMD_HF_BLOCKED_OP,
     "ngram shift-head helper provided (fusion_mtmd_hf_ngram_shift_head); remaining: future-ngram wiring (per-shift heads + relative-position stream + ngram embedding tables)",
     "encoder stacks + decoder self/cross attn + ngram embedding tables + future-ngram heads"},
    {"t5gemma", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/gated-GELU + qk-norm + softcap + window-mask config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator; sliding-window semantics verified via dense additive mask, sparse/ring execution not claimed",
     "Gemma-style enc/dec stacks (RMS, gated gelu, q/k norm w) + softcap cfg + sliding-window score_bias masks"},
    {"t5gemma2", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/gated-GELU + qk-norm + softcap + window-mask config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "wire provisioning pending at integrator; sliding-window semantics verified via dense additive mask, sparse/ring execution not claimed",
     "Gemma-style enc/dec stacks (RMS, gated gelu, q/k norm w) + softcap cfg + sliding-window score_bias masks"},
    {"umt5", "GAP-SEQ2SEQ", "fusion_mtmd_hf_build_encoder_stack + fusion_mtmd_hf_build_decoder_stack (RMS_PRE/gated-GELU config)",
     FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
     "T5 relative-position bucketing must be precomputed by the caller into score_bias (no bucketing op); per-layer bias in UMT5; wire provisioning pending",
     "per-layer relative_attention_bias -> score_bias + gated DenseReluDense wi_0/wi_1/wo + EncDecAttention"},
};

} // namespace

const fusion_mtmd_hf_family_info * fusion_mtmd_hf_family_table(size_t * count) {
    if (count) {
        *count = sizeof(kFamilies) / sizeof(kFamilies[0]);
    }
    return kFamilies;
}

const fusion_mtmd_hf_family_info * fusion_mtmd_hf_family_lookup(const char * hf_name) {
    if (!hf_name) {
        return nullptr;
    }
    size_t n = 0;
    const auto * table = fusion_mtmd_hf_family_table(&n);
    for (size_t i = 0; i < n; i++) {
        if (std::strcmp(table[i].hf_name, hf_name) == 0) {
            return &table[i];
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Token-shape formulas
// ---------------------------------------------------------------------------

int64_t fusion_mtmd_hf_conv1d_out_len(int64_t in, int64_t kernel, int64_t stride, int64_t pad) {
    if (in <= 0 || kernel <= 0 || stride <= 0 || pad < 0) {
        return -1;
    }
    const int64_t num = in + 2 * pad - kernel;
    if (num < 0) {
        return -1;
    }
    return num / stride + 1;
}

int64_t fusion_mtmd_hf_whisper_tokens(int64_t n_mel_frames) {
    if (n_mel_frames <= 0) {
        return -1;
    }
    // whisper-enc.cpp: conv1d kernel 3, stride 2, pad 1 -> (n + 1) / 2.
    return (n_mel_frames + 1) / 2;
}

int64_t fusion_mtmd_hf_wav2vec2_frames(int64_t n_samples) {
    if (n_samples <= 0) {
        return -1;
    }
    static constexpr int64_t kKernel[7] = {10, 3, 3, 3, 3, 2, 2};
    static constexpr int64_t kStride[7] = {5, 2, 2, 2, 2, 2, 2};
    int64_t len = n_samples;
    for (int i = 0; i < 7; i++) {
        len = fusion_mtmd_hf_conv1d_out_len(len, kKernel[i], kStride[i], 0);
        if (len < 0) {
            return -1;
        }
    }
    return len;
}

int64_t fusion_mtmd_hf_conformer_tokens(int64_t n_frames) {
    if (n_frames <= 0) {
        return -1;
    }
    // conformer.cpp build(): n_pos = n_frames / 2.
    return n_frames / 2;
}

int64_t fusion_mtmd_hf_ast_tokens(int64_t n_mel, int64_t n_frames, int64_t patch) {
    if (n_mel <= 0 || n_frames <= 0 || patch <= 0) {
        return -1;
    }
    return (n_mel / patch) * (n_frames / patch);
}

int64_t fusion_mtmd_hf_seq2seq_src_tokens(int64_t n_src_ids) {
    return n_src_ids > 0 ? n_src_ids : -1;
}

int64_t fusion_mtmd_hf_seq2seq_tgt_tokens(int64_t n_tgt_ids) {
    return n_tgt_ids > 0 ? n_tgt_ids : -1;
}

// ---------------------------------------------------------------------------
// HF name -> role map
// ---------------------------------------------------------------------------

static bool contains(const std::string & s, const char * needle) {
    return s.find(needle) != std::string::npos;
}

static std::string lowered(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) {
        out.push_back((char) ((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c));
    }
    return out;
}

std::string fusion_mtmd_hf_tensor_role(const std::string & hf_name) {
    if (hf_name.empty()) {
        return "unknown";
    }
    // HF checkpoint spellings differ in case (T5 writes "SelfAttention",
    // BART writes "self_attn", both appear in the wild), so match on the
    // lowered form and emit canonical lowercase roles.
    const std::string s = lowered(hf_name);

    // Embedding / head / final-norm roles first (they contain "decoder" /
    // "encoder" substrings on many checkpoints).
    if (contains(s, "lm_head")) {
        return "lm_head";
    }
    if (contains(s, "shared.weight") || contains(s, "embed_tokens.weight") ||
        contains(s, "wte.weight") || contains(s, ".embeddings.word") ||
        contains(s, "encoder.embed_tokens") || contains(s, "decoder.embed_tokens")) {
        if (contains(s, "encoder.embed_tokens")) {
            return "encoder.embed_tokens";
        }
        if (contains(s, "decoder.embed_tokens")) {
            return "decoder.embed_tokens";
        }
        return "embed.shared";
    }
    if (contains(s, "relative_attention_bias") || contains(s, "relative_position_bias")) {
        return "relative_bias";
    }
    if (contains(s, "position_embeddings") || contains(s, "position_embedding") ||
        contains(s, ".pos_embed")) {
        return contains(s, "decoder") ? "decoder.pos_embd" : "encoder.pos_embd";
    }
    const bool is_final = contains(s, "final_layer_norm") || contains(s, ".norm.weight") ||
                          contains(s, "final_norm");

    // T5-style layer names.
    const bool t5_enc = contains(s, "encoder.block.") || contains(s, "encoder.layers.");
    const bool t5_dec = contains(s, "decoder.block.") || contains(s, "decoder.layers.");

    // BART-style layer names.
    const bool bart_enc = contains(s, "encoder.layers.");
    const bool bart_dec = contains(s, "decoder.layers.");

    auto role = [&](const char * block, const char * sub) -> std::string {
        return std::string(block) + ".layer." + sub;
    };

    const bool in_decoder = contains(s, "decoder") && !contains(s, "encoder_decoder");
    const bool in_encoder = contains(s, "encoder");

    if (t5_enc || bart_enc || (in_encoder && !in_decoder)) {
        if (is_final && !contains(s, ".layers.")) {
            return "encoder.final_norm";
        }
        if (contains(s, "self_attention") || contains(s, "self_attn") || contains(s, "selfattention")) {
            if (contains(s, ".q.") || contains(s, ".q_") || contains(s, "q_proj")) return role("encoder", "self_attn.q");
            if (contains(s, ".k.") || contains(s, ".k_") || contains(s, "k_proj")) return role("encoder", "self_attn.k");
            if (contains(s, ".v.") || contains(s, ".v_") || contains(s, "v_proj")) return role("encoder", "self_attn.v");
            if (contains(s, ".o.") || contains(s, ".o_") || contains(s, "o_proj") ||
                contains(s, "out_proj")) return role("encoder", "self_attn.o");
        }
        if (contains(s, "densereludense") || contains(s, "fc1") || contains(s, "fc2") ||
            contains(s, ".mlp.") || contains(s, "wi_0") || contains(s, "wi_1")) {
            if (contains(s, "wi_0") || contains(s, "fc1")) return role("encoder", "ffn.up");
            if (contains(s, "wi_1")) return role("encoder", "ffn.gate");
            if (contains(s, "wo") || contains(s, "fc2")) return role("encoder", "ffn.down");
            return role("encoder", "ffn.up");
        }
        return "unknown";
    }
    if (t5_dec || bart_dec || in_decoder) {
        if (is_final && !contains(s, ".layers.") && !contains(s, "block.")) {
            return "decoder.final_norm";
        }
        if (contains(s, "cross_attention") || contains(s, "encoder_attn") || contains(s, "encdecattention")) {
            if (contains(s, ".q.") || contains(s, ".q_") || contains(s, "q_proj")) return role("decoder", "cross_attn.q");
            if (contains(s, ".k.") || contains(s, ".k_") || contains(s, "k_proj")) return role("decoder", "cross_attn.k");
            if (contains(s, ".v.") || contains(s, ".v_") || contains(s, "v_proj")) return role("decoder", "cross_attn.v");
            if (contains(s, ".o.") || contains(s, ".o_") || contains(s, "o_proj") ||
                contains(s, "out_proj")) return role("decoder", "cross_attn.o");
        }
        if (contains(s, "self_attention") || contains(s, "self_attn") || contains(s, "selfattention")) {
            if (contains(s, ".q.") || contains(s, ".q_") || contains(s, "q_proj")) return role("decoder", "self_attn.q");
            if (contains(s, ".k.") || contains(s, ".k_") || contains(s, "k_proj")) return role("decoder", "self_attn.k");
            if (contains(s, ".v.") || contains(s, ".v_") || contains(s, "v_proj")) return role("decoder", "self_attn.v");
            if (contains(s, ".o.") || contains(s, ".o_") || contains(s, "o_proj") ||
                contains(s, "out_proj")) return role("decoder", "self_attn.o");
        }
        if (contains(s, "densereludense") || contains(s, "reludense") || contains(s, "fc1") || contains(s, "fc2") ||
            contains(s, ".mlp.") || contains(s, "wi_0") || contains(s, "wi_1") || contains(s, ".wo.")) {
            if (contains(s, "wi_0") || contains(s, "fc1")) return role("decoder", "ffn.up");
            if (contains(s, "wi_1")) return role("decoder", "ffn.gate");
            if (contains(s, "fc2") || contains(s, ".wo.")) return role("decoder", "ffn.down");
            return role("decoder", "ffn.up");
        }
        return "unknown";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Generic seq2seq builder
// ---------------------------------------------------------------------------

namespace {

int64_t head_dim(const fusion_mtmd_hf_seq2seq_config & cfg) {
    if (cfg.n_head <= 0 || cfg.n_embd <= 0 || cfg.n_embd % cfg.n_head != 0) {
        return -1;
    }
    return cfg.n_embd / cfg.n_head;
}

quant_tensor_tensor * apply_norm(quant_tensor_context * ctx,
                                 const fusion_mtmd_hf_seq2seq_config & cfg,
                                 quant_tensor_tensor * x,
                                 quant_tensor_tensor * w, quant_tensor_tensor * b) {
    quant_tensor_tensor * y = nullptr;
    if (cfg.norm_kind == FUSION_MTMD_HF_NORM_RMS_PRE) {
        y = quant_tensor_rms_norm(ctx, x, cfg.eps);
    } else {
        y = quant_tensor_norm(ctx, x, cfg.eps);
    }
    if (w) {
        y = quant_tensor_mul(ctx, y, w);
    }
    if (b) {
        y = quant_tensor_add(ctx, y, b);
    }
    return y;
}

quant_tensor_tensor * apply_act(quant_tensor_context * ctx, int act, quant_tensor_tensor * x) {
    switch (act) {
        case FUSION_MTMD_HF_ACT_GELU_ERF: return quant_tensor_gelu_erf(ctx, x);
        case FUSION_MTMD_HF_ACT_SILU:     return quant_tensor_silu(ctx, x);
        default:                          return quant_tensor_relu(ctx, x);
    }
}

quant_tensor_tensor * build_ffn(quant_tensor_context * ctx,
                                const fusion_mtmd_hf_seq2seq_config & cfg,
                                const fusion_mtmd_hf_ffn_weights & w,
                                quant_tensor_tensor * x) {
    quant_tensor_tensor * up = quant_tensor_mul_mat(ctx, w.up_w, x);
    if (w.up_b) {
        up = quant_tensor_add(ctx, up, w.up_b);
    }
    quant_tensor_tensor * h = up;
    if (w.gate_w) {
        quant_tensor_tensor * gate = quant_tensor_mul_mat(ctx, w.gate_w, x);
        if (w.gate_b) {
            gate = quant_tensor_add(ctx, gate, w.gate_b);
        }
        gate = apply_act(ctx, cfg.act, gate);
        h = quant_tensor_mul(ctx, up, gate);
    } else {
        h = apply_act(ctx, cfg.act, up);
    }
    quant_tensor_tensor * out = quant_tensor_mul_mat(ctx, w.down_w, h);
    if (w.down_b) {
        out = quant_tensor_add(ctx, out, w.down_b);
    }
    return out;
}

} // namespace

quant_tensor_tensor * fusion_mtmd_hf_build_attention(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const fusion_mtmd_hf_attn_weights & w,
        quant_tensor_tensor * q_in, quant_tensor_tensor * kv_in) {
    const int64_t d = head_dim(cfg);
    if (d <= 0 || !w.q_w || !w.k_w || !w.v_w || !w.o_w || !q_in || !kv_in) {
        return nullptr;
    }
    const int64_t n_q  = q_in->ne[1];
    const int64_t n_kv = kv_in->ne[1];
    const int64_t h    = cfg.n_head;

    // Mirror fusion_mtmd_graph::build_attn's non-flash layout exactly:
    //   q,k: [d_head, n_pos, n_head] after permute(0,2,1,3) of the 4d view
    //   v:   permute(1,2,0,3) + cont -> [n_kv, n_head, d_head]
    //   kq = mul_mat(k, q)           -> [n_kv, n_q, n_head]
    //   kqv = mul_mat(v, kq)         -> [d_head, n_q, n_head]
    // Cross-attention is the same code with n_q != n_kv; bidirectional
    // attention is score_bias == nullptr (no causal mask).
    quant_tensor_tensor * q = quant_tensor_mul_mat(ctx, w.q_w, q_in);
    if (w.q_b) {
        q = quant_tensor_add(ctx, q, w.q_b);
    }
    q = quant_tensor_reshape_4d(ctx, q, d, h, n_q, 1);
    if (w.q_norm_w) {
        // Per-head RMSNorm over d_head (Gemma/T5Gemma qk-norm).
        q = quant_tensor_mul(ctx, quant_tensor_rms_norm(ctx, q, cfg.eps), w.q_norm_w);
    }
    q = quant_tensor_permute(ctx, q, 0, 2, 1, 3);

    quant_tensor_tensor * k = quant_tensor_mul_mat(ctx, w.k_w, kv_in);
    if (w.k_b) {
        k = quant_tensor_add(ctx, k, w.k_b);
    }
    k = quant_tensor_reshape_4d(ctx, k, d, h, n_kv, 1);
    if (w.k_norm_w) {
        k = quant_tensor_mul(ctx, quant_tensor_rms_norm(ctx, k, cfg.eps), w.k_norm_w);
    }
    k = quant_tensor_permute(ctx, k, 0, 2, 1, 3);

    quant_tensor_tensor * v = quant_tensor_mul_mat(ctx, w.v_w, kv_in);
    if (w.v_b) {
        v = quant_tensor_add(ctx, v, w.v_b);
    }
    v = quant_tensor_reshape_4d(ctx, v, d, h, n_kv, 1);
    v = quant_tensor_permute(ctx, v, 1, 2, 0, 3);
    v = quant_tensor_cont(ctx, v);

    quant_tensor_tensor * kq = quant_tensor_mul_mat(ctx, k, q);
    const float scale = 1.0f / std::sqrt((float) d);
    if (cfg.softcap > 0.0f) {
        // T5Gemma logit softcap: cap * tanh(scale * scores / cap), then
        // softmax with unit scale (scale already folded in). Existing
        // tanh + scale ops only; no new tensor op.
        kq = quant_tensor_scale(ctx, quant_tensor_tanh(ctx, quant_tensor_scale(ctx, kq, scale / cfg.softcap)),
                                cfg.softcap);
        kq = quant_tensor_soft_max_ext(ctx, kq, w.score_bias, 1.0f, 0.0f);
    } else {
        kq = quant_tensor_soft_max_ext(ctx, kq, w.score_bias, scale, 0.0f);
    }

    quant_tensor_tensor * kqv = quant_tensor_mul_mat(ctx, v, kq);
    kqv = quant_tensor_permute(ctx, kqv, 0, 2, 1, 3);
    quant_tensor_tensor * cur = quant_tensor_cont_2d(ctx, kqv, kqv->ne[0] * kqv->ne[1], kqv->ne[2]);

    cur = quant_tensor_mul_mat(ctx, w.o_w, cur);
    if (w.o_b) {
        cur = quant_tensor_add(ctx, cur, w.o_b);
    }
    return cur;
}

quant_tensor_tensor * fusion_mtmd_hf_build_encoder_layer(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const fusion_mtmd_hf_encoder_layer_weights & w,
        quant_tensor_tensor * inp) {
    if (!inp) {
        return nullptr;
    }
    if (cfg.norm_kind == FUSION_MTMD_HF_NORM_LN_POST) {
        quant_tensor_tensor * x = fusion_mtmd_hf_build_attention(ctx, cfg, w.attn, inp, inp);
        x = apply_norm(ctx, cfg, quant_tensor_add(ctx, inp, x), w.norm1_w, w.norm1_b);
        quant_tensor_tensor * y = build_ffn(ctx, cfg, w.ffn, x);
        return apply_norm(ctx, cfg, quant_tensor_add(ctx, x, y), w.norm2_w, w.norm2_b);
    }
    quant_tensor_tensor * h = apply_norm(ctx, cfg, inp, w.norm1_w, w.norm1_b);
    h = fusion_mtmd_hf_build_attention(ctx, cfg, w.attn, h, h);
    quant_tensor_tensor * x = quant_tensor_add(ctx, inp, h);
    h = apply_norm(ctx, cfg, x, w.norm2_w, w.norm2_b);
    h = build_ffn(ctx, cfg, w.ffn, h);
    return quant_tensor_add(ctx, x, h);
}

quant_tensor_tensor * fusion_mtmd_hf_build_decoder_layer(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const fusion_mtmd_hf_decoder_layer_weights & w,
        quant_tensor_tensor * inp, quant_tensor_tensor * enc_out) {
    if (!inp || !enc_out) {
        return nullptr;
    }
    if (cfg.norm_kind == FUSION_MTMD_HF_NORM_LN_POST) {
        quant_tensor_tensor * x = fusion_mtmd_hf_build_attention(ctx, cfg, w.self_attn, inp, inp);
        x = apply_norm(ctx, cfg, quant_tensor_add(ctx, inp, x), w.norm1_w, w.norm1_b);
        quant_tensor_tensor * c = fusion_mtmd_hf_build_attention(ctx, cfg, w.cross_attn, x, enc_out);
        x = apply_norm(ctx, cfg, quant_tensor_add(ctx, x, c), w.norm2_w, w.norm2_b);
        quant_tensor_tensor * y = build_ffn(ctx, cfg, w.ffn, x);
        return apply_norm(ctx, cfg, quant_tensor_add(ctx, x, y), w.norm3_w, w.norm3_b);
    }
    quant_tensor_tensor * h = apply_norm(ctx, cfg, inp, w.norm1_w, w.norm1_b);
    h = fusion_mtmd_hf_build_attention(ctx, cfg, w.self_attn, h, h);
    quant_tensor_tensor * x = quant_tensor_add(ctx, inp, h);
    h = apply_norm(ctx, cfg, x, w.norm2_w, w.norm2_b);
    h = fusion_mtmd_hf_build_attention(ctx, cfg, w.cross_attn, h, enc_out);
    x = quant_tensor_add(ctx, x, h);
    h = apply_norm(ctx, cfg, x, w.norm3_w, w.norm3_b);
    h = build_ffn(ctx, cfg, w.ffn, h);
    return quant_tensor_add(ctx, x, h);
}

quant_tensor_tensor * fusion_mtmd_hf_build_encoder_stack(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const std::vector<fusion_mtmd_hf_encoder_layer_weights> & layers,
        quant_tensor_tensor * inp, quant_tensor_tensor * pos_embd,
        quant_tensor_tensor * final_norm_w, quant_tensor_tensor * final_norm_b) {
    quant_tensor_tensor * cur = inp;
    if (!cur) {
        return nullptr;
    }
    if (pos_embd) {
        cur = quant_tensor_add(ctx, cur, pos_embd);
    }
    for (const auto & layer : layers) {
        cur = fusion_mtmd_hf_build_encoder_layer(ctx, cfg, layer, cur);
        if (!cur) {
            return nullptr;
        }
    }
    if (final_norm_w) {
        cur = apply_norm(ctx, cfg, cur, final_norm_w, final_norm_b);
    }
    return cur;
}

quant_tensor_tensor * fusion_mtmd_hf_build_decoder_stack(
        quant_tensor_context * ctx, const fusion_mtmd_hf_seq2seq_config & cfg,
        const std::vector<fusion_mtmd_hf_decoder_layer_weights> & layers,
        quant_tensor_tensor * inp, quant_tensor_tensor * enc_out,
        quant_tensor_tensor * pos_embd,
        quant_tensor_tensor * final_norm_w, quant_tensor_tensor * final_norm_b) {
    quant_tensor_tensor * cur = inp;
    if (!cur || !enc_out) {
        return nullptr;
    }
    if (pos_embd) {
        cur = quant_tensor_add(ctx, cur, pos_embd);
    }
    for (const auto & layer : layers) {
        cur = fusion_mtmd_hf_build_decoder_layer(ctx, cfg, layer, cur, enc_out);
        if (!cur) {
            return nullptr;
        }
    }
    if (final_norm_w) {
        cur = apply_norm(ctx, cfg, cur, final_norm_w, final_norm_b);
    }
    return cur;
}

quant_tensor_tensor * fusion_mtmd_hf_build_wav2vec_frontend(
        quant_tensor_context * ctx,
        const std::vector<fusion_mtmd_hf_wav2vec_layer> & layers,
        quant_tensor_tensor * waveform) {
    quant_tensor_tensor * cur = waveform;
    if (!ctx || !cur) {
        return nullptr;
    }
    for (const auto & layer : layers) {
        if (!layer.conv_w) {
            return nullptr;
        }
        cur = quant_tensor_conv_1d(ctx, layer.conv_w, cur, (int) layer.stride, 0, 1);
        if (layer.conv_b) {
            cur = quant_tensor_add(ctx, cur, layer.conv_b);
        }
        if (layer.n_groups > 0) {
            cur = quant_tensor_group_norm(ctx, cur, (int) layer.n_groups, layer.eps);
            if (layer.norm_w) {
                cur = quant_tensor_mul(ctx, cur, layer.norm_w);
            }
            if (layer.norm_b) {
                cur = quant_tensor_add(ctx, cur, layer.norm_b);
            }
        }
        cur = quant_tensor_gelu_erf(ctx, cur);
    }
    return cur;
}

quant_tensor_tensor * fusion_mtmd_hf_build_ast_patch(
        quant_tensor_context * ctx,
        quant_tensor_tensor * mel, quant_tensor_tensor * conv_w,
        int64_t patch, quant_tensor_tensor * cls_token,
        quant_tensor_tensor * distill_token) {
    if (!ctx || !mel || !conv_w || patch <= 0) {
        return nullptr;
    }
    const int64_t n_frames = mel->ne[0];
    const int64_t n_mel    = mel->ne[1];
    quant_tensor_tensor * x = quant_tensor_reshape_4d(ctx, mel, n_frames, n_mel, 1, 1);
    x = quant_tensor_conv_2d(ctx, conv_w, x, (int) patch, (int) patch, 0, 0, 1, 1);
    // [w', h', out, 1] -> [out, w', h', 1] (ggml permute takes inverse axes)
    x = quant_tensor_permute(ctx, x, 1, 2, 0, 3);
    x = quant_tensor_cont_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2]);
    if (distill_token) {
        x = quant_tensor_concat(ctx, distill_token, x, 1);
    }
    if (cls_token) {
        x = quant_tensor_concat(ctx, cls_token, x, 1);
    }
    return x;
}

quant_tensor_tensor * fusion_mtmd_hf_ngram_shift_head(
        quant_tensor_context * ctx,
        quant_tensor_tensor * hidden, quant_tensor_tensor * lm_w,
        quant_tensor_tensor * idx_i32) {
    if (!ctx || !hidden || !lm_w || !idx_i32) {
        return nullptr;
    }
    return quant_tensor_mul_mat(ctx, lm_w, quant_tensor_get_rows(ctx, hidden, idx_i32));
}

quant_tensor_tensor * fusion_mtmd_hf_conv_transpose1d(
        quant_tensor_context * ctx,
        quant_tensor_tensor * x, quant_tensor_tensor * conv_w,
        quant_tensor_tensor * bias, int stride, int pad, float negative_slope) {
    if (!ctx || !x || !conv_w) {
        return nullptr;
    }
    quant_tensor_tensor * cur = quant_tensor_conv_transpose_1d(ctx, conv_w, x, stride, pad, 1);
    if (bias) {
        cur = quant_tensor_add(ctx, cur, bias);
    }
    return quant_tensor_leaky_relu(ctx, cur, negative_slope, false);
}

quant_tensor_tensor * fusion_mtmd_hf_rvq_lookup(
        quant_tensor_context * ctx,
        quant_tensor_tensor * x, quant_tensor_tensor * codebook,
        quant_tensor_tensor * code_bias) {
    if (!ctx || !x || !codebook) {
        return nullptr;
    }
    // scores [C, n]: mul_mat(codebook [d, C], x [d, n]) -> [C, n].
    quant_tensor_tensor * scores = quant_tensor_mul_mat(ctx, codebook, x);
    if (code_bias) {
        scores = quant_tensor_sub(ctx, scores, code_bias);
    }
    // quant_tensor_argmax already returns I32 indices [n] (1-D over ne1).
    quant_tensor_tensor * idx = quant_tensor_argmax(ctx, scores);
    return quant_tensor_get_rows(ctx, codebook, idx);
}

quant_tensor_tensor * fusion_mtmd_hf_expand_by_indices(
        quant_tensor_context * ctx,
        quant_tensor_tensor * x, quant_tensor_tensor * idx_i32) {
    if (!ctx || !x || !idx_i32) {
        return nullptr;
    }
    return quant_tensor_get_rows(ctx, x, idx_i32);
}

// ---------------------------------------------------------------------------
// Native .quant audio loading (HQNT1 config convention; see header)
// ---------------------------------------------------------------------------

namespace {

struct ByteCursor {
    const uint8_t * p;
    const uint8_t * end;
    bool ok() const { return p <= end; }
    bool need(size_t n) const { return (size_t) (end - p) >= n; }
    bool u32(uint32_t & v) {
        if (!need(4)) return false;
        std::memcpy(&v, p, 4); p += 4; return true;
    }
    bool u64(uint64_t & v) {
        if (!need(8)) return false;
        std::memcpy(&v, p, 8); p += 8; return true;
    }
    bool str(std::string & s) {
        uint64_t len = 0;
        if (!u64(len) || len > (uint64_t) (end - p)) return false;
        s.assign((const char *) p, (size_t) len); p += len; return true;
    }
    bool skip(size_t n) {
        if (!need(n)) return false;
        p += n; return true;
    }
};

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    uint8_t t[4]; std::memcpy(t, &v, 4); b.insert(b.end(), t, t + 4);
}
void put_u64(std::vector<uint8_t> & b, uint64_t v) {
    uint8_t t[8]; std::memcpy(t, &v, 8); b.insert(b.end(), t, t + 8);
}
void put_str(std::vector<uint8_t> & b, const std::string & s) {
    put_u64(b, (uint64_t) s.size());
    b.insert(b.end(), s.begin(), s.end());
}
uint64_t align_up(uint64_t v, uint64_t a) { return a <= 1 ? v : (v + a - 1) / a * a; }

// Skip one GGUF KV value (v3 types 0..12). Returns false on bad type/truncation.
bool skip_kv_value(ByteCursor & c, uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return c.skip(1);
        case 2: case 3: return c.skip(2);
        case 4: case 5: case 6: return c.skip(4);
        case 10: case 11: case 12: return c.skip(8);
        case 8: { std::string s; return c.str(s); }
        case 9: {
            uint32_t et = 0; uint64_t n = 0;
            if (!c.u32(et) || !c.u64(n)) return false;
            if (et == 8) { for (uint64_t i = 0; i < n; i++) { std::string s; if (!c.str(s)) return false; } return true; }
            size_t esz = 0;
            switch (et) { case 0: case 1: case 7: esz = 1; break; case 2: case 3: esz = 2; break;
                          case 4: case 5: case 6: esz = 4; break; case 10: case 11: case 12: esz = 8; break;
                          default: return false; }
            if (n > (uint64_t) (c.end - c.p) / (esz ? esz : 1)) return false;
            return c.skip((size_t) (n * esz));
        }
        default: return false;
    }
}

// Walk GGUF KV entries; capture byte range and general.alignment (u32).
bool scan_gguf_kv(ByteCursor & c, uint64_t n_kv, uint32_t & alignment, std::string & err, const char * what) {
    alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key;
        uint32_t type = 0;
        if (!c.str(key) || !c.u32(type)) { err = std::string("truncated GGUF KV at entry ") + std::to_string(i) + " in " + what; return false; }
        if (key == "general.alignment" && type == 4) {
            uint32_t v = 0;
            if (!c.u32(v)) { err = std::string("truncated general.alignment in ") + what; return false; }
            alignment = v;
            continue;
        }
        if (!skip_kv_value(c, type)) { err = std::string("unsupported/truncated GGUF KV type ") + std::to_string(type) + " for key '" + key + "' in " + what; return false; }
    }
    return true;
}

std::string qerr(const char * path, const std::string & msg) {
    return std::string("fusion_mtmd_hf_quant: '") + (path ? path : "?") + "': " + msg;
}

struct ShapeInfo { std::string name; std::vector<uint64_t> dims; };

bool parse_hqnt_config(const std::vector<uint8_t> & cfg, uint64_t & n_kv,
                       std::vector<uint8_t> & kv_bytes, uint32_t & alignment,
                       std::vector<ShapeInfo> & shapes, std::string & err, const char * path) {
    ByteCursor c{cfg.data(), cfg.data() + cfg.size()};
    if (cfg.size() < 8 || std::memcmp(cfg.data(), "HQNT", 4) != 0) {
        err = qerr(path, "config blob is not an HQNT1 audio .quant config (magic mismatch)");
        return false;
    }
    c.p += 4;
    uint32_t ver = 0, kv_len = 0;
    if (!c.u32(ver) || ver != 1) { err = qerr(path, "unsupported HQNT config version " + std::to_string(ver)); return false; }
    if (!c.u64(n_kv) || !c.u32(kv_len) || !c.need(kv_len)) { err = qerr(path, "truncated HQNT config (kv section)"); return false; }
    kv_bytes.assign(c.p, c.p + kv_len); c.p += kv_len;
    uint32_t n_shapes = 0;
    if (!c.u32(alignment) || !c.u32(n_shapes)) { err = qerr(path, "truncated HQNT config (alignment/shapes)"); return false; }
    if (alignment == 0 || alignment > 65536) { err = qerr(path, "invalid alignment " + std::to_string(alignment) + " in HQNT config"); return false; }
    for (uint32_t i = 0; i < n_shapes; i++) {
        ShapeInfo s;
        uint32_t name_len = 0, nd = 0;
        if (!c.u32(name_len) || !c.need(name_len)) { err = qerr(path, "truncated HQNT shape name"); return false; }
        s.name.assign((const char *) c.p, name_len); c.p += name_len;
        if (!c.u32(nd) || nd == 0 || nd > 4) { err = qerr(path, "invalid ndims for tensor '" + s.name + "' in HQNT config"); return false; }
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dim = 0;
            if (!c.u64(dim)) { err = qerr(path, "truncated HQNT shape dims for tensor '" + s.name + "'"); return false; }
            s.dims.push_back(dim);
        }
        shapes.push_back(std::move(s));
    }
    return true;
}

} // namespace

bool fusion_mtmd_hf_quant_has_suffix(const char * path) {
    if (!path) return false;
    const std::string s(path);
    if (s.size() < 6) return false;
    std::string tail = s.substr(s.size() - 6);
    for (auto & ch : tail) { if (ch >= 'A' && ch <= 'Z') ch = (char) (ch - 'A' + 'a'); }
    return tail == ".quant";
}

bool fusion_mtmd_hf_quant_detect(const char * path) {
    if (!path) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {0, 0, 0, 0};
    f.read(magic, 4);
    return f.gcount() == 4 && std::memcmp(magic, "QUA1", 4) == 0;
}

bool fusion_mtmd_hf_quant_build_gguf_buffer(const char * quant_path,
                                            std::vector<uint8_t> & gguf_out,
                                            std::string & error) {
    gguf_out.clear();
    error.clear();
    if (!quant_path) { error = qerr("?", "null path"); return false; }
    quant::QuantReader reader(quant_path);
    if (!reader.valid()) {
        error = qerr(quant_path, "cannot open valid .quant file (bad magic/truncated header)");
        return false;
    }
    if (!reader.verify_integrity()) {
        error = qerr(quant_path, ".quant SHA256 integrity check failed");
        return false;
    }
    const auto cfg = reader.read_config();
    uint64_t n_kv = 0;
    uint32_t alignment = 32;
    std::vector<uint8_t> kv_bytes;
    std::vector<ShapeInfo> shapes;
    if (!parse_hqnt_config(cfg, n_kv, kv_bytes, alignment, shapes, error, quant_path)) {
        return false;
    }
    {
        ByteCursor kc{kv_bytes.data(), kv_bytes.data() + kv_bytes.size()};
        uint32_t kv_align = 32;
        if (!scan_gguf_kv(kc, n_kv, kv_align, error, quant_path)) {
            error = qerr(quant_path, error);
            return false;
        }
        if (kv_align != alignment) {
            error = qerr(quant_path, "HQNT alignment " + std::to_string(alignment) +
                                     " disagrees with GGUF general.alignment " + std::to_string(kv_align));
            return false;
        }
    }
    struct Decoded { ShapeInfo shape; std::vector<float> data; };
    std::vector<Decoded> decoded;
    decoded.reserve(shapes.size());
    for (const auto & s : shapes) {
        quant::Tensor t = reader.read_tensor(s.name);
        if (t.numel() == 0) {
            error = qerr(quant_path, "tensor '" + s.name + "' missing or undecodable in .quant file");
            return false;
        }
        uint64_t expect = 1;
        for (uint64_t d : s.dims) expect *= d;
        if ((uint64_t) t.numel() != expect) {
            error = qerr(quant_path, "tensor '" + s.name + "' element count " + std::to_string(t.numel()) +
                                     " != HQNT shape product " + std::to_string(expect));
            return false;
        }
        Decoded d;
        d.shape = s;
        const float * src = t.data<float>();
        d.data.assign(src, src + t.numel());
        decoded.push_back(std::move(d));
    }
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(out, 3);
    put_u64(out, (uint64_t) decoded.size());
    put_u64(out, n_kv);
    out.insert(out.end(), kv_bytes.begin(), kv_bytes.end());
    uint64_t rel = 0;
    for (const auto & d : decoded) {
        rel = align_up(rel, alignment);
        put_str(out, d.shape.name);
        put_u32(out, (uint32_t) d.shape.dims.size());
        for (uint64_t dim : d.shape.dims) put_u64(out, dim);
        put_u32(out, 0);
        put_u64(out, rel);
        rel += (uint64_t) d.data.size() * 4;
    }
    if (out.size() % alignment != 0) {
        out.insert(out.end(), alignment - out.size() % alignment, 0);
    }
    const uint64_t data_start = out.size();
    (void) data_start;
    uint64_t cur_rel = 0;
    for (const auto & d : decoded) {
        const uint64_t target = align_up(cur_rel, alignment);
        while (cur_rel < target) { out.push_back(0); cur_rel++; }
        const uint8_t * bytes = (const uint8_t *) d.data.data();
        out.insert(out.end(), bytes, bytes + d.data.size() * 4);
        cur_rel += (uint64_t) d.data.size() * 4;
    }
    gguf_out = std::move(out);
    return true;
}

bool fusion_mtmd_hf_quant_write_from_gguf(const char * gguf_path,
                                          const char * quant_path,
                                          std::string & error) {
    error.clear();
    if (!gguf_path || !quant_path) { error = qerr("?", "null path"); return false; }
    std::ifstream f(gguf_path, std::ios::binary | std::ios::ate);
    if (!f) { error = qerr(gguf_path, "cannot open GGUF file"); return false; }
    const std::streamoff sz = f.tellg();
    if (sz < 24) { error = qerr(gguf_path, "GGUF file too small"); return false; }
    f.seekg(0);
    std::vector<uint8_t> buf((size_t) sz);
    if (!f.read((char *) buf.data(), sz)) { error = qerr(gguf_path, "cannot read GGUF file"); return false; }
    if (std::memcmp(buf.data(), "GGUF", 4) != 0) { error = qerr(gguf_path, "bad GGUF magic (expected GGUF)"); return false; }
    ByteCursor c{buf.data(), buf.data() + buf.size()};
    c.p += 4;
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!c.u32(version) || !c.u64(n_tensors) || !c.u64(n_kv)) { error = qerr(gguf_path, "truncated GGUF header"); return false; }
    if (version != 3) { error = qerr(gguf_path, "unsupported GGUF version " + std::to_string(version) + " (v3 required)"); return false; }
    const uint8_t * kv_begin = c.p;
    uint32_t alignment = 32;
    if (!scan_gguf_kv(c, n_kv, alignment, error, gguf_path)) { error = qerr(gguf_path, error); return false; }
    const uint8_t * kv_end = c.p;
    struct GgufTensor { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t offset; };
    std::vector<GgufTensor> gt;
    for (uint64_t i = 0; i < n_tensors; i++) {
        GgufTensor t;
        uint32_t nd = 0;
        if (!c.str(t.name) || !c.u32(nd) || nd == 0 || nd > 4) { error = qerr(gguf_path, "truncated GGUF tensor info"); return false; }
        for (uint32_t d = 0; d < nd; d++) { uint64_t dim = 0; if (!c.u64(dim)) { error = qerr(gguf_path, "truncated GGUF tensor dims for '" + t.name + "'"); return false; } t.dims.push_back(dim); }
        if (!c.u32(t.type) || !c.u64(t.offset)) { error = qerr(gguf_path, "truncated GGUF tensor '" + t.name + "'"); return false; }
        gt.push_back(std::move(t));
    }
    const uint64_t data_start = align_up((uint64_t) (c.p - buf.data()), alignment);
    std::vector<uint8_t> cfg;
    cfg.insert(cfg.end(), {'H', 'Q', 'N', 'T'});
    put_u32(cfg, 1);
    put_u64(cfg, n_kv);
    put_u32(cfg, (uint32_t) (kv_end - kv_begin));
    cfg.insert(cfg.end(), kv_begin, kv_end);
    put_u32(cfg, alignment);
    put_u32(cfg, (uint32_t) gt.size());
    for (const auto & t : gt) {
        put_u32(cfg, (uint32_t) t.name.size());
        cfg.insert(cfg.end(), t.name.begin(), t.name.end());
        put_u32(cfg, (uint32_t) t.dims.size());
        for (uint64_t d : t.dims) put_u64(cfg, d);
    }
    std::vector<quant::FormatBlockEntry> ft;
    std::vector<quant::TensorEntry> te;
    std::vector<quant::BlockData> blocks;
    std::vector<std::string> names;
    uint32_t bid = 0;
    for (const auto & t : gt) {
        if (t.type != 0) {
            error = qerr(gguf_path, "tensor '" + t.name + "' has GGUF tensor type " + std::to_string(t.type) +
                                    " (only F32=0 is bridged to audio .quant)");
            return false;
        }
        uint64_t numel = 1;
        for (uint64_t d : t.dims) numel *= d;
        const uint64_t off = data_start + t.offset;
        if (off + numel * 4 > buf.size()) { error = qerr(gguf_path, "tensor '" + t.name + "' data out of range"); return false; }
        const float * src = (const float *) (buf.data() + off);
        quant::TensorEntry e{};
        e.block_start = bid;
        uint32_t bcnt = 0;
        for (uint64_t o = 0; o < numel;) {
            const uint32_t chunk = (uint32_t) std::min<uint64_t>(32768, numel - o);
            quant::BlockData bd;
            bd.format = quant::Format::Q_32;
            bd.num_weights = chunk;
            bd.indices.resize((size_t) chunk * 4);
            std::memcpy(bd.indices.data(), src + o, (size_t) chunk * 4);
            blocks.push_back(std::move(bd));
            quant::FormatBlockEntry fbe{};
            fbe.block_id = bid++;
            fbe.format = (uint8_t) quant::Format::Q_32;
            fbe.cb_bytes = 0;
            ft.push_back(fbe);
            ++bcnt;
            o += chunk;
        }
        e.num_blocks = bcnt;
        te.push_back(e);
        names.push_back(t.name);
    }
    quant::QuantWriter w(quant_path);
    quant::QuantHeader hdr{};
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = (uint32_t) cfg.size();
    w.write_header(hdr, cfg.data());
    w.write_format_table(ft);
    w.write_tensor_table(te, names);
    for (auto & bd : blocks) w.write_block(bd);
    w.close();
    return true;
}
