/*
 * Ported from tools/mtmd/mtmd-model.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"
#include "fusion_mtmd_impl.h"

#include <algorithm>
#include <array>
#include <map>
#include <vector>
#include <unordered_set>
#include <cstdint>
#include <cmath>

enum fusion_mtmd_modality {
    FUSION_MTMD_MODALITY_VISION,
    FUSION_MTMD_MODALITY_AUDIO,
    FUSION_MTMD_MODALITY_GEN_AUDIO,
};

// gen-side voice reference (chatterbox): speech tokens, mel-rate features and the speaker vector
struct fusion_mtmd_gen_ref {
    std::vector<int32_t> tokens;
    std::vector<float>   feat;
    std::vector<float>   spk;
};

// a predefined voice: backbone rows, plus the gen-side reference when the gen stack needs one
struct fusion_mtmd_gen_voice {
    std::vector<float> rows;
    fusion_mtmd_gen_ref       ref;
};

enum ffn_op_type {
    FFN_GELU,
    FFN_GELU_ERF,
    FFN_SILU,
    FFN_GELU_QUICK,
    FFN_RELU_SQR,
};

enum norm_type {
    NORM_TYPE_NORMAL,
    NORM_TYPE_RMS,
};

enum patch_merge_type {
    PATCH_MERGE_FLAT,
    PATCH_MERGE_SPATIAL_UNPAD,
};

// the low bits select the algo, Pillow-compatible (matching PIL.Image.resize output)
// RESIZE_ALGO_FLAG_TORCH matches torchvision's antialiased resize of uint8 images on the CPU (int16 weights), bilinear and bicubic only
enum resize_algo {
    RESIZE_ALGO_BILINEAR,
    RESIZE_ALGO_BICUBIC,
    RESIZE_ALGO_LANCZOS,

    RESIZE_ALGO_FLAG_TORCH = 1 << 8,
};

// Padding style for img_tool::resize
//   PAD_NONE    - no padding; direct resize to target dimensions
//   PAD_CEIL    - aspect-preserving pad (default)
//   PAD_NEAREST - aspect-preserving pad with nearest-integer rounding (Pillow byte-parity)
enum pad_style {
    PAD_NONE,
    PAD_CEIL,
    PAD_NEAREST,
};

struct fusion_mtmd_hparams {
    int32_t image_size = 0;
    int32_t patch_size = 0;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    int32_t projection_dim = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    // 0 = derive from n_embd; set when qkv width != n_embd
    int32_t n_embd_head = 0;
    int32_t n_layer = 0;
    int32_t n_merge = 1; // number of patch merges **per-side**

    // for preprocessor
    int32_t image_longest_edge = 0;
    int32_t image_min_pixels = -1;
    int32_t image_max_pixels = -1;
    resize_algo image_resize_algo = RESIZE_ALGO_BICUBIC;
    pad_style image_resize_pad = PAD_CEIL; // padding style when resizing
    bool image_round_half_even = false;    // smart_resize rounds .5 to even, like Python round() in the HF processor
    bool image_floor_before_align = false;
    std::array<uint8_t, 3> image_pad_color = {0, 0, 0};

    // (preprocessor) for llava-uhd style models
    std::vector<fusion_mtmd_image_size> image_res_candidates;
    int32_t preproc_min_tiles = 0;
    int32_t preproc_max_tiles = 0;
    int32_t max_slice_nums = 9; // llava-uhd slice cap; per-model, carried in the GGUF
    int32_t preproc_tile_size = 0; // local tile size (deepseek-ocr, lfm2)
    float preproc_max_pixels_tolerance = 1.0f;
    resize_algo image_resize_algo_rf = RESIZE_ALGO_BICUBIC;
    resize_algo image_resize_algo_ov = RESIZE_ALGO_BICUBIC;
    pad_style image_pad_rf = PAD_CEIL;  // padding style for the refined image (e.g. llava-1.6)
    pad_style image_pad_ov = PAD_NONE;  // padding style for the overview image (e.g. llava-1.6)
    std::array<uint8_t, 3> image_pad_color_rf = {0, 0, 0}; // padding color for refined image
    std::array<uint8_t, 3> image_pad_color_ov = {0, 0, 0}; // padding color for overview image

    float image_mean[3];
    float image_std[3];

    // for models using dynamic image size, we need to have a smaller image size to warmup
    // otherwise, user will get OOM every time they load the model
    int32_t warmup_image_size = 0;
    int32_t warmup_audio_size = 3000;

    ffn_op_type ffn_op = FFN_GELU;

    patch_merge_type mm_patch_merge_type = PATCH_MERGE_FLAT;

    float eps = 1e-6;
    float rope_theta = 0.0;
    float kq_scale = 0.0f; // 0 = derive 1/sqrt(d_head) in the graph

    float swiglu_clamp = 0.0f;
    int32_t n_expert_used = 0;
    std::vector<int32_t> feature_layers;
    int32_t attn_window_size = 0;
    int32_t n_wa_pattern = 0;
    std::unordered_set<int32_t> wa_layer_indexes; // explicit layer indexes that use full attention (for irregular patterns like YoutuVL)
    std::vector<int32_t> wa_pattern_mode; // mimovl: per-layer window-attention mode

    // deepseek4v: resize solver caps the LLM token count of the aligner grid
    int32_t dsv4_max_n_token  = 0;
    int32_t dsv4_max_wh_ratio = 0;

    // deepseek-ocr (sam)
    int32_t sam_n_layer = 0;
    int32_t sam_n_head  = 0;
    int32_t sam_n_embd  = 0;

    // Granite4 Vision
    std::vector<int32_t> proj_spatial_offsets;
    int32_t downsample_query_side;
    int32_t downsample_window_side;

    // Muse Glimmer vision (per-block sparse-window pattern, learned pos-emb, patch-temporal)
    // NOTE: these perhaps shouldn't have the architecture prefix
    int32_t muse_glimmer_patch_temporal = 0;
    int32_t muse_glimmer_sparse_factor  = 0;

    // audio
    int32_t n_mel_bins = 0; // whisper preprocessor
    int32_t proj_stack_factor = 0; // ultravox
    int32_t subsampling_factor = 0; // parakeet

    int32_t audio_chunk_size           = 0;
    int32_t audio_conv_kernel_size     = 0;
    int32_t audio_max_pos_emb          = 0;
    int32_t audio_proj_window_size     = 0;
    int32_t audio_proj_downsample_rate = 0;
    int32_t audio_proj_head_count      = 0;

    // audio pyramid (muse-spark, vibevoice): widths, folded samples (vibevoice: conv strides) and blocks per stage
    std::vector<int32_t> audio_hidden_sizes;
    std::vector<int32_t> audio_patch_sizes;
    std::vector<int32_t> audio_depths;

    int32_t audio_samples_per_token() const {
        int64_t n = 1;
        for (int32_t p : audio_patch_sizes) {
            n *= p;
            QUANT_TENSOR_ASSERT(n >= 1 && n <= (1 << 20));
        }
        return (int32_t) n;
    }

    // vibevoice: leading samples of a chunk that only feed the causal convs, at least their receptive field
    int32_t audio_n_ctx = 0;

    // audio-to-mel preprocessor params
    int32_t audio_chunk_len   = -1; // in seconds
    int32_t audio_sample_rate = -1;
    int32_t audio_n_fft       = -1;
    int32_t audio_window_len  = -1;
    int32_t audio_hop_len     = -1;

    // parakeet
    std::vector<float> mel_filters;
    std::vector<float> window;

    // nemotron transcribe
    int32_t audio_rope_dims = 0;
    int32_t spk_n_embd      = 0;
    int32_t spk_n_layer     = 0;
    int32_t spk_n_head      = 0;

    // mimo-audio-tokenizer: residual vector quantizer
    int32_t rvq_num_quantizers = 0;
    std::vector<int32_t> rvq_codebook_size; // per-quantizer bin count (ragged, e.g. 1024/1024/256/128x17)

    // threshold for the "out_eos_score" graph output
    float gen_eos_threshold = 0.0f;

    // name of the weight variant, some pipelines tune themselves on it
    std::string gen_model_variant;
    std::string gen_default_voice;

    // sampling defaults of the generated audio: greedy, no top-k, no repetition penalty
    float   gen_temp           = 0.0f;
    int32_t gen_top_k          = 0;
    float   gen_top_p          = 1.0f;
    float   gen_penalty_repeat = 1.0f;
    int32_t gen_penalty_last_n = 0;

    // pocket-tts
    static constexpr int32_t pockettts_max_spk_seconds = 30;
    // qwen3tts: the reference encoder mask is dense, so cost is quadratic in the clip
    static constexpr int32_t qwen3tts_max_ref_seconds = 30;
    // fish_s2: the codec encoder runs at 44.1 kHz, memory grows with the clip
    static constexpr int32_t fish_s2_max_spk_seconds = 30;
    // voxcpm2: the AudioVAE encoder runs at 16 kHz, memory grows with the clip
    static constexpr int32_t voxcpm2_max_spk_seconds = 30;
    // zonos3: the reference uses the first 60 s
    static constexpr int32_t zonos3_max_spk_seconds = 60;
    int32_t seanet_n_stage    = 0;
    std::vector<int32_t> seanet_ratios; // encoder order (reversed compared to the config)
    int32_t mimi_downsample   = 0;      // encoder frame rate / model frame rate
    int32_t mimi_tfm_context  = 0;      // attention window of the mimi transformers, in frames
    int32_t flow_n_step       = 1;      // lsd_decode steps

    // qwen3tts code2wav
    int32_t wav_tfm_n_layer      = 0;
    int32_t wav_tfm_n_embd       = 0;
    int32_t wav_tfm_n_ff         = 0;
    int32_t wav_tfm_n_head       = 0;
    int32_t wav_tfm_n_head_kv    = 0;
    float   wav_tfm_eps          = 1e-5f;
    float   wav_tfm_rope_theta   = 10000.0f;
    int32_t wav_upsample_n_block = 0;
    int32_t wav_dac_n_block      = 0;
    int32_t wav_dac_n_res        = 0;
    int32_t wav_tfm_swa          = 0; // pre_transformer's KV cache size, in frames
    int32_t wav_frame_stack      = 0; // lfm3a codec: decoder positions per frame

    // fish_s2_spkenc in a drama3_gen mmproj: backbone rows as drama3_gen builds them
    bool spkenc_drama3_rows = false;

    // mimo-v2.5: LLM-side connector (input_local_transformer)
    int32_t audio_local_n_layer = 0;
    int32_t audio_local_group_size = 0;

    // legacy
    bool has_llava_projector = false;
    int minicpmv_version = 0;
    int32_t minicpmv_query_num = 0;         // MiniCPM-V query number
    int32_t insert_layer_id   = 0;          // MiniCPM-V 4.6 ViT merger insertion layer

    // custom value provided by user, can be undefined if not set
    int32_t custom_image_min_tokens = -1;
    int32_t custom_image_max_tokens = -1;

    // max image tokens of the model, set if set_default_max_tokens() lowered it, -1 otherwise
    int32_t model_image_max_tokens = -1;

    void set_image_resize_algo(resize_algo algo, bool torch = false) {
        QUANT_TENSOR_ASSERT(!(torch && algo == RESIZE_ALGO_LANCZOS) && "torchvision has no lanczos");
        image_resize_algo = static_cast<resize_algo>(torch ? algo | RESIZE_ALGO_FLAG_TORCH : algo);
    }

    void set_limit_image_tokens(int n_tokens_min, int n_tokens_max) {
        const int patch_area = patch_size * patch_size * n_merge * n_merge;
        image_min_pixels = (custom_image_min_tokens > 0 ? custom_image_min_tokens : n_tokens_min) * patch_area;
        image_max_pixels = (custom_image_max_tokens > 0 ? custom_image_max_tokens : n_tokens_max) * patch_area;
        warmup_image_size = static_cast<int>(std::sqrt(image_max_pixels));
    }

    // used by longest_edge preprocessor (no model-specific value for min/max tokens)
    void set_limit_image_tokens() {
        const int patch_area = patch_size * patch_size * n_merge * n_merge;
        if (custom_image_min_tokens > 0) {
            image_min_pixels = custom_image_min_tokens * patch_area;
        }
        if (custom_image_max_tokens > 0) {
            image_max_pixels = custom_image_max_tokens * patch_area;
        }
    }

    // encoder patches of the default image cap: the cost of qwen-vl at 46x46 merged tokens
    static constexpr int default_max_patches = 46 * 46 * 4;

    // cap the max image tokens so that the encoder sees at most default_max_patches patches
    void set_default_max_patches() {
        const int merge = std::max(1, n_merge);
        set_default_max_tokens(default_max_patches / (merge * merge));
    }

    // cap the max image tokens to n_tokens, unless the user sets a custom max
    // warmup reserves the final max, so no image needs a bigger compute buffer than the warmup
    void set_default_max_tokens(int n_tokens) {
        QUANT_TENSOR_ASSERT(n_tokens > 0);
        const int merge      = std::max(1, n_merge);
        const int patch_area = patch_size * patch_size * merge * merge;
        if (custom_image_max_tokens <= 0 && (image_max_pixels <= 0 || image_max_pixels > n_tokens * patch_area)) {
            if (image_max_pixels > 0) {
                model_image_max_tokens = image_max_pixels / patch_area;
            }
            image_max_pixels = n_tokens * patch_area;
        }
        image_min_pixels = std::min(image_min_pixels, image_max_pixels);
        const int n_max_tokens   = image_max_pixels > 0 ? image_max_pixels / patch_area : n_tokens;
        const int n_tok_per_side = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n_max_tokens))));
        warmup_image_size = n_tok_per_side * patch_size * merge;
    }
    // sam vit deepseek-ocr
    std::vector<int32_t> global_attn_indices() const {
        return {  2,  5,  8, 11 };
    }
    bool is_global_attn(int32_t layer) const {
        const auto indices = global_attn_indices();

        for (const auto & idx : indices) {
            if (layer == idx) {
                return true;
            }
        }

        return false;
    }

    bool is_feature_layer(int32_t layer) const {
        return std::find(feature_layers.begin(), feature_layers.end(), layer) != feature_layers.end();
    }
};

struct fusion_mtmd_layer {
    // layernorm 1 (or layer input norm, or pre-attention norm)
    quant_tensor_tensor * ln_1_w = nullptr;
    quant_tensor_tensor * ln_1_b = nullptr;

    // attention
    quant_tensor_tensor * k_w = nullptr;
    quant_tensor_tensor * k_b = nullptr;
    quant_tensor_tensor * q_w = nullptr;
    quant_tensor_tensor * q_b = nullptr;
    quant_tensor_tensor * v_w = nullptr;
    quant_tensor_tensor * v_b = nullptr;
    quant_tensor_tensor * qkv_w = nullptr;
    quant_tensor_tensor * qkv_b = nullptr;

    quant_tensor_tensor * o_w = nullptr;
    quant_tensor_tensor * o_b = nullptr;

    quant_tensor_tensor * attn_sinks = nullptr;

    quant_tensor_tensor * k_norm = nullptr;
    quant_tensor_tensor * q_norm = nullptr;
    quant_tensor_tensor * k_norm_b = nullptr;
    quant_tensor_tensor * q_norm_b = nullptr;

    // lfm3: per-head sigmoid gate on the attention output
    quant_tensor_tensor * attn_gate_w = nullptr;

    quant_tensor_tensor * attn_post_norm_w = nullptr;

    quant_tensor_tensor * ff_up_w = nullptr;
    quant_tensor_tensor * ff_up_b = nullptr;
    quant_tensor_tensor * ff_gate_w = nullptr;
    quant_tensor_tensor * ff_gate_b = nullptr;
    quant_tensor_tensor * ff_down_w = nullptr;
    quant_tensor_tensor * ff_down_b = nullptr;

    // MoE FFN (dots3note vision pyramid blocks)
    quant_tensor_tensor * ff_gate_inp_w  = nullptr;
    quant_tensor_tensor * ff_gate_exps_w = nullptr;
    quant_tensor_tensor * ff_up_exps_w   = nullptr;
    quant_tensor_tensor * ff_down_exps_w = nullptr;
    quant_tensor_tensor * ff_exp_probs_b = nullptr;

    // layernorm 2 (or pre-FFN norm)
    quant_tensor_tensor * ln_2_w = nullptr;
    quant_tensor_tensor * ln_2_b = nullptr;

    quant_tensor_tensor * ff_post_norm_w = nullptr;

    // depthwise causal conv block (muse-spark audio), conv_norm_w is declared below
    quant_tensor_tensor * conv_w = nullptr;
    quant_tensor_tensor * conv_b = nullptr;

    // layer scale (no bias)
    quant_tensor_tensor * ls_1_w   = nullptr;
    quant_tensor_tensor * ls_2_w   = nullptr;
    quant_tensor_tensor * ls_out_w = nullptr; // gemma4

    // qwen3vl deepstack merger
    quant_tensor_tensor * deepstack_norm_w = nullptr;
    quant_tensor_tensor * deepstack_norm_b = nullptr;
    quant_tensor_tensor * deepstack_fc1_w = nullptr;
    quant_tensor_tensor * deepstack_fc1_b = nullptr;
    quant_tensor_tensor * deepstack_fc2_w = nullptr;
    quant_tensor_tensor * deepstack_fc2_b = nullptr;

    // lfm3vl conv layers
    quant_tensor_tensor * conv2d_in_proj_w  = nullptr;
    quant_tensor_tensor * conv2d_spatial_w  = nullptr; // may be nullptr
    quant_tensor_tensor * conv2d_out_proj_w = nullptr;

    // sam rel_pos
    quant_tensor_tensor * rel_pos_w = nullptr;
    quant_tensor_tensor * rel_pos_h = nullptr;
    // lfm2
    quant_tensor_tensor * ff_norm_w     = nullptr;
    quant_tensor_tensor * ff_norm_b     = nullptr;
    quant_tensor_tensor * ff_norm_1_w   = nullptr;
    quant_tensor_tensor * ff_norm_1_b   = nullptr;
    quant_tensor_tensor * ff_up_1_w     = nullptr;
    quant_tensor_tensor * ff_up_1_b     = nullptr;
    quant_tensor_tensor * ff_down_1_w   = nullptr;
    quant_tensor_tensor * ff_down_1_b   = nullptr;
    quant_tensor_tensor * pos_bias_u    = nullptr;
    quant_tensor_tensor * pos_bias_v    = nullptr;
    quant_tensor_tensor * norm_conv_w   = nullptr;
    quant_tensor_tensor * norm_conv_b   = nullptr;
    quant_tensor_tensor * linear_pos_w  = nullptr;

    quant_tensor_tensor * conv_norm_w    = nullptr;
    quant_tensor_tensor * conv_norm_b    = nullptr;
    quant_tensor_tensor * conv_norm_mean = nullptr;  // parakeet
    quant_tensor_tensor * conv_norm_var  = nullptr;  // parakeet
    quant_tensor_tensor * conv_dw_w      = nullptr;
    quant_tensor_tensor * conv_dw_b      = nullptr;
    quant_tensor_tensor * conv_pw1_w     = nullptr;
    quant_tensor_tensor * conv_pw1_b     = nullptr;
    quant_tensor_tensor * conv_pw2_w     = nullptr;
    quant_tensor_tensor * conv_pw2_b     = nullptr;

    // gemma4 audio conformer per-layer
    quant_tensor_tensor * attn_pre_norm_w   = nullptr;
    quant_tensor_tensor * attn_k_rel_w      = nullptr;
    quant_tensor_tensor * per_dim_scale_w   = nullptr;
    quant_tensor_tensor * per_dim_k_scale_w = nullptr;
    quant_tensor_tensor * ff_post_norm_1_w  = nullptr;

    // granite_speech conformer per-layer
    quant_tensor_tensor * attn_rel_pos_emb = nullptr;

    // granite_speech qformer cross-attention
    quant_tensor_tensor * cross_attn_q_w    = nullptr;
    quant_tensor_tensor * cross_attn_q_b    = nullptr;
    quant_tensor_tensor * cross_attn_k_w    = nullptr;
    quant_tensor_tensor * cross_attn_k_b    = nullptr;
    quant_tensor_tensor * cross_attn_v_w    = nullptr;
    quant_tensor_tensor * cross_attn_v_b    = nullptr;
    quant_tensor_tensor * cross_attn_o_w    = nullptr;
    quant_tensor_tensor * cross_attn_o_b    = nullptr;
    quant_tensor_tensor * cross_attn_norm_w = nullptr;
    quant_tensor_tensor * cross_attn_norm_b = nullptr;

    // qwen3tts speaker encoder: SE-Res2Net block, tdnn1/tdnn2 reuse conv_pw1_w/b and conv_pw2_w/b above
    quant_tensor_tensor * se_conv1_w = nullptr;
    quant_tensor_tensor * se_conv1_b = nullptr;
    quant_tensor_tensor * se_conv2_w = nullptr;
    quant_tensor_tensor * se_conv2_b = nullptr;
    std::vector<quant_tensor_tensor *> res2_conv_w; // Res2Net hierarchical branches
    std::vector<quant_tensor_tensor *> res2_conv_b;

    bool has_deepstack() const {
        return deepstack_fc1_w != nullptr;
    }
};

// Expanded MobileNetV5 block structure for Gemma3n vision encoder
struct mobilenetv5_block {
    // Stage 0 (Edge Residual)
    quant_tensor_tensor * s0_conv_exp_w = nullptr;
    quant_tensor_tensor * s0_bn1_w      = nullptr;
    quant_tensor_tensor * s0_conv_pwl_w = nullptr;
    quant_tensor_tensor * s0_bn2_w      = nullptr;

    // Stage 1+ (Universal Inverted Residual)
    quant_tensor_tensor * dw_start_w    = nullptr;
    quant_tensor_tensor * dw_start_bn_w = nullptr;

    quant_tensor_tensor * pw_exp_w      = nullptr;
    quant_tensor_tensor * pw_exp_bn_w   = nullptr;

    quant_tensor_tensor * dw_mid_w      = nullptr;
    quant_tensor_tensor * dw_mid_bn_w   = nullptr;

    quant_tensor_tensor * pw_proj_w     = nullptr;
    quant_tensor_tensor * pw_proj_bn_w  = nullptr;

    quant_tensor_tensor * layer_scale_w = nullptr;

    // Attention (MQA) components
    quant_tensor_tensor * attn_q_w = nullptr;
    quant_tensor_tensor * attn_k_w = nullptr;
    quant_tensor_tensor * attn_v_w = nullptr;
    quant_tensor_tensor * attn_o_w = nullptr;

    // Optional downsampling/norm in attention
    quant_tensor_tensor * attn_k_dw_w   = nullptr;
    quant_tensor_tensor * attn_k_norm_w = nullptr;
    quant_tensor_tensor * attn_v_dw_w   = nullptr;
    quant_tensor_tensor * attn_v_norm_w = nullptr;

    // Block norm (often present in attention blocks)
    quant_tensor_tensor * attn_norm_w   = nullptr;
};

struct yasa2_block {
    quant_tensor_tensor * dw_w  = nullptr;
    quant_tensor_tensor * dw_b  = nullptr;
    quant_tensor_tensor * ln_w  = nullptr;
    quant_tensor_tensor * ln_b  = nullptr;
    quant_tensor_tensor * pw1_w = nullptr;
    quant_tensor_tensor * pw1_b = nullptr;
    quant_tensor_tensor * grn_w = nullptr;
    quant_tensor_tensor * grn_b = nullptr;
    quant_tensor_tensor * pw2_w = nullptr;
    quant_tensor_tensor * pw2_b = nullptr;
};

struct yasa2_stage {
    quant_tensor_tensor * down_ln_w   = nullptr;
    quant_tensor_tensor * down_ln_b   = nullptr;
    quant_tensor_tensor * down_conv_w = nullptr;
    quant_tensor_tensor * down_conv_b = nullptr;
    std::vector<yasa2_block> blocks;
};

// QFormer projector block for models with 1 (or more) QFormer projectors
// Granite Speech, Granite4 Vision
struct qf_block {
    quant_tensor_tensor * qf_proj_query       = nullptr;
    quant_tensor_tensor * qf_proj_norm_w      = nullptr;
    quant_tensor_tensor * qf_proj_norm_b      = nullptr;
    quant_tensor_tensor * qf_proj_linear_w    = nullptr;
    quant_tensor_tensor * qf_proj_linear_b    = nullptr;
    quant_tensor_tensor * qf_proj_post_norm_w = nullptr;
    quant_tensor_tensor * qf_proj_post_norm_b = nullptr;
    quant_tensor_tensor * qf_proj_img_pos     = nullptr; // Vision only
    std::vector<fusion_mtmd_layer> qf_proj_layers;
};

// pocket-tts SEANet stack, used in both directions:
// encoder = conv_in -> per stage (residual unit, strided conv) -> conv_out
// decoder = conv_in -> per stage (strided convtr, residual unit) -> conv_out
struct fusion_mtmd_seanet {
    // one residual unit: ELU -> dilated conv -> ELU -> pointwise conv, added to the input
    struct stage {
        quant_tensor_tensor * res_conv1_w = nullptr;
        quant_tensor_tensor * res_conv1_b = nullptr;
        quant_tensor_tensor * res_conv2_w = nullptr;
        quant_tensor_tensor * res_conv2_b = nullptr;
        quant_tensor_tensor * scale_conv_w = nullptr; // strided conv (encoder) or convtr (decoder)
        quant_tensor_tensor * scale_conv_b = nullptr;
    };

    quant_tensor_tensor * conv_in_w  = nullptr;
    quant_tensor_tensor * conv_in_b  = nullptr;
    quant_tensor_tensor * conv_out_w = nullptr;
    quant_tensor_tensor * conv_out_b = nullptr;
    std::vector<stage> stages;
};

// vibevoice-asr: causal conv pyramid over the raw waveform
// stage = strided conv -> ConvNeXt blocks (RMS norm, depthwise conv, layer scale, then RMS norm, MLP, layer scale)
struct fusion_mtmd_cnx_encoder {
    std::vector<quant_tensor_tensor *> conv_w; // stem, one downsample conv per stage, head
    std::vector<quant_tensor_tensor *> conv_b;
    std::vector<fusion_mtmd_layer>    blocks; // ln_1, conv (depthwise), ls_1, ln_2, ffn_up, ffn_down, ls_2
};

// pocket-tts flow-matching decoder (SimpleMLPAdaLN)
struct fusion_mtmd_flow_net {
    // AdaLN res block: in_ln -> modulate -> Linear -> SiLU -> Linear, gated residual
    struct block {
        quant_tensor_tensor * norm_w = nullptr;
        quant_tensor_tensor * norm_b = nullptr;
        quant_tensor_tensor * up_w   = nullptr;
        quant_tensor_tensor * up_b   = nullptr;
        quant_tensor_tensor * down_w = nullptr;
        quant_tensor_tensor * down_b = nullptr;
        quant_tensor_tensor * ada_w  = nullptr; // -> shift, scale, gate
        quant_tensor_tensor * ada_b  = nullptr;
    };

    // timestep embedder: cos/sin(t * freqs) -> Linear -> SiLU -> Linear -> RMSNorm
    struct time_embd {
        quant_tensor_tensor * freqs  = nullptr;
        quant_tensor_tensor * up_w   = nullptr;
        quant_tensor_tensor * up_b   = nullptr;
        quant_tensor_tensor * down_w = nullptr;
        quant_tensor_tensor * down_b = nullptr;
        quant_tensor_tensor * norm   = nullptr; // RMSNorm alpha
    };

    quant_tensor_tensor * input_proj_w = nullptr;
    quant_tensor_tensor * input_proj_b = nullptr;
    quant_tensor_tensor * cond_embd_w  = nullptr;
    quant_tensor_tensor * cond_embd_b  = nullptr;
    quant_tensor_tensor * final_ada_w  = nullptr; // -> shift, scale
    quant_tensor_tensor * final_ada_b  = nullptr;
    quant_tensor_tensor * final_proj_w = nullptr;
    quant_tensor_tensor * final_proj_b = nullptr;
    std::vector<time_embd> time;
    std::vector<block> blocks;
};

// qwen3tts code2wav: RVQ codes -> raw PCM
struct fusion_mtmd_code2wav {
    // "upsample" stage: one ConvNeXt block plus the causal ConvTranspose1d before it
    struct upsample_block {
        quant_tensor_tensor * conv_w   = nullptr; // causal ConvTranspose1d, 2x
        quant_tensor_tensor * conv_b   = nullptr;
        quant_tensor_tensor * dwconv_w = nullptr; // depthwise causal conv, k=7
        quant_tensor_tensor * dwconv_b = nullptr;
        quant_tensor_tensor * norm_w   = nullptr; // LayerNorm
        quant_tensor_tensor * norm_b   = nullptr;
        quant_tensor_tensor * pw1_w    = nullptr; // pointwise expand
        quant_tensor_tensor * pw1_b    = nullptr;
        quant_tensor_tensor * pw2_w    = nullptr; // pointwise project
        quant_tensor_tensor * pw2_b    = nullptr;
        quant_tensor_tensor * gamma    = nullptr; // layer scale
    };

    // one DAC residual unit: SnakeBeta -> dilated causal conv -> SnakeBeta -> pointwise causal conv
    struct dac_res {
        quant_tensor_tensor * act1_alpha = nullptr;
        quant_tensor_tensor * act1_beta  = nullptr;
        quant_tensor_tensor * conv1_w    = nullptr;
        quant_tensor_tensor * conv1_b    = nullptr;
        quant_tensor_tensor * act2_alpha = nullptr;
        quant_tensor_tensor * act2_beta  = nullptr;
        quant_tensor_tensor * conv2_w    = nullptr;
        quant_tensor_tensor * conv2_b    = nullptr;
    };

    // one DAC upsample block (SnakeBeta -> causal ConvTranspose1d -> 3 residual units)
    struct dac_block {
        quant_tensor_tensor * snake_alpha = nullptr;
        quant_tensor_tensor * snake_beta  = nullptr;
        quant_tensor_tensor * conv_w      = nullptr; // causal ConvTranspose1d
        quant_tensor_tensor * conv_b      = nullptr;
        std::vector<dac_res> res;
    };

    // quantizer: RVQ codebook decode
    quant_tensor_tensor * quant_first_in_w  = nullptr; // semantic RVQ, in_proj (1x1 conv, loaded as 2D)
    quant_tensor_tensor * quant_first_out_w = nullptr;
    quant_tensor_tensor * quant_first_out_b = nullptr;
    quant_tensor_tensor * quant_first_cb_w  = nullptr; // codebook (1 layer)
    quant_tensor_tensor * quant_rest_in_w   = nullptr; // acoustic RVQ
    quant_tensor_tensor * quant_rest_out_w  = nullptr;
    quant_tensor_tensor * quant_rest_cb_w   = nullptr; // codebooks, merged 3D [15, vocab, dim]

    // fish_s2 codec encoder: in_proj bias and l2-normalized codebooks for the nearest-entry search
    quant_tensor_tensor * quant_first_in_b      = nullptr;
    quant_tensor_tensor * quant_rest_in_b       = nullptr;
    quant_tensor_tensor * quant_first_cb_norm_w = nullptr;
    quant_tensor_tensor * quant_rest_cb_norm_w  = nullptr;

    quant_tensor_tensor * pre_conv_w = nullptr;
    quant_tensor_tensor * pre_conv_b = nullptr;

    quant_tensor_tensor * tfm_in_proj_w     = nullptr;
    quant_tensor_tensor * tfm_in_proj_b     = nullptr;
    quant_tensor_tensor * tfm_out_proj_w    = nullptr;
    quant_tensor_tensor * tfm_out_proj_b    = nullptr;
    quant_tensor_tensor * tfm_output_norm_w = nullptr;
    std::vector<fusion_mtmd_layer> tfm_layers; // reuses the generic block fields (ln_1/attn/ln_2/ffn/ls_1/ls_2)

    std::vector<upsample_block> upsample;

    quant_tensor_tensor * dac_entry_w = nullptr;
    quant_tensor_tensor * dac_entry_b = nullptr;
    std::vector<dac_block> dac;
    quant_tensor_tensor * dac_post_snake_alpha = nullptr;
    quant_tensor_tensor * dac_post_snake_beta  = nullptr;
    quant_tensor_tensor * dac_post_conv_w      = nullptr;
    quant_tensor_tensor * dac_post_conv_b      = nullptr;
};

struct fusion_mtmd_chatterbox {
    // espnet rel-pos conformer layer of the flow encoder
    struct enc_layer {
        quant_tensor_tensor * norm_mha_w = nullptr;
        quant_tensor_tensor * norm_mha_b = nullptr;
        quant_tensor_tensor * attn_q_w = nullptr;
        quant_tensor_tensor * attn_q_b = nullptr;
        quant_tensor_tensor * attn_k_w = nullptr;
        quant_tensor_tensor * attn_k_b = nullptr;
        quant_tensor_tensor * attn_v_w = nullptr;
        quant_tensor_tensor * attn_v_b = nullptr;
        quant_tensor_tensor * attn_pos_w = nullptr;      // linear_pos, no bias
        quant_tensor_tensor * attn_pos_bias_u = nullptr;
        quant_tensor_tensor * attn_pos_bias_v = nullptr;
        quant_tensor_tensor * attn_out_w = nullptr;
        quant_tensor_tensor * attn_out_b = nullptr;
        quant_tensor_tensor * norm_ff_w = nullptr;
        quant_tensor_tensor * norm_ff_b = nullptr;
        quant_tensor_tensor * ffn_1_w = nullptr;
        quant_tensor_tensor * ffn_1_b = nullptr;
        quant_tensor_tensor * ffn_2_w = nullptr;
        quant_tensor_tensor * ffn_2_b = nullptr;
    };

    // causal conv block of the estimator (conv k3 left padded + layer norm)
    struct causal_block {
        quant_tensor_tensor * conv_w = nullptr;
        quant_tensor_tensor * conv_b = nullptr;
        quant_tensor_tensor * norm_w = nullptr;
        quant_tensor_tensor * norm_b = nullptr;
    };

    // time conditioned resnet of the estimator
    struct resnet {
        causal_block block1;
        causal_block block2;
        quant_tensor_tensor * mlp_w = nullptr;      // time projection (mlp.1)
        quant_tensor_tensor * mlp_b = nullptr;
        quant_tensor_tensor * res_conv_w = nullptr;
        quant_tensor_tensor * res_conv_b = nullptr;
    };

    // diffusers style transformer block of the estimator
    struct tfm_block {
        quant_tensor_tensor * norm1_w = nullptr;
        quant_tensor_tensor * norm1_b = nullptr;
        quant_tensor_tensor * attn_q_w = nullptr;   // no bias on qkv
        quant_tensor_tensor * attn_k_w = nullptr;
        quant_tensor_tensor * attn_v_w = nullptr;
        quant_tensor_tensor * attn_out_w = nullptr; // to_out.0
        quant_tensor_tensor * attn_out_b = nullptr;
        quant_tensor_tensor * norm3_w = nullptr;
        quant_tensor_tensor * norm3_b = nullptr;
        quant_tensor_tensor * ff_in_w = nullptr;    // ff.net.0.proj
        quant_tensor_tensor * ff_in_b = nullptr;
        quant_tensor_tensor * ff_out_w = nullptr;   // ff.net.2
        quant_tensor_tensor * ff_out_b = nullptr;
    };

    // one estimator stage: resnet, transformer stack, boundary causal conv (null on mid stages)
    struct est_stage {
        resnet res;
        std::vector<tfm_block> tfm;
        quant_tensor_tensor * conv_w = nullptr;
        quant_tensor_tensor * conv_b = nullptr;
    };

    // snake resblock unit of the hift vocoder
    struct hift_res_unit {
        quant_tensor_tensor * act1_alpha = nullptr;
        quant_tensor_tensor * act2_alpha = nullptr;
        quant_tensor_tensor * conv1_w = nullptr;
        quant_tensor_tensor * conv1_b = nullptr;
        quant_tensor_tensor * conv2_w = nullptr;
        quant_tensor_tensor * conv2_b = nullptr;
    };
    struct hift_res {
        std::vector<hift_res_unit> units;   // dilations 1/3/5 on conv1
    };

    // one hift upsample stage: conv transpose, source injection, 3 resblocks
    struct hift_up {
        quant_tensor_tensor * up_w = nullptr;
        quant_tensor_tensor * up_b = nullptr;
        quant_tensor_tensor * source_down_w = nullptr;
        quant_tensor_tensor * source_down_b = nullptr;
        hift_res source_res;
        hift_res res_0;
        hift_res res_1;
        hift_res res_2;
    };

    // f0 predictor conv of the hift vocoder
    struct f0_conv {
        quant_tensor_tensor * w = nullptr;
        quant_tensor_tensor * b = nullptr;
    };

    // s3 tokenizer attention block (neox rope on q/k, fsmn memory on v)
    struct s3tok_block {
        quant_tensor_tensor * attn_ln_w = nullptr;
        quant_tensor_tensor * attn_ln_b = nullptr;
        quant_tensor_tensor * attn_q_w = nullptr;
        quant_tensor_tensor * attn_q_b = nullptr;
        quant_tensor_tensor * attn_k_w = nullptr;   // no bias
        quant_tensor_tensor * attn_v_w = nullptr;
        quant_tensor_tensor * attn_v_b = nullptr;
        quant_tensor_tensor * fsmn_w = nullptr;
        quant_tensor_tensor * attn_out_w = nullptr;
        quant_tensor_tensor * attn_out_b = nullptr;
        quant_tensor_tensor * mlp_ln_w = nullptr;
        quant_tensor_tensor * mlp_ln_b = nullptr;
        quant_tensor_tensor * mlp_in_w = nullptr;
        quant_tensor_tensor * mlp_in_b = nullptr;
        quant_tensor_tensor * mlp_out_w = nullptr;
        quant_tensor_tensor * mlp_out_b = nullptr;
    };

    // folded batchnorm (w/b stay null on the affine free variant)
    struct bn {
        quant_tensor_tensor * mean = nullptr;
        quant_tensor_tensor * var  = nullptr;
        quant_tensor_tensor * w    = nullptr;
        quant_tensor_tensor * b    = nullptr;
    };

    // fcm residual 2d block of the speaker encoder, the shortcut is null on stride 1 blocks
    struct spk_res2d {
        quant_tensor_tensor * conv1_w = nullptr;
        bn bn1;
        quant_tensor_tensor * conv2_w = nullptr;
        bn bn2;
        quant_tensor_tensor * shortcut_w = nullptr;
        bn shortcut_bn;
    };

    // cam dense tdnn layer of the speaker encoder
    struct spk_cam_layer {
        bn nl1_bn;
        quant_tensor_tensor * linear1_w = nullptr;
        bn nl2_bn;
        quant_tensor_tensor * local_w = nullptr;    // cam_layer.linear_local
        quant_tensor_tensor * ctx1_w = nullptr;     // cam_layer.linear1
        quant_tensor_tensor * ctx1_b = nullptr;
        quant_tensor_tensor * ctx2_w = nullptr;     // cam_layer.linear2
        quant_tensor_tensor * ctx2_b = nullptr;
    };
    struct spk_cam_block {
        std::vector<spk_cam_layer> layers;
        bn transit_bn;
        quant_tensor_tensor * transit_w = nullptr;
    };

    // flow encoder
    quant_tensor_tensor * input_embedding_w = nullptr;  // flow.input_embedding
    quant_tensor_tensor * embed_linear_w = nullptr;     // fenc.embed.out.0
    quant_tensor_tensor * embed_linear_b = nullptr;
    quant_tensor_tensor * embed_norm_w = nullptr;       // fenc.embed.out.1
    quant_tensor_tensor * embed_norm_b = nullptr;
    quant_tensor_tensor * pre_conv1_w = nullptr;        // pre_lookahead_layer
    quant_tensor_tensor * pre_conv1_b = nullptr;
    quant_tensor_tensor * pre_conv2_w = nullptr;
    quant_tensor_tensor * pre_conv2_b = nullptr;
    std::vector<enc_layer> enc;
    quant_tensor_tensor * up_conv_w = nullptr;          // fenc.up_layer.conv
    quant_tensor_tensor * up_conv_b = nullptr;
    quant_tensor_tensor * up_embed_linear_w = nullptr;  // fenc.up_embed.out.0
    quant_tensor_tensor * up_embed_linear_b = nullptr;
    quant_tensor_tensor * up_embed_norm_w = nullptr;    // fenc.up_embed.out.1
    quant_tensor_tensor * up_embed_norm_b = nullptr;
    std::vector<enc_layer> up_enc;
    quant_tensor_tensor * after_norm_w = nullptr;
    quant_tensor_tensor * after_norm_b = nullptr;
    quant_tensor_tensor * encoder_proj_w = nullptr;     // flow.encoder_proj
    quant_tensor_tensor * encoder_proj_b = nullptr;

    // cfm estimator
    quant_tensor_tensor * time_mlp_1_w = nullptr;
    quant_tensor_tensor * time_mlp_1_b = nullptr;
    quant_tensor_tensor * time_mlp_2_w = nullptr;
    quant_tensor_tensor * time_mlp_2_b = nullptr;
    quant_tensor_tensor * time_embed_mixer_w = nullptr; // meanflow variant only
    est_stage est_down;
    std::vector<est_stage> est_mid;
    est_stage est_up;
    causal_block est_final_block;
    quant_tensor_tensor * est_final_proj_w = nullptr;
    quant_tensor_tensor * est_final_proj_b = nullptr;

    // hift vocoder
    quant_tensor_tensor * hift_pre_w = nullptr;
    quant_tensor_tensor * hift_pre_b = nullptr;
    std::vector<hift_up> hift_ups;
    quant_tensor_tensor * hift_post_w = nullptr;
    quant_tensor_tensor * hift_post_b = nullptr;
    std::vector<f0_conv> f0_condnet;
    quant_tensor_tensor * f0_classifier_w = nullptr;
    quant_tensor_tensor * f0_classifier_b = nullptr;

    // s3 tokenizer
    quant_tensor_tensor * s3tok_conv1_w = nullptr;
    quant_tensor_tensor * s3tok_conv1_b = nullptr;
    quant_tensor_tensor * s3tok_conv2_w = nullptr;
    quant_tensor_tensor * s3tok_conv2_b = nullptr;
    std::vector<s3tok_block> s3tok_blocks;
    quant_tensor_tensor * s3tok_down_w = nullptr;       // quantizer._codebook.project_down
    quant_tensor_tensor * s3tok_down_b = nullptr;

    // CAMPPlus speaker encoder
    quant_tensor_tensor * spk_conv1_w = nullptr;
    bn spk_bn1;
    spk_res2d spk_layer1_0;
    spk_res2d spk_layer1_1;
    spk_res2d spk_layer2_0;
    spk_res2d spk_layer2_1;
    quant_tensor_tensor * spk_conv2_w = nullptr;
    bn spk_bn2;
    quant_tensor_tensor * spk_tdnn_w = nullptr;
    bn spk_tdnn_bn;
    spk_cam_block spk_block1;
    spk_cam_block spk_block2;
    spk_cam_block spk_block3;
    bn spk_out_bn;
    quant_tensor_tensor * spk_dense_w = nullptr;
    bn spk_dense_bn;
    quant_tensor_tensor * spk_affine_w = nullptr;
    quant_tensor_tensor * spk_affine_b = nullptr;
};

// drama3 tower: extra tensors around the generic block
struct fusion_mtmd_drama3_layer {
    quant_tensor_tensor * enorm_w    = nullptr;
    quant_tensor_tensor * hnorm_w    = nullptr;
    quant_tensor_tensor * eh_proj_w  = nullptr; // [code embd; hidden] -> hidden
    quant_tensor_tensor * embd_w     = nullptr;
    quant_tensor_tensor * out_norm_w = nullptr;
};

// zonos3 ZAC codec decoder (a.gen.wav.*)
struct fusion_mtmd_zonos3_wav {
    struct convnext {
        quant_tensor_tensor * dw_w   = nullptr; // [K, C]
        quant_tensor_tensor * dw_b   = nullptr;
        quant_tensor_tensor * norm_w = nullptr;
        quant_tensor_tensor * norm_b = nullptr;
        quant_tensor_tensor * pw1_w  = nullptr;
        quant_tensor_tensor * pw1_b  = nullptr;
        quant_tensor_tensor * pw2_w  = nullptr;
        quant_tensor_tensor * pw2_b  = nullptr;
    };
    struct layer {
        quant_tensor_tensor * norm1_w    = nullptr;
        quant_tensor_tensor * norm1_b    = nullptr;
        quant_tensor_tensor * qkv_w      = nullptr;
        quant_tensor_tensor * wo_w       = nullptr;
        quant_tensor_tensor * attn_scale = nullptr;
        quant_tensor_tensor * norm2_w    = nullptr;
        quant_tensor_tensor * norm2_b    = nullptr;
        quant_tensor_tensor * ffn1_w     = nullptr;
        quant_tensor_tensor * ffn2_w     = nullptr;
        quant_tensor_tensor * ffn_scale  = nullptr;
    };
    struct stage {
        quant_tensor_tensor * in_w  = nullptr;
        quant_tensor_tensor * out_w = nullptr; // nullptr in the last stage
        std::vector<layer> layers;
    };

    quant_tensor_tensor * sem_table = nullptr; // folded through its out_proj
    quant_tensor_tensor * sem_bias  = nullptr;
    std::vector<convnext> sem;
    quant_tensor_tensor * sem_out_w = nullptr;
    quant_tensor_tensor * sem_out_b = nullptr;
    quant_tensor_tensor * res_table = nullptr; // merged
    quant_tensor_tensor * res_bias  = nullptr; // [latent, n_codebooks - 1]

    std::vector<stage> stages;

    std::vector<convnext> head;
    quant_tensor_tensor * head_norm_w = nullptr;
    quant_tensor_tensor * head_norm_b = nullptr;
    quant_tensor_tensor * head_out_w  = nullptr; // both iSTFT branches
    quant_tensor_tensor * head_out_b  = nullptr;

    // read on the host
    std::vector<float> mixer;    // [2, fir_kernel]
    std::vector<float> resample; // [rs_new, rs_kernel_len]
    int64_t fir_kernel    = 0;
    int64_t rs_new        = 0;
    int64_t rs_kernel_len = 0;
};

// tiny-voca: duration predictor and source-filter heads (graphs), the small linear layers between the stacks (host)
// the prosody and acoustic stacks are loaded by the text-model library, see fusion_mtmd_owned_text_load()
struct fusion_mtmd_tiny_voca {
    quant_tensor_tensor * dur_conv1_w = nullptr; // [3, n_embd, n_pred]
    quant_tensor_tensor * dur_conv1_b = nullptr;
    quant_tensor_tensor * dur_norm1_w = nullptr;
    quant_tensor_tensor * dur_norm1_b = nullptr;
    quant_tensor_tensor * dur_conv2_w = nullptr; // [3, n_pred, n_pred]
    quant_tensor_tensor * dur_conv2_b = nullptr;
    quant_tensor_tensor * dur_norm2_w = nullptr;
    quant_tensor_tensor * dur_norm2_b = nullptr;
    quant_tensor_tensor * dur_out_w   = nullptr; // [n_pred, 2]: log(1 + frames), pause logit
    quant_tensor_tensor * dur_out_b   = nullptr;
    quant_tensor_tensor * harm_w      = nullptr; // [n_embd, n_cep_causal + n_cep_anti + harm_steps]
    quant_tensor_tensor * harm_b      = nullptr;
    quant_tensor_tensor * noise_w     = nullptr; // [n_embd, n_noise_cep + noise_steps]
    quant_tensor_tensor * noise_b     = nullptr;

    // read on the host, row-major as in the reference
    std::vector<float> token_class;    // [n_vocab]: 0 = pause, 1 = consonant, 2 = vowel
    std::vector<float> frame_pos_w;    // [n_embd, 3]
    std::vector<float> frame_pos_b;    // [n_embd]
    std::vector<float> prosody_head_w; // [3, n_embd]: log(F0 / 200 Hz), voiced logit, energy
    std::vector<float> prosody_head_b;
    std::vector<float> prosody_proj_w; // [n_embd, 3]
    std::vector<float> prosody_proj_b;

    // unknown-word model of the phonemizer, run on the host by fusion_mtmd_gen_audio_g2p(): letters -> CMUdict phonemes
    // embedding (each letter takes n_slot positions), bidirectional GRU layers, CTC output read greedily
    struct g2p_gru {
        std::vector<float> w_ih; // [3 * n_hidden, n_in]: reset, update, new
        std::vector<float> w_hh; // [3 * n_hidden, n_hidden]
        std::vector<float> b_ih;
        std::vector<float> b_hh;
    };
    std::vector<float> g2p_embd;     // [n_letter + 1, n_width], row 0 unused
    std::vector<float> g2p_slot;     // [n_slot, n_width]
    std::vector<g2p_gru> g2p_layers; // forward, reverse, for each layer
    std::vector<float> g2p_out_w;    // [n_symbol + 1, 2 * n_hidden], output 0 is the CTC blank
    std::vector<float> g2p_out_b;
    int64_t g2p_n_width  = 0;
    int64_t g2p_n_hidden = 0;
};

// snake-activated conv decoder of the DAC / Oobleck family (a.gen.vae.*): yue2 VAE, minimax_music3 vocoder
struct fusion_mtmd_snake_vae {
    // x + beta * sin(alpha * x)^2, alpha and beta folded at conversion
    struct snake {
        quant_tensor_tensor * alpha = nullptr;
        quant_tensor_tensor * beta  = nullptr;
    };
    struct res_unit {
        snake         act1;
        quant_tensor_tensor * conv1_w = nullptr; // k = 7, dilated
        quant_tensor_tensor * conv1_b = nullptr;
        snake         act2;
        quant_tensor_tensor * conv2_w = nullptr; // k = 1
        quant_tensor_tensor * conv2_b = nullptr;
    };
    struct block {
        snake         act;
        quant_tensor_tensor * up_w = nullptr; // ConvTranspose1d, k = 2 * stride
        quant_tensor_tensor * up_b = nullptr;
        std::vector<res_unit> res;
    };

    quant_tensor_tensor * in_proj_w = nullptr; // optional k = 1 conv before conv_in
    quant_tensor_tensor * in_proj_b = nullptr;
    quant_tensor_tensor * in_w      = nullptr;
    quant_tensor_tensor * in_b      = nullptr;
    std::vector<block> blocks;
    snake         post;
    quant_tensor_tensor * out_w     = nullptr;
    quant_tensor_tensor * out_b     = nullptr; // optional

    // output samples per latent frame
    int64_t ratio() const {
        int64_t r = 1;
        for (const auto & blk : blocks) {
            r *= blk.up_w->ne[0] / 2;
        }
        return r;
    }
    int64_t n_latent() const {
        return (in_proj_w ? in_proj_w : in_w)->ne[1];
    }
};

// yue2: projections of the flow-matching NAR (a.gen.nar.*), the VAE is fusion_mtmd_model::snake_vae
// the NAR transformer layers are loaded by the text-model library, see fusion_mtmd_yue2_nar_load()
struct fusion_mtmd_yue2 {
    quant_tensor_tensor * inp_w = nullptr; // latent -> backbone embd
    quant_tensor_tensor * inp_b = nullptr;
    quant_tensor_tensor * out_w = nullptr; // backbone hidden -> velocity
    quant_tensor_tensor * out_b = nullptr;

    // time embedder MLP, read on the host
    std::vector<float> time0_w; // [256, n_embd]
    std::vector<float> time0_b;
    std::vector<float> time2_w; // [n_embd, n_embd]
    std::vector<float> time2_b;
};

// minimax_music3: condition encoder (a.gen.cond.*) and flow-matching DiT (a.gen.flow.*)
// the depth decoder is the generic a.gen.code.* layers, the vocoder is fusion_mtmd_model::snake_vae
struct fusion_mtmd_music3 {
    quant_tensor_tensor * cond_layer_w = nullptr; // mix of the hidden states of a frame, softmax and scale folded in
    quant_tensor_tensor * cond_w       = nullptr; // k = 3 conv
    quant_tensor_tensor * cond_b       = nullptr;

    quant_tensor_tensor * time_freq  = nullptr; // random Fourier features, 2 * pi folded in
    quant_tensor_tensor * time_in_w  = nullptr;
    quant_tensor_tensor * time_in_b  = nullptr;
    quant_tensor_tensor * time_out_w = nullptr;
    quant_tensor_tensor * time_out_b = nullptr;
    quant_tensor_tensor * pre_w      = nullptr; // k = 1 conv over [latent, zeros, cond], residual
    quant_tensor_tensor * proj_in_w  = nullptr;
    quant_tensor_tensor * proj_out_w = nullptr;
    quant_tensor_tensor * post_w     = nullptr; // k = 1 conv, residual
    std::vector<fusion_mtmd_layer> dit;
};

// voxcpm2: LocEnc, LocDiT projections, FSQ, residual LM fusion, stop head and the causal AudioVAE
// the LocDiT layers are model.layers, the residual LM layers are loaded by the text-model library, see fusion_mtmd_voxcpm2_res_load()
struct fusion_mtmd_voxcpm2 {
    quant_tensor_tensor * rope_factors = nullptr; // LongRoPE factors of LocEnc and LocDiT

    // LocEnc: [special token, patch latents] -> output of the special token -> backbone input row
    std::vector<fusion_mtmd_layer> enc_layers;
    quant_tensor_tensor * enc_special = nullptr;
    quant_tensor_tensor * enc_in_w    = nullptr;
    quant_tensor_tensor * enc_in_b    = nullptr;
    quant_tensor_tensor * enc_norm_w  = nullptr;
    quant_tensor_tensor * enc_to_lm_w = nullptr;
    quant_tensor_tensor * enc_to_lm_b = nullptr;

    // LocDiT: [lm, res, time, cond patch, noisy patch] -> velocity of the noisy patch
    quant_tensor_tensor * dit_in_w     = nullptr;
    quant_tensor_tensor * dit_in_b     = nullptr;
    quant_tensor_tensor * dit_cond_w   = nullptr;
    quant_tensor_tensor * dit_cond_b   = nullptr;
    quant_tensor_tensor * dit_out_w    = nullptr;
    quant_tensor_tensor * dit_out_b    = nullptr;
    quant_tensor_tensor * time0_w      = nullptr; // time_mlp, the constant dt term is folded into time1_b
    quant_tensor_tensor * time0_b      = nullptr;
    quant_tensor_tensor * time1_w      = nullptr;
    quant_tensor_tensor * time1_b      = nullptr;
    quant_tensor_tensor * lm_to_dit_w  = nullptr;
    quant_tensor_tensor * lm_to_dit_b  = nullptr;
    quant_tensor_tensor * res_to_dit_w = nullptr;
    quant_tensor_tensor * res_to_dit_b = nullptr;

    // backbone hidden state: FSQ (audio rows), residual LM input, stop head
    quant_tensor_tensor * fsq_in_w    = nullptr;
    quant_tensor_tensor * fsq_in_b    = nullptr;
    quant_tensor_tensor * fsq_out_w   = nullptr;
    quant_tensor_tensor * fsq_out_b   = nullptr;
    quant_tensor_tensor * fusion_w    = nullptr;
    quant_tensor_tensor * fusion_b    = nullptr;
    quant_tensor_tensor * stop_proj_w = nullptr;
    quant_tensor_tensor * stop_proj_b = nullptr;
    quant_tensor_tensor * stop_head_w = nullptr;

    // AudioVAE decoder (gen): depthwise conv, conv k = 1, upsample blocks with a sample-rate scale and bias, Snake, conv
    quant_tensor_tensor * dec_in_dw_w = nullptr;
    quant_tensor_tensor * dec_in_dw_b = nullptr;
    quant_tensor_tensor * dec_in_w    = nullptr;
    quant_tensor_tensor * dec_in_b    = nullptr;
    std::vector<quant_tensor_tensor *> dec_sr_scale;
    std::vector<quant_tensor_tensor *> dec_sr_bias;
    std::vector<fusion_mtmd_code2wav::dac_block> dec;
    quant_tensor_tensor * dec_post_alpha = nullptr;
    quant_tensor_tensor * dec_post_beta  = nullptr;
    quant_tensor_tensor * dec_out_w      = nullptr;
    quant_tensor_tensor * dec_out_b      = nullptr;

    // AudioVAE encoder (spkenc): conv, downsample blocks (residual units, Snake, strided conv), fc_mu
    quant_tensor_tensor * enc_conv_in_w = nullptr;
    quant_tensor_tensor * enc_conv_in_b = nullptr;
    std::vector<fusion_mtmd_code2wav::dac_block> enc;
    quant_tensor_tensor * enc_mu_w = nullptr;
    quant_tensor_tensor * enc_mu_b = nullptr;
};

struct fusion_mtmd_vocos {
    quant_tensor_tensor * input_w        = nullptr;
    quant_tensor_tensor * input_b        = nullptr;
    quant_tensor_tensor * norm_w         = nullptr;
    quant_tensor_tensor * norm_b         = nullptr;
    quant_tensor_tensor * output_norm_w  = nullptr;
    quant_tensor_tensor * output_norm_b  = nullptr;
    quant_tensor_tensor * output_w       = nullptr;
    quant_tensor_tensor * output_b       = nullptr;
    std::vector<fusion_mtmd_code2wav::upsample_block> blocks;
};

// the weights and hparams of one modality of an mmproj file, read-only once loaded
struct fusion_mtmd_model {
    fusion_mtmd_modality modality = FUSION_MTMD_MODALITY_VISION;
    fusion_mtmd_projector_type proj_type = FUSION_MTMD_PROJECTOR_TYPE_MLP;
    fusion_mtmd_hparams hparams;

    // runtime requirements declared by the model, applied by fusion_mtmd_subcontext
    int max_nodes        = 8192;
    bool flash_attn_auto = true; // false: FUSION_MTMD_FLASH_ATTN_TYPE_AUTO resolves to disabled

    // weights
    quant_tensor_context_ptr        ctx_data;
    quant_tensor_backend_buffer_ptr buf;
    std::map<quant_tensor_backend_dev_t, size_t> mem_weights;

    // embeddings
    quant_tensor_tensor * class_embedding = nullptr;
    quant_tensor_tensor * class_position_embedding = nullptr;
    quant_tensor_tensor * patch_embeddings_0 = nullptr;
    quant_tensor_tensor * patch_embeddings_1 = nullptr;  // additional patch kernel; interpretation is model-specific (Qwen2VL, Nemotron Omni)
    quant_tensor_tensor * patch_bias = nullptr;
    quant_tensor_tensor * position_embeddings = nullptr;
    quant_tensor_tensor * rope_freqs = nullptr;
    quant_tensor_tensor * norm_embd_w = nullptr;
    quant_tensor_tensor * norm_embd_b = nullptr;

    // "indexed" patch embedding norms
    quant_tensor_tensor * patch_norm_1_w = nullptr;
    quant_tensor_tensor * patch_norm_1_b = nullptr;
    quant_tensor_tensor * patch_norm_2_w = nullptr;
    quant_tensor_tensor * patch_norm_2_b = nullptr;
    quant_tensor_tensor * patch_norm_3_w = nullptr;
    quant_tensor_tensor * patch_norm_3_b = nullptr;

    quant_tensor_tensor * pre_ln_w = nullptr;
    quant_tensor_tensor * pre_ln_b = nullptr;

    std::vector<fusion_mtmd_layer> layers;

    // one patch embedder per audio pyramid stage (muse-spark)
    struct audio_patch {
        quant_tensor_tensor * proj_w = nullptr;
        quant_tensor_tensor * proj_b = nullptr;
        quant_tensor_tensor * norm_w = nullptr;
    };
    std::vector<audio_patch> a_patches;

    int32_t n_deepstack_layers = 0; // used by Qwen3-VL, calculated from fusion_mtmd_layer

    quant_tensor_tensor * post_ln_w;
    quant_tensor_tensor * post_ln_b;

    quant_tensor_tensor * mm_fc_w;
    quant_tensor_tensor * mm_fc_b;
    quant_tensor_tensor * mm_ffn_up_w = nullptr;
    quant_tensor_tensor * mm_ffn_up_b = nullptr;
    quant_tensor_tensor * mm_ffn_gate_w = nullptr;
    quant_tensor_tensor * mm_ffn_gate_b = nullptr;
    quant_tensor_tensor * mm_ffn_down_w = nullptr;
    quant_tensor_tensor * mm_ffn_down_b = nullptr;
    quant_tensor_tensor * mm_post_norm_w = nullptr;
    quant_tensor_tensor * mm_post_norm_b = nullptr;

    // LLaVA projection
    quant_tensor_tensor * mm_input_norm_w = nullptr;
    quant_tensor_tensor * mm_input_norm_b = nullptr;
    quant_tensor_tensor * mm_0_w = nullptr;
    quant_tensor_tensor * mm_0_b = nullptr;
    quant_tensor_tensor * mm_2_w = nullptr;
    quant_tensor_tensor * mm_2_b = nullptr;
    quant_tensor_tensor * mm_merger_fc1_w = nullptr;   // minimax-m3
    quant_tensor_tensor * mm_merger_fc1_b = nullptr;
    quant_tensor_tensor * mm_merger_fc2_w = nullptr;
    quant_tensor_tensor * mm_merger_fc2_b = nullptr;

    quant_tensor_tensor * image_newline = nullptr;
    quant_tensor_tensor * view_seperator = nullptr;
    quant_tensor_tensor * tok_embd_sep = nullptr; // [n_embd_text, n_sep] rows of the text model tok_embd (MiniCPM-V 4.7)


    // Yi type models with mlp+normalization projection
    quant_tensor_tensor * mm_1_w = nullptr; // Yi type models have 0, 1, 3, 4
    quant_tensor_tensor * mm_1_b = nullptr;
    quant_tensor_tensor * mm_3_w = nullptr;
    quant_tensor_tensor * mm_3_b = nullptr;
    quant_tensor_tensor * mm_4_w = nullptr;
    quant_tensor_tensor * mm_4_b = nullptr;
    quant_tensor_tensor * mm_5_w = nullptr;
    quant_tensor_tensor * mm_5_b = nullptr;
    quant_tensor_tensor * mm_6_w = nullptr;
    quant_tensor_tensor * mm_6_b = nullptr;

    // GLMV-Edge projection
    quant_tensor_tensor * mm_model_adapter_conv_w = nullptr;
    quant_tensor_tensor * mm_model_adapter_conv_b = nullptr;

    // MobileVLM projection
    quant_tensor_tensor * mm_model_mlp_1_w = nullptr;
    quant_tensor_tensor * mm_model_mlp_1_b = nullptr;
    quant_tensor_tensor * mm_model_mlp_3_w = nullptr;
    quant_tensor_tensor * mm_model_mlp_3_b = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_0_0_w = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_0_1_w = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_0_1_b = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_1_fc1_w = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_1_fc1_b = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_1_fc2_w = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_1_fc2_b = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_2_0_w = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_2_1_w = nullptr;
    quant_tensor_tensor * mm_model_block_1_block_2_1_b = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_0_0_w = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_0_1_w = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_0_1_b = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_1_fc1_w = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_1_fc1_b = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_1_fc2_w = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_1_fc2_b = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_2_0_w = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_2_1_w = nullptr;
    quant_tensor_tensor * mm_model_block_2_block_2_1_b = nullptr;

    // MobileVLM_V2 projection
    quant_tensor_tensor * mm_model_mlp_0_w = nullptr;
    quant_tensor_tensor * mm_model_mlp_0_b = nullptr;
    quant_tensor_tensor * mm_model_mlp_2_w = nullptr;
    quant_tensor_tensor * mm_model_mlp_2_b = nullptr;
    quant_tensor_tensor * mm_model_peg_0_w = nullptr;
    quant_tensor_tensor * mm_model_peg_0_b = nullptr;

    // MINICPMV projection
    quant_tensor_tensor * mm_model_pos_embed_k = nullptr;
    quant_tensor_tensor * mm_model_query = nullptr;
    quant_tensor_tensor * mm_model_proj   = nullptr;
    quant_tensor_tensor * mm_model_proj_b = nullptr;
    quant_tensor_tensor * mm_model_kv_proj = nullptr;
    quant_tensor_tensor * mm_model_attn_q_w = nullptr;
    quant_tensor_tensor * mm_model_attn_q_b = nullptr;
    quant_tensor_tensor * mm_model_attn_k_w = nullptr;
    quant_tensor_tensor * mm_model_attn_k_b = nullptr;
    quant_tensor_tensor * mm_model_attn_v_w = nullptr;
    quant_tensor_tensor * mm_model_attn_v_b = nullptr;
    quant_tensor_tensor * mm_model_attn_o_w = nullptr;
    quant_tensor_tensor * mm_model_attn_o_b = nullptr;
    quant_tensor_tensor * mm_model_ln_q_w = nullptr;
    quant_tensor_tensor * mm_model_ln_q_b = nullptr;
    quant_tensor_tensor * mm_model_ln_kv_w = nullptr;
    quant_tensor_tensor * mm_model_ln_kv_b = nullptr;
    quant_tensor_tensor * mm_model_ln_post_w = nullptr;
    quant_tensor_tensor * mm_model_ln_post_b = nullptr;

    // MiniCPM-V 4.6 ViT merger (window self-attention + ViT MLP downsample)
    quant_tensor_tensor * vit_merger_ln1_w     = nullptr;
    quant_tensor_tensor * vit_merger_ln1_b     = nullptr;
    quant_tensor_tensor * vit_merger_attn_q_w  = nullptr;
    quant_tensor_tensor * vit_merger_attn_q_b  = nullptr;
    quant_tensor_tensor * vit_merger_attn_k_w  = nullptr;
    quant_tensor_tensor * vit_merger_attn_k_b  = nullptr;
    quant_tensor_tensor * vit_merger_attn_v_w  = nullptr;
    quant_tensor_tensor * vit_merger_attn_v_b  = nullptr;
    quant_tensor_tensor * vit_merger_attn_o_w  = nullptr;
    quant_tensor_tensor * vit_merger_attn_o_b  = nullptr;
    quant_tensor_tensor * vit_merger_ds_ln_w   = nullptr;
    quant_tensor_tensor * vit_merger_ds_ln_b   = nullptr;
    quant_tensor_tensor * vit_merger_ds_up_w   = nullptr;
    quant_tensor_tensor * vit_merger_ds_up_b   = nullptr;
    quant_tensor_tensor * vit_merger_ds_down_w = nullptr;
    quant_tensor_tensor * vit_merger_ds_down_b = nullptr;

    // gemma3
    quant_tensor_tensor * mm_input_proj_w = nullptr;
    quant_tensor_tensor * mm_soft_emb_norm_w = nullptr;

    // mobilenetv5 for gemma3n
    std::vector<mobilenetv5_block> mobilenet_blocks;
    std::vector<int> mobilenet_stage_ends;
    quant_tensor_tensor * mobilenet_stem_conv_w = nullptr;
    quant_tensor_tensor * mobilenet_stem_conv_b = nullptr;
    quant_tensor_tensor * mobilenet_stem_norm_w = nullptr;
    quant_tensor_tensor * mm_post_proj_norm_w = nullptr;

    // Multi-Scale Fusion Adapter (MSFA) components
    quant_tensor_tensor * msfa_concat_conv_w = nullptr;
    quant_tensor_tensor * msfa_concat_norm_w = nullptr;
    quant_tensor_tensor * msfa_ffn_expand_w = nullptr;
    quant_tensor_tensor * msfa_ffn_project_w = nullptr;
    quant_tensor_tensor * msfa_ffn_expand_bn = nullptr;
    quant_tensor_tensor * msfa_ffn_project_bn = nullptr;

    // yasa2
    quant_tensor_tensor * yasa_patch_w = nullptr;
    quant_tensor_tensor * yasa_patch_b = nullptr;
    quant_tensor_tensor * yasa_patch_ln_w = nullptr;
    quant_tensor_tensor * yasa_patch_ln_b = nullptr;
    quant_tensor_tensor * yasa_backbone_ln_w = nullptr;
    quant_tensor_tensor * yasa_backbone_ln_b = nullptr;
    quant_tensor_tensor * yasa_vision_pos_embed = nullptr;
    std::vector<yasa2_stage> yasa_stages;

    // lfm3vl
    quant_tensor_tensor * lfm3vl_embedding_norm_w = nullptr;

    // pixtral, glm4v
    quant_tensor_tensor * token_embd_img_break = nullptr;

    // deepseek4v sentinel embeddings (image_newline is reused for IMAGE_NEW_LINE)
    quant_tensor_tensor * token_embd_img_start = nullptr;
    quant_tensor_tensor * token_embd_img_end   = nullptr;
    quant_tensor_tensor * token_embd_img_pad   = nullptr;
    quant_tensor_tensor * mm_patch_merger_w = nullptr;
    quant_tensor_tensor * mm_patch_merger_b = nullptr;

    // ultravox / whisper encoder
    quant_tensor_tensor * conv1d_1_w = nullptr;
    quant_tensor_tensor * conv1d_1_b = nullptr;
    quant_tensor_tensor * conv1d_2_w = nullptr;
    quant_tensor_tensor * conv1d_2_b = nullptr;
    quant_tensor_tensor * conv_out_w = nullptr;
    quant_tensor_tensor * conv_out_b = nullptr;
    quant_tensor_tensor * mm_norm_pre_w = nullptr;
    quant_tensor_tensor * mm_norm_pre_b = nullptr;
    quant_tensor_tensor * mm_norm_mid_w = nullptr;

    // mimo-audio-tokenizer: post-transformer downsample + RVQ codebook
    // higgs-audio: depthwise downsample conv of the projector
    quant_tensor_tensor * downsample_conv_w = nullptr;
    quant_tensor_tensor * downsample_conv_b = nullptr; // higgs-audio only
    quant_tensor_tensor * downsample_norm_w = nullptr;
    quant_tensor_tensor * downsample_norm_b = nullptr;
    quant_tensor_tensor * rvq_codebook = nullptr; // merged 3D [n_q, max_bins, dim]

    // mimo-v2.5: text-side RVQ code embedding ("text codebook")
    quant_tensor_tensor * mm_a_code_embd = nullptr; // merged 3D [n_channels, vocab, dim]

    // mimo-v2.5: LLM-side connector (input_local_transformer, separate from the
    // audio_tokenizer's own encoder `layers`)
    std::vector<fusion_mtmd_layer> mm_a_local_layers;
    quant_tensor_tensor * mm_a_local_norm_w = nullptr;

    // qwen3a
    quant_tensor_tensor * conv2d_1_w = nullptr;
    quant_tensor_tensor * conv2d_1_b = nullptr;
    quant_tensor_tensor * conv2d_2_w = nullptr;
    quant_tensor_tensor * conv2d_2_b = nullptr;
    quant_tensor_tensor * conv2d_3_w = nullptr;
    quant_tensor_tensor * conv2d_3_b = nullptr;

    // qwen3tts speaker encoder (ECAPA-TDNN)
    // reused tensors: stem conv is conv1d_1_w/b, feature aggregation is conv_out_w/b, output proj is mm_fc_w/b
    quant_tensor_tensor * spk_asp_attn_w = nullptr;
    quant_tensor_tensor * spk_asp_attn_b = nullptr;
    quant_tensor_tensor * spk_asp_tdnn_w = nullptr;
    quant_tensor_tensor * spk_asp_tdnn_b = nullptr;

    // qwen3tts code_predictor
    quant_tensor_tensor * gen_code_proj_in_w  = nullptr; // small_to_mtp_projection
    quant_tensor_tensor * gen_code_proj_in_b  = nullptr;
    quant_tensor_tensor * gen_code_embd_w     = nullptr; // per-codebook embedding, merged 3D
    quant_tensor_tensor * gen_code_head_w     = nullptr; // per-codebook output head, merged 3D
    quant_tensor_tensor * gen_code_out_embd_w = nullptr; // codebook-0 embedding, fed back into the talker
    quant_tensor_tensor * gen_code_norm_w     = nullptr; // final norm
    quant_tensor_tensor * gen_code_tok_embd_w = nullptr; // fish_s2: input embedding shared by all codebooks

    // lfm3a depthformer (MaskGIT)
    quant_tensor_tensor * gen_code_head_norm_w = nullptr; // per-codebook norm before the tied head, merged 2D
    quant_tensor_tensor * gen_code_mask_embd   = nullptr;

    // qwen3tts reference encoder: reference clip -> RVQ codes, uses seanet and downsample_w too
    std::vector<fusion_mtmd_layer> ref_enc_layers;
    quant_tensor_tensor * ref_quant_first_in_w = nullptr;
    quant_tensor_tensor * ref_quant_first_cb   = nullptr;
    quant_tensor_tensor * ref_quant_rest_in_w  = nullptr;
    quant_tensor_tensor * ref_quant_rest_cb    = nullptr; // acoustic codebooks, merged 3D

    bool has_ref_encoder() const {
        return ref_quant_rest_cb != nullptr;
    }

    // qwen3tts code2wav: RVQ codes -> raw PCM
    fusion_mtmd_code2wav c2w;
    std::vector<fusion_mtmd_drama3_layer> drama3_layers;
    fusion_mtmd_zonos3_wav zonos3;
    fusion_mtmd_yue2 yue2;
    fusion_mtmd_voxcpm2 voxcpm2;
    fusion_mtmd_music3 music3;
    fusion_mtmd_snake_vae snake_vae; // yue2, minimax_music3
    fusion_mtmd_tiny_voca tiny_voca;

    // pocket-tts: SEANet stack, shared by the encoder (speaker path) and the decoder (gen path)
    fusion_mtmd_seanet seanet;

    // vibevoice-asr: acoustic and semantic encoders
    fusion_mtmd_cnx_encoder cnx_enc[2];

    // pocket-tts: voice latent -> backbone embd (speaker path)
    quant_tensor_tensor * spk_proj_w      = nullptr;
    quant_tensor_tensor * downsample_w    = nullptr;

    // pocket-tts: flow-matching decoder, backbone hidden state -> next latent
    fusion_mtmd_flow_net flow;
    quant_tensor_tensor * gen_out_eos_w   = nullptr;
    quant_tensor_tensor * gen_out_eos_b   = nullptr;
    quant_tensor_tensor * gen_input_lin_w = nullptr; // latent -> backbone embd
    quant_tensor_tensor * gen_emb_mean    = nullptr;
    quant_tensor_tensor * gen_emb_std     = nullptr;
    quant_tensor_tensor * gen_quant_out_w = nullptr; // latent -> decoder dim
    quant_tensor_tensor * gen_upsample_w  = nullptr; // depthwise convtr, frame rate -> encoder frame rate
    std::vector<fusion_mtmd_layer> gen_tfm_layers; // mimi decoder_transformer

    // chatterbox flow encoder, cfm estimator, hift vocoder, s3 tokenizer and CAMPPlus speaker encoder
    fusion_mtmd_chatterbox cbx;

    // chatterbox tensors read on the host, see cbx_read_tensor()
    std::map<std::string, quant_tensor_tensor *> cbx_tensors;
    std::map<std::string, quant_tensor_tensor *> zonos3_spk; // a.spk.*
    // predefined voices, no rows if the voice is named in the prompt (lfm3a)
    std::map<std::string, fusion_mtmd_gen_voice> gen_voices;

    // soprano: Vocos decoder, hidden states -> STFT coefficients
    fusion_mtmd_vocos vocos;

    // cogvlm
    quant_tensor_tensor * mm_post_fc_norm_w = nullptr;
    quant_tensor_tensor * mm_post_fc_norm_b = nullptr;
    quant_tensor_tensor * mm_h_to_4h_w = nullptr;
    quant_tensor_tensor * mm_gate_w = nullptr;
    quant_tensor_tensor * mm_4h_to_h_w = nullptr;
    quant_tensor_tensor * mm_boi = nullptr;
    quant_tensor_tensor * mm_eoi = nullptr;

    // hunyuanvl perceiver
    quant_tensor_tensor * mm_pre_norm_w  = nullptr;
    quant_tensor_tensor * mm_img_begin   = nullptr;
    quant_tensor_tensor * mm_img_end     = nullptr;

    // deepseek ocr sam
    quant_tensor_tensor * patch_embed_proj_w = nullptr;
    quant_tensor_tensor * patch_embed_proj_b = nullptr;
    quant_tensor_tensor * pos_embed          = nullptr;

    quant_tensor_tensor * neck_0_w;
    quant_tensor_tensor * neck_1_w;
    quant_tensor_tensor * neck_1_b;
    quant_tensor_tensor * neck_2_w;
    quant_tensor_tensor * neck_3_w;
    quant_tensor_tensor * neck_3_b;
    quant_tensor_tensor * net_2;
    quant_tensor_tensor * net_3;

    int32_t n_sam_layers = 12; // used by deepseek-ocr sam encoder

    std::vector<fusion_mtmd_layer> sam_layers;

    // nemotron transcribe: speaker expert, Sortformer head, fusion
    std::vector<fusion_mtmd_layer> spk_layers;
    quant_tensor_tensor * spk_inp_proj_w     = nullptr;
    quant_tensor_tensor * spk_pre_ln_w       = nullptr;
    quant_tensor_tensor * spk_pre_ln_b       = nullptr;
    quant_tensor_tensor * spk_post_ln_w      = nullptr;
    quant_tensor_tensor * spk_post_ln_b      = nullptr;
    quant_tensor_tensor * spk_head_proj_w    = nullptr;
    quant_tensor_tensor * spk_head_proj_b    = nullptr;
    quant_tensor_tensor * spk_head_up_w      = nullptr;
    quant_tensor_tensor * spk_head_up_b      = nullptr;
    quant_tensor_tensor * spk_head_fc1_w     = nullptr;
    quant_tensor_tensor * spk_head_fc1_b     = nullptr;
    quant_tensor_tensor * spk_head_fc2_w     = nullptr;
    quant_tensor_tensor * spk_head_fc2_b     = nullptr;
    quant_tensor_tensor * fusion_asr_norm_w  = nullptr;
    quant_tensor_tensor * fusion_asr_norm_b  = nullptr;
    quant_tensor_tensor * fusion_spk_norm_w  = nullptr;
    quant_tensor_tensor * fusion_spk_norm_b  = nullptr;
    quant_tensor_tensor * fusion_spk_kernel  = nullptr;
    std::vector<float> spk_sil_emb;

    // deepseek-ocr-2
    quant_tensor_tensor * resample_query_768 = nullptr;
    quant_tensor_tensor * resample_query_1024 = nullptr;

    // lfm2 audio
    std::array<quant_tensor_tensor *, 7> pre_encode_conv_X_w = {nullptr};
    std::array<quant_tensor_tensor *, 7> pre_encode_conv_X_b = {nullptr};
    quant_tensor_tensor * pre_encode_out_w = nullptr;
    quant_tensor_tensor * pre_encode_out_b = nullptr;

    // gemma4
    quant_tensor_tensor * std_bias = nullptr;
    quant_tensor_tensor * std_scale = nullptr;
    // Gemma4ClippableLinear
    struct clamp_info {
        float inp_max;
        float inp_min;
        float out_max;
        float out_min;
    };
    std::map<std::string, clamp_info> clamp_info_map;

    // gemma4 audio conformer
    std::array<quant_tensor_tensor *, 2> sscp_conv_w = {nullptr};
    std::array<quant_tensor_tensor *, 2> sscp_conv_b = {nullptr};
    std::array<quant_tensor_tensor *, 2> sscp_norm_w = {nullptr};
    quant_tensor_tensor * sscp_inp_proj_w = nullptr;
    quant_tensor_tensor * sscp_inp_proj_b = nullptr;
    quant_tensor_tensor * audio_out_proj_w = nullptr;
    quant_tensor_tensor * audio_out_proj_b = nullptr;

    // granite_speech encoder
    quant_tensor_tensor * inp_proj_w    = nullptr;
    quant_tensor_tensor * inp_proj_b    = nullptr;
    quant_tensor_tensor * ctc_out_w     = nullptr;
    quant_tensor_tensor * ctc_out_b     = nullptr;
    quant_tensor_tensor * ctc_out_mid_w = nullptr;
    quant_tensor_tensor * ctc_out_mid_b = nullptr;
    // qformer projector(s)
    std::vector<qf_block> qf_proj_blocks;

    bool audio_has_avgpool() const {
        return proj_type == FUSION_MTMD_PROJECTOR_TYPE_QWEN2A
            || proj_type == FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO
            || proj_type == FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO;
    }

    bool audio_has_stack_frames() const {
        return proj_type == FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX
            || proj_type == FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL
            || proj_type == FUSION_MTMD_PROJECTOR_TYPE_MERALION;
    }

    // this should be equal to the embedding dimension of the text model
    int n_mmproj_embd() const;

    int n_output_tokens(const fusion_mtmd_image_f32 * img) const;

    // for M-RoPE, this will be the number of token positions in X and Y directions
    // for other models, X will be the total number of tokens and Y will be 1
    int n_output_tokens_x(const fusion_mtmd_image_f32 * img) const;
    int n_output_tokens_y(const fusion_mtmd_image_f32 * img) const;

    // max number of output tokens per image, -1 if not dynamic size
    int image_max_tokens() const;

    // NOT-IMPLEMENTED-TRACKED[E-046]: with fusion_mtmd_batch, frame merging
    // (this: 2 for qwen-vl video) and chunk batching are distinct concerns
    // sharing this helper; splitting them needs the batch-API merge-frame
    // entry point first (see impl).
    int n_temporal_merge() const;

    // read a chatterbox tensor by name as F32, returns the element count (0 if not found), out may be null to query the size
    size_t cbx_read_tensor(const char * name, float * out, size_t n_max) const;
};

struct fusion_mtmd_model_params {
    // custom value provided by user, -1 if not set
    int32_t image_min_tokens = -1;
    int32_t image_max_tokens = -1;
    bool no_alloc = false; // only create the tensors, do not read their data
    fusion_mtmd_progress_callback progress_callback = nullptr;
    void * progress_callback_user_data = nullptr;
};

// the modalities of an mmproj file, a missing one is nullptr
struct fusion_mtmd_models {
    std::unique_ptr<fusion_mtmd_model> v;
    std::unique_ptr<fusion_mtmd_model> a;
    std::unique_ptr<fusion_mtmd_model> gen_a;
};

// the weights are allocated in buft, throws on error
fusion_mtmd_models fusion_mtmd_model_load(const char * fname, const fusion_mtmd_model_params & params, quant_tensor_backend_buffer_type_t buft);

struct fusion_mtmd_model_caps {
    bool has_vision;
    bool has_audio;
    bool has_gen_audio;
};

// read the modalities of an mmproj file without loading its tensors
fusion_mtmd_model_caps fusion_mtmd_model_get_caps(const char * fname);
