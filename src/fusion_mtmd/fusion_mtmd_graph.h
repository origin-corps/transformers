/*
 * Ported from tools/mtmd/mtmd-graph.h @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#pragma once

#include "quant_tensor.h"
#include "quant_tensor_cpp.h"
#include "fusion_mtmd_subcontext.h"
#include "fusion_mtmd_impl.h"
#include "fusion_mtmd_model.h"

#include <vector>
#include <functional>

#define DEFAULT_INTERPOLATION_MODE (static_cast<uint32_t>(QUANT_TENSOR_SCALE_MODE_BILINEAR) | static_cast<uint32_t>(QUANT_TENSOR_SCALE_FLAG_ANTIALIAS))

struct build_vit_opts {
    // single attention-mask source for all layers: returns the mask for
    // layer il (nullptr = no mask)
    std::function<quant_tensor_tensor * (int il)> attn_mask_for_layer;

    // hook at layer output embeddings
    std::function<void(quant_tensor_tensor * cur, int il)> callback_layer_out = nullptr;

    // whether to skip the automatic post-layernorm (model.post_ln_w) applied at the end
    bool skip_post_ln = false;
};

struct fusion_mtmd_graph {
    const fusion_mtmd_model & model;
    const fusion_mtmd_hparams & hparams;
    fusion_mtmd_projector_type proj_type;

    const fusion_mtmd_image_f32 & img; // for backward compat
    const fusion_mtmd_image_f32_batch * img_batch = nullptr;

    const int patch_size;
    const int n_patches_x;
    const int n_patches_y;
    const int n_patches;
    const int n_embd;
    const int n_head;
    const int n_head_kv;
    const int d_head;
    const int n_layer;
    const int n_mmproj_embd;
    const float eps;
    float kq_scale; // from hparams.kq_scale (0 = derived 1/sqrt(d_head))
    const fusion_mtmd_flash_attn_type flash_attn_type;

    // NOT-IMPLEMENTED-TRACKED[E-034]: n_batch semantics for merged video
    // frames need the E-031 graph-level work; currently entry count.
    int n_batch = 1;

    quant_tensor_context_ptr ctx0_ptr;
    quant_tensor_context * ctx0;
    quant_tensor_cgraph * gf;

    fusion_mtmd_graph(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32 & img);

    // build sub-graph, reuse buf from parent
    fusion_mtmd_graph(const fusion_mtmd_graph & parent);

    virtual ~fusion_mtmd_graph() = default;
    virtual quant_tensor_cgraph * build() = 0;

    // wrapper around quant_tensor_mul_mat, allow hooking (e.g. LoRA, clamping) depending on the model
    // tensor w should be the weight matrix, and tensor x should be the input
    virtual quant_tensor_tensor * build_mm(quant_tensor_tensor * w, quant_tensor_tensor * x) const;
    // build_mm with optional bias: build_mm(w, x) followed by adding b (when non-null)
    virtual quant_tensor_tensor * build_mm(quant_tensor_tensor * w, quant_tensor_tensor * b, quant_tensor_tensor * x) const;

    virtual bool support_batch() const {
        return false;
    }

    //
    // utility functions
    //
    void cb(quant_tensor_tensor * cur0, const char * name, int il) const;

    const fusion_mtmd_image_f32 & get_img(size_t idx) const {
        QUANT_TENSOR_ASSERT(img_batch);
        QUANT_TENSOR_ASSERT(idx < img_batch->entries.size());
        return img_batch->entries[idx];
    }

    // siglip2 naflex
    quant_tensor_tensor * resize_position_embeddings(uint32_t interpolation_mode = DEFAULT_INTERPOLATION_MODE);

    // build vision transformer (ViT) cgraph
    // this function should cover most of the models
    // if your model has specific features, you should probably duplicate this function
    quant_tensor_tensor * build_vit(
                quant_tensor_tensor * inp,
                int64_t n_pos,
                norm_type norm_t,
                ffn_op_type ffn_t,
                quant_tensor_tensor * learned_pos_embd,
                std::function<quant_tensor_tensor *(quant_tensor_tensor *, const fusion_mtmd_layer &)> add_pos,
                const build_vit_opts & opts = {});

    // build the input after conv2d (inp_raw --> patches)
    // returns tensor with shape [n_embd, n_patches]
    quant_tensor_tensor * build_inp();

    quant_tensor_tensor * build_inp_raw(int channels = 3);

    // qwen-vl style temporal merge, handles n_batch == 1 (image) or n_batch == 2 (2 video frames)
    // requires patch_embeddings_0 and patch_embeddings_1; returns tensor with shape [w, h, n_embd, 1]
    quant_tensor_tensor * build_inp_temporal_merge();

    // f16 if flash attn is enabled, set it with set_input_attn_mask()
    // idx is only needed when the graph has more than one mask
    quant_tensor_tensor * build_inp_attn_mask(int64_t n_kv, int64_t n_q, int idx = 0);

    quant_tensor_tensor * build_norm(
            quant_tensor_tensor * cur,
            quant_tensor_tensor * mw,
            quant_tensor_tensor * mb,
            norm_type type,
            float norm_eps,
            int il) const;

    quant_tensor_tensor * build_ffn(
            quant_tensor_tensor * cur,
            quant_tensor_tensor * up,
            quant_tensor_tensor * up_b,
            quant_tensor_tensor * gate,
            quant_tensor_tensor * gate_b,
            quant_tensor_tensor * down,
            quant_tensor_tensor * down_b,
            ffn_op_type type_op,
            int il) const;

    quant_tensor_tensor * build_moe_ffn(
            quant_tensor_tensor * cur,
            const fusion_mtmd_layer & layer,
            ffn_op_type type_op,
            int il) const;

    quant_tensor_tensor * build_attn(
            quant_tensor_tensor * wo,
            quant_tensor_tensor * wo_b,
            quant_tensor_tensor * q_cur,
            quant_tensor_tensor * k_cur,
            quant_tensor_tensor * v_cur,
            quant_tensor_tensor * kq_mask,
            float kq_scale,
            int il,
            quant_tensor_tensor * sinks = nullptr) const;

    // implementation of the 2D RoPE using two quant_tensor_rope_ext calls
    //
    // unlike QUANT_TENSOR_ROPE_TYPE_VISION which forces NEOX ordering, this rotates adjacent pairs (normal ordering)
    //
    // example:
    //  given a single head with size = 8 --> [00000000]
    //  dims [0, 4) rotate with pos_a, dims [4, 8) rotate with pos_b --> [aaaabbbb]
    //  interleave_freq = false --> both halves use the same inv_freq set (like QUANT_TENSOR_ROPE_TYPE_VISION)
    //  interleave_freq = true  --> first half uses even inv_freq, second half uses odd inv_freq (used by pixtral)
    quant_tensor_tensor * build_rope_2d(
        quant_tensor_context * ctx0,
        quant_tensor_tensor * cur,
        quant_tensor_tensor * pos_a, // first half
        quant_tensor_tensor * pos_b, // second half
        const float freq_base,
        const bool interleave_freq
    );

    // aka pixel_shuffle / pixel_unshuffle / patch_merger (Kimi-VL)
    // support dynamic resolution
    quant_tensor_tensor * build_patch_merge_permute(quant_tensor_tensor * cur, int scale_factor);

    // Generic function to stack frames for audio processing
    // Abstracts out the StackAudioFrames logic used by ultravox
    quant_tensor_tensor * build_stack(quant_tensor_tensor * cur, int32_t stack_factor, int32_t n_embed);

    // append the separators of img.suffix_type after the image tokens
    quant_tensor_tensor * build_suffix(quant_tensor_tensor * cur);
};

static inline std::string get_attn_mask_name(int idx) {
    return idx == 0 ? "attn_mask" : "attn_mask_" + std::to_string(idx);
}

// create the graph builder of the subcontext's projector, params is only needed by encode()
std::unique_ptr<fusion_mtmd_graph> fusion_mtmd_get_graph_builder(fusion_mtmd_subcontext * ctx, const fusion_mtmd_image_f32_batch & imgs,
                                                   const fusion_mtmd_subctx_encode_params * params = nullptr);
