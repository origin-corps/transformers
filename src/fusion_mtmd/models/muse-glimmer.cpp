/*
 * Ported from tools/mtmd/models/muse-glimmer.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// MuseGlimmer vision encoder: 50-layer ViT with 2D RoPE, sparse block-diagonal
// window attention (every 4th + last layer global), pixel-shuffle downsample, then
// adapter MLP + LLM's vision_projection.
//
// Several quantities are precomputed on host and fed as named graph inputs (filled in
// fusion_mtmd-subcontext.cpp set_input, FUSION_MTMD_PROJECTOR_TYPE_MUSE_GLIMMER branch):
//   muse_glimmer_pos_w/_h [n_tok] i32         : 1-indexed RoPE positions (sparse-permuted order)
//   muse_glimmer_sp_perm  [n_tok] i32         : window grouping permutation (applied after ln_pre)
//   muse_glimmer_inv_perm [n_tok] i32         : inverse of sp_perm (applied after blocks)
//   muse_glimmer_ds_perm  [n_tok] i32         : pixel-shuffle gather (original order)
//   attn_mask             [n_tok, n_tok] f32 (f16 with flash attn) : block-diagonal window mask (sparse layers)
quant_tensor_cgraph * fusion_mtmd_graph_muse_glimmer::build() {
    const int ds = hparams.n_merge;              // downsample factor (2)
    const int sf = hparams.muse_glimmer_sparse_factor;   // 4
    const int n_tok     = n_patches;
    const int n_out     = (n_patches_x / ds) * (n_patches_y / ds);
    const float rope_base = hparams.rope_theta;  // 10000

    auto inp_i32 = [&](const char * name, int64_t n) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_I32, n);
        quant_tensor_set_name(t, name);
        quant_tensor_set_input(t);
        return t;
    };

    quant_tensor_tensor * pos_w    = inp_i32("muse_glimmer_pos_w",    n_tok);
    quant_tensor_tensor * pos_h    = inp_i32("muse_glimmer_pos_h",    n_tok);
    quant_tensor_tensor * sp_perm  = inp_i32("muse_glimmer_sp_perm",  n_tok);
    quant_tensor_tensor * inv_perm = inp_i32("muse_glimmer_inv_perm", n_tok);
    quant_tensor_tensor * ds_perm  = inp_i32("muse_glimmer_ds_perm",  n_tok);

    quant_tensor_tensor * sp_mask = build_inp_attn_mask(n_tok, n_tok);

    // patchify via build_inp (conv2d over raw pixels) + bilinear-resized learned pos-emb
    // pos-emb grid is resized with height and width swapped, to match the trainer reference
    const int n_per_side = (int) std::sqrt(model.position_embeddings->ne[1]);
    quant_tensor_tensor * pos_embd = quant_tensor_reshape_3d(ctx0, model.position_embeddings, n_embd, n_per_side, n_per_side);
    pos_embd = quant_tensor_permute(ctx0, pos_embd, 2, 0, 1, 3);
    pos_embd = quant_tensor_interpolate(ctx0, pos_embd, n_patches_y, n_patches_x, n_embd, 1, QUANT_TENSOR_SCALE_MODE_BILINEAR);
    pos_embd = quant_tensor_permute(ctx0, pos_embd, 1, 2, 0, 3);
    pos_embd = quant_tensor_cont_2d(ctx0, pos_embd, n_embd, n_tok);

    quant_tensor_tensor * x = build_inp();                                                     // [n_embd, n_tok, 1]
    x = quant_tensor_add(ctx0, x, pos_embd);
    cb(x, "after_posemb", -1);

    // group patches into pgrid x pgrid windows (sparse attention order)
    x = quant_tensor_get_rows(ctx0, x, sp_perm);
    cb(x, "after_sp_perm", -1);

    // per-layer mask: sparse layers get sp_mask, global layers (every sf-th and last) get none
    std::vector<quant_tensor_tensor *> attn_mask_layers(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const bool is_global = (il == n_layer - 1) || ((il + 1) % sf == 0);
        attn_mask_layers[il] = is_global ? nullptr : sp_mask;
    }

    // 2D RoPE: first half of head_dim uses width pos, second half uses height pos
    auto add_pos = [&](quant_tensor_tensor * cur, const fusion_mtmd_layer &) {
        return build_rope_2d(ctx0, cur, pos_w, pos_h, rope_base, false);
    };

    build_vit_opts opts;
    opts.attn_mask_layers = std::move(attn_mask_layers);

    // pre_ln, per-layer transformer, post_ln (all inside build_vit); reference uses exact (erf) GELU
    x = build_vit(x, n_tok, NORM_TYPE_NORMAL, FFN_GELU_ERF, nullptr, add_pos, opts);

    // un-permute back to original grid order
    x = quant_tensor_get_rows(ctx0, x, inv_perm);
    cb(x, "after_inv_perm", -1);

    // pixel-shuffle downsample: gather f*f spatial neighbors then concat channel-outer.
    // out[c*(ds*ds)+s, o] = x[ds_perm gathered][o*(ds*ds)+s, c]
    x = quant_tensor_get_rows(ctx0, x, ds_perm);                 // [n_embd, n_tok], grouped
    x = quant_tensor_reshape_3d(ctx0, x, n_embd, ds * ds, n_out);// [c, s, o]
    x = quant_tensor_permute(ctx0, x, 1, 0, 2, 3);               // [s, c, o]
    x = quant_tensor_cont(ctx0, x);
    x = quant_tensor_reshape_2d(ctx0, x, n_embd * ds * ds, n_out); // [6144, n_out]
    cb(x, "encoder_out", -1);

    // adapter (6144->4096->4096, exact GELU each) + LLM vision_projection (4096->6656)
    x = build_mm(model.mm_0_w, x);
    x = quant_tensor_gelu_erf(ctx0, x);
    x = build_mm(model.mm_1_w, x);
    x = quant_tensor_gelu_erf(ctx0, x);
    x = build_mm(model.mm_2_w, x);                       // [6656, n_out]
    cb(x, "projected", -1);

    quant_tensor_build_forward_expand(gf, x);
    return gf;
}
