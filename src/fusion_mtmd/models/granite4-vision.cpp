/*
 * Ported from tools/mtmd/models/granite4-vision.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"
#include "../fusion_mtmd_impl.h"
#include "../fusion_mtmd_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

/*
 * Granite Vision 4.1 vision graph
 *
 *   Stage 1a: SigLIP vision tower (N layers, post-norm)
 *   Stage 1b: WindowQFormer blocks (deepstack + spatial)
 *   Stage 1c: Concatenate and pack outputs
 *   Stage 1d: Assemble the anyres tiles into one token sequence
 */

// ---------------------------------------------------------------------------
// Member method implementations
// ---------------------------------------------------------------------------

// split the stacked tiles into the batch axis, then run the usual patch embedding
quant_tensor_tensor * fusion_mtmd_graph_granite4_vision::build_tile_inp() {
    quant_tensor_tensor * inp_raw = build_inp_raw();

    if (n_tiles > 1) {
        const int px = img.nx();
        inp_raw = quant_tensor_reshape_4d(ctx0, inp_raw, px * px, n_tiles, 3, 1);
        inp_raw = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, inp_raw, 0, 2, 1, 3));
        inp_raw = quant_tensor_reshape_4d(ctx0, inp_raw, px, px, 3, n_tiles);
    }

    quant_tensor_tensor * inp = quant_tensor_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = quant_tensor_reshape_3d(ctx0, inp, tile_side * tile_side, n_embd, n_tiles);
    inp = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, inp));
    if (model.patch_bias) {
        inp = quant_tensor_add(ctx0, inp, model.patch_bias);
    }
    return inp;
}

quant_tensor_tensor * fusion_mtmd_graph_granite4_vision::gather(
        quant_tensor_tensor * src,
        const std::string & name,
        int idx_len) {
    // one index row per tile, all rows hold the same permutation
    quant_tensor_tensor * idx = quant_tensor_new_tensor_2d(ctx0, QUANT_TENSOR_TYPE_I32, idx_len, n_tiles);
    quant_tensor_set_name(idx, name.c_str());
    quant_tensor_set_input(idx);
    return quant_tensor_get_rows(ctx0, src, idx);
}

quant_tensor_tensor * fusion_mtmd_graph_granite4_vision::interp_down(
        quant_tensor_tensor * src,
        int side,
        int new_side) {
    const int n_embd = src->ne[0];
    quant_tensor_tensor * t = quant_tensor_reshape_4d(ctx0, src, n_embd, side, side, n_tiles);
    t = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, t, 2, 0, 1, 3));
    // fold the tile axis into the channel axis, quant_tensor_pool_2d only pools the first two axes
    t = quant_tensor_reshape_3d(ctx0, t, side, side, n_embd * n_tiles);
    const int kernel = side / new_side;
    t = quant_tensor_pool_2d(ctx0, t, QUANT_TENSOR_OP_POOL_AVG, kernel, kernel, kernel, kernel, 0, 0);
    t = quant_tensor_reshape_4d(ctx0, t, new_side, new_side, n_embd, n_tiles);
    t = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, t, 1, 2, 0, 3));
    return quant_tensor_reshape_3d(ctx0, t, n_embd, new_side * new_side, n_tiles);
}

// ---------------------------------------------------------------------------
// build_block - WindowQFormer block implementation
// ---------------------------------------------------------------------------

quant_tensor_tensor * fusion_mtmd_graph_granite4_vision::build_block(
        const qf_block & blk,
        quant_tensor_tensor * h,
        int bid,
        int spatial_offset,
        int image_side,
        int window_side,
        int query_side,
        float qformer_eps) {

    const int n_embd = h->ne[0];
    QUANT_TENSOR_ASSERT(h->ne[1] == image_side * image_side);
    const int n = image_side / window_side;
    const int new_side = n * query_side;
    const int n_windows = n * n;
    const int n_win_all = n_windows * n_tiles; // windows of every tile, batched together
    const int enc_len = window_side * window_side;
    const int query_len = query_side * query_side;

    auto cbx = [&](quant_tensor_tensor * & t, const char * step) {
        const std::string name = "g4v_blk" + std::to_string(bid) + "_" + step;
        quant_tensor_set_name(t, name.c_str());
    };

    // 1. Top-level LN
    cbx(h, "inp");
    quant_tensor_tensor * x = build_norm(h, blk.qf_proj_norm_w, blk.qf_proj_norm_b, NORM_TYPE_NORMAL, eps, bid);
    cbx(x, "norm");

    // 2. enc = _win(x, image_side, window_side)
    quant_tensor_tensor * enc;
    {
        quant_tensor_tensor * enc_flat = gather(x,
            "g4v_blk" + std::to_string(bid) + "_win_idx",
            image_side * image_side);
        enc = quant_tensor_reshape_3d(ctx0, enc_flat, n_embd, enc_len, n_win_all);
    }
    cbx(enc, "enc");

    // 3. downsampled = downsampler(x)
    quant_tensor_tensor * d;
    (void) spatial_offset;
    if (spatial_offset >= 0) {
        d = gather(x,
            "g4v_blk" + std::to_string(bid) + "_spatial_idx",
            new_side * new_side);
    } else {
        d = interp_down(x, image_side, new_side);
    }
    cbx(d, "downsampled");

    // 4. query_embeds = query + _win(d, new_side, query_side)
    quant_tensor_tensor * q_in;
    {
        quant_tensor_tensor * dw_flat = gather(d,
            "g4v_blk" + std::to_string(bid) + "_qwin_idx",
            new_side * new_side);
        quant_tensor_tensor * dw = quant_tensor_reshape_3d(ctx0, dw_flat, n_embd, query_len, n_win_all);
        q_in = quant_tensor_add(ctx0, dw, blk.qf_proj_query);
    }
    cbx(q_in, "query_embeds");

    // 5. encoder_embeds = enc + image_positions → (C, enc_len, n_windows)
    quant_tensor_tensor * e_in = quant_tensor_add(ctx0, enc, blk.qf_proj_img_pos);
    cbx(e_in, "encoder_embeds");

    // 6. Qformer forward.
    quant_tensor_tensor * q = build_norm(q_in, blk.qf_proj_post_norm_w, blk.qf_proj_post_norm_b, NORM_TYPE_NORMAL, qformer_eps, bid);

    // Helper for linear projections with window batching
    auto linear = [&](quant_tensor_tensor * x, quant_tensor_tensor * w, quant_tensor_tensor * b) -> quant_tensor_tensor * {
        quant_tensor_tensor * t = quant_tensor_reshape_2d(ctx0, x, x->ne[0], x->ne[1] * x->ne[2]);
        t = build_mm(w, t);
        if (b) t = quant_tensor_add(ctx0, t, b);
        return t;
    };

    // Get the single QFormer layer
    QUANT_TENSOR_ASSERT(blk.qf_proj_layers.size() == 1);
    const auto & pl = blk.qf_proj_layers[0];

    // 6a. Self-attention
    quant_tensor_tensor * sa_out;
    {
        const int d_h = 64;
        const int n_head = n_embd / d_h;
        const int nq = q->ne[1];
        const float scale = 1.0f / std::sqrt((float) d_h);

        quant_tensor_tensor * Q = linear(q, pl.q_w, pl.q_b);
        quant_tensor_tensor * K = linear(q, pl.k_w, pl.k_b);
        quant_tensor_tensor * V = linear(q, pl.v_w, pl.v_b);

        Q = quant_tensor_reshape_4d(ctx0, Q, d_h, n_head, nq, n_win_all);
        K = quant_tensor_reshape_4d(ctx0, K, d_h, n_head, nq, n_win_all);
        V = quant_tensor_reshape_4d(ctx0, V, d_h, n_head, nq, n_win_all);

        sa_out = build_attn(pl.o_w, pl.o_b, Q, K, V, nullptr, scale, bid);
        sa_out = quant_tensor_reshape_3d(ctx0, sa_out, n_embd, nq, n_win_all);

        sa_out = quant_tensor_add(ctx0, sa_out, q);
        sa_out = build_norm(sa_out, pl.ln_1_w, pl.ln_1_b,
                            NORM_TYPE_NORMAL, qformer_eps, bid);
    }
    cbx(sa_out, "sa_out");

    // 6b. Cross-attention
    quant_tensor_tensor * ca_out;
    {
        const int d_h = 64;
        const int n_head = n_embd / d_h;
        const int nq = sa_out->ne[1];
        const int nkv = e_in->ne[1];
        const float scale = 1.0f / std::sqrt((float) d_h);

        quant_tensor_tensor * Q = linear(sa_out, pl.cross_attn_q_w, pl.cross_attn_q_b);
        quant_tensor_tensor * K = linear(e_in, pl.cross_attn_k_w, pl.cross_attn_k_b);
        quant_tensor_tensor * V = linear(e_in, pl.cross_attn_v_w, pl.cross_attn_v_b);

        Q = quant_tensor_reshape_4d(ctx0, Q, d_h, n_head, nq, n_win_all);
        K = quant_tensor_reshape_4d(ctx0, K, d_h, n_head, nkv, n_win_all);
        V = quant_tensor_reshape_4d(ctx0, V, d_h, n_head, nkv, n_win_all);

        ca_out = build_attn(pl.cross_attn_o_w, pl.cross_attn_o_b,
                            Q, K, V, nullptr, scale, bid);
        ca_out = quant_tensor_reshape_3d(ctx0, ca_out, n_embd, nq, n_win_all);

        ca_out = quant_tensor_add(ctx0, ca_out, sa_out);
        ca_out = build_norm(ca_out, pl.cross_attn_norm_w, pl.cross_attn_norm_b,
                            NORM_TYPE_NORMAL, qformer_eps, bid);
    }
    cbx(ca_out, "ca_out");

    // 6c. FFN
    quant_tensor_tensor * ffn;
    {
        quant_tensor_tensor * t = quant_tensor_reshape_2d(ctx0, ca_out, n_embd, query_len * n_win_all);
        t = build_mm(pl.ff_up_w, t);
        if (pl.ff_up_b) t = quant_tensor_add(ctx0, t, pl.ff_up_b);
        t = quant_tensor_gelu_erf(ctx0, t);
        t = build_mm(pl.ff_down_w, t);
        if (pl.ff_down_b) t = quant_tensor_add(ctx0, t, pl.ff_down_b);
        t = quant_tensor_reshape_3d(ctx0, t, n_embd, query_len, n_win_all);
        ffn = quant_tensor_add(ctx0, t, ca_out);
        ffn = build_norm(ffn, pl.ln_2_w, pl.ln_2_b, NORM_TYPE_NORMAL, qformer_eps, bid);
    }
    cbx(ffn, "qformer_out");

    // 7. _unwin back to raster
    quant_tensor_tensor * unwinned;
    {
        quant_tensor_tensor * flat = quant_tensor_reshape_3d(ctx0, ffn, n_embd, query_len * n_windows, n_tiles);
        unwinned = gather(flat,
            "g4v_blk" + std::to_string(bid) + "_unwin_idx",
            new_side * new_side);
    }
    cbx(unwinned, "unwin");

    // 8. out_linear
    quant_tensor_tensor * out = build_mm(blk.qf_proj_linear_w, unwinned);
    if (blk.qf_proj_linear_b) out = quant_tensor_add(ctx0, out, blk.qf_proj_linear_b);
    cbx(out, "out");

    return out;
}

// ---------------------------------------------------------------------------
// build() - top-level graph
// ---------------------------------------------------------------------------

// Build the K-tiled, base-scaled newline row tensor.
// Shape: (n_mmproj_embd, 1)
quant_tensor_tensor * fusion_mtmd_graph_granite4_vision::build_newline_row(quant_tensor_context * ctx0) {
    const int K = (int) model.qf_proj_blocks.size();
    QUANT_TENSOR_ASSERT(K > 0);
    QUANT_TENSOR_ASSERT(n_mmproj_embd % K == 0);
    const int projection_dim = n_mmproj_embd / K;
    QUANT_TENSOR_ASSERT(model.image_newline != nullptr);
    QUANT_TENSOR_ASSERT(quant_tensor_nelements(model.image_newline) == projection_dim);

    // Build newline_row[k*projection_dim + d] = nl[d] * (k == 0 ? base : 1.0)
    quant_tensor_tensor * nl = model.image_newline; // (projection_dim,)
    quant_tensor_tensor * nl_first_2d = quant_tensor_reshape_2d(ctx0, nl, projection_dim, 1);
    quant_tensor_tensor * nl_row_2d;
    if (K == 1) {
        nl_row_2d = nl_first_2d;
    } else {
        quant_tensor_tensor * nl_2d = quant_tensor_reshape_2d(ctx0, nl, projection_dim, 1);
        quant_tensor_tensor * rest_template = quant_tensor_new_tensor_2d(
            ctx0, QUANT_TENSOR_TYPE_F32, projection_dim, K - 1);
        quant_tensor_tensor * nl_rest = quant_tensor_repeat(ctx0, nl_2d, rest_template);
        nl_row_2d = quant_tensor_concat(ctx0, nl_first_2d, nl_rest, 1); // (projection_dim, K)
    }
    nl_row_2d = quant_tensor_cont(ctx0, nl_row_2d);
    return quant_tensor_reshape_2d(ctx0, nl_row_2d, n_mmproj_embd, 1);
}

// Assemble [overview, tile(0,0), tile(0,1), ...] into one token sequence:
// the overview tokens first, then the tile grid read in raster order with one newline per row.
// ref: https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/llava_next/modeling_llava_next.py#L266
quant_tensor_tensor * fusion_mtmd_graph_granite4_vision::build_anyres_assembly(quant_tensor_tensor * cur, int out_side) {
    const int n_dim  = cur->ne[0];
    const int grid_x = anyres.grid_x;
    const int grid_y = anyres.grid_y;
    const int cur_w  = grid_x * out_side;
    const int cur_h  = grid_y * out_side;
    QUANT_TENSOR_ASSERT(cur->ne[1] == out_side * out_side);
    QUANT_TENSOR_ASSERT(cur->ne[2] == 1 + grid_x * grid_y);

    quant_tensor_tensor * base = quant_tensor_view_2d(ctx0, cur, n_dim, out_side * out_side, cur->nb[1], 0);

    quant_tensor_tensor * tiles = quant_tensor_view_3d(ctx0, cur, n_dim, out_side * out_side, grid_x * grid_y,
                                       cur->nb[1], cur->nb[2], cur->nb[2]);

    // (n_dim*out_side, out_side, grid_x, grid_y) -> interleave the tiles of a grid row
    tiles = quant_tensor_reshape_4d(ctx0, tiles, n_dim * out_side, out_side, grid_x, grid_y);
    tiles = quant_tensor_cont(ctx0, quant_tensor_permute(ctx0, tiles, 0, 2, 1, 3));
    tiles = quant_tensor_reshape_3d(ctx0, tiles, n_dim, cur_w, cur_h);

    // drop the tokens that only cover the padding added when resizing to the grid
    int off_x, off_y, w, h;
    fusion_mtmd_anyres_unpad(cur_w, cur_h, anyres.orig_nx, anyres.orig_ny, off_x, off_y, w, h);
    if (w != cur_w || h != cur_h) {
        tiles = quant_tensor_cont(ctx0, quant_tensor_view_3d(ctx0, tiles, n_dim, w, h,
                                             tiles->nb[1], tiles->nb[2],
                                             off_x * tiles->nb[1] + off_y * tiles->nb[2]));
    }

    quant_tensor_tensor * nl = quant_tensor_repeat_4d(ctx0, build_newline_row(ctx0), n_dim, 1, h, 1);
    tiles = quant_tensor_concat(ctx0, tiles, nl, 1);
    tiles = quant_tensor_reshape_2d(ctx0, tiles, n_dim, (w + 1) * h);

    return quant_tensor_concat(ctx0, base, tiles, 1);
}

quant_tensor_cgraph * fusion_mtmd_graph_granite4_vision::build() {
    QUANT_TENSOR_ASSERT(model.patch_embeddings_0 != nullptr);
    QUANT_TENSOR_ASSERT(model.position_embeddings != nullptr);
    QUANT_TENSOR_ASSERT(model.class_embedding == nullptr);
    QUANT_TENSOR_ASSERT(!model.qf_proj_blocks.empty());

    // --- Stage 1a: SigLIP encoder producing intermediate hidden states ---
    quant_tensor_tensor * inp = build_tile_inp();
    inp = quant_tensor_add(ctx0, inp, model.position_embeddings);
    cb(inp, "pos_embed", -1);

    const int tile_n_patches = tile_side * tile_side;

    quant_tensor_tensor * inpL = inp;
    std::vector<quant_tensor_tensor *> layer_outs(n_layer, nullptr);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        quant_tensor_tensor * cur = inpL;

        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);

        // Self-attention
        quant_tensor_tensor * Qcur = build_mm(layer.q_w, cur);
        if (layer.q_b) Qcur = quant_tensor_add(ctx0, Qcur, layer.q_b);
        quant_tensor_tensor * Kcur = build_mm(layer.k_w, cur);
        if (layer.k_b) Kcur = quant_tensor_add(ctx0, Kcur, layer.k_b);
        quant_tensor_tensor * Vcur = build_mm(layer.v_w, cur);
        if (layer.v_b) Vcur = quant_tensor_add(ctx0, Vcur, layer.v_b);

        Qcur = quant_tensor_reshape_4d(ctx0, Qcur, d_head, n_head, tile_n_patches, n_tiles);
        Kcur = quant_tensor_reshape_4d(ctx0, Kcur, d_head, n_head, tile_n_patches, n_tiles);
        Vcur = quant_tensor_reshape_4d(ctx0, Vcur, d_head, n_head, tile_n_patches, n_tiles);

        cur = build_attn(layer.o_w, layer.o_b,
                         Qcur, Kcur, Vcur, nullptr, kq_scale, il);
        cur = quant_tensor_reshape_3d(ctx0, cur, n_embd, tile_n_patches, n_tiles);

        cur = quant_tensor_add(ctx0, cur, inpL);
        inpL = cur;

        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
        cur = build_ffn(cur,
                        layer.ff_up_w, layer.ff_up_b,
                        layer.ff_gate_w, layer.ff_gate_b,
                        layer.ff_down_w, layer.ff_down_b,
                        hparams.ffn_op, il);
        cur = quant_tensor_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);
        layer_outs[il] = cur;
        inpL = cur;
    }

    // --- Stage 1b/1c: WindowQFormer blocks ---
    const int projector_count = hparams.feature_layers.size();
    const float qformer_eps = 1e-12f;

    quant_tensor_tensor * mmproj = nullptr;
    for (int bid = 0; bid < projector_count; ++bid) {
        const auto & blk = model.qf_proj_blocks[bid];

        int vlayer = hparams.feature_layers[bid];
        QUANT_TENSOR_ASSERT(vlayer >= 0 && vlayer < n_layer);
        quant_tensor_tensor * h = layer_outs[vlayer];

        quant_tensor_tensor * stream = build_block(
            blk, h, bid,
            hparams.proj_spatial_offsets[bid],
            tile_side,
            hparams.downsample_window_side,
            hparams.downsample_query_side,
            qformer_eps);
        cb(stream, (std::string("proj_") + std::to_string(bid) + std::string("_v_out")).c_str(), vlayer);
        mmproj = mmproj ? quant_tensor_concat(ctx0, mmproj, stream, 0) : stream;
    }

    // --- Stage 1d: assemble the tiles and weave in the newline tokens ---
    if (anyres.is_tiled()) {
        const int out_side = tile_side / hparams.downsample_window_side * hparams.downsample_query_side;
        mmproj = build_anyres_assembly(mmproj, out_side);
        quant_tensor_set_name(mmproj, "g4v_mmproj_out_anyres");
    } else {
        quant_tensor_set_name(mmproj, "g4v_mmproj_out");
    }
    quant_tensor_build_forward_expand(gf, mmproj);

    return gf;
}
