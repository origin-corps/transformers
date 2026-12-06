/*
 * Ported from tools/mtmd/models/chatterbox-spkenc.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843 (MIT; see THIRD_PARTY_NOTICES.md).
 * Fusion changes: Fusion file/symbol naming (fusion_mtmd_* public API,
 * quant_tensor_* tensor API, fusion_mtmd_text_* text-model glue),
 * C++20. Wire strings preserved byte-identical (clip.* GGUF keys,
 * tensor names, projector name strings).
 */
#include "fusion_mtmd_models.h"

// Chatterbox speaker encoder: CAMPPlus x-vector on kaldi fbank features, see s3gen/xvector.py

static constexpr float bn_eps = 1e-5f;

// per-channel batchnorm on x [C, T], w/b are null on the affine=False variant
quant_tensor_tensor * fusion_mtmd_graph_chatterbox_spkenc::bn1d(const fusion_mtmd_chatterbox::bn & n, quant_tensor_tensor * x) {
    quant_tensor_tensor * sd = quant_tensor_sqrt(ctx0, quant_tensor_scale_bias(ctx0, n.var, 1.0f, bn_eps));
    if (!n.w) {
        return quant_tensor_div(ctx0, quant_tensor_sub(ctx0, x, n.mean), sd);
    }
    quant_tensor_tensor * a     = quant_tensor_div(ctx0, n.w, sd);
    quant_tensor_tensor * shift = quant_tensor_sub(ctx0, n.b, quant_tensor_mul(ctx0, n.mean, a));
    return quant_tensor_add(ctx0, quant_tensor_mul(ctx0, x, a), shift);
}

// batchnorm on a conv2d activation [W=T, H=F, C, 1], stats on ne2
static quant_tensor_tensor * cbx_bn2d(quant_tensor_context * ctx0, const fusion_mtmd_chatterbox::bn & n, quant_tensor_tensor * x) {
    const int C = (int) x->ne[2];
    quant_tensor_tensor * mean = quant_tensor_reshape_4d(ctx0, n.mean, 1, 1, C, 1);
    quant_tensor_tensor * var  = quant_tensor_reshape_4d(ctx0, n.var,  1, 1, C, 1);
    quant_tensor_tensor * w    = quant_tensor_reshape_4d(ctx0, n.w, 1, 1, C, 1);
    quant_tensor_tensor * b    = quant_tensor_reshape_4d(ctx0, n.b, 1, 1, C, 1);
    quant_tensor_tensor * a     = quant_tensor_div(ctx0, w, quant_tensor_sqrt(ctx0, quant_tensor_scale_bias(ctx0, var, 1.0f, bn_eps)));
    quant_tensor_tensor * shift = quant_tensor_sub(ctx0, b, quant_tensor_mul(ctx0, mean, a));
    return quant_tensor_add(ctx0, quant_tensor_mul(ctx0, x, a), shift);
}

quant_tensor_tensor * fusion_mtmd_graph_chatterbox_spkenc::bn2d_relu(const fusion_mtmd_chatterbox::bn & n, quant_tensor_tensor * x) {
    return quant_tensor_relu(ctx0, cbx_bn2d(ctx0, n, x));
}

// fcm residual 2d block, stride on the frequency axis only
quant_tensor_tensor * fusion_mtmd_graph_chatterbox_spkenc::res2d(const fusion_mtmd_chatterbox::spk_res2d & r, quant_tensor_tensor * x,
                                                  int stride) {
    quant_tensor_tensor * cur = quant_tensor_conv_2d(ctx0, r.conv1_w, x, 1, stride, 1, 1, 1, 1);
    cur = bn2d_relu(r.bn1, cur);
    cur = quant_tensor_conv_2d(ctx0, r.conv2_w, cur, 1, 1, 1, 1, 1, 1);
    // bn2 without the relu, applied before the residual add
    cur = cbx_bn2d(ctx0, r.bn2, cur);
    quant_tensor_tensor * res = x;
    if (r.shortcut_w) {
        res = quant_tensor_conv_2d(ctx0, r.shortcut_w, x, 1, stride, 0, 0, 1, 1);
        res = cbx_bn2d(ctx0, r.shortcut_bn, res);
    }
    return quant_tensor_relu(ctx0, quant_tensor_add(ctx0, cur, res));
}

// cam dense tdnn layer: bottleneck then context-gated conv; x [C_in, T] -> [growth, T]
quant_tensor_tensor * fusion_mtmd_graph_chatterbox_spkenc::cam_layer(const fusion_mtmd_chatterbox::spk_cam_layer & l, quant_tensor_tensor * x,
                                                      int dil, quant_tensor_tensor * segfix) {
    quant_tensor_tensor * h = quant_tensor_relu(ctx0, bn1d(l.nl1_bn, x));
    h = cbx_conv1d(l.linear1_w, nullptr, h, 1, 0, 0);
    h = quant_tensor_relu(ctx0, bn1d(l.nl2_bn, h));

    quant_tensor_tensor * k = l.local_w;
    const int pad = ((int) k->ne[0] - 1) / 2 * dil;
    quant_tensor_tensor * y = cbx_conv1d_dil(k, nullptr, h, pad, dil);

    // context: global mean plus ceil-mode segment means of length 100
    const int T = (int) h->ne[1];
    const int C = (int) h->ne[0];
    const int S = (T + 99) / 100;
    quant_tensor_tensor * ht = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, h)); // [T, C]
    quant_tensor_tensor * gmean = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, quant_tensor_mean(ctx0, ht))); // [C, 1]
    quant_tensor_tensor * seg;
    {
        quant_tensor_tensor * padded = ht;
        if (S * 100 != T) {
            padded = quant_tensor_pad_ext(ctx0, ht, 0, S * 100 - T, 0, 0, 0, 0, 0, 0);
        }
        quant_tensor_tensor * pooled = quant_tensor_pool_1d(ctx0, padded, QUANT_TENSOR_OP_POOL_AVG, 100, 100, 0); // [S, C]
        pooled = quant_tensor_mul(ctx0, pooled, segfix);
        quant_tensor_tensor * exp = quant_tensor_interpolate(ctx0, pooled, S * 100, C, 1, 1, QUANT_TENSOR_SCALE_MODE_NEAREST);
        exp = quant_tensor_cont(ctx0, quant_tensor_view_2d(ctx0, exp, T, C, exp->nb[1], 0));
        seg = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, exp));        // [C, T]
    }
    quant_tensor_tensor * context = quant_tensor_add(ctx0, seg, gmean);
    context = cbx_conv1d(l.ctx1_w, l.ctx1_b, context, 1, 0, 0);
    context = quant_tensor_relu(ctx0, context);
    context = cbx_conv1d(l.ctx2_w, l.ctx2_b, context, 1, 0, 0);
    quant_tensor_tensor * m = quant_tensor_sigmoid(ctx0, context);
    return quant_tensor_mul(ctx0, y, m);
}

quant_tensor_cgraph * fusion_mtmd_graph_chatterbox_spkenc::build() {
    const auto & c = model.cbx;

    const int T  = img.nx();
    const int T1 = (T - 1) / 2 + 1;
    const int S  = (T1 + 99) / 100;
    quant_tensor_tensor * segfix = quant_tensor_new_tensor_1d(ctx0, QUANT_TENSOR_TYPE_F32, S);
    quant_tensor_set_name(segfix, "inp_segfix");
    quant_tensor_set_input(segfix);

    // fbank features [T, 80] from the preprocessor
    quant_tensor_tensor * inp = build_inp_raw(1);

    // fcm 2d front: [W=T, H=F=80, C=1] -> [T, 10, 32] -> [320, T]
    quant_tensor_tensor * x = quant_tensor_reshape_4d(ctx0, inp, T, 80, 1, 1);
    x = quant_tensor_conv_2d(ctx0, c.spk_conv1_w, x, 1, 1, 1, 1, 1, 1);
    x = bn2d_relu(c.spk_bn1, x);
    x = res2d(c.spk_layer1_0, x, 2);
    x = res2d(c.spk_layer1_1, x, 1);
    x = res2d(c.spk_layer2_0, x, 2);
    x = res2d(c.spk_layer2_1, x, 1);
    x = quant_tensor_conv_2d(ctx0, c.spk_conv2_w, x, 1, 2, 1, 1, 1, 1);
    x = bn2d_relu(c.spk_bn2, x);
    x = quant_tensor_reshape_2d(ctx0, x, T, 320);
    x = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));               // [320, T]
    cb(x, "spk_fcm", -1);

    // tdnn k5 stride 2 over time, then the three cam dense blocks
    x = cbx_conv1d(c.spk_tdnn_w, nullptr, x, 2, 2, 2); // [128, T1]
    x = quant_tensor_relu(ctx0, bn1d(c.spk_tdnn_bn, x));
    cb(x, "spk_tdnn", -1);

    static const int block_dil[3] = {1, 2, 2};
    const fusion_mtmd_chatterbox::spk_cam_block * blocks[3] = { &c.spk_block1, &c.spk_block2, &c.spk_block3 };
    for (int bi = 1; bi <= 3; bi++) {
        const auto & blk = *blocks[bi - 1];
        for (const auto & l : blk.layers) {
            quant_tensor_tensor * out = cam_layer(l, x, block_dil[bi - 1], segfix);
            x = quant_tensor_concat(ctx0, x, out, 0);
        }
        x = quant_tensor_relu(ctx0, bn1d(blk.transit_bn, x));
        x = cbx_conv1d(blk.transit_w, nullptr, x, 1, 0, 0);
        cb(x, "spk_block", bi);
    }
    x = quant_tensor_relu(ctx0, bn1d(c.spk_out_bn, x)); // [512, T1]

    // statistics pooling: mean and unbiased std over time -> [1024, 1]
    quant_tensor_tensor * xt = quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, x));                 // [T1, 512]
    quant_tensor_tensor * mean = quant_tensor_mean(ctx0, xt);                                    // [1, 512]
    quant_tensor_tensor * m2   = quant_tensor_mean(ctx0, quant_tensor_mul(ctx0, xt, xt));
    quant_tensor_tensor * var  = quant_tensor_sub(ctx0, m2, quant_tensor_mul(ctx0, mean, mean));
    var = quant_tensor_scale(ctx0, var, (float) T1 / (float) (T1 - 1));
    quant_tensor_tensor * sd = quant_tensor_sqrt(ctx0, quant_tensor_relu(ctx0, var));
    quant_tensor_tensor * stats = quant_tensor_concat(ctx0, quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, mean)),
                                            quant_tensor_cont(ctx0, quant_tensor_transpose(ctx0, sd)), 0); // [1024, 1]
    cb(stats, "spk_stats_pool", -1);

    // the x-vector stays raw, the gen graph normalizes it
    quant_tensor_tensor * dw = quant_tensor_reshape_2d(ctx0, c.spk_dense_w, 1024, 192);
    quant_tensor_tensor * emb = quant_tensor_mul_mat(ctx0, dw, stats);                           // [192, 1]
    emb = bn1d(c.spk_dense_bn, emb);
    emb = quant_tensor_cont(ctx0, quant_tensor_reshape_1d(ctx0, emb, 192));
    cb(emb, "spk_embd", -1);
    quant_tensor_set_name(emb, "out_xvec");
    quant_tensor_set_output(emb);
    quant_tensor_build_forward_expand(gf, emb);
    return gf;
}
