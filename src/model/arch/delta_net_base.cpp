// delta_net_base.cpp - gated delta-net builder base (W1).
//
// Change notice: ported from pinned upstream src/models/delta-net-base.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming;
// graph ops recorded on FusionArchGraphContext IR with throwing shape
// checks; recurrent replay bookkeeping carried by FusionGraphInputRs /
// FusionArchCparams; C++20.

#include <quant/arch_models.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {
namespace {

bool rs_replay_keep(const FusionArchCparams& cparams, int64_t n_seq_tokens) {
    return n_seq_tokens >= 2 && n_seq_tokens <= cparams.n_rs_seq + 1;
}

} // namespace

std::pair<FusionTensor, FusionTensor> FusionDeltaNetBase::build_delta_net(FusionTensor q, FusionTensor k,
                                                                           FusionTensor v, FusionTensor g,
                                                                           FusionTensor b, FusionTensor s) {
    const int64_t S_k = q.ne_dim(0);
    const int64_t H_k = q.ne_dim(1);
    const int64_t n_tokens_v = q.ne_dim(2);
    const int64_t n_seqs = q.ne_dim(3);

    const int64_t S_v = v.ne_dim(0);
    const int64_t H_v = v.ne_dim(1);

    ARCH_REQUIRE(S_k == S_v, "delta_net: S_k != S_v");
    ARCH_REQUIRE(H_v % H_k == 0, "delta_net: H_v not divisible by H_k");
    ARCH_REQUIRE(q.ne_dim(0) == S_k && q.ne_dim(1) == H_k && q.ne_dim(2) == n_tokens_v && q.ne_dim(3) == n_seqs,
                 "delta_net: q shape");
    ARCH_REQUIRE(k.ne_dim(0) == S_k && k.ne_dim(1) == H_k && k.ne_dim(2) == n_tokens_v && k.ne_dim(3) == n_seqs,
                 "delta_net: k shape");
    ARCH_REQUIRE(v.ne_dim(0) == S_v && v.ne_dim(1) == H_v && v.ne_dim(2) == n_tokens_v && v.ne_dim(3) == n_seqs,
                 "delta_net: v shape");
    ARCH_REQUIRE(g.ne_dim(0) == 1 || g.ne_dim(0) == S_v, "delta_net: g dim0");
    ARCH_REQUIRE(g.ne_dim(1) == H_v && g.ne_dim(2) == n_tokens_v && g.ne_dim(3) == n_seqs, "delta_net: g shape");
    ARCH_REQUIRE(b.ne_dim(0) == 1 && b.ne_dim(1) == H_v && b.ne_dim(2) == n_tokens_v && b.ne_dim(3) == n_seqs,
                 "delta_net: b shape");
    ARCH_REQUIRE(s.ne_dim(0) == S_v && s.ne_dim(1) == S_v && s.ne_dim(2) == H_v && s.ne_dim(3) == n_seqs,
                 "delta_net: s shape");

    FusionTensor result = gated_delta_net(q, k, v, g, b, s, FusionTensor::absent(), FusionTensor::absent(),
                                          FusionTensor::absent(), FusionTensor::absent(), false);
    FusionTensor output = view_4d(result, S_v, H_v, n_tokens_v, n_seqs,
                                  arch_row_size(result.type, S_v),
                                  arch_row_size(result.type, S_v * H_v),
                                  arch_row_size(result.type, S_v * H_v * n_tokens_v), 0);

    FusionTensor new_state = view_4d(result, S_v, S_v, H_v, n_seqs,
                                     arch_row_size(result.type, S_v),
                                     arch_row_size(result.type, S_v * S_v),
                                     arch_row_size(result.type, S_v * S_v * H_v),
                                     arch_row_size(result.type, S_v * H_v * n_tokens_v * n_seqs));

    return {output, new_state};
}

FusionTensor FusionDeltaNetBase::build_conv_state(FusionGraphInputRs* inp, FusionTensor conv_states_all,
                                                  FusionTensor qkv_mixed, int64_t conv_kernel_size,
                                                  int64_t conv_channels, int il) {
    const int64_t n_seqs = ubatch().n_seqs;

    if (cparams().rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    }

    FusionTensor conv_states = build_rs(inp, conv_states_all, model().hparams().n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = reshape_3d(conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = transpose(qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    FusionTensor conv_input = concat(conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

FusionTensor FusionDeltaNetBase::build_kda_conv1d(FusionGraphInputRs* inp, FusionTensor conv_states_all,
                                                  FusionTensor conv_states_seq, int64_t qkv, FusionTensor x_proj,
                                                  FusionTensor conv_w, int64_t d_conv, int64_t head_dim,
                                                  int64_t n_heads, int64_t n_seq_tokens, int64_t n_seqs, int il) {
    const int64_t d_inner = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total = 3 * conv_state_size;

    FusionTensor x_3d = reshape_3d(x_proj, d_inner, n_seq_tokens, n_seqs);

    FusionTensor conv_x;
    if (cparams().rs_replay) {
        conv_x = build_conv_state_replay(inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        FusionTensor conv_state = view_3d(conv_states_seq, d_conv - 1, d_inner, n_seqs,
                                          (d_conv - 1) * conv_states_seq.element_size(),
                                          n_embd_r_total * conv_states_seq.element_size(),
                                          qkv * conv_state_size * conv_states_seq.element_size());

        conv_x = concat(conv_state, transpose(x_3d), 0);

        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1,
                               arch_row_size(conv_states_all.type, qkv * conv_state_size));
    }

    FusionTensor conv_weight = reshape_2d(conv_w, d_conv, d_inner);
    FusionTensor conv_out = ssm_conv(conv_x, conv_weight);
    conv_out = reshape_2d(conv_out, d_inner, n_tokens());
    conv_out = silu(conv_out);

    return reshape_4d(conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

FusionTensor FusionDeltaNetBase::build_conv_state_replay(FusionGraphInputRs* inp, FusionTensor conv_states_all,
                                                         FusionTensor x, int64_t n_conv, int64_t channels, int il,
                                                         FusionTensor hist_rows, int64_t blk) {
    const FusionRecurrentState* mctx_cur = inp->mctx;
    const auto& cp = cparams();
    const int64_t kv_head = mctx_cur->get_head();

    const int64_t n_hist = n_conv + cp.n_rs_seq + 1;
    const int64_t n_seqs = ubatch().n_seqs;
    const int64_t n_seq_tokens = ubatch().n_seq_tokens;

    ARCH_REQUIRE(conv_states_all.ne_dim(0) % (channels * n_hist) == 0, "conv_state_replay: row divisibility");
    const int64_t n_blk = conv_states_all.ne_dim(0) / (channels * n_hist);

    ARCH_REQUIRE(blk >= 0 && blk < n_blk, "conv_state_replay: blk range");
    ARCH_REQUIRE(x.ne_dim(0) == channels && x.ne_dim(1) == n_seq_tokens && x.ne_dim(2) == n_seqs,
                 "conv_state_replay: x shape");
    ARCH_REQUIRE(n_conv <= inp->n_conv, "conv_state_replay: n_conv exceeds input");

    if (!hist_rows.present) {
        hist_rows = build_rs(inp, conv_states_all, conv_states_all.ne_dim(0), n_seqs);
    }
    ARCH_REQUIRE(hist_rows.ne_dim(0) == conv_states_all.ne_dim(0) && hist_rows.ne_dim(1) == n_seqs,
                 "conv_state_replay: hist rows shape");

    FusionTensor hist;
    if (n_blk == 1) {
        hist = reshape_3d(hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = reshape_4d(hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = view_3d(hist, channels, n_hist, n_seqs, hist.nb_dim(1), hist.nb_dim(3), blk * hist.nb_dim(2));
    }
    cb(hist, "conv_hist", il);

    FusionGraphInputRs* in = inp;
    FusionTensor win_cols = n_conv == in->rep_cols_r.ne_dim(0) ? in->rep_cols_r : in->rep_cols_p;
    ARCH_REQUIRE(win_cols.present && win_cols.ne_dim(0) == n_conv, "conv_state_replay: window cols");

    FusionTensor cols = concat(get_rows(hist, win_cols), x, 1);
    FusionTensor conv_input = cont(transpose(cols));
    cb(conv_input, "conv_input", il);

    const int64_t n_dst = rs_replay_keep(cp, n_seq_tokens) ? n_conv + n_seq_tokens : n_conv;

    FusionTensor tail = view_3d(cols, channels, n_dst, n_seqs, cols.nb_dim(1), cols.nb_dim(2),
                                (n_conv + n_seq_tokens - n_dst) * cols.nb_dim(1));
    FusionTensor hist_all = reshape_3d(conv_states_all, channels, n_blk * n_hist, conv_states_all.ne_dim(1));
    FusionTensor hist_dst = view_3d(hist_all, channels, n_dst, n_seqs, hist_all.nb_dim(1), hist_all.nb_dim(2),
                                    kv_head * hist_all.nb_dim(2) + blk * n_hist * hist_all.nb_dim(1));
    build_forward_expand(cpy(tail, hist_dst));

    return conv_input;
}

FusionTensor FusionDeltaNetBase::build_recurrent_attn_replay(FusionGraphInputRs* inp, FusionTensor ssm_states_all,
                                                             FusionTensor q, FusionTensor k, FusionTensor v,
                                                             FusionTensor g, FusionTensor b, FusionTensor s, int il) {
    const FusionRecurrentState* mctx_cur = inp->mctx;
    const auto& hp = model().hparams();
    const auto& cp = cparams();

    const int64_t kv_head = mctx_cur->get_head();

    const int64_t n_pend = cp.n_rs_seq + 1;
    const int64_t n_seqs = ubatch().n_seqs;
    const int64_t n_seq_tokens = ubatch().n_seq_tokens;

    const int64_t S_k = k.ne_dim(0);
    const int64_t H_k = k.ne_dim(1);
    const int64_t S_v = v.ne_dim(0);
    const int64_t H_v = v.ne_dim(1);
    const int64_t g0 = g.ne_dim(0);

    const int64_t row_size = arch_row_size(ssm_states_all.type, static_cast<int64_t>(hp.n_embd_s()));

    FusionTensor spk = mctx_cur->get_spk_l(il);
    FusionTensor spv = mctx_cur->get_spv_l(il);
    FusionTensor spgb = mctx_cur->get_spgb_l(il);

    FusionTensor ck = reshape_4d(spk, S_k, H_k, n_pend, spk.ne_dim(1));
    FusionTensor cv = reshape_4d(spv, S_v, H_v, n_pend, spv.ne_dim(1));
    FusionTensor cgb = reshape_4d(spgb, g0, H_v, 2 * n_pend, spgb.ne_dim(1));

    auto gather = [&](FusionTensor rows, FusionTensor c) {
        return reshape_4d(build_rs(inp, rows, rows.ne_dim(0), n_seqs, nullptr, true),
                          c.ne_dim(0), c.ne_dim(1), c.ne_dim(2), n_seqs);
    };

    FusionTensor pk = gather(spk, ck);
    FusionTensor pv = gather(spv, cv);
    FusionTensor pgb = gather(spgb, cgb);

    const bool keep = rs_replay_keep(cp, n_seq_tokens);

    FusionTensor state_dst = view_2d(ssm_states_all, hp.n_embd_s(), n_seqs, ssm_states_all.nb_dim(1),
                                     kv_head * row_size);

    auto store_inputs = [&]() {
        const int64_t n_st = std::min(n_seq_tokens, n_pend);
        auto store = [&](FusionTensor xv, FusionTensor c, int64_t t0) {
            FusionTensor x_st = view_4d(xv, xv.ne_dim(0), xv.ne_dim(1), n_st, n_seqs,
                                        xv.nb_dim(1), xv.nb_dim(2), xv.nb_dim(3), 0);
            FusionTensor dst = view_4d(c, xv.ne_dim(0), xv.ne_dim(1), n_st, n_seqs,
                                       c.nb_dim(1), c.nb_dim(2), c.nb_dim(3),
                                       kv_head * c.nb_dim(3) + t0 * c.nb_dim(2));
            build_forward_expand(cpy(x_st, dst));
        };
        store(k, ck, 0);
        store(v, cv, 0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    };

    FusionTensor result = gated_delta_net(q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);

    FusionTensor output = view_4d(result, S_v, H_v, n_seq_tokens, n_seqs,
                                  arch_row_size(result.type, S_v),
                                  arch_row_size(result.type, S_v * H_v),
                                  arch_row_size(result.type, S_v * H_v * n_seq_tokens), 0);
    cb(output, "attn_output", il);

    FusionTensor new_state = view_2d(result, hp.n_embd_s(), n_seqs,
                                     arch_row_size(result.type, static_cast<int64_t>(hp.n_embd_s())),
                                     arch_row_size(result.type, S_v * H_v * n_seq_tokens * n_seqs));
    build_forward_expand(cpy(new_state, state_dst));

    store_inputs();

    return output;
}

FusionTensor FusionDeltaNetBase::build_recurrent_attn(FusionGraphInputRs* inp, FusionTensor ssm_states_all,
                                                      FusionTensor q, FusionTensor k, FusionTensor v,
                                                      FusionTensor g, FusionTensor b, FusionTensor s, int il) {
    if (cparams().rs_replay) {
        return build_recurrent_attn_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    ARCH_REQUIRE(cparams().n_rs_seq == 0, "recurrent_attn: rollback requires replay mode");

    const int64_t kv_head = inp->mctx->get_head();
    const int64_t n_seqs = s.ne_dim(3);

    auto attn_out = build_delta_net(q, k, v, g, b, s);
    FusionTensor output = attn_out.first;
    FusionTensor new_state = attn_out.second;
    cb(output, "attn_output", il);
    cb(new_state, "new_state", il);

    build_forward_expand(cpy(new_state,
                             view_2d(ssm_states_all, model().hparams().n_embd_s(), n_seqs, ssm_states_all.nb_dim(1),
                                     kv_head * static_cast<int64_t>(model().hparams().n_embd_s()) *
                                         ssm_states_all.element_size())));

    return output;
}

} // namespace quant

#undef ARCH_REQUIRE
