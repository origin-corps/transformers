// mamba_base.cpp - recurrent state-space builder base (W1).
//
// Change notice: ported from pinned upstream src/models/mamba-base.cpp
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Changed: Fusion naming
// (FusionMambaBase, FusionTensor roles); graph ops recorded on
// FusionArchGraphContext IR with shape checks that throw instead of
// aborting; state access via FusionGraphInputRs; C++20.

#include <quant/arch_models.h>

#include <algorithm>
#include <stdexcept>

#define ARCH_REQUIRE(cond, msg) \
    do { \
        if (!(cond)) throw std::runtime_error(msg); \
    } while (0)

namespace quant {

FusionTensor FusionMambaBase::build_mamba_layer(FusionGraphInputRs* inp, FusionTensor cur,
                                                const FusionUbatch& ubatch_v, int il) {
    const FusionRecurrentState* mctx_cur = inp->mctx;
    const auto& hp = model().hparams();
    const auto& layer = model().layer(il);

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t dt_rank = hp.ssm_dt_rank;
    const int64_t n_head = d_inner;
    const int64_t head_dim = 1;
    const int64_t n_seqs = ubatch_v.n_seqs;
    const bool ssm_dt_b_c_rms = hp.ssm_dt_b_c_rms;
    const int64_t n_seq_tokens = ubatch_v.n_seq_tokens;

    ARCH_REQUIRE(n_seqs != 0, "mamba: n_seqs must be nonzero");
    ARCH_REQUIRE(ubatch_v.equal_seqs(), "mamba: ubatch sequences must be equal length");
    ARCH_REQUIRE(ubatch_v.n_tokens == n_seq_tokens * n_seqs, "mamba: token count mismatch");
    ARCH_REQUIRE(d_inner % n_head == 0, "mamba: d_inner not divisible by n_head");

    const FusionTensor conv_states_all = mctx_cur->get_r_l(il);
    const FusionTensor ssm_states_all = mctx_cur->get_s_l(il);
    const int64_t kv_head = mctx_cur->get_head();

    FusionTensor conv = build_rs(inp, conv_states_all, hp.n_embd_r(), n_seqs);
    conv = reshape_3d(conv, d_conv - 1, d_inner, n_seqs);

    cur = reshape_3d(cur, cur.ne_dim(0), n_seq_tokens, n_seqs);

    FusionTensor xz = build_lora_mm(layer.t("ssm_in"), cur);
    FusionTensor x = view_3d(xz, d_inner, xz.ne_dim(1), xz.ne_dim(2), xz.nb_dim(1), xz.nb_dim(2), 0);
    FusionTensor z = view_3d(xz, d_inner, xz.ne_dim(1), xz.ne_dim(2), xz.nb_dim(1), xz.nb_dim(2),
                             d_inner * xz.element_size());

    {
        FusionTensor conv_x = concat(conv, transpose(x), 0);
        FusionTensor last_conv = view_3d(conv_x, d_conv - 1, d_inner, n_seqs, conv_x.nb_dim(1), conv_x.nb_dim(2),
                                         n_seq_tokens * conv_x.nb_dim(0));
        build_forward_expand(cpy(last_conv,
                                 view_1d(conv_states_all, (d_conv - 1) * d_inner * n_seqs,
                                         kv_head * (d_conv - 1) * d_inner * conv_states_all.element_size())));

        x = ssm_conv(conv_x, layer.t("ssm_conv1d"));
        x = add(x, layer.t("ssm_conv1d_b"));
        x = silu(x);
    }

    {
        FusionTensor x_db = build_lora_mm(layer.t("ssm_x"), x);
        FusionTensor dt = view_3d(x_db, dt_rank, n_seq_tokens, n_seqs, x_db.nb_dim(1), x_db.nb_dim(2), 0);
        FusionTensor B = view_4d(x_db, d_state, 1, n_seq_tokens, n_seqs, d_state * x_db.nb_dim(0), x_db.nb_dim(1),
                                 x_db.nb_dim(2), x_db.element_size() * dt_rank);
        FusionTensor C = view_4d(x_db, d_state, 1, n_seq_tokens, n_seqs, d_state * x_db.nb_dim(0), x_db.nb_dim(1),
                                 x_db.nb_dim(2), x_db.element_size() * (dt_rank + d_state));

        if (ssm_dt_b_c_rms || (layer.has("ssm_dt_norm") && layer.has("ssm_b_norm") && layer.has("ssm_c_norm"))) {
            dt = build_norm(dt, layer.t("ssm_dt_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            B = build_norm(B, layer.t("ssm_b_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            C = build_norm(C, layer.t("ssm_c_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
        } else {
            dt = cont(dt);
        }

        dt = build_lora_mm(layer.t("ssm_dt"), dt);
        dt = add(dt, layer.t("ssm_dt_b"));

        cur = x;
        x = reshape_4d(x, head_dim, n_head, n_seq_tokens, n_seqs);

        FusionTensor A = layer.t("ssm_a");

        auto get_ssm_rows = [&](FusionArchGraphContext* gctx, FusionTensor states, FusionTensor ids) {
            FusionTensor ssm = gctx->reshape_4d(states, d_state, head_dim, n_head, mctx_cur->get_size());
            return gctx->ssm_scan(ssm, x, dt, A, B, C, ids, 1);
        };

        FusionTensor y_ssm = build_rs(inp, ssm_states_all, hp.n_embd_s(), ubatch_v.n_seqs, get_ssm_rows);

        build_forward_expand(cpy(view_1d(y_ssm, d_state * d_inner * n_seqs, x.nb_dim(3) * x.ne_dim(3)),
                                 view_1d(ssm_states_all, d_state * d_inner * n_seqs,
                                         kv_head * d_state * d_inner * ssm_states_all.element_size())));

        FusionTensor y = view_3d(y_ssm, d_inner, n_seq_tokens, n_seqs, x.nb_dim(2), x.nb_dim(3), 0);
        y = add(y, mul(cur, layer.t("ssm_d")));
        y = swiglu_split(cont(z), y);

        cur = build_lora_mm(layer.t("ssm_out"), y);
    }

    cur = reshape_2d(cur, cur.ne_dim(0), n_seq_tokens * n_seqs);
    return cur;
}

FusionTensor FusionMambaBase::build_mamba2_layer(FusionGraphInputRs* inp, FusionTensor cur,
                                                 const FusionUbatch& ubatch_v, int il) const {
    const FusionRecurrentState* mctx_cur = inp->mctx;
    const auto& hp = model().hparams();
    const FusionArchLayer& layer = model().layer(il);

    const int64_t kv_head = mctx_cur->get_head();
    const int64_t mem_size = mctx_cur->get_size();

    const int64_t d_conv = hp.ssm_d_conv;
    const int64_t d_inner = hp.ssm_d_inner;
    const int64_t d_state = hp.ssm_d_state;
    const int64_t n_head = hp.ssm_dt_rank;
    const int64_t head_dim = d_inner / n_head;
    const int64_t n_group = hp.ssm_n_group;
    const int64_t n_seqs = ubatch_v.n_seqs;
    const int64_t n_seq_tokens = ubatch_v.n_seq_tokens;
    const int64_t K = cparams().n_rs_seq > 0 ? cparams().n_rs_seq + 1 : 1;

    ARCH_REQUIRE(n_seqs != 0, "mamba2: n_seqs must be nonzero");
    ARCH_REQUIRE(ubatch_v.equal_seqs(), "mamba2: ubatch sequences must be equal length");
    ARCH_REQUIRE(ubatch_v.n_tokens == n_seq_tokens * n_seqs, "mamba2: token count mismatch");
    ARCH_REQUIRE(d_inner % n_head == 0, "mamba2: d_inner not divisible by n_head");
    ARCH_REQUIRE(d_inner % n_group == 0, "mamba2: d_inner not divisible by n_group");

    const FusionTensor conv_states_all = mctx_cur->get_r_l(il);
    const FusionTensor ssm_states_all = mctx_cur->get_s_l(il);
    const int64_t state_slots = ssm_states_all.ne_dim(1);

    FusionTensor conv = build_rs(inp, conv_states_all, hp.n_embd_r(), n_seqs);
    conv = reshape_3d(conv, d_conv - 1, d_inner + 2 * n_group * d_state, n_seqs);

    FusionTensor zxBCdt = build_lora_mm(layer.t("ssm_in"), cur);
    zxBCdt = reshape_3d(zxBCdt, zxBCdt.ne_dim(0), n_seq_tokens, n_seqs);

    FusionTensor z = view_4d(zxBCdt, head_dim, n_head, n_seq_tokens, n_seqs, head_dim * zxBCdt.nb_dim(0),
                             zxBCdt.nb_dim(1), zxBCdt.nb_dim(2), 0);
    FusionTensor xBC = view_3d(zxBCdt, d_inner + 2 * n_group * d_state, n_seq_tokens, n_seqs, zxBCdt.nb_dim(1),
                               zxBCdt.nb_dim(2), d_inner * zxBCdt.element_size());
    FusionTensor dt = view_3d(zxBCdt, n_head, n_seq_tokens, n_seqs, zxBCdt.nb_dim(1), zxBCdt.nb_dim(2),
                              (2 * d_inner + 2 * n_group * d_state) * zxBCdt.element_size());

    {
        FusionTensor conv_x = concat(conv, transpose(xBC), 0);
        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1, 0);
        xBC = ssm_conv(conv_x, layer.t("ssm_conv1d"));
        xBC = add(xBC, layer.t("ssm_conv1d_b"));
        xBC = silu(xBC);
    }

    {
        FusionTensor x = view_4d(xBC, head_dim, n_head, n_seq_tokens, n_seqs, head_dim * xBC.nb_dim(0),
                                 xBC.nb_dim(1), xBC.nb_dim(2), 0);
        FusionTensor B = view_4d(xBC, d_state, n_group, n_seq_tokens, n_seqs, d_state * xBC.nb_dim(0),
                                 xBC.nb_dim(1), xBC.nb_dim(2), d_inner * xBC.element_size());
        FusionTensor C = view_4d(xBC, d_state, n_group, n_seq_tokens, n_seqs, d_state * xBC.nb_dim(0),
                                 xBC.nb_dim(1), xBC.nb_dim(2), (d_inner + n_group * d_state) * xBC.element_size());

        dt = add(cont(dt), layer.t("ssm_dt_b"));

        FusionTensor A = layer.t("ssm_a");

        auto get_ssm_rows = [&](FusionArchGraphContext* gctx, FusionTensor states, FusionTensor ids) {
            FusionTensor ssm = gctx->reshape_4d(states, d_state, head_dim, n_head, state_slots);
            return gctx->ssm_scan(ssm, x, dt, A, B, C, ids, K);
        };

        FusionTensor y_ssm = build_rs(inp, ssm_states_all, hp.n_embd_s(), ubatch_v.n_seqs, get_ssm_rows);
        const int64_t D = d_state * d_inner;
        const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);
        const int64_t row_size = arch_row_size(ssm_states_all.type, D);
        const int64_t y_row_size = arch_row_size(y_ssm.type, D);
        const int64_t state_offset = x.n_elements() * x.element_size();

        build_forward_expand(cpy(view_3d(y_ssm, D, n_seqs, n_written,
                                         y_row_size, y_row_size * n_seqs, state_offset),
                                 view_3d(ssm_states_all, D, n_seqs, n_written,
                                         ssm_states_all.nb_dim(1), static_cast<int64_t>(mem_size) * row_size,
                                         kv_head * row_size)));

        FusionTensor y = view_4d(y_ssm, head_dim, n_head, n_seq_tokens, n_seqs, x.nb_dim(1), n_head * x.nb_dim(1),
                                 n_seq_tokens * n_head * x.nb_dim(1), 0);
        y = add(y, mul(x, layer.t("ssm_d")));
        cb(y, "mamba2_y_add_d", il);
        y = swiglu_split(cont(z), y);

        if (layer.has("ssm_norm")) {
            y = reshape_4d(y, d_inner / n_group, n_group, n_seq_tokens, n_seqs);
            if (hp.ssm_norm_eps > 0.0f) {
                y = mul(rms_norm(y, hp.ssm_norm_eps), layer.t("ssm_norm"));
            } else {
                y = build_norm(y, layer.t("ssm_norm"), FusionTensor::absent(), FusionNormType::kRms, il);
            }
        }

        y = reshape_2d(y, d_inner, n_seq_tokens * n_seqs);
        cur = build_lora_mm(layer.t("ssm_out"), y);
    }

    cb(cur, "mamba_out", il);
    return cur;
}

} // namespace quant

#undef ARCH_REQUIRE
