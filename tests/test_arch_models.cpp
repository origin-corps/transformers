// test_arch_models.cpp - mock-file verification for arch translation.
//
// Change notice: new Fusion test for the pinned upstream architecture
// wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Verifies mock
// container round-trip + hyperparameter rules; registry/base/arch
// cases are added with their waves below as they land.

#include <quant/arch_models.h>
#include <quant/mock_gguf.h>

#include <cmath>
#include <cstdio>
#include <memory>

namespace {

int failures = 0;

void check(bool cond, const char* label) {
    if (!cond) {
        std::printf("FAIL: %s\n", label);
        ++failures;
    } else {
        std::printf("ok: %s\n", label);
    }
}

// synthetic present tensor (dims only; strides filled by ensure_node)
quant::FusionTensor make_t(int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
    quant::FusionTensor t;
    t.present = true;
    t.ne = {ne0, ne1, ne2, ne3};
    return t;
}

// Synthetic carrier model for base tests (no arch file needed here).
class SyntheticModel final : public quant::FusionArchModelBase {
public:
    SyntheticModel() : FusionArchModelBase(quant::QuantArch::Llama) {}
    void load_arch_hparams(quant::FusionArchLoader&) override {}
    void load_arch_tensors(quant::FusionArchLoader&) override {}
    std::unique_ptr<quant::FusionArchGraphContext> build_arch_graph(quant::FusionUbatch ub,
                                                                    quant::FusionArchCparams cp) const override {
        return std::make_unique<quant::FusionArchGraphContext>(*this, ub, cp);
    }
    void init_synthetic() {
        auto& hp = hparams();
        hp.arch_wire = "llama";
        hp.n_vocab = 50;
        hp.n_embd = 32;
        hp.n_layer_all = 2;
        hp.n_head_ = 4;
        hp.n_head_kv_ = 2;
        hp.n_ff = 64;
        hp.n_embd_head_k_ = 8;
        hp.n_embd_head_v_ = 8;
        hp.n_rot_ = 8;
        layers_.assign(2, quant::FusionArchLayer{});
    }
};

std::unique_ptr<SyntheticModel> load_dense_mock() {
    auto model = std::make_unique<SyntheticModel>();
    model->init_synthetic();
    return model;
}

} // namespace

int main() {
    using namespace quant;

    // mock writer -> parser round-trip (metadata + tensor table)
    {
        MockArchSpec spec;
        spec.wire = "llama";
        const auto bytes = build_mock_llama_bytes(spec);
        const auto manifest = parse_mock_gguf(bytes);
        check(manifest.kv.count("general.architecture") == 1, "mock llama architecture kv");
        check(manifest.kv.count("llama.embedding_length") == 1, "mock llama embd kv");
        check(manifest.tensors.count("token_embd.weight") == 1, "mock llama tok_embd tensor");
        check(manifest.tensors.count("blk.0.attn_q.weight") == 1, "mock llama blk0 attn_q");
        check(manifest.tensors.count("blk.1.ffn_down.weight") == 1, "mock llama blk1 ffn_down");
        const auto dims = manifest.tensors.at("token_embd.weight");
        check(dims[0] == 32 && dims[1] == 50, "mock llama tok_embd dims survive wire round-trip");
    }

    // SSM recurrent-size rules ported in hyperparams
    {
        FusionArchHyperparams hp;
        hp.n_embd = 64;
        hp.ssm_d_conv = 4;
        hp.ssm_d_inner = 128;
        hp.ssm_d_state = 16;
        hp.ssm_n_group = 2;
        // (4-1) * (128 + 2*2*16) = 576
        check(hp.n_embd_r() == 576, "hyperparams n_embd_r ssm rule");
        check(hp.n_embd_s() == 2048, "hyperparams n_embd_s ssm rule");

        FusionArchHyperparams rwkv;
        rwkv.n_embd = 32;
        rwkv.wkv_head_size = 8;
        rwkv.token_shift_count = 1;
        check(rwkv.n_embd_r() == 32, "hyperparams n_embd_r rwkv rule");
        check(rwkv.n_embd_s() == 256, "hyperparams n_embd_s rwkv rule");
    }

    // ---- W1 bases (synthetic recurrent state, graph-construction evidence) ----
    try {
        // mamba2 layer
        {
            auto model = load_dense_mock();
            auto& hp = model->hparams();
            hp.ssm_d_conv = 4;
            hp.ssm_d_inner = 16;
            hp.ssm_d_state = 4;
            hp.ssm_dt_rank = 4;
            hp.ssm_n_group = 2;
            hp.ssm_norm_eps = 1e-5f;
            auto& layer = model->layer(0);
            layer.set("ssm_in", make_t(32, 52));
            layer.set("ssm_conv1d", make_t(4, 32));
            layer.set("ssm_conv1d_b", make_t(32));
            layer.set("ssm_dt_b", make_t(4));
            layer.set("ssm_a", make_t(4, 16));
            layer.set("ssm_d", make_t(1));
            layer.set("ssm_out", make_t(16, 32));

            FusionRecurrentState st;
            st.head = 0;
            st.size = 1;
            st.r_layers = {make_t(96, 2)};
            st.s_layers = {make_t(64, 3)};
            FusionGraphInputRs inp;
            inp.mctx = &st;
            FusionUbatch ub{4, 2, 2};
            FusionMambaBase ctx(*model, ub, {});
            auto cur = ctx.input_tensor("cur", 32, 4);
            auto out = ctx.build_mamba2_layer(&inp, cur, ub, 0);
            check(out.ne_dim(0) == 32 && out.ne_dim(1) == 4, "mamba2 layer output dims");
            check(ctx.node_count(FusionOp::kSsmScan) >= 1, "mamba2 scan node");
            check(ctx.node_count(FusionOp::kSsmConv) >= 1, "mamba2 conv node");
        }
        // mamba (v1) layer
        {
            auto model = load_dense_mock();
            auto& hp = model->hparams();
            hp.ssm_d_conv = 4;
            hp.ssm_d_inner = 16;
            hp.ssm_d_state = 4;
            hp.ssm_dt_rank = 8;
            hp.ssm_n_group = 0;
            auto& layer = model->layer(0);
            layer.set("ssm_in", make_t(32, 32));
            layer.set("ssm_conv1d", make_t(4, 16));
            layer.set("ssm_conv1d_b", make_t(16));
            layer.set("ssm_x", make_t(16, 16));
            layer.set("ssm_dt", make_t(8, 16));
            layer.set("ssm_dt_b", make_t(16));
            layer.set("ssm_a", make_t(4, 16));
            layer.set("ssm_d", make_t(1));
            layer.set("ssm_out", make_t(16, 32));

            FusionRecurrentState st;
            st.head = 0;
            st.size = 2;
            st.r_layers = {make_t(48, 2)};
            st.s_layers = {make_t(64, 2)};
            FusionGraphInputRs inp;
            inp.mctx = &st;
            FusionUbatch ub{4, 2, 2};
            FusionMambaBase ctx(*model, ub, {});
            auto cur = ctx.input_tensor("cur", 32, 4);
            auto out = ctx.build_mamba_layer(&inp, cur, ub, 0);
            check(out.ne_dim(0) == 32 && out.ne_dim(1) == 4, "mamba layer output dims");
            check(ctx.node_count(FusionOp::kSsmScan) >= 1, "mamba scan node");
        }
        // delta-net: direct, conv state, recurrent attn, replay
        {
            auto model = load_dense_mock();
            auto& hp = model->hparams();
            hp.ssm_d_conv = 4;
            hp.ssm_d_inner = 16;
            hp.ssm_d_state = 4;
            hp.ssm_n_group = 0;
            FusionUbatch ub{2, 2, 1};
            FusionDeltaNetBase ctx(*model, ub, {});

            auto q = ctx.input_tensor("q", 8, 2, 2, 1);
            auto kk = ctx.input_tensor("k", 8, 2, 2, 1);
            auto v = ctx.input_tensor("v", 8, 4, 2, 1);
            auto g = ctx.input_tensor("g", 1, 4, 2, 1);
            auto b = ctx.input_tensor("b", 1, 4, 2, 1);
            auto s = ctx.input_tensor("s", 8, 8, 4, 1);
            auto dn = ctx.build_delta_net(q, kk, v, g, b, s);
            check(dn.first.ne_dim(0) == 8 && dn.first.ne_dim(1) == 4, "delta_net output dims");
            check(dn.second.ne_dim(0) == 8 && dn.second.ne_dim(2) == 4, "delta_net state dims");

            FusionRecurrentState st;
            st.head = 0;
            st.size = 1;
            st.r_layers = {make_t(48, 1)};
            st.s_layers = {make_t(64, 1)};
            FusionGraphInputRs inp;
            inp.mctx = &st;
            auto qkv_mixed = ctx.input_tensor("qkv", 16, 2, 1);
            auto conv_in = ctx.build_conv_state(&inp, st.r_layers[0], qkv_mixed, 4, 16, 0);
            check(conv_in.ne_dim(0) == 5 && conv_in.ne_dim(1) == 16, "delta conv state dims");

            auto attn_out = ctx.build_recurrent_attn(&inp, st.s_layers[0], q, kk, v, g, b, s, 0);
            check(attn_out.ne_dim(0) == 8 && attn_out.ne_dim(1) == 4, "delta recurrent attn dims");

            // replay variants
            FusionArchCparams replay;
            replay.rs_replay = true;
            replay.n_rs_seq = 2;
            FusionDeltaNetBase rctx(*model, ub, replay);
            st.spk_layers = {make_t(48, 1)};
            st.spv_layers = {make_t(96, 1)};
            st.spgb_layers = {make_t(24, 1)};
            FusionGraphInputRs rinp;
            rinp.mctx = &st;
            rinp.n_conv = 4;
            rinp.rep_cols_r = make_t(3);
            rinp.rep_cols_p = make_t(3);
            rinp.rep_n = make_t(1);
            auto rq = rctx.input_tensor("q", 8, 2, 2, 1);
            auto rk = rctx.input_tensor("k", 8, 2, 2, 1);
            auto rv = rctx.input_tensor("v", 8, 4, 2, 1);
            auto rg = rctx.input_tensor("g", 1, 4, 2, 1);
            auto rb = rctx.input_tensor("b", 1, 4, 2, 1);
            auto rs = rctx.input_tensor("s", 8, 8, 4, 1);
            auto rout = rctx.build_recurrent_attn(&rinp, st.s_layers[0], rq, rk, rv, rg, rb, rs, 0);
            check(rout.ne_dim(0) == 8 && rout.ne_dim(1) == 4, "delta replay attn dims");
            auto rconv = rctx.build_conv_state(&rinp, make_t(96, 1), rctx.input_tensor("x", 16, 2, 1), 4, 16, 0);
            check(rconv.ne_dim(0) == 5 && rconv.ne_dim(1) == 16, "delta replay conv dims");
            auto kda = rctx.build_kda_conv1d(&rinp, make_t(192, 1), make_t(192, 1), 0,
                                             rctx.input_tensor("xp", 32, 2, 1), make_t(4, 32),
                                             4, 8, 4, 2, 1, 0);
            check(kda.ne_dim(0) == 8 && kda.ne_dim(1) == 4, "delta kda conv dims");
        }
        // lfm shortconv (recurrent + stateless) and ffns
        {
            auto model = load_dense_mock();
            auto& hp = model->hparams();
            hp.n_shortconv_l_cache = 4;
            hp.causal_attn = true;
            auto& layer = model->layer(0);
            layer.set("shortconv_in_proj", make_t(32, 96));
            layer.set("shortconv_conv", make_t(4, 32));
            layer.set("shortconv_out_proj", make_t(32, 32));
            FusionRecurrentState st;
            st.head = 0;
            st.size = 1;
            st.r_layers = {make_t(96, 2)};
            FusionGraphInputRs inp;
            inp.mctx = &st;
            FusionUbatch ub{4, 2, 2};
            FusionLfmBase ctx(*model, ub, {});
            auto cur = ctx.input_tensor("cur", 32, 4);
            auto out = ctx.build_lfm_shortconv(&st, &inp, cur, 0);
            check(out.ne_dim(0) == 32 && out.ne_dim(1) == 4, "lfm shortconv recurrent dims");
            auto out2 = ctx.build_lfm_shortconv(cur, 0);
            check(out2.ne_dim(0) == 32 && out2.ne_dim(1) == 4, "lfm shortconv stateless dims");

            layer.set("ffn_up", make_t(32, 64));
            layer.set("ffn_gate", make_t(32, 64));
            layer.set("ffn_down", make_t(64, 32));
            auto dffn = ctx.build_lfm_dense_ffn(cur, 0);
            check(dffn.ne_dim(0) == 32 && dffn.ne_dim(1) == 4, "lfm dense ffn dims");

            layer.set("ffn_gate_inp", make_t(32, 4));
            layer.set("ffn_up_exps", make_t(32, 64, 4));
            layer.set("ffn_gate_exps", make_t(32, 64, 4));
            layer.set("ffn_down_exps", make_t(64, 32, 4));
            model->hparams().n_expert = 4;
            model->hparams().n_expert_used = 2;
            auto mffn = ctx.build_lfm_moe_ffn(cur, 0);
            check(mffn.ne_dim(0) == 32 && mffn.ne_dim(1) == 4, "lfm moe ffn dims");
            check(ctx.node_count(FusionOp::kMulMatId) >= 1, "lfm moe node");
        }
        // rwkv6 channel + time mix
        {
            auto model = load_dense_mock();
            auto& hp = model->hparams();
            hp.wkv_head_size = 8;
            hp.token_shift_count = 1;
            auto& layer = model->layer(0);
            layer.set("channel_mix_lerp_k", make_t(32));
            layer.set("channel_mix_lerp_r", make_t(32));
            layer.set("channel_mix_receptance", make_t(32, 32));
            layer.set("channel_mix_key", make_t(32, 32));
            layer.set("channel_mix_value", make_t(32, 32));

            layer.set("time_mix_first", make_t(8, 8));
            layer.set("time_mix_lerp_x", make_t(32));
            layer.set("time_mix_w1", make_t(32, 40));
            layer.set("time_mix_w2", make_t(8, 32, 5));
            layer.set("time_mix_lerp_w", make_t(32));
            layer.set("time_mix_lerp_k", make_t(32));
            layer.set("time_mix_lerp_v", make_t(32));
            layer.set("time_mix_lerp_r", make_t(32));
            layer.set("time_mix_lerp_g", make_t(32));
            layer.set("time_mix_receptance", make_t(32, 32));
            // GQA-style: k/v project to head_size * n_head_kv rows (16)
            layer.set("time_mix_key", make_t(32, 16));
            layer.set("time_mix_value", make_t(32, 16));
            layer.set("time_mix_gate", make_t(32, 32));
            layer.set("time_mix_decay_w1", make_t(32, 32));
            layer.set("time_mix_decay_w2", make_t(32, 32));
            layer.set("time_mix_decay", make_t(32));
            layer.set("time_mix_ln", make_t(32));
            layer.set("time_mix_ln_b", make_t(32));
            layer.set("time_mix_output", make_t(32, 32));

            FusionRecurrentState st;
            st.head = 0;
            st.size = 1;
            st.s_layers = {make_t(256, 1)};
            FusionGraphInputRs inp;
            inp.mctx = &st;
            FusionUbatch ub{4, 4, 1};
            FusionRwkv6Base ctx(*model, ub, {});
            auto cur = ctx.input_tensor("cur", 32, 4);
            auto xprev = ctx.input_tensor("xprev", 32, 4);
            auto cm = ctx.build_rwkv6_channel_mix(layer, cur, xprev, QuantArch::Rwkv6);
            check(cm.ne_dim(0) == 32 && cm.ne_dim(1) == 4, "rwkv6 channel mix dims");
            FusionTensor tm;
            try {
                tm = ctx.build_rwkv6_time_mix(&inp, cur, xprev, ub, 0);
            } catch (const std::exception& ex) {
                std::printf("rwkv6 tm failed after %zu nodes, last ops:", ctx.nodes().size());
                for (size_t i = ctx.nodes().size() > 3 ? ctx.nodes().size() - 3 : 0; i < ctx.nodes().size(); ++i) {
                    std::printf(" %s[%lld,%lld,%lld,%lld]", fusion_op_name(ctx.nodes()[i].op),
                                (long long) ctx.nodes()[i].output.ne_dim(0), (long long) ctx.nodes()[i].output.ne_dim(1),
                                (long long) ctx.nodes()[i].output.ne_dim(2), (long long) ctx.nodes()[i].output.ne_dim(3));
                }
                std::printf(" err=%s\n", ex.what());
                throw;
            }
            check(tm.ne_dim(0) == 32 && tm.ne_dim(1) == 4 && tm.ne_dim(2) == 1, "rwkv6 time mix dims");
            check(ctx.node_count(FusionOp::kRwkvWkv6) >= 1, "rwkv6 wkv node");
        }
        // rwkv7 channel + time mix (both first-value branches)
        {
            auto model = load_dense_mock();
            auto& hp = model->hparams();
            hp.wkv_head_size = 8;
            hp.token_shift_count = 1;
            auto& layer = model->layer(0);
            layer.set("channel_mix_lerp_k", make_t(32));
            layer.set("channel_mix_key", make_t(32, 32));
            layer.set("channel_mix_value", make_t(32, 32));

            layer.set("time_mix_lerp_fused", make_t(32, 1, 1, 5));
            layer.set("time_mix_receptance", make_t(32, 32));
            layer.set("time_mix_key", make_t(32, 32));
            layer.set("time_mix_value", make_t(32, 32));
            layer.set("time_mix_w1", make_t(32, 32));
            layer.set("time_mix_w2", make_t(32, 32));
            layer.set("time_mix_w0", make_t(32));
            layer.set("time_mix_v0", make_t(32));
            layer.set("time_mix_v1", make_t(32, 32));
            layer.set("time_mix_v2", make_t(32, 32));
            layer.set("time_mix_a0", make_t(32));
            layer.set("time_mix_a1", make_t(32, 32));
            layer.set("time_mix_a2", make_t(32, 32));
            layer.set("time_mix_k_k", make_t(32, 1));
            layer.set("time_mix_k_a", make_t(32, 1));
            layer.set("time_mix_r_k", make_t(32));
            layer.set("time_mix_output", make_t(32, 32));

            FusionRecurrentState st;
            st.head = 0;
            st.size = 1;
            st.s_layers = {make_t(256, 1)};
            FusionGraphInputRs inp;
            inp.mctx = &st;
            FusionUbatch ub{2, 2, 1};
            FusionRwkv7Base ctx(*model, ub, {});
            auto cur = ctx.input_tensor("cur", 32, 2, 1);
            auto xprev = ctx.input_tensor("xprev", 32, 2, 1);
            auto cm = ctx.build_rwkv7_channel_mix(layer, ctx.input_tensor("c", 32, 2), ctx.input_tensor("p", 32, 2),
                                                  QuantArch::Rwkv7);
            check(cm.ne_dim(0) == 32 && cm.ne_dim(1) == 2, "rwkv7 channel mix dims");
            FusionTensor first = FusionTensor::absent();
            auto tm1 = ctx.build_rwkv7_time_mix(&inp, cur, xprev, first, ub, 0);
            check(tm1.ne_dim(0) == 32 && tm1.ne_dim(1) == 2, "rwkv7 time mix dims (first layer)");
            check(first.present, "rwkv7 first-layer value captured");
            auto tm2 = ctx.build_rwkv7_time_mix(&inp, cur, xprev, first, ub, 0);
            check(tm2.ne_dim(0) == 32 && tm2.ne_dim(1) == 2, "rwkv7 time mix dims (residual)");
            check(ctx.node_count(FusionOp::kRwkvWkv7) >= 2, "rwkv7 wkv nodes");
        }
    } catch (const std::exception& ex) {
        std::printf("FAIL: W1 bases threw: %s\n", ex.what());
        ++failures;
    }

    if (failures != 0) {
        std::printf("test_arch_models: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_arch_models: all checks passed\n");
    return 0;
}
