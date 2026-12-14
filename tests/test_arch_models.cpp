// test_arch_models.cpp - mock-file verification for arch translation.
//
// Change notice: new Fusion test for the pinned upstream architecture
// wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Verifies mock
// container round-trip + hyperparameter rules; registry/base/arch
// cases are added with their waves below as they land.

#include <quant/arch_models.h>
#include <quant/mock_gguf.h>
#include <quant/quant_arch_load.h>

#include <quant/arch_registry.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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

std::vector<uint8_t> build_mock_mamba_bytes(bool mamba2) {
    quant::MockGgufWriter w;
    const std::string a = mamba2 ? "mamba2" : "mamba";
    const int64_t n_embd = 32;
    const int64_t n_vocab = 50;
    const int64_t n_layer = 2;
    const int64_t d_conv = 4;
    const int64_t d_inner = 32;
    const int64_t d_state = 16;
    const int64_t dt_rank = 8;
    const int64_t n_group = mamba2 ? 1 : 0;
    const int64_t conv_dim = mamba2 ? d_inner + 2 * n_group * d_state : d_inner;
    const int64_t d_in_proj = mamba2 ? d_inner + conv_dim + dt_rank : 2 * d_inner;

    w.add_str("general.architecture", a);
    w.add_str("general.name", "mock-" + a);
    w.add_u32(a + ".context_length", 128);
    w.add_u32(a + ".embedding_length", static_cast<uint32_t>(n_embd));
    w.add_u32(a + ".block_count", static_cast<uint32_t>(n_layer));
    w.add_u32(a + ".feed_forward_length", static_cast<uint32_t>(n_embd * 4));
    w.add_u32(a + ".attention.head_count", 4);
    w.add_u32(a + ".attention.head_count_kv", 4);
    w.add_u32(a + ".attention.key_length", 8);
    w.add_u32(a + ".attention.value_length", 8);
    w.add_u32(a + ".vocab_size", static_cast<uint32_t>(n_vocab));
    w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);

    w.add_u32(a + ".ssm.conv_kernel", static_cast<uint32_t>(d_conv));
    w.add_u32(a + ".ssm.inner_size", static_cast<uint32_t>(d_inner));
    w.add_u32(a + ".ssm.state_size", static_cast<uint32_t>(d_state));
    w.add_u32(a + ".ssm.time_step_rank", static_cast<uint32_t>(dt_rank));
    if (mamba2) {
        w.add_u32(a + ".ssm.group_count", static_cast<uint32_t>(n_group));
    } else {
        w.add_bool(a + ".ssm.dt_b_c_rms", false);
    }

    w.add_tensor("token_embd.weight", {n_embd, n_vocab});
    w.add_tensor("output_norm.weight", {n_embd});
    w.add_tensor("output.weight", {n_embd, n_vocab});

    for (int i = 0; i < n_layer; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        w.add_tensor(b + "attn_norm.weight", {n_embd});
        w.add_tensor(b + "ssm_in.weight", {n_embd, d_in_proj});
        w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
        w.add_tensor(b + "ssm_conv1d.bias", {conv_dim});
        if (mamba2) {
            w.add_tensor(b + "ssm_dt.bias", {dt_rank});
            w.add_tensor(b + "ssm_a", {1, dt_rank});
            w.add_tensor(b + "ssm_d", {1, dt_rank});
            w.add_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group});
        } else {
            w.add_tensor(b + "ssm_x.weight", {d_inner, dt_rank + 2 * d_state});
            w.add_tensor(b + "ssm_dt.weight", {dt_rank, d_inner});
            w.add_tensor(b + "ssm_dt.bias", {d_inner});
            w.add_tensor(b + "ssm_a", {d_state, d_inner});
            w.add_tensor(b + "ssm_d", {d_inner});
        }
        w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
    }
    return w.build();
}

} // namespace

int main() {
    using namespace quant;

    // mock writer -> parser round-trip (metadata + tensor table)
    {
        MockArchSpec spec;
        spec.wire = "llama";
        const auto bytes = build_mock_dense_bytes(spec);
        const auto manifest = parse_mock_gguf(bytes);
        check(manifest.kv.count("general.architecture") == 1, "mock llama architecture kv");
        check(manifest.kv.count("llama.embedding_length") == 1, "mock llama embd kv");
        check(manifest.tensors.count("token_embd.weight") == 1, "mock llama tok_embd tensor");
        check(manifest.tensors.count("blk.0.attn_q.weight") == 1, "mock llama blk0 attn_q");
        check(manifest.tensors.count("blk.1.ffn_down.weight") == 1, "mock llama blk1 ffn_down");
        const auto dims = manifest.tensors.at("token_embd.weight");
        check(dims[0] == 32 && dims[1] == 50, "mock llama tok_embd dims survive wire round-trip");

        // E-119: .quant (QUA1/QMN1) bytes enter through the same factory
        // bytes entry point (magic-sniffed dispatch to the quant loader).
        {
            std::string qerr;
            const std::string qpath = "test_arch_factory_quant_tmp.quant";
            check(write_quant_arch_file(manifest, qpath, &qerr), "write .quant arch file for bytes test");
            std::vector<uint8_t> qbytes;
            {
                std::ifstream in(qpath, std::ios::binary);
                qbytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            }
            check(qbytes.size() > 4 && std::memcmp(qbytes.data(), "QUA1", 4) == 0, ".quant bytes carry QUA1 magic");
            auto qres = make_arch_model_from_bytes(qbytes);
            if (!qres.model) std::printf("quant-bytes factory error: %s\n", qres.error.c_str());
            check(qres.model != nullptr, ".quant bytes factory creates model");
            if (qres.model) {
                check(std::string(arch_wire_name(QuantArch::Llama)) == "llama", "quant-bytes wire name llama");
                check(qres.model->hparams().n_layer() == 2, "quant-bytes mock n_layer");
            }
            auto pres = make_arch_model_from_quant(qpath);
            check(pres.model != nullptr, ".quant path factory creates model");
            std::remove(qpath.c_str());
        }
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

    // ---- W0 registry + W2 archs (mock-file graph evidence) ----
    try {
        check(arch_status_count(ArchStatus::kImplemented) == 148, "registry implemented count");
        check(arch_status_count(ArchStatus::kExcludedUpstreamTest) == 27, "registry upstream-excluded count");
        check(arch_status_count(ArchStatus::kNoImplementation) == 1, "registry no-implementation count (gptj)");
        check(arch_status_count(ArchStatus::kUnknownSentinel) == 1, "registry sentinel count");
        check(arch_status_count(ArchStatus::kPending) == 9, "registry pending count");
        check(arch_status_count(ArchStatus::kExcludedUpstreamTest) == 27, "registry upstream-excluded count");
        check(arch_status_count(ArchStatus::kNoImplementation) == 1, "registry no-implementation count (gptj)");
        check(arch_status_count(ArchStatus::kUnknownSentinel) == 1, "registry sentinel count");
        check(std::string(arch_wire_name(QuantArch::Llama)) == "llama", "wire name llama");
        check(std::string(arch_wire_name(QuantArch::Qwen2moe)) == "qwen2moe", "wire name qwen2moe");
        check(std::string(arch_wire_name(QuantArch::Mamba)) == "mamba", "wire name mamba");
        check(std::string(arch_wire_name(QuantArch::Mamba2)) == "mamba2", "wire name mamba2");
        check(std::string(arch_wire_name(QuantArch::Unknown)) == "(unknown)", "wire name unknown sentinel");
        check(arch_from_wire_name("qwen3") == std::optional<QuantArch>(QuantArch::Qwen3), "wire->arch qwen3");
        check(!arch_from_wire_name("bogus-arch").has_value(), "wire->arch bogus rejected");

        FusionUbatch ub{3, 3, 1};

        // ---- W4 recurrent/SSM families ----
        // mamba (Mamba1 recurrent SSM)
        {
            auto res = make_arch_model_from_bytes(build_mock_mamba_bytes(false));
            if (!res.model) std::printf("mamba factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mamba factory creates model");
            if (res.model) {
                check(res.model->hparams().n_layer() == 2, "mamba mock n_layer");
                check(res.model->hparams().ssm_d_inner == 32, "mamba ssm_d_inner");
                check(res.model->hparams().n_embd_r() == 3 * 32, "mamba n_embd_r");
                check(res.model->hparams().n_embd_s() == 16 * 32, "mamba n_embd_s");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "mamba logits dims");
                check(graph->node_count(FusionOp::kSsmScan) == 2, "mamba scan nodes");
                check(graph->node_count(FusionOp::kSsmConv) == 2, "mamba conv nodes");
                check(graph->node_count(FusionOp::kRecurrentRead) == 2, "mamba conv reads");
                check(graph->node_count(FusionOp::kCpy) == 4, "mamba state write-backs");
            }
        }
        // mamba2 (Mamba2 recurrent SSM)
        {
            auto res = make_arch_model_from_bytes(build_mock_mamba_bytes(true));
            if (!res.model) std::printf("mamba2 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mamba2 factory creates model");
            if (res.model) {
                check(res.model->hparams().n_layer() == 2, "mamba2 mock n_layer");
                check(res.model->hparams().ssm_n_group == 1, "mamba2 ssm_n_group");
                check(res.model->hparams().n_embd_r() == 3 * 64, "mamba2 n_embd_r");
                check(res.model->hparams().n_embd_s() == 16 * 32, "mamba2 n_embd_s");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "mamba2 logits dims");
                check(graph->node_count(FusionOp::kSsmScan) == 2, "mamba2 scan nodes");
                check(graph->node_count(FusionOp::kSsmConv) == 2, "mamba2 conv nodes");
                check(graph->node_count(FusionOp::kRecurrentRead) == 2, "mamba2 conv reads");
                check(graph->node_count(FusionOp::kStateStore) == 4, "mamba2 conv + ssm write-backs");
                check(graph->node_count(FusionOp::kCpy) == 2, "mamba2 ssm write-backs");
            }
        }
        // falcon-h1 (parallel mamba2 + attention + FFN hybrid)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t d_conv = 4, d_inner = 32, d_state = 16, dt_rank = 8;
            const int64_t n_group = 1, conv_dim = d_inner + 2 * n_group * d_state;
            const int64_t d_in_proj = conv_dim + d_inner + dt_rank;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64;

            quant::MockGgufWriter w;
            const std::string a = "falcon-h1";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-" + a);
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", static_cast<uint32_t>(n_embd));
            w.add_u32(a + ".block_count", static_cast<uint32_t>(n_layer));
            w.add_u32(a + ".feed_forward_length", static_cast<uint32_t>(n_ff));
            w.add_u32(a + ".attention.head_count", static_cast<uint32_t>(n_head));
            w.add_u32(a + ".attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
            w.add_u32(a + ".attention.key_length", static_cast<uint32_t>(n_embd_head));
            w.add_u32(a + ".attention.value_length", static_cast<uint32_t>(n_embd_head));
            w.add_u32(a + ".vocab_size", static_cast<uint32_t>(n_vocab));
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", static_cast<uint32_t>(d_conv));
            w.add_u32(a + ".ssm.inner_size", static_cast<uint32_t>(d_inner));
            w.add_u32(a + ".ssm.state_size", static_cast<uint32_t>(d_state));
            w.add_u32(a + ".ssm.time_step_rank", static_cast<uint32_t>(dt_rank));
            w.add_u32(a + ".ssm.group_count", static_cast<uint32_t>(n_group));

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ssm_in.weight", {n_embd, d_in_proj});
                w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                w.add_tensor(b + "ssm_conv1d.bias", {conv_dim});
                w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                w.add_tensor(b + "ssm_a", {1, dt_rank});
                w.add_tensor(b + "ssm_d", {1, dt_rank});
                w.add_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group});
                w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_head * n_head_kv});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_head * n_head_kv});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("falcon-h1 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "falcon-h1 factory creates model");
            check(std::string(arch_wire_name(QuantArch::FalconH1)) == "falcon-h1", "wire name falcon-h1");
            if (res.model) {
                check(res.model->hparams().n_layer() == 2, "falcon-h1 mock n_layer");
                check(res.model->hparams().ssm_d_inner == 32, "falcon-h1 ssm_d_inner");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "falcon-h1 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "falcon-h1 attention nodes");
                check(graph->node_count(FusionOp::kSsmScan) == 2, "falcon-h1 scan nodes");
                check(graph->node_count(FusionOp::kSsmConv) == 2, "falcon-h1 conv nodes");
                check(graph->node_count(FusionOp::kRecurrentRead) == 2, "falcon-h1 conv reads");
                check(graph->node_count(FusionOp::kRope) == 4, "falcon-h1 rope nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 0, "falcon-h1 dense (no moe)");
            }
        }
        // bailingmoe2 (fused QKV + per-head QK norm + dense lead + MoE
        // shared expert + router correction bias + sigmoid gating)
        {
            MockArchSpec spec;
            spec.wire = "bailingmoe2";
            spec.include_output = true;
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.n_ff_shexp = spec.n_ff;
            spec.fused_qkv = true;
            spec.qk_norm_q_dim = 8; // per-head width
            spec.qk_norm_k_dim = 8;
            spec.exp_probs_b = true;
            spec.gating_wire = 2; // sigmoid
            spec.expert_weights_norm = true;
            spec.has_dense_lead = true;
            spec.dense_lead = 1;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("bailingmoe2 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "bailingmoe2 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Bailingmoe2)) == "bailingmoe2", "wire name bailingmoe2");
            if (res.model) {
                check(res.model->hparams().n_expert == 4, "bailingmoe2 n_expert");
                check(res.model->hparams().n_expert_shared == 1, "bailingmoe2 n_expert_shared");
                check(res.model->hparams().n_layer_dense_lead == 1, "bailingmoe2 dense lead");
                check(res.model->hparams().expert_gating_func == 2, "bailingmoe2 sigmoid gating");
                check(res.model->hparams().expert_weights_norm, "bailingmoe2 expert weights norm");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "bailingmoe2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "bailingmoe2 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "bailingmoe2 moe nodes (1 moe layer)");
                check(graph->node_count(FusionOp::kRmsNorm) >= 9, "bailingmoe2 rms norms incl q/k");
            }
            // Same spec with sqrt-softplus gating (wire 4)
            spec.gating_wire = 4;
            auto res4 = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res4.model != nullptr, "bailingmoe2 sqrt-softplus factory creates model");
            if (res4.model) {
                auto graph4 = res4.model->build_arch_graph(ub, {});
                check(graph4->node_count(FusionOp::kSoftplus) == 1, "bailingmoe2 sqrt-softplus softplus node");
                check(graph4->node_count(FusionOp::kSqrt) == 1, "bailingmoe2 sqrt-softplus sqrt node");
            }
        }

        // dbrx (LayerNorm + fused QKV + clamp + attn_out_norm + pure MoE)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "dbrx";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-dbrx");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);
            w.add_f32(a + ".attention.clamp_kqv", 8.0f);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_qkv.weight", {n_embd, n_embd + 2 * n_embd_gqa});
                w.add_tensor(b + "attn_output.weight", {n_embd, n_embd});
                w.add_tensor(b + "attn_out_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("dbrx factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "dbrx factory creates model");
            check(std::string(arch_wire_name(QuantArch::Dbrx)) == "dbrx", "wire name dbrx");
            if (res.model) {
                check(res.model->hparams().n_expert == 4, "dbrx n_expert");
                check(res.model->hparams().f_norm_eps == 1e-5f, "dbrx f_norm_eps");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "dbrx logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "dbrx attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "dbrx moe nodes");
                check(graph->node_count(FusionOp::kClamp) == 6, "dbrx clamp nodes (q/k/v per layer)");
                check(graph->node_count(FusionOp::kRope) == 4, "dbrx rope nodes");
                check(graph->node_count(FusionOp::kNorm) == 5, "dbrx layernorm nodes (attn+ffn per layer + output)");
            }
        }

        // afmoe (attention output gate + dual norms + MoE + shared + correction)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 1;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "afmoe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-afmoe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".leading_dense_block_count", 0);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid
            w.add_f32(a + ".expert_weights_scale", 2.826f);
            w.add_bool(a + ".expert_weights_norm", true);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("afmoe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "afmoe factory creates model");
            check(std::string(arch_wire_name(QuantArch::Afmoe)) == "afmoe", "wire name afmoe");
            if (res.model) {
                check(res.model->hparams().n_expert_shared == 1, "afmoe shared expert count");
                check(res.model->hparams().expert_gating_func == 2, "afmoe sigmoid gating");
                check(res.model->hparams().expert_weights_norm, "afmoe expert weights norm");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "afmoe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "afmoe attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "afmoe moe node");
                check(graph->node_count(FusionOp::kSigmoid) >= 1, "afmoe attention gate sigmoid");
                check(graph->node_count(FusionOp::kMulMat) >= 8, "afmoe shared + proj matmuls");
            }
        }

        // deepseek (v1 MoE: dense lead + routed + shared expert + scale)
        {
            MockArchSpec spec;
            spec.wire = "deepseek";
            spec.include_output = false; // output.weight kTensorDuplicated fallback
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.n_ff_shexp = spec.n_ff;
            spec.has_dense_lead = true;
            spec.dense_lead = 1;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("deepseek factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "deepseek factory creates model");
            check(std::string(arch_wire_name(QuantArch::Deepseek)) == "deepseek", "wire name deepseek");
            if (res.model) {
                check(res.model->hparams().n_layer_dense_lead == 1, "deepseek dense lead");
                check(res.model->hparams().n_expert_shared == 1, "deepseek expert_shared_count");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "deepseek logits");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "deepseek moe node");
                check(graph->node_count(FusionOp::kAttn) == 2, "deepseek attn nodes");
            }
        }

        // lfm2 (hybrid shortconv + attention; per-layer pattern; LFM2 norms)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_shortconv = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "lfm2";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-lfm2");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".shortconv_l_cache", n_shortconv);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 1, 1, 0, });

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("token_embd_norm.weight", {n_embd}); // LFM2 output norm name
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                const bool is_recr = i < 3; // pattern {1,1,1,0}
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                if (is_recr) {
                    w.add_tensor(b + "shortconv.conv.weight", {n_shortconv, n_embd});
                    w.add_tensor(b + "shortconv.in_proj.weight", {n_embd, 3 * n_embd});
                    w.add_tensor(b + "shortconv.out_proj.weight", {n_embd, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_output.weight", {n_embd, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("lfm2 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "lfm2 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Lfm2)) == "lfm2", "wire name lfm2");
            if (res.model) {
                check(res.model->hparams().n_shortconv_l_cache == 4, "lfm2 shortconv cache");
                check(res.model->n_layers() == 4, "lfm2 n_layer");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "lfm2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "lfm2 one attention layer");
                check(graph->node_count(FusionOp::kSsmConv) == 3, "lfm2 shortconv layers");
                check(graph->node_count(FusionOp::kRecurrentRead) == 3, "lfm2 conv reads");
                check(graph->node_count(FusionOp::kRope) == 2, "lfm2 rope (attention q/k)");
                check(graph->node_count(FusionOp::kMulMatId) == 0, "lfm2 dense (no moe)");
            }
        }

        // lfm2moe (shortconv+dense layer0, attention+MoE layer1)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_shortconv = 4, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "lfm2moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-lfm2moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid wire
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".shortconv_l_cache", n_shortconv);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("token_embd_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "shortconv.conv.weight", {n_shortconv, n_embd});
                    w.add_tensor(b + "shortconv.in_proj.weight", {n_embd, 3 * n_embd});
                    w.add_tensor(b + "shortconv.out_proj.weight", {n_embd, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_output.weight", {n_embd, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("lfm2moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "lfm2moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::Lfm2moe)) == "lfm2moe", "wire name lfm2moe");
            if (res.model) {
                check(res.model->hparams().n_layer_dense_lead == 1, "lfm2moe dense lead");
                check(res.model->hparams().n_expert == 4, "lfm2moe n_expert");
                // wire 2 (sigmoid) translated to Fusion kSigmoid == 1 storage
                check(res.model->hparams().expert_gating_func == 1, "lfm2moe gating translated sigmoid");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "lfm2moe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "lfm2moe one attention layer");
                check(graph->node_count(FusionOp::kSsmConv) == 1, "lfm2moe one shortconv layer");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "lfm2moe one MoE layer");
                check(graph->node_count(FusionOp::kRecurrentRead) == 1, "lfm2moe conv read");
            }
        }

        // glm4moe (attn_post_norm as FFN norm + optional QK norms + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "glm4moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-glm4moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_bool(a + ".expert_weights_norm", true);
            // expert_gating_func absent -> loader defaults wire NONE to SIGMOID (2)
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("glm4moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "glm4moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::Glm4Moe)) == "glm4moe", "wire name glm4moe");
            if (res.model) {
                check(res.model->hparams().expert_gating_func == 2, "glm4moe gating defaults sigmoid wire");
                check(res.model->hparams().n_layer_dense_lead == 1, "glm4moe dense lead");
                check(res.model->hparams().expert_weights_norm, "glm4moe weights norm");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "glm4moe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "glm4moe attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "glm4moe moe node");
                check(graph->node_count(FusionOp::kRmsNorm) >= 8, "glm4moe rms norms incl qk+post");
            }
        }

        // jamba (mamba layer + dense, attention-no-rope layer + MoE)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t d_inner = 64, d_state = 16, dt_rank = 8, d_conv = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "jamba";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-jamba");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", dt_rank);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_in.weight", {n_embd, 2 * d_inner});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, d_inner});
                    w.add_tensor(b + "ssm_conv1d.bias", {d_inner});
                    w.add_tensor(b + "ssm_x.weight", {d_inner, dt_rank + 2 * d_state});
                    w.add_tensor(b + "ssm_dt_norm.weight", {dt_rank});
                    w.add_tensor(b + "ssm_dt.weight", {dt_rank, d_inner});
                    w.add_tensor(b + "ssm_dt.bias", {d_inner});
                    w.add_tensor(b + "ssm_b_norm.weight", {d_state});
                    w.add_tensor(b + "ssm_c_norm.weight", {d_state});
                    w.add_tensor(b + "ssm_a", {d_state, d_inner});
                    w.add_tensor(b + "ssm_d", {d_inner});
                    w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_output.weight", {n_embd, n_embd});
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("jamba factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "jamba factory creates model");
            check(std::string(arch_wire_name(QuantArch::Jamba)) == "jamba", "wire name jamba");
            if (res.model) {
                check(res.model->hparams().ssm_d_inner == 64, "jamba ssm_d_inner");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "jamba logits dims");
                check(graph->node_count(FusionOp::kSsmScan) == 1, "jamba mamba scan node");
                check(graph->node_count(FusionOp::kAttn) == 1, "jamba attention node");
                check(graph->node_count(FusionOp::kRope) == 0, "jamba no-rope attention");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "jamba moe node");
                check(graph->node_count(FusionOp::kRecurrentRead) == 1, "jamba conv read");
                check(graph->node_count(FusionOp::kCpy) == 2, "jamba state write-backs");
            }
        }

        // granitehybrid (mamba2 layer + MoE/shared, attention layer + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t d_inner = 64, d_state = 16, dt_rank = 8, d_conv = 4, n_group = 1;
            const int64_t conv_dim = d_inner + 2 * n_group * d_state;
            const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + dt_rank;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4, n_ff_shexp = 32;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "granitehybrid";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-granitehybrid");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff_shexp);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".logit_scale", 2.0f);
            w.add_f32(a + ".residual_scale", 0.5f);
            w.add_f32(a + ".embedding_scale", 1.5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", dt_rank);
            w.add_u32(a + ".ssm.group_count", n_group);
            w.add_bool(a + ".rope.scaling.finetuned", true);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_in.weight", {n_embd, d_in_proj});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                    w.add_tensor(b + "ssm_conv1d.bias", {conv_dim});
                    w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                    w.add_tensor(b + "ssm_a", {1, dt_rank});
                    w.add_tensor(b + "ssm_d", {1, dt_rank});
                    w.add_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group});
                    w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                }
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_shexp});
                w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_shexp, n_embd});
                w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_shexp});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("granitehybrid factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "granitehybrid factory creates model");
            check(std::string(arch_wire_name(QuantArch::GraniteHybrid)) == "granitehybrid", "wire name granitehybrid");
            if (res.model) {
                check(res.model->hparams().f_logit_scale == 2.0f, "granitehybrid logit scale");
                check(res.model->hparams().f_residual_scale == 0.5f, "granitehybrid residual scale");
                check(res.model->hparams().rope_enabled, "granitehybrid rope enabled");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "granitehybrid logits dims");
                check(graph->node_count(FusionOp::kSsmScan) == 1, "granitehybrid scan node");
                check(graph->node_count(FusionOp::kAttn) == 1, "granitehybrid attn node");
                check(graph->node_count(FusionOp::kRope) == 2, "granitehybrid rope nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "granitehybrid moe nodes");
                check(graph->node_count(FusionOp::kRecurrentRead) == 1, "granitehybrid conv read");
            }
        }

        // grovemoe (main + chunk experts chained, shared router probs)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 1;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_ff_chexp = 16, n_expert = 8, n_chunk = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "grovemoe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-grovemoe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_chunk_feed_forward_length", n_ff_chexp);
            w.add_f32(a + ".expert_group_scale", 0.5f);
            w.add_u32(a + ".experts_per_group", 2);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            const std::string b = "blk.0.";
            w.add_tensor(b + "attn_norm.weight", {n_embd});
            w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
            w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
            w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
            w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
            w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
            w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
            w.add_tensor(b + "ffn_norm.weight", {n_embd});
            w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
            w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
            w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
            w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
            w.add_tensor(b + "ffn_gate_chexps.weight", {n_embd, n_ff_chexp, n_chunk});
            w.add_tensor(b + "ffn_down_chexps.weight", {n_ff_chexp, n_embd, n_chunk});
            w.add_tensor(b + "ffn_up_chexps.weight", {n_embd, n_ff_chexp, n_chunk});

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("grovemoe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "grovemoe factory creates model");
            check(std::string(arch_wire_name(QuantArch::Grovemoe)) == "grovemoe", "wire name grovemoe");
            if (res.model) {
                check(res.model->hparams().n_group_experts == 2, "grovemoe experts_per_group");
                check(res.model->hparams().expert_group_scale == 0.5f, "grovemoe group scale");
                check(res.model->hparams().n_ff_chexp == 16, "grovemoe chunk ff");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "grovemoe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "grovemoe attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "grovemoe main+chunk moe nodes");
                {
                    // Chunk branch must read the shared FFN input (same x node
                    // as main MoE) with remap divisor recorded in fparams[1].
                    const FusionArchNode* main_moe = nullptr;
                    const FusionArchNode* chunk_moe = nullptr;
                    for (const auto& n : graph->nodes()) {
                        if (n.op == FusionOp::kMulMatId) {
                            if (main_moe == nullptr) main_moe = &n;
                            else chunk_moe = &n;
                        }
                    }
                    check(main_moe != nullptr && chunk_moe != nullptr, "grovemoe both moe nodes found");
                    if (main_moe != nullptr && chunk_moe != nullptr) {
                        check(chunk_moe->inputs.size() >= 4 && main_moe->inputs.size() >= 4 &&
                                  chunk_moe->inputs[3] == main_moe->inputs[3],
                              "grovemoe chunk reads shared ffn input");
                        check(chunk_moe->fparams[1] == 2.0f, "grovemoe chunk remap divisor recorded");
                        check(chunk_moe->iparams[1] == 2, "grovemoe chunk top-k clamped to chunk count");
                    }
                }
                check(graph->node_count(FusionOp::kRope) == 2, "grovemoe rope nodes");
                check(graph->node_count(FusionOp::kScale) >= 1, "grovemoe group scale node");
            }
        }

        // llada-moe (non-causal cacheless attention + per-head QK norms + pure MoE)
        {
            MockArchSpec spec;
            spec.wire = "llada-moe";
            spec.include_output = true;
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("llada-moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "llada-moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::LladaMoe)) == "llada-moe", "wire name llada-moe");
            if (res.model) {
                check(!res.model->hparams().causal_attn, "llada-moe non-causal");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "llada-moe logits dims");
                check(graph->node_count(FusionOp::kAttnNoCache) == 2, "llada-moe cacheless attn nodes");
                check(graph->node_count(FusionOp::kAttn) == 0, "llada-moe no cached attn");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "llada-moe moe nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 4, "llada-moe qk rms norms");
            }
        }

        // minicpm5-moe (attention output gate + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "minicpm5_moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-minicpm5_moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            // expert_gating_func absent -> sigmoid default in graph builder

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("minicpm5_moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "minicpm5_moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::Minicpm5Moe)) == "minicpm5_moe", "wire name minicpm5_moe");
            if (res.model) {
                check(res.model->hparams().n_layer_dense_lead == 1, "minicpm5_moe dense lead");
                check(res.model->hparams().expert_weights_norm, "minicpm5_moe weights norm");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "minicpm5_moe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "minicpm5_moe attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "minicpm5_moe moe node");
                check(graph->node_count(FusionOp::kSigmoid) >= 2, "minicpm5_moe attention gate sigmoids");
                check(graph->node_count(FusionOp::kRope) == 4, "minicpm5_moe rope nodes");
            }
        }

        // nemotron_h (mamba2 block + attention block + seq-MoE FFN block)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 3;
            const int64_t d_inner = 64, d_state = 16, dt_rank = 8, d_conv = 4, n_group = 1;
            const int64_t conv_dim = d_inner + 2 * n_group * d_state;
            const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + dt_rank;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "nemotron_h";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-nemotron_h");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", dt_rank);
            w.add_u32(a + ".ssm.group_count", n_group);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_in.weight", {n_embd, d_in_proj});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                    w.add_tensor(b + "ssm_conv1d.bias", {conv_dim});
                    w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                    w.add_tensor(b + "ssm_a", {1, dt_rank});
                    w.add_tensor(b + "ssm_d", {1, dt_rank});
                    w.add_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group});
                    w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
                } else if (i == 1) {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("nemotron_h factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "nemotron_h factory creates model");
            check(std::string(arch_wire_name(QuantArch::NemotronH)) == "nemotron_h", "wire name nemotron_h");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "nemotron_h logits dims");
                check(graph->node_count(FusionOp::kSsmScan) == 1, "nemotron_h mamba2 scan node");
                check(graph->node_count(FusionOp::kAttn) == 1, "nemotron_h attention node");
                check(graph->node_count(FusionOp::kRope) == 0, "nemotron_h no-rope attention");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "nemotron_h seq moe node");
                check(graph->node_count(FusionOp::kRecurrentRead) == 1, "nemotron_h conv read");
                bool seq_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId && n.iparams[7] == 1) seq_seen = true;
                }
                check(seq_seen, "nemotron_h seq moe mode recorded");
            }
        }

        // nemotron_h_moe (trunk = nemotron_h; mamba2 block + seq-MoE FFN block)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t d_inner = 64, d_state = 16, dt_rank = 8, d_conv = 4, n_group = 1;
            const int64_t conv_dim = d_inner + 2 * n_group * d_state;
            const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + dt_rank;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;

            quant::MockGgufWriter w;
            const std::string a = "nemotron_h_moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-nemotron_h_moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", dt_rank);
            w.add_u32(a + ".ssm.group_count", n_group);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_in.weight", {n_embd, d_in_proj});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                    w.add_tensor(b + "ssm_conv1d.bias", {conv_dim});
                    w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                    w.add_tensor(b + "ssm_a", {1, dt_rank});
                    w.add_tensor(b + "ssm_d", {1, dt_rank});
                    w.add_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group});
                    w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("nemotron_h_moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "nemotron_h_moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::NemotronHMoe)) == "nemotron_h_moe", "wire name nemotron_h_moe");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "nemotron_h_moe logits dims");
                check(graph->node_count(FusionOp::kSsmScan) == 1, "nemotron_h_moe scan node");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "nemotron_h_moe seq moe node");
                bool seq_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId && n.iparams[7] == 1) seq_seen = true;
                }
                check(seq_seen, "nemotron_h_moe seq mode recorded");
            }
        }

        // cohere2moe (parallel FFN + SWA pattern + dense lead + MoE/shared x0.5)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "cohere2moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-cohere2moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 1, 1, 0});
            w.add_f32(a + ".logit_scale", 2.0f);
            w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);
            // rms epsilon absent -> LayerNorm branch; gating absent -> sigmoid

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("cohere2moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "cohere2moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::Cohere2moe)) == "cohere2moe", "wire name cohere2moe");
            if (res.model) {
                check(res.model->hparams().n_swa == 64, "cohere2moe sliding window");
                check(res.model->hparams().expert_gating_func == 2, "cohere2moe gating defaults sigmoid wire");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(3), "cohere2moe swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "cohere2moe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "cohere2moe attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 3, "cohere2moe moe nodes");
                check(graph->node_count(FusionOp::kRope) == 6, "cohere2moe rope on swa+dense-prefix layers");
                check(graph->node_count(FusionOp::kScale) >= 4, "cohere2moe shared-sum + logit scales");
                check(graph->node_count(FusionOp::kNorm) >= 5, "cohere2moe layernorm nodes");
            }
        }

        // exaone-moe (SWA period 4 + QK norms + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "exaone-moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-exaone-moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_gating_func", 1); // softmax wire
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".attention.sliding_window", 128);
            // no sliding_window_pattern key -> default period 4
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("exaone-moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "exaone-moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::ExaoneMoe)) == "exaone-moe", "wire name exaone-moe");
            if (res.model) {
                check(res.model->hparams().n_swa == 128, "exaone-moe sliding window");
                check(res.model->hparams().expert_gating_func == 1, "exaone-moe softmax gating wire");
                check(res.model->hparams().is_swa(0) && res.model->hparams().is_swa(2) &&
                          !res.model->hparams().is_swa(3),
                      "exaone-moe swa pattern period 4");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "exaone-moe logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "exaone-moe attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 3, "exaone-moe moe nodes");
                check(graph->node_count(FusionOp::kRope) == 6, "exaone-moe rope on swa layers only");
            }
        }

        // laguna (softplus attn gate per-element + SWA + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "laguna";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-laguna");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_shared_feed_forward_length", n_ff);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".attention.sliding_window", 128);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            // gating absent -> sigmoid default; shared count absent -> 1

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_embd_head * n_head}); // per-element gate
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("laguna factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "laguna factory creates model");
            check(std::string(arch_wire_name(QuantArch::Laguna)) == "laguna", "wire name laguna");
            if (res.model) {
                check(res.model->hparams().n_swa == 128, "laguna sliding window");
                check(res.model->hparams().n_expert_shared == 1, "laguna shared default 1");
                check(!res.model->hparams().is_swa(0) && res.model->hparams().is_swa(1), "laguna swa dense-first pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "laguna logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "laguna attn nodes");
                check(graph->node_count(FusionOp::kSoftplus) == 2, "laguna softplus gate nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "laguna moe node");
                check(graph->node_count(FusionOp::kRope) == 4, "laguna rope nodes");
            }
        }

        // lfm3 (shortconv + gated SWA attention + sandwich post norms)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 3;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_shortconv = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "lfm3";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-lfm3");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".shortconv.l_cache", n_shortconv);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0, 1});
            w.add_f32(a + ".rope.freq_base_swa", 5000.0f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                const bool is_recr = i != 1;
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                if (is_recr) {
                    w.add_tensor(b + "shortconv.conv.weight", {n_shortconv, n_embd});
                    w.add_tensor(b + "shortconv.in_proj.weight", {n_embd, 3 * n_embd});
                    w.add_tensor(b + "shortconv.out_proj.weight", {n_embd, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, n_head});
                    w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("lfm3 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "lfm3 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Lfm3)) == "lfm3", "wire name lfm3");
            if (res.model) {
                check(res.model->hparams().n_swa == 64, "lfm3 sliding window");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "lfm3 swa pattern");
                check(res.model->hparams().causal_attn, "lfm3 causal default");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "lfm3 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "lfm3 one attention layer");
                check(graph->node_count(FusionOp::kSsmConv) == 2, "lfm3 shortconv layers");
                check(graph->node_count(FusionOp::kRecurrentRead) == 2, "lfm3 conv reads");
                check(graph->node_count(FusionOp::kSigmoid) >= 1, "lfm3 per-head gate sigmoid");
                check(graph->node_count(FusionOp::kRmsNorm) >= 12, "lfm3 sandwich norms incl qk+post");
                check(graph->node_count(FusionOp::kMulMatId) == 0, "lfm3 dense (no moe)");
            }
        }

        // maion-coder (SWA pattern + interleave latent MoE + post norms)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4, latent = 16;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "maion-coder";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-maion-coder");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".interleave_moe_layer_step", 2);
            w.add_u32(a + ".moe_latent_size", latent);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 1, 0, 0});
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                const bool is_moe = (i + 1) % 2 == 0;
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (is_moe) {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_latent_down.weight", {n_embd, latent});
                    w.add_tensor(b + "ffn_gate_exps.weight", {latent, n_ff, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {latent, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, latent, n_expert});
                    w.add_tensor(b + "ffn_latent_up.weight", {latent, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("maion-coder factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "maion-coder factory creates model");
            check(std::string(arch_wire_name(QuantArch::MaionCoder)) == "maion-coder", "wire name maion-coder");
            if (res.model) {
                check(res.model->hparams().n_moe_layer_step == 2, "maion-coder moe step");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(2), "maion-coder swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "maion-coder logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "maion-coder attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "maion-coder interleaved moe nodes");
                check(graph->node_count(FusionOp::kRope) == 8, "maion-coder rope nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 16, "maion-coder post+qk norms");
            }
        }

        // deepseek2 (MLA decompressed + LoRA Q + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t q_lora = 16, kv_lora = 16;
            const int64_t n_ff = 64, n_expert = 4;

            quant::MockGgufWriter w;
            const std::string a = "deepseek2";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-deepseek2");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.q_lora_rank", q_lora);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            // expert_gating_func absent -> softmax default (wire 1)

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q_a.weight", {n_embd, q_lora});
                w.add_tensor(b + "attn_q_a_norm.weight", {q_lora});
                w.add_tensor(b + "attn_q_b.weight", {q_lora, n_head * head_k});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("deepseek2 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "deepseek2 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Deepseek2)) == "deepseek2", "wire name deepseek2");
            if (res.model) {
                check(res.model->hparams().n_lora_kv == 16, "deepseek2 kv lora rank");
                check(res.model->hparams().expert_gating_func == 1, "deepseek2 gating defaults softmax wire");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "deepseek2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "deepseek2 attn nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "deepseek2 rope nodes (q+k per layer)");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "deepseek2 moe node");
                check(graph->node_count(FusionOp::kRepeat) == 2, "deepseek2 k_pe repeat nodes");
            }
        }

        // dream (dense diffusion: non-causal cacheless attn + output bias)
        {
            MockArchSpec spec;
            spec.wire = "dream";
            spec.include_output = true;
            spec.output_bias = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("dream factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "dream factory creates model");
            check(std::string(arch_wire_name(QuantArch::Dream)) == "dream", "wire name dream");
            if (res.model) {
                check(!res.model->hparams().causal_attn, "dream non-causal");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "dream logits dims");
                check(graph->node_count(FusionOp::kAttnNoCache) == 2, "dream cacheless attn nodes");
                check(graph->node_count(FusionOp::kAttn) == 0, "dream no cached attn");
                check(graph->node_count(FusionOp::kMulMatId) == 0, "dream dense (no moe)");
            }
        }

        // flint (SWA+rope patterns + QK norms + sinks + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "flint";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-flint");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid wire
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 1, 0, 0});
            w.add_u32_array(a + ".attention.rope_pattern", {1, 1, 0, 0});
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_sinks.weight", {n_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("flint factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "flint factory creates model");
            check(std::string(arch_wire_name(QuantArch::Flint)) == "flint", "wire name flint");
            if (res.model) {
                check(res.model->hparams().n_swa == 64, "flint sliding window");
                check(res.model->hparams().expert_gating_func == 2, "flint sigmoid gating wire");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(2), "flint swa pattern");
                check(res.model->hparams().has_rope(0) && !res.model->hparams().has_rope(2), "flint rope pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "flint logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "flint attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 3, "flint moe nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "flint rope on pattern layers only");
            }
        }

        // kolibri1 (SWA pattern + post norms + pure MoE/shared every layer)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "kolibri1";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-kolibri1");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid wire
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 1, 0, 0});
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("kolibri1 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "kolibri1 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Kolibri1)) == "kolibri1", "wire name kolibri1");
            if (res.model) {
                check(res.model->hparams().n_expert_shared == 1, "kolibri1 shared count");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(2), "kolibri1 swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "kolibri1 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "kolibri1 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 4, "kolibri1 moe every layer");
                check(graph->node_count(FusionOp::kRope) == 4, "kolibri1 rope on swa layers only");
                check(graph->node_count(FusionOp::kRmsNorm) >= 20, "kolibri1 post+qk norms");
            }
        }

        // beam (NoPE scale + biased attn gate + residual scaling + sandwich norms)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 4;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "beam";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-beam");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0, 1, 0});
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".final_logit_softcapping", 30.0f);
            // gating absent -> sigmoid default

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_gate.bias", {n_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("beam factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "beam factory creates model");
            check(std::string(arch_wire_name(QuantArch::Beam)) == "beam", "wire name beam");
            if (res.model) {
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "beam swa pattern");
                check(res.model->hparams().f_final_logit_softcapping == 30.0f, "beam final softcap");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "beam logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "beam attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 3, "beam moe nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "beam rope on swa layers only");
                check(graph->node_count(FusionOp::kSigmoid) >= 4, "beam attn gate sigmoids");
                check(graph->node_count(FusionOp::kScale) >= 16, "beam residual scaling nodes");
            }
        }

        // maple (SWA pattern + QK norms + swiglu-clamp MoE every layer)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "maple";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-maple");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});
            w.add_f32(a + ".swiglu_clamp_exp", 7.0f);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("maple factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "maple factory creates model");
            check(std::string(arch_wire_name(QuantArch::Maple)) == "maple", "wire name maple");
            if (res.model) {
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "maple swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "maple logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "maple attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "maple moe every layer");
                bool clamp_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId &&
                        n.iparams[2] == static_cast<int64_t>(FusionFfnAct::kSwigluClamp) && n.fparams[2] == 7.0f) {
                        clamp_seen = true;
                    }
                }
                check(clamp_seen, "maple swiglu clamp act+limit recorded");
                check(graph->node_count(FusionOp::kRope) == 2, "maple rope on swa layer only");
            }
        }

        // clover_moe (gated-delta layer + full-attention layer + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t d_state = 8, dt_rank = 4, n_group = 2, d_conv = 4;
            const int64_t d_inner = d_state * dt_rank; // 32
            const int64_t key_dim = d_state * n_group;         // 16
            const int64_t value_dim = d_state * dt_rank;       // 32
            const int64_t conv_dim = key_dim * 2 + value_dim;  // 64
            const int64_t n_head = 4, n_embd_head = 8;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head;

            quant::MockGgufWriter w;
            const std::string a = "clover_moe";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-clover_moe");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", dt_rank);
            w.add_u32(a + ".ssm.group_count", n_group);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "attn_qkv.weight", {n_embd, conv_dim});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, value_dim});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                    w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                    w.add_tensor(b + "ssm_a", {dt_rank});
                    w.add_tensor(b + "ssm_beta.weight", {n_embd, dt_rank});
                    w.add_tensor(b + "ssm_alpha.weight", {n_embd, dt_rank});
                    w.add_tensor(b + "ssm_norm.weight", {d_state});
                    w.add_tensor(b + "ssm_out.weight", {value_dim, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head * 2});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                }
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_gate_inp_shexp.weight", {n_embd});
                w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("clover_moe factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "clover_moe factory creates model");
            check(std::string(arch_wire_name(QuantArch::CloverMoe)) == "clover_moe", "wire name clover_moe");
            if (res.model) {
                check(res.model->hparams().ssm_d_inner == 32, "clover_moe ssm_d_inner");
                check(res.model->hparams().n_embd_r() == 3 * 64, "clover_moe n_embd_r");
                check(res.model->hparams().n_embd_s() == 8 * 32, "clover_moe n_embd_s");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "clover_moe logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "clover_moe delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 1, "clover_moe conv node");
                check(graph->node_count(FusionOp::kAttn) == 1, "clover_moe full attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "clover_moe moe nodes");
                check(graph->node_count(FusionOp::kRecurrentRead) >= 2, "clover_moe state reads");
                check(graph->node_count(FusionOp::kL2Norm) == 2, "clover_moe l2 norm nodes");
            }
        }

        // ergo (SWA + QK norms + resid scales + seq MoE post-exp-norm)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "ergo";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-ergo");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            // gating absent -> sigmoid default in graph builder

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "attn_resid_scale.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_resid_scale.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_post_exp_norm.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_post_shexp_norm.weight", {n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("ergo factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "ergo factory creates model");
            check(std::string(arch_wire_name(QuantArch::Ergo)) == "ergo", "wire name ergo");
            if (res.model) {
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "ergo swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "ergo logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "ergo attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "ergo seq moe node");
                check(graph->node_count(FusionOp::kRope) == 2, "ergo rope on swa layer only");
                bool seq_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId) {
                        seq_seen = n.iparams[7] == 1 && n.inputs.size() == 5;
                    }
                }
                check(seq_seen, "ergo seq moe + post_exp_norm input recorded");
            }
        }

        // qwen3next (gated-delta layer + full-attention layer + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t d_state = 8, dt_rank = 4, n_group = 2, d_conv = 4;
            const int64_t d_inner = d_state * dt_rank;
            const int64_t key_dim = d_state * n_group;
            const int64_t value_dim = d_state * dt_rank;
            const int64_t conv_dim = key_dim * 2 + value_dim;
            const int64_t n_head = 4, n_embd_head = 8;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head;

            quant::MockGgufWriter w;
            const std::string a = "qwen3next";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-qwen3next");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", dt_rank);
            w.add_u32(a + ".ssm.group_count", n_group);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "attn_qkv.weight", {n_embd, conv_dim});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, value_dim});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                    w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                    w.add_tensor(b + "ssm_a", {dt_rank});
                    w.add_tensor(b + "ssm_beta_alpha.weight", {n_embd, 2 * dt_rank});
                    w.add_tensor(b + "ssm_norm.weight", {d_state});
                    w.add_tensor(b + "ssm_out.weight", {value_dim, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head * 2});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                    w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                }
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_gate_inp_shexp.weight", {n_embd});
                w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("qwen3next factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "qwen3next factory creates model");
            check(std::string(arch_wire_name(QuantArch::Qwen3next)) == "qwen3next", "wire name qwen3next");
            if (res.model) {
                check(res.model->hparams().ssm_d_inner == 32, "qwen3next ssm_d_inner");
                check(res.model->hparams().n_embd_r() == 3 * 64, "qwen3next n_embd_r");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "qwen3next logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "qwen3next delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 1, "qwen3next conv node");
                check(graph->node_count(FusionOp::kAttn) == 1, "qwen3next full attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "qwen3next moe nodes");
                check(graph->node_count(FusionOp::kRepeat) == 2, "qwen3next head repeat interleave");
            }
        }

        // bailingmoe3 (KDA layer + MLA layer + dense lead + clamped MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t head_dim = 8, d_inner = 32, d_conv = 4;
            const int64_t n_head = 4, head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t kv_lora = 16, q_lora = 16;
            const int64_t n_ff = 64, n_expert = 4;

            quant::MockGgufWriter w;
            const std::string a = "bailingmoe3";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-bailingmoe3");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            w.add_u32(a + ".attention.q_lora_rank", q_lora);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".kda.head_dim", head_dim);
            w.add_bool(a + ".kda.safe_gate", true);
            w.add_f32(a + ".kda.gate_lower_bound", -5.0f);
            w.add_f32(a + ".swiglu_clamp_exp", 7.0f);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid wire
            w.add_bool(a + ".expert_weights_norm", true);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_conv1d_q.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_k.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_v.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "attn_q.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_k.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_v.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_f_a.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_beta.weight", {n_embd, n_head});
                    w.add_tensor(b + "ssm_a", {1, n_head});
                    w.add_tensor(b + "ssm_dt.bias", {d_inner});
                    w.add_tensor(b + "ssm_g_a.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_norm.weight", {head_dim});
                    w.add_tensor(b + "attn_output.weight", {d_inner, n_embd});
                } else {
                    w.add_tensor(b + "attn_q_a.weight", {n_embd, q_lora});
                    w.add_tensor(b + "attn_q_a_norm.weight", {q_lora});
                    w.add_tensor(b + "attn_q_b.weight", {q_lora, n_head * head_k});
                    w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                    w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                    w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                    w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, n_head});
                    w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                }
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("bailingmoe3 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "bailingmoe3 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Bailingmoe3)) == "bailingmoe3", "wire name bailingmoe3");
            if (res.model) {
                check(res.model->hparams().kda_gate_lower_bound == -5.0f, "bailingmoe3 kda gate bound");
                check(res.model->hparams().n_embd_head_kda == 8, "bailingmoe3 kda head dim");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "bailingmoe3 logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "bailingmoe3 delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 3, "bailingmoe3 kda conv nodes");
                check(graph->node_count(FusionOp::kAttn) == 1, "bailingmoe3 mla attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "bailingmoe3 moe node");
                bool clamp_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId &&
                        n.iparams[2] == static_cast<int64_t>(FusionFfnAct::kSwigluClamp) && n.fparams[2] == 7.0f) {
                        clamp_seen = true;
                    }
                }
                check(clamp_seen, "bailingmoe3 swiglu clamp recorded");
            }
        }

        // kimi-linear (KDA layer + MLA layer (no rope) + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t head_dim = 8, d_inner = 32, d_conv = 4;
            const int64_t n_head = 4, head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t kv_lora = 16;
            const int64_t n_ff = 64, n_expert = 4;

            quant::MockGgufWriter w;
            const std::string a = "kimi-linear";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-kimi-linear");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            // q_lora absent -> direct wq path on MLA layers
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".kda.head_dim", head_dim);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid wire
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".expert_weights_scale", 2.446f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_conv1d_q.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_k.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_v.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "attn_q.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_k.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_v.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_f_a.weight", {n_embd, head_dim});
                    w.add_tensor(b + "ssm_f_b.weight", {head_dim, d_inner});
                    w.add_tensor(b + "ssm_beta.weight", {n_embd, n_head});
                    w.add_tensor(b + "ssm_a", {1, n_head});
                    w.add_tensor(b + "ssm_dt.bias", {d_inner});
                    w.add_tensor(b + "ssm_g_a.weight", {n_embd, head_dim});
                    w.add_tensor(b + "ssm_g_b.weight", {head_dim, d_inner});
                    w.add_tensor(b + "ssm_norm.weight", {head_dim});
                    w.add_tensor(b + "attn_output.weight", {d_inner, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_head * head_k});
                    w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                    w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                    w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                    w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                    w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                }
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("kimi-linear factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "kimi-linear factory creates model");
            check(std::string(arch_wire_name(QuantArch::KimiLinear)) == "kimi-linear", "wire name kimi-linear");
            if (res.model) {
                check(res.model->hparams().n_embd_head_kda == 8, "kimi-linear kda head dim");
                check(res.model->hparams().expert_weights_scale == 2.446f, "kimi-linear routed scale");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "kimi-linear logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "kimi-linear delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 3, "kimi-linear kda conv nodes");
                check(graph->node_count(FusionOp::kAttn) == 1, "kimi-linear mla attn node");
                check(graph->node_count(FusionOp::kRope) == 0, "kimi-linear no-rope mla");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "kimi-linear moe node");
            }
        }

        // minimax-01 (lightning layer + softmax layer + MoE every layer)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_embd_head = 8;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head;

            quant::MockGgufWriter w;
            const std::string a = "minimax-01";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-minimax-01");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".residual_scale", 0.5f);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "attn_norm_2.weight", {n_embd_head * n_head});
                    w.add_tensor(b + "attn_qkv.weight", {n_embd, 3 * n_embd_head * n_head});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, n_embd_head * n_head});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                }
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("minimax-01 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "minimax-01 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Minimax01)) == "minimax-01", "wire name minimax-01");
            if (res.model) {
                check(res.model->hparams().f_residual_scale == 0.5f, "minimax-01 residual scale");
                check(res.model->hparams().n_embd_s() == 8 * 32, "minimax-01 lightning state size");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "minimax-01 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "minimax-01 softmax attn node");
                check(graph->node_count(FusionOp::kMulMat) >= 8, "minimax-01 lightning matmuls");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "minimax-01 moe nodes");
                check(graph->node_count(FusionOp::kRecurrentRead) == 1, "minimax-01 state read");
                check(graph->node_count(FusionOp::kCpy) >= 1, "minimax-01 state writeback");
            }
        }

        // muse-spark (weightless norms + resid scales + latent MoE + SWA)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4, latent = 16;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "muse-spark";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-muse-spark");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".post_norm_epsilon", 1e-6f);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});
            w.add_f32(a + ".rope.freq_base_swa", 5000.0f);
            w.add_f32(a + ".final_logit_softcapping", 30.0f);
            w.add_f32(a + ".logit_scale", 2.0f);
            w.add_u32(a + ".moe_latent_size", latent);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_u32(a + ".expert_gating_func", 2); // sigmoid wire
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                w.add_tensor(b + "attn_resid_alpha.weight", {n_embd});
                w.add_tensor(b + "attn_resid_beta.weight", {n_embd});
                w.add_tensor(b + "ffn_resid_alpha.weight", {n_embd});
                w.add_tensor(b + "ffn_resid_beta.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                w.add_tensor(b + "ffn_latent_down.weight", {n_embd, latent});
                w.add_tensor(b + "ffn_latent_up.weight", {latent, n_embd});
                w.add_tensor(b + "ffn_pre_exp_norm.weight", {latent});
                w.add_tensor(b + "ffn_post_exp_norm.weight", {latent});
                w.add_tensor(b + "ffn_gate_exps.weight", {latent, n_ff, n_expert});
                w.add_tensor(b + "ffn_up_exps.weight", {latent, n_ff, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff, latent, n_expert});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("muse-spark factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "muse-spark factory creates model");
            check(std::string(arch_wire_name(QuantArch::MuseSpark)) == "muse-spark", "wire name muse-spark");
            if (res.model) {
                check(res.model->hparams().f_post_norm_eps == 1e-6f, "muse-spark post norm eps");
                check(res.model->hparams().f_final_logit_softcapping == 30.0f, "muse-spark final softcap");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "muse-spark swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "muse-spark logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "muse-spark attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "muse-spark moe nodes");
                check(graph->node_count(FusionOp::kRope) == 2, "muse-spark rope on swa layer only");
                bool post_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId && n.inputs.size() == 6) post_seen = true;
                }
                check(post_seen, "muse-spark post_exp_norm input recorded");
            }
        }

        // step35 (SWA pattern + optional QK norms/gate + dense/MoE probed FFN)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = n_embd / n_head;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "step35";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-step35");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});
            w.add_f32(a + ".swiglu_clamp_exp", 7.0f);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_bool(a + ".expert_weights_norm", true);
            // gating absent -> sigmoid default in graph builder

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("step35 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "step35 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Step35)) == "step35", "wire name step35");
            if (res.model) {
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "step35 swa pattern");
                check(res.model->hparams().expert_gating_func == 2, "step35 gating defaults sigmoid wire");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "step35 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "step35 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "step35 moe node");
                check(graph->node_count(FusionOp::kSigmoid) >= 2, "step35 attn gate sigmoids");
                bool clamp_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId &&
                        n.iparams[2] == static_cast<int64_t>(FusionFfnAct::kSwigluClamp)) {
                        clamp_seen = true;
                    }
                }
                check(clamp_seen, "step35 swiglu clamp recorded");
            }
        }

        // mimo2 (SWA pattern + sinks + value scale + dense/MoE probed FFN)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 4, n_embd_head = 8;
            const int64_t n_ff = 64, n_expert = 4;
            const int64_t n_embd_gqa = n_embd_head * n_head_kv;

            quant::MockGgufWriter w;
            const std::string a = "mimo2";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-mimo2");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", n_embd_head);
            w.add_u32(a + ".attention.value_length", n_embd_head);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".attention.sliding_window", 64);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});
            w.add_f32(a + ".attention.value_scale", 1.5f);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_qkv.weight", {n_embd, n_embd_head * n_head + 2 * n_embd_gqa});
                w.add_tensor(b + "attn_sinks.weight", {n_head});
                w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("mimo2 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mimo2 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Mimo2)) == "mimo2", "wire name mimo2");
            if (res.model) {
                check(res.model->hparams().f_attn_value_scale == 1.5f, "mimo2 value scale");
                check(res.model->hparams().is_swa(0) && !res.model->hparams().is_swa(1), "mimo2 swa pattern");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "mimo2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "mimo2 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "mimo2 moe node");
                check(graph->node_count(FusionOp::kScale) >= 2, "mimo2 value scale nodes");
            }
        }

        // llama (dense, tok_embd output fallback)
        {
            MockArchSpec spec;
            spec.wire = "llama";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("llama factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "llama factory creates model");
            if (res.model) {
                check(res.model->hparams().n_layer() == 2, "llama mock n_layer");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "llama logits dims");
                check(graph->node_count(FusionOp::kMulMat) >= 15, "llama mul_mat nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "llama rope nodes");
                check(graph->node_count(FusionOp::kAttn) == 2, "llama attn nodes");
            }
        }
        // llama MoE branch (+ shared expert)
        {
            MockArchSpec spec;
            spec.wire = "llama";
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.n_ff_shexp = 16;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "llama moe factory creates model");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kMulMatId) == 2, "llama moe expert nodes");
                check(graph->t_logits.ne_dim(0) == 50, "llama moe logits");
            }
        }
        // qwen (fused qkv, neox rope mode)
        {
            MockArchSpec spec;
            spec.wire = "qwen";
            auto res = make_arch_model_from_bytes(build_mock_qwen_bytes(spec));
            check(res.model != nullptr, "qwen factory creates model");
            if (res.model) {
                check(res.model->hparams().rope_mode == 2, "qwen rope mode neox");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "qwen logits dims");
                check(graph->node_count(FusionOp::kView) >= 6, "qwen fused qkv views");
            }
        }
        // qwen2 (output fallback, GQA)
        {
            MockArchSpec spec;
            spec.wire = "qwen2";
            auto res = make_arch_model_from_bytes(build_mock_qwen2_bytes(spec));
            check(res.model != nullptr, "qwen2 factory creates model");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "qwen2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "qwen2 attn nodes");
            }
        }
        // qwen3 (per-head Q/K norms)
        {
            MockArchSpec spec;
            spec.wire = "qwen3";
            auto res = make_arch_model_from_bytes(build_mock_qwen3_bytes(spec));
            check(res.model != nullptr, "qwen3 factory creates model");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "qwen3 logits dims");
                check(graph->node_count(FusionOp::kRmsNorm) >= 9, "qwen3 rms norm nodes (incl q/k norms)");
            }
        }
        // ---- W3 shared-backbone cluster (mock-file graph evidence) ----
        {
            // baichuan: 7B variant ropes, other sizes do not
            MockArchSpec spec;
            spec.wire = "baichuan";
            spec.n_layer = 32;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_qwen2_bytes(spec));
            check(res.model != nullptr, "baichuan factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "baichuan logits dims");
                check(graph->node_count(FusionOp::kRope) == 64, "baichuan 7B rope nodes");
                check(graph->node_count(FusionOp::kAttn) == 32, "baichuan attn nodes");
            }
            spec.n_layer = 2;
            auto res2 = make_arch_model_from_bytes(build_mock_qwen2_bytes(spec));
            check(res2.model != nullptr, "baichuan small factory");
            if (res2.model) {
                auto graph = res2.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kRope) == 0, "baichuan non-7B has no rope nodes");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "internlm2";
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_qwen2_bytes(spec));
            check(res.model != nullptr, "internlm2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "internlm2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "internlm2 attn nodes");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "exaone";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "exaone factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "exaone logits dims");
                check(graph->node_count(FusionOp::kRope) == 4, "exaone rope nodes");
            }
        }
        {
            // smollm3: every fourth layer skips rope (layers 0..2 of 4 rope)
            MockArchSpec spec;
            spec.wire = "smollm3";
            spec.n_layer = 4;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "smollm3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kRope) == 6, "smollm3 rope nodes (no-rope step 4)");
                check(graph->node_count(FusionOp::kAttn) == 4, "smollm3 attn nodes");
            }
        }
        {
            // arcee: sequential relu^2 FFN (sqr nodes, no MoE dispatch)
            MockArchSpec spec;
            spec.wire = "arcee";
            spec.seq_ffn = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "arcee factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kSqr) >= 2, "arcee relu-sqr nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 0, "arcee dense (no moe nodes)");
                check(graph->t_logits.ne_dim(0) == 50, "arcee logits dims");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "qwen3moe";
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "qwen3moe factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kMulMatId) == 2, "qwen3moe expert nodes");
                check(graph->t_logits.ne_dim(0) == 50, "qwen3moe logits dims");
            }
        }
        {
            // qwen2moe: shared expert gated by silu(g)/g (div nodes)
            MockArchSpec spec;
            spec.wire = "qwen2moe";
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.n_ff_shexp = 16;
            spec.shexp_gate_inp = true;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "qwen2moe factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kMulMatId) == 2, "qwen2moe expert nodes");
                check(graph->node_count(FusionOp::kDiv) == 2, "qwen2moe shared-expert gate div nodes");
                check(graph->t_logits.ne_dim(0) == 50, "qwen2moe logits dims");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "granite";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "granite factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kScale) >= 1, "granite logit scale node");
                check(graph->t_logits.ne_dim(0) == 50, "granite logits dims");
            }
        }
        {
            // granite peri-layer post norms (HyperCLOVAX variant):
            // attn_post_norm/ffn_post_norm tensors present in manifest.
            MockArchSpec spec;
            spec.wire = "granite";
            spec.extra_post_norms = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("granite peri error: %s\n", res.error.c_str());
            check(res.model != nullptr, "granite peri factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "granite peri logits dims");
                check(graph->node_count(FusionOp::kRmsNorm) >= 6, "granite peri norm nodes (pre+post)");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "granitemoe";
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.n_ff_shexp = 16;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "granitemoe factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kMulMatId) == 2, "granitemoe expert nodes");
                check(graph->t_logits.ne_dim(0) == 50, "granitemoe logits dims");
            }
        }
        {
            // minicpm: default embedding scale + per-layer residual scales
            MockArchSpec spec;
            spec.wire = "minicpm";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "minicpm factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kScale) >= 6, "minicpm scale nodes (emb/residual/logit)");
                check(graph->t_logits.ne_dim(0) == 50, "minicpm logits dims");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "olmo2";
            spec.post_norms = true;
            spec.qk_norm_q_dim = 32;
            spec.qk_norm_k_dim = 16;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "olmo2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kRmsNorm) >= 9, "olmo2 post/qk norm nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "olmo2 rope nodes");
                check(graph->t_logits.ne_dim(0) == 50, "olmo2 logits dims");
            }
        }
        {
            // olmo2 optional sliding-window pattern (n_pattern=4)
            MockArchSpec spec;
            spec.wire = "olmo2";
            spec.post_norms = true;
            spec.qk_norm_q_dim = 32;
            spec.qk_norm_k_dim = 16;
            spec.include_output = true;
            spec.n_layer = 4;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["olmo2.attention.sliding_window"] = FusionKvValue::make_u32(256);
            auto res = make_arch_model(QuantArch::Olmo2, manifest);
            check(res.model != nullptr, "olmo2 swa factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                int attn_swa = 0, attn_full = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    if (n.iparams[0] == 256) ++attn_swa; else ++attn_full;
                }
                // pattern period 4: 3 SWA + 1 full per 4 layers
                check(attn_swa == 3 && attn_full == 1, "olmo2 per-layer windows");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "olmoe";
            spec.n_head_kv = spec.n_head; // MHA: full-width K norm matches K width
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.qk_norm_q_dim = 32;
            spec.qk_norm_k_dim = 32;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "olmoe factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kMulMatId) == 2, "olmoe expert nodes");
                check(graph->t_logits.ne_dim(0) == 50, "olmoe logits dims");
            }
        }

        {
            MockArchSpec spec;
            spec.wire = "xverse";
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_qwen2_bytes(spec));
            check(res.model != nullptr, "xverse factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "xverse logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "xverse attn nodes");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "seed_oss";
            spec.attn_post_as_ffn_norm = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "seed_oss factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "seed_oss logits dims");
                check(graph->node_count(FusionOp::kRope) == 4, "seed_oss rope nodes");
            }
        }
        {
            // plamo: parallel FFN (attn_out + ffn_out + residual adds)
            MockArchSpec spec;
            spec.wire = "plamo";
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "plamo factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "plamo logits dims");
                check(graph->node_count(FusionOp::kAdd) == 4, "plamo parallel add nodes (2 per layer)");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "bailingmoe";
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.n_ff_shexp = 64; // n_ff_exp (64) * n_expert_shared (1)
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "bailingmoe factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kMulMatId) == 2, "bailingmoe expert nodes");
                check(graph->t_logits.ne_dim(0) == 50, "bailingmoe logits dims");
            }
        }

        // ---- W4 sequential-GELU / layer-norm cluster ----
        {
            // codeshell: layer norms with bias, seq gelu
            MockArchSpec spec;
            spec.wire = "codeshell";
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "codeshell factory");
            if (res.model) {
                check(res.model->hparams().rope_mode == 2, "codeshell rope mode offset-half");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 5, "codeshell layer-norm nodes (attn/ffn/output)");
                check(graph->node_count(FusionOp::kRmsNorm) == 0, "codeshell has no rms-norm nodes");
                check(graph->node_count(FusionOp::kGelu) == 2, "codeshell gelu nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "codeshell rope nodes");
                check(graph->node_count(FusionOp::kAdd) == 15, "codeshell add nodes (norm/wo/ff biases + residuals)");
                check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "codeshell logits dims");
            }
        }
        {
            // falcon: no ffn norm, ffn reads first attn norm, parallel sum;
            // the second-attn-norm variant adds one norm per layer
            MockArchSpec spec;
            spec.wire = "falcon";
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.fused_qkv = true;
            spec.omit_ffn_norm = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "falcon factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 3, "falcon layer-norm nodes (attn + output, no ffn norm)");
                check(graph->node_count(FusionOp::kGelu) == 2, "falcon gelu nodes");
                check(graph->node_count(FusionOp::kAdd) == 7, "falcon add nodes (parallel sums)");
                check(graph->t_logits.ne_dim(0) == 50, "falcon logits dims");
            }
            spec.second_attn_norm = true;
            auto res2 = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res2.model != nullptr, "falcon second-norm factory");
            if (res2.model) {
                auto graph2 = res2.model->build_arch_graph(ub, {});
                check(graph2->node_count(FusionOp::kNorm) == 5, "falcon second attn norm nodes");
                check(graph2->node_count(FusionOp::kAdd) == 9, "falcon second-norm add nodes");
            }
        }
        {
            // gptneox: metadata selects serial vs parallel residual; the
            // serial graph carries an ffn_inp node label, parallel does not
            auto has_label = [](const FusionArchGraphContext& g, const std::string& label) {
                for (const auto& n : g.nodes()) {
                    if (n.label == label) return true;
                }
                return false;
            };
            MockArchSpec spec;
            spec.wire = "gptneox";
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.fused_qkv = true;
            spec.fused_qkv_bias = true;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "gptneox factory");
            if (res.model) {
                check(!res.model->hparams().parallel_residual, "gptneox serial by default");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 5, "gptneox layer-norm nodes");
                check(graph->node_count(FusionOp::kGelu) == 2, "gptneox gelu nodes");
                check(graph->node_count(FusionOp::kAdd) == 17, "gptneox serial add nodes");
                check(has_label(*graph, "ffn_inp@0"), "gptneox serial has ffn_inp residual node");
            }
            spec.parallel_residual = true;
            auto res2 = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res2.model != nullptr, "gptneox parallel factory");
            if (res2.model) {
                check(res2.model->hparams().parallel_residual, "gptneox parallel_residual metadata read");
                auto graph2 = res2.model->build_arch_graph(ub, {});
                check(graph2->node_count(FusionOp::kGelu) == 2, "gptneox parallel gelu nodes");
                check(!has_label(*graph2, "ffn_inp@0"), "gptneox parallel has no ffn_inp node");
                check(graph2->t_logits.ne_dim(0) == 50, "gptneox parallel logits dims");
            }
        }
        {
            MockArchSpec spec;
            spec.wire = "starcoder2";
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "starcoder2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 5, "starcoder2 layer-norm nodes");
                check(graph->node_count(FusionOp::kGelu) == 2, "starcoder2 gelu nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "starcoder2 rope nodes");
                check(graph->node_count(FusionOp::kAdd) == 15, "starcoder2 add nodes");
                check(graph->t_logits.ne_dim(0) == 50, "starcoder2 logits dims");
            }
        }
        {
            // bloom: embedding-output norm, no rope nodes at all
            MockArchSpec spec;
            spec.wire = "bloom";
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.fused_qkv = true;
            spec.fused_qkv_bias = true;
            spec.tok_norm = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "bloom factory");
            if (res.model) {
                check(!res.model->hparams().rope_enabled, "bloom rope disabled");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 6, "bloom layer-norm nodes (incl token norm)");
                check(graph->node_count(FusionOp::kGelu) == 2, "bloom gelu nodes");
                check(graph->node_count(FusionOp::kRope) == 0, "bloom has no rope nodes");
                check(graph->node_count(FusionOp::kAdd) == 18, "bloom add nodes");
                check(graph->t_logits.ne_dim(0) == 50, "bloom logits dims");
            }
        }
        {
            // phi2: scaled Q (scale nodes), parallel FFN off the attn
            // norm, output bias add
            MockArchSpec spec;
            spec.wire = "phi2";
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.omit_ffn_norm = true;
            spec.output_bias = true;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "phi2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 3, "phi2 layer-norm nodes (attn + output)");
                check(graph->node_count(FusionOp::kGelu) == 2, "phi2 gelu nodes");
                check(graph->node_count(FusionOp::kScale) == 2, "phi2 q-scale nodes");
                check(graph->node_count(FusionOp::kAdd) == 14, "phi2 add nodes (incl output bias)");
                check(graph->t_logits.ne_dim(0) == 50, "phi2 logits dims");
            }
        }
        {
            // orion: gated silu sibling on the same layer-norm backbone
            MockArchSpec spec;
            spec.wire = "orion";
            spec.norm_bias = true;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "orion factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->node_count(FusionOp::kNorm) == 5, "orion layer-norm nodes");
                check(graph->node_count(FusionOp::kSilu) == 2, "orion silu nodes");
                check(graph->node_count(FusionOp::kGelu) == 0, "orion has no gelu nodes");
                check(graph->node_count(FusionOp::kAdd) == 9, "orion add nodes");
                check(graph->t_logits.ne_dim(0) == 50, "orion logits dims");
            }
        }

        // ---- W5 cluster: router-on-input, expert biases/sinks, parallel LN,
        // ---- Q/K-norm placement, learned positions, mixed dense/MoE ----
        {
            auto has_label = [](const FusionArchGraphContext& g, const std::string& label) {
                for (const auto& n : g.nodes()) {
                    if (n.label == label) return true;
                }
                return false;
            };
            // smallthinker: router matmul reads the layer input (t_layer_inp),
            // relu expert activation recorded on the dispatch node
            {
                MockArchSpec spec;
                spec.wire = "smallthinker";
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.gating_wire = 1;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "smallthinker factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "smallthinker expert nodes");
                    bool router_on_input = true;
                    bool relu_recorded = true;
                    int moe_seen = 0;
                    for (const auto& n : graph->nodes()) {
                        if (n.op != FusionOp::kMulMatId) continue;
                        ++moe_seen;
                        if (n.iparams[2] != static_cast<int64_t>(FusionFfnAct::kRelu)) relu_recorded = false;
                        const auto& probs_node = graph->nodes().at(static_cast<size_t>(n.inputs[4]));
                        const auto& router_node = graph->nodes().at(static_cast<size_t>(
                            probs_node.op == FusionOp::kSoftmax ? probs_node.inputs[0] : n.inputs[4]));
                        if (router_node.op != FusionOp::kMulMat) {
                            router_on_input = false;
                            continue;
                        }
                        const int32_t expect_inp = graph->t_layer_inp.at(static_cast<size_t>(moe_seen - 1)).id;
                        if (router_node.inputs[1] != expect_inp) router_on_input = false;
                    }
                    check(router_on_input, "smallthinker router scores read the layer input");
                    check(relu_recorded && moe_seen == 2, "smallthinker relu expert activation recorded");
                    check(has_label(*graph, "ffn_moe_logits@0"), "smallthinker router logits label");
                    check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "smallthinker logits dims");
                }
            }
            // openai-moe: sinks on attn nodes, expert biases on
            // dispatch nodes, limited act + softmax-weight gating recorded
            {
                MockArchSpec spec;
                spec.wire = "gpt-oss";
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.attn_post_as_ffn_norm = true;
                spec.attn_sinks = true;
                spec.expert_biases = true;
                spec.wo_bias = true;
                spec.include_output = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "openai-moe factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "openai-moe expert nodes");
                    bool sinks_ok = true;
                    bool biases_ok = true;
                    int attn_seen = 0;
                    for (const auto& n : graph->nodes()) {
                        if (n.op == FusionOp::kAttn) {
                            ++attn_seen;
                            if (n.inputs.size() != 4) sinks_ok = false;
                            const auto& sd = graph->nodes().at(static_cast<size_t>(n.inputs[3])).output;
                            if (sd.ne_dim(0) != 4) sinks_ok = false;
                        }
                        if (n.op == FusionOp::kMulMatId) {
                            if (n.inputs.size() != 8 || n.iparams[5] != 7) biases_ok = false;
                            if (n.iparams[2] != static_cast<int64_t>(FusionFfnAct::kLimitedSwiglu)) biases_ok = false;
                            if (n.iparams[4] != static_cast<int64_t>(FusionGatingFunc::kSoftmaxWeight)) biases_ok = false;
                        }
                    }
                    check(sinks_ok && attn_seen == 2, "openai-moe attn sinks recorded per layer");
                    check(biases_ok, "openai-moe expert biases + limited act recorded");
                    check(graph->node_count(FusionOp::kRmsNorm) == 5, "openai-moe rms norms (incl post-norm as ffn norm)");
                    check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "openai-moe logits dims");
                }
            }
            // command-r: parallel LN, no qk norms on the shallow variant;
            // the deep variant adds per-head Q/K norms
            {
                MockArchSpec spec;
                spec.wire = "command-r";
                spec.include_output = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "command-r factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kNorm) == 3, "command-r layer-norm nodes (attn + output)");
                    check(graph->node_count(FusionOp::kRmsNorm) == 0, "command-r has no rms-norm nodes");
                    check(graph->node_count(FusionOp::kScale) == 1, "command-r logit multiplier node");
                    check(graph->t_logits.ne_dim(0) == 50, "command-r logits dims");
                }
                spec.n_layer = 64;
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                spec.qk_norm_2d = true;
                auto res2 = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res2.model != nullptr, "command-r deep factory");
                if (res2.model) {
                    auto graph2 = res2.model->build_arch_graph(ub, {});
                    check(graph2->node_count(FusionOp::kNorm) == 193, "command-r deep qk norm nodes");
                }
            }
            // stablelm: serial with ffn norm + qk norms; parallel without
            {
                MockArchSpec spec;
                spec.wire = "stablelm";
                spec.norm_bias = true;
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                spec.qk_norm_2d = true;
                spec.include_output = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "stablelm factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kNorm) == 9, "stablelm serial norm nodes (incl qk)");
                    check(has_label(*graph, "ffn_inp@0"), "stablelm serial has ffn_inp node");
                    check(graph->t_logits.ne_dim(0) == 50, "stablelm logits dims");
                }
                spec.qk_norm_q_dim = 0;
                spec.qk_norm_k_dim = 0;
                spec.omit_ffn_norm = true;
                auto res2 = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res2.model != nullptr, "stablelm parallel factory");
                if (res2.model) {
                    auto graph2 = res2.model->build_arch_graph(ub, {});
                    check(graph2->node_count(FusionOp::kNorm) == 3, "stablelm parallel norm nodes");
                    check(!has_label(*graph2, "ffn_inp@0"), "stablelm parallel has no ffn_inp node");
                }
            }
            // maincoder: Q/K norms land after the first rope node
            {
                MockArchSpec spec;
                spec.wire = "maincoder";
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "maincoder factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    // A norm node directly consuming a rope output proves the
                    // norm-after-rope placement (cb labels are overwritten by
                    // the later Qcur label on the same node).
                    bool norm_after_rope = false;
                    for (const auto& n : graph->nodes()) {
                        if (n.op == FusionOp::kRmsNorm && !n.inputs.empty() &&
                            graph->nodes().at(static_cast<size_t>(n.inputs[0])).op == FusionOp::kRope) {
                            norm_after_rope = true;
                        }
                    }
                    check(norm_after_rope, "maincoder qk norms after rope");
                    check(graph->node_count(FusionOp::kRmsNorm) == 9, "maincoder rms norm nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "maincoder logits dims");
                }
            }
            // openelm: fused qkv views, per-head qk norms
            {
                MockArchSpec spec;
                spec.wire = "openelm";
                spec.fused_qkv = true;
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "openelm factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kView) >= 6, "openelm fused qkv views");
                    check(graph->node_count(FusionOp::kRmsNorm) == 9, "openelm rms norm nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "openelm logits dims");
                }
            }
            // jais2 + nemotron: sequential squared-relu on layer norms
            for (const char* wire : {"jais2", "nemotron"}) {
                MockArchSpec spec;
                spec.wire = wire;
                spec.seq_ffn = true;
                spec.norm_bias = true;
                spec.ff_bias = true;
                spec.wo_bias = true;
                spec.include_output = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, wire);
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kNorm) == 5, "ln relu-sqr norm nodes");
                    check(graph->node_count(FusionOp::kSqr) >= 2, "ln relu-sqr sqr nodes");
                    check(graph->node_count(FusionOp::kRelu) >= 2, "ln relu-sqr relu nodes");
                    check(graph->node_count(FusionOp::kGelu) == 0, "ln relu-sqr has no gelu nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "ln relu-sqr logits dims");
                }
            }
            // gpt2 + starcoder: learned positions gathered once, no rope
            for (const char* wire : {"gpt2", "starcoder"}) {
                MockArchSpec spec;
                spec.wire = wire;
                spec.seq_ffn = true;
                spec.norm_bias = true;
                spec.ff_bias = true;
                spec.wo_bias = true;
                spec.fused_qkv = true;
                spec.fused_qkv_bias = true;
                spec.pos_embd = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, wire);
                if (res.model) {
                    check(!res.model->hparams().rope_enabled, "learned-pos arch rope disabled");
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kNorm) == 5, "learned-pos norm nodes");
                    check(graph->node_count(FusionOp::kGelu) == 2, "learned-pos gelu nodes");
                    check(graph->node_count(FusionOp::kRope) == 0, "learned-pos has no rope nodes");
                    check(has_label(*graph, "pos_embd@-1"), "learned-pos position rows label");
                    check(graph->t_logits.ne_dim(0) == 50, "learned-pos logits dims");
                }
            }
            // rnd1: non-causal flag recorded, qk norms + moe
            {
                MockArchSpec spec;
                spec.wire = "rnd1";
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "rnd1 factory");
                if (res.model) {
                    check(!res.model->hparams().causal_attn, "rnd1 non-causal attention recorded");
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "rnd1 expert nodes");
                    check(graph->node_count(FusionOp::kRmsNorm) == 9, "rnd1 rms norm nodes");
                }
            }
            // hunyuan-moe: qk norms after rope, plain shared expert (silu ffn per layer)
            {
                MockArchSpec spec;
                spec.wire = "hunyuan-moe";
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                spec.n_ff_shexp = 16;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "hunyuan-moe factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "hunyuan-moe expert nodes");
                    check(graph->node_count(FusionOp::kSilu) == 2, "hunyuan-moe shared expert silu nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "hunyuan-moe logits dims");
                }
            }
            // minimax-m2: full-width qk norms, router bias add before softmax
            {
                MockArchSpec spec;
                spec.wire = "minimax-m2";
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.qk_norm_q_dim = 32;
                spec.qk_norm_k_dim = 16;
                spec.exp_probs_b = true;
                spec.gating_wire = 1;
                spec.include_output = true;
                spec.rot_dim = 4; // partial rope: rot narrower than the head
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "minimax-m2 factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "minimax-m2 expert nodes");
                    check(graph->node_count(FusionOp::kAdd) == 6, "minimax-m2 add nodes (residuals + router bias)");
                    check(graph->node_count(FusionOp::kRmsNorm) == 9, "minimax-m2 rms norm nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "minimax-m2 logits dims");
                }
            }
            // phimoe: biased rms norms, scaled Q, output bias
            {
                MockArchSpec spec;
                spec.wire = "phimoe";
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.norm_bias = true;
                spec.wo_bias = true;
                spec.output_bias = true;
                spec.include_output = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "phimoe factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "phimoe expert nodes");
                    check(graph->node_count(FusionOp::kRmsNorm) == 5, "phimoe rms norm nodes");
                    check(graph->node_count(FusionOp::kScale) == 2, "phimoe scaled-Q nodes");
                    check(graph->node_count(FusionOp::kAdd) >= 10, "phimoe bias/residual add nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "phimoe logits dims");
                }
            }
            // ernie45 dense + ernie45-moe mixed (lead dense block, then MoE)
            {
                MockArchSpec spec;
                spec.wire = "ernie4_5";
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "ernie45 factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 0, "ernie45 dense (no moe nodes)");
                    check(graph->node_count(FusionOp::kRope) == 4, "ernie45 rope nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "ernie45 logits dims");
                }
                MockArchSpec mspec;
                mspec.wire = "ernie4_5-moe";
                mspec.n_expert = 4;
                mspec.n_expert_used = 2;
                mspec.has_dense_lead = true;
                mspec.dense_lead = 1;
                mspec.moe_step = 1;
                mspec.exp_probs_b = true;
                mspec.n_ff_shexp = 16;
                auto mres = make_arch_model_from_bytes(build_mock_dense_bytes(mspec));
                check(mres.model != nullptr, "ernie45-moe factory");
                if (mres.model) {
                    auto graph = mres.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 1, "ernie45-moe only the MoE lead-off layer dispatches");
                    check(graph->t_logits.ne_dim(0) == 50, "ernie45-moe logits dims");
                }
            }
            // phi3: packed gate/up halves split per layer, scaled Q
            {
                MockArchSpec spec;
                spec.wire = "phi3";
                spec.seq_ffn = true;
                spec.ffn_up_fused = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                check(res.model != nullptr, "phi3 factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kSwigluSplit) == 2, "phi3 swiglu split nodes");
                    check(graph->node_count(FusionOp::kScale) == 2, "phi3 scaled-Q nodes");
                    check(graph->node_count(FusionOp::kView) >= 4, "phi3 gate/value half views");
                    check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "phi3 logits dims");
                }
            }
            // dots1: dense lead block, then MoE with plain shared expert; MHA widths
            {
                MockArchSpec spec;
                spec.wire = "dots1";
                spec.n_head_kv = spec.n_head;
                spec.n_expert = 4;
                spec.n_expert_used = 2;
                spec.has_dense_lead = true;
                spec.dense_lead = 1;
                spec.exp_probs_b = true;
                spec.n_ff_shexp = 64;
                spec.gating_wire = 1;
                spec.qk_norm_q_dim = 8;
                spec.qk_norm_k_dim = 8;
                spec.include_output = true;
                auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
                if (!res.model) std::printf("dots1 factory error: %s\n", res.error.c_str());
                check(res.model != nullptr, "dots1 factory");
                if (res.model) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->node_count(FusionOp::kMulMatId) == 1, "dots1 expert nodes (dense lead block present)");
                    check(graph->node_count(FusionOp::kRmsNorm) == 9, "dots1 rms norm nodes");
                    check(graph->t_logits.ne_dim(0) == 50, "dots1 logits dims");
                }
            }
        }

        // ---- W6 sliding-window + dense pending cluster ----
        {
            // granite_swa: per-layer sliding windows, sinks, scales
            MockArchSpec spec;
            spec.wire = "granite_swa";
            spec.n_layer = 4;
            spec.attn_sinks = true;
            // per-layer SWA pattern + sliding window are injected below via
            // a custom writer; build_mock_dense_bytes cannot carry them.
            auto base = parse_mock_gguf(build_mock_dense_bytes(spec));
            base.kv["granite_swa.attention.sliding_window"] = FusionKvValue::make_u32(16);
            {
                FusionKvValue pat;
                pat.kind = FusionKvValue::Kind::kArrU32;
                pat.arr_u32 = {1, 0, 1, 0};
                base.kv["granite_swa.attention.sliding_window_pattern"] = pat;
            }
            base.kv["granite_swa.attention.rope_pattern"] = [&] {
                FusionKvValue p;
                p.kind = FusionKvValue::Kind::kArrU32;
                p.arr_u32 = {1, 1, 1, 1};
                return p;
            }();
            auto res = make_arch_model(QuantArch::GraniteSwa, base);
            if (!res.model) std::printf("granite_swa error: %s\n", res.error.c_str());
            check(res.model != nullptr, "granite_swa factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "granite_swa logits dims");
                // per-layer windows recorded on kAttn
                int64_t w0 = -1, w1 = -1, w2 = -1, w3 = -1;
                int seen = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    const int64_t w = n.iparams[0];
                    if (seen == 0) w0 = w;
                    if (seen == 1) w1 = w;
                    if (seen == 2) w2 = w;
                    if (seen == 3) w3 = w;
                    ++seen;
                }
                check(seen == 4, "granite_swa attn nodes");
                check(w0 == 16 && w1 == 0 && w2 == 16 && w3 == 0, "granite_swa per-layer windows");
                check(graph->node_count(FusionOp::kAttn) == 4, "granite_swa sinks-carrying attn");
                int sinks_nodes = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn && n.inputs.size() >= 4) ++sinks_nodes;
                }
                check(sinks_nodes == 4, "granite_swa attn sinks per layer");
            }
        }
        {
            // granite_swa MoE variant (GraniteMoeSWA): expert_count > 0
            // takes the routed-expert branch with shared expert + sinks.
            MockArchSpec spec;
            spec.wire = "granite_swa";
            spec.n_layer = 2;
            spec.attn_sinks = true;
            spec.n_expert = 2;
            spec.n_expert_used = 1;
            spec.n_ff_shexp = 8;
            auto base = parse_mock_gguf(build_mock_dense_bytes(spec));
            base.kv["granite_swa.attention.sliding_window"] = FusionKvValue::make_u32(16);
            auto res = make_arch_model(QuantArch::GraniteSwa, base);
            if (!res.model) std::printf("granite_swa moe error: %s\n", res.error.c_str());
            check(res.model != nullptr, "granite_swa moe factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "granite_swa moe logits dims");
                check(graph->node_count(FusionOp::kMulMatId) >= 2, "granite_swa moe expert nodes");
                check(graph->node_count(FusionOp::kAttn) == 2, "granite_swa moe attn nodes");
            }
        }
        {
            // olmo: norm-without-scale dense + no rope-scale clamps
            MockArchSpec spec;
            spec.wire = "olmo";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("olmo error: %s\n", res.error.c_str());
            check(res.model != nullptr, "olmo factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "olmo logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "olmo attn nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "olmo rope nodes");
                // no learned norm scales anywhere on OLMo norms
                check(graph->node_count(FusionOp::kNorm) >= 4, "olmo layer-norm nodes");
            }
        }
        {
            // exaone4: pre norms removed, attn/ffn post norms, per-head qk norms
            MockArchSpec spec;
            spec.wire = "exaone4";
            spec.post_norms = true;   // not used by our builder; harmless extras
            spec.qk_norm_q_dim = 8;   // head dim 32/4=8
            spec.qk_norm_k_dim = 8;
            // rebuild without pre-norms; our builder requests attn_post_norm + ffn_post_norm
            auto bytes = build_mock_dense_bytes(spec); // includes pre+post conflicts; use manifest filtering
            (void) bytes;
            // Construct manifest manually for exaone4 tensor table.
            MockGgufWriter w;
            w.add_str("general.architecture", "exaone4");
            w.add_str("general.name", "mock-exaone4");
            w.add_u32("exaone4.vocab_size", 50);
            w.add_u32("exaone4.context_length", 128);
            w.add_u32("exaone4.embedding_length", 32);
            w.add_u32("exaone4.block_count", 2);
            w.add_u32("exaone4.feed_forward_length", 64);
            w.add_u32("exaone4.attention.head_count", 4);
            w.add_u32("exaone4.attention.head_count_kv", 2);
            w.add_u32("exaone4.attention.key_length", 8);
            w.add_u32("exaone4.attention.value_length", 8);
            w.add_u32("exaone4.rope.dimension_count", 8);
            w.add_f32("exaone4.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "attn_post_norm.weight", {32});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("exaone4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "exaone4 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "exaone4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "exaone4 attn nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 4 + 1, "exaone4 post norms");
            }
        }
        {
            // plamo3: fused qkv, pre+post norms, seq swiglu, per-head qk norms
            MockArchSpec spec;
            spec.wire = "plamo3";
            spec.fused_qkv = true;
            spec.ffn_up_fused = true;
            spec.seq_ffn = true;
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            spec.extra_post_norms = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("plamo3 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "plamo3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "plamo3 logits dims");
                check(graph->node_count(FusionOp::kSwigluSplit) >= 1, "plamo3 swiglu split nodes");
                check(graph->node_count(FusionOp::kAttn) == 2, "plamo3 attn nodes");
            }
        }
        {
            // gemma2: pre+post norms, GELU, embedding/attn scale, softcap,
            // per-layer sliding windows
            MockArchSpec spec;
            spec.wire = "gemma2";
            spec.extra_post_norms = true;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["gemma2.attention.sliding_window"] = FusionKvValue::make_u32(32);
            manifest.kv["gemma2.attn_logit_softcapping"] = FusionKvValue::make_f32(50.0f);
            manifest.kv["gemma2.final_logit_softcapping"] = FusionKvValue::make_f32(30.0f);
            auto res = make_arch_model(QuantArch::Gemma2, manifest);
            if (!res.model) std::printf("gemma2 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "gemma2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "gemma2 logits dims");
                check(graph->node_count(FusionOp::kGelu) >= 1, "gemma2 gelu nodes");
                check(graph->node_count(FusionOp::kTanh) >= 1, "gemma2 final softcap tanh");
                int attn_seen = 0, w_swa = -1, w_dense = -1, softcap_seen = -1;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    if (attn_seen == 0) { w_swa = (int) n.iparams[0]; softcap_seen = (int) n.fparams[1]; }
                    if (attn_seen == 1) w_dense = (int) n.iparams[0];
                    ++attn_seen;
                }
                check(attn_seen == 2, "gemma2 attn nodes");
                check(w_swa == 32 && w_dense == 0, "gemma2 per-layer windows");
                check(softcap_seen == 50, "gemma2 attn softcap recorded");
                // embedding scale + post norms recorded
                check(graph->node_count(FusionOp::kScale) >= 2, "gemma2 scale nodes");
            }
        }
        {
            // gemma2 without post norms (VaultGemma variant): builder
            // probes attn_post_norm presence and skips post-norm mode.
            MockArchSpec spec;
            spec.wire = "gemma2";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("gemma2 nopost error: %s\n", res.error.c_str());
            check(res.model != nullptr, "gemma2 nopost factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "gemma2 nopost logits dims");
                check(graph->node_count(FusionOp::kGelu) >= 1, "gemma2 nopost gelu nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 4, "gemma2 nopost pre-norm nodes");
            }
        }
        {
            // cohere2: parallel + shared attn norm, no-rope dense layers,
            // per-layer windows, logit multiplier
            MockArchSpec spec;
            spec.wire = "cohere2";
            spec.n_layer = 4;
            spec.norm_bias = false;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["cohere2.attention.sliding_window"] = FusionKvValue::make_u32(64);
            auto res = make_arch_model(QuantArch::Cohere2, manifest);
            if (!res.model) std::printf("cohere2 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "cohere2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "cohere2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "cohere2 attn nodes");
                // pattern4: 3 SWA + 1 full; rope on SWA layers only
                int rope_nodes = 0, swa_nodes = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kRope) ++rope_nodes;
                }
                (void) swa_nodes;
                // 4-layer graph, kRope on SWA layers for q+k
                check(rope_nodes == 6, "cohere2 per-layer rope (3 SWA layers x2)");
                int attn_swa = 0, attn_full = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    if (n.iparams[0] == 64) ++attn_swa; else ++attn_full;
                }
                check(attn_swa == 3 && attn_full == 1, "cohere2 per-layer windows");
            }
        }
        {
            // jais: layer-norm + biases, ALiBi, no rope, attention scale
            MockArchSpec spec;
            spec.wire = "jais";
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.ff_gate_bias = true;
            spec.include_output = true;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["jais.attention.max_alibi_bias"] = FusionKvValue::make_f32(8.0f);
            auto res = make_arch_model(QuantArch::Jais, manifest);
            if (!res.model) std::printf("jais error: %s\n", res.error.c_str());
            check(res.model != nullptr, "jais factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "jais logits dims");
                check(graph->node_count(FusionOp::kRope) == 0, "jais has no rope");
                check(graph->node_count(FusionOp::kAttn) == 2, "jais attn nodes");
                bool alibi_seen = false, scale_ok = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    if (n.fparams[2] == 8.0f) alibi_seen = true;
                    // attention scale 1/head_dim = 1/8 (head_dim=32/4=8)
                    if (n.fparams[0] == 1.0f / 8.0f) scale_ok = true;
                }
                check(alibi_seen, "jais alibi max bias recorded");
                check(scale_ok, "jais attention scale 1/head_dim");
            }
        }

        {
            // mellum: MoE + per-head qk norms + per-layer sliding windows
            MockArchSpec spec;
            spec.wire = "mellum";
            spec.n_layer = 4;
            spec.n_expert = 4;
            spec.n_expert_used = 2;
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            spec.wo_bias = true;
            spec.include_output = true;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["mellum.attention.sliding_window"] = FusionKvValue::make_u32(128);
            auto res = make_arch_model(QuantArch::Mellum, manifest);
            if (!res.model) std::printf("mellum error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mellum factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "mellum logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "mellum attn nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 8, "mellum per-head qk norms");
                int attn_swa = 0, attn_full = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    if (n.iparams[0] == 128) ++attn_swa; else ++attn_full;
                }
                check(attn_swa == 3 && attn_full == 1, "mellum per-layer windows");
            }
        }

        {
            // gemma: embedding scale + pre-scaled Q + GELU parallel FFN
            MockArchSpec spec;
            spec.wire = "gemma";
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("gemma error: %s\n", res.error.c_str());
            check(res.model != nullptr, "gemma factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "gemma logits dims");
                check(graph->node_count(FusionOp::kGelu) == 2, "gemma gelu nodes");
                check(graph->node_count(FusionOp::kScale) >= 3, "gemma emb + Q scale nodes");
                bool attn_scale_one = true;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn && n.fparams[0] != 1.0f) attn_scale_one = false;
                }
                check(attn_scale_one, "gemma Q pre-scaled (attn scale 1)");
            }
        }
        {
            // gemma3: pre+post norms, per-head qk norms, GELU, final
            // softcap, per-layer sliding windows (pattern 6) + SWA rope base
            MockArchSpec spec;
            spec.wire = "gemma3";
            spec.n_layer = 6;
            spec.extra_post_norms = true;
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["gemma3.attention.sliding_window"] = FusionKvValue::make_u32(32);
            manifest.kv["gemma3.final_logit_softcapping"] = FusionKvValue::make_f32(30.0f);
            manifest.kv["gemma3.rope.freq_base_swa"] = FusionKvValue::make_f32(5000.0f);
            auto res = make_arch_model(QuantArch::Gemma3, manifest);
            if (!res.model) std::printf("gemma3 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "gemma3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "gemma3 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 6, "gemma3 attn nodes");
                check(graph->node_count(FusionOp::kGelu) >= 6, "gemma3 gelu nodes");
                check(graph->node_count(FusionOp::kTanh) == 1, "gemma3 final softcap tanh");
                int attn_swa = 0, attn_full = 0;
                float first_rope_base = 0.0f, last_rope_base = 0.0f;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn) {
                        if (n.iparams[0] == 32) ++attn_swa; else ++attn_full;
                    }
                    if (n.op == FusionOp::kRope) {
                        if (first_rope_base == 0.0f) first_rope_base = n.fparams[0];
                        last_rope_base = n.fparams[0];
                    }
                }
                check(attn_swa == 5 && attn_full == 1, "gemma3 per-layer windows (pattern 6)");
                check(first_rope_base == 5000.0f && last_rope_base != 5000.0f, "gemma3 SWA rope base per layer");
            }
        }
        {
            // refact: dense + fixed ALiBi max bias 8
            MockArchSpec spec;
            spec.wire = "refact";
            spec.wo_bias = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("refact error: %s\n", res.error.c_str());
            check(res.model != nullptr, "refact factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "refact logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "refact attn nodes");
                bool alibi_seen = true;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn && n.fparams[2] != 8.0f) alibi_seen = false;
                }
                check(alibi_seen, "refact alibi max bias 8 recorded");
            }
        }
        {
            // hunyuan-dense: per-head Q/K norms after rope
            MockArchSpec spec;
            spec.wire = "hunyuan-dense";
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("hunyuan-dense error: %s\n", res.error.c_str());
            check(res.model != nullptr, "hunyuan-dense factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "hunyuan-dense logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "hunyuan-dense attn nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "hunyuan-dense rope nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 9, "hunyuan-dense qk norms after rope");
            }
        }
        {
            // mpt: learned pos + ALiBi + clamp + optional full Q/K norms +
            // seq GELU with activation scales
            MockArchSpec spec;
            spec.wire = "mpt";
            spec.n_head_kv = spec.n_head; // MHA: full-width Q/K norms match
            spec.fused_qkv = true;
            spec.fused_qkv_bias = true;
            spec.seq_ffn = true;
            spec.norm_bias = true;
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.pos_embd = true;
            spec.ffn_act_scales = true;
            spec.qk_norm_q_dim = 32;
            spec.qk_norm_k_dim = 32;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["mpt.attention.max_alibi_bias"] = FusionKvValue::make_f32(8.0f);
            manifest.kv["mpt.attention.clamp_kqv"] = FusionKvValue::make_f32(10.0f);
            auto res = make_arch_model(QuantArch::Mpt, manifest);
            if (!res.model) std::printf("mpt error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mpt factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "mpt logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "mpt attn nodes");
                check(graph->node_count(FusionOp::kRope) == 0, "mpt has no rope");
                check(graph->node_count(FusionOp::kGelu) == 2, "mpt seq gelu nodes");
                check(graph->node_count(FusionOp::kClamp) >= 6, "mpt clamp kqv nodes");
                check(graph->node_count(FusionOp::kDiv) >= 2, "mpt act scales div nodes");
                bool alibi_seen = true, pos_seen = false;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn && n.fparams[2] != 8.0f) alibi_seen = false;
                    if (n.label.find("pos_embd") != std::string::npos) pos_seen = true;
                }
                check(alibi_seen, "mpt alibi max bias recorded");
                check(pos_seen, "mpt learned position rows label");
            }
        }

        {
            // apertus: xIELU sequential FFN with per-layer parameters
            MockArchSpec spec;
            spec.wire = "apertus";
            spec.seq_ffn = true;
            spec.qk_norm_q_dim = 8;
            spec.qk_norm_k_dim = 8;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            auto xielu_arr = [](std::vector<float> v) {
                FusionKvValue kv;
                kv.kind = FusionKvValue::Kind::kArrF32;
                kv.arr_f32 = std::move(v);
                return kv;
            };
            manifest.kv["xielu.alpha_n"] = xielu_arr({0.1f, 0.2f});
            manifest.kv["xielu.alpha_p"] = xielu_arr({0.3f, 0.4f});
            manifest.kv["xielu.beta"] = xielu_arr({1.0f, 1.0f});
            manifest.kv["xielu.eps"] = xielu_arr({0.01f, 0.01f});
            auto res = make_arch_model(QuantArch::Apertus, manifest);
            if (!res.model) std::printf("apertus error: %s\n", res.error.c_str());
            check(res.model != nullptr, "apertus factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "apertus logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "apertus attn nodes");
                check(graph->node_count(FusionOp::kXielu) == 2, "apertus xielu nodes");
                int xi = 0;
                bool params_ok = true;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kXielu) continue;
                    if (xi == 0 && (n.fparams[0] != 0.1f || n.fparams[1] != 0.3f)) params_ok = false;
                    if (xi == 1 && (n.fparams[0] != 0.2f || n.fparams[1] != 0.4f)) params_ok = false;
                    ++xi;
                }
                check(params_ok, "apertus per-layer xielu parameters");
            }
        }
        {
            // spark2_5: per-head sigmoid attention gate + SWA windows
            MockArchSpec spec;
            spec.wire = "spark2_5";
            spec.n_layer = 4;
            spec.attn_gate = true;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["spark2_5.attention.sliding_window"] = FusionKvValue::make_u32(64);
            {
                FusionKvValue pat;
                pat.kind = FusionKvValue::Kind::kArrU32;
                pat.arr_u32 = {1, 0, 1, 0};
                manifest.kv["spark2_5.attention.sliding_window_pattern"] = pat;
            }
            auto res = make_arch_model(QuantArch::Spark25, manifest);
            if (!res.model) std::printf("spark2_5 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "spark2_5 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "spark2_5 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "spark2_5 attn nodes");
                int gate_labels = 0, swa = 0, full = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("attn_gate@") != std::string::npos) ++gate_labels;
                    if (n.op == FusionOp::kAttn) {
                        if (n.iparams[0] == 64) ++swa; else ++full;
                    }
                }
                check(gate_labels == 4, "spark2_5 attn gate per layer");
                check(swa == 2 && full == 2, "spark2_5 per-layer windows");
            }
        }
        {
            // talkie: weightless norms + embedding-skip scale per block
            MockArchSpec spec;
            spec.wire = "talkie";
            spec.qk_norm_2d = true;
            spec.qk_norm_q_dim = 1;
            spec.layer_out_scale = true;
            spec.include_output = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("talkie error: %s\n", res.error.c_str());
            check(res.model != nullptr, "talkie factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "talkie logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "talkie attn nodes");
                check(graph->node_count(FusionOp::kRope) == 4, "talkie rope nodes");
                int skip_labels = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("embd_skip") != std::string::npos) ++skip_labels;
                }
                check(skip_labels == 2, "talkie embedding-skip per layer");
            }
        }
        {
            // nanbeige: physical layers loop twice with shared weights +
            // loop norm between loops
            MockArchSpec spec;
            spec.wire = "nanbeige";
            spec.n_layer = 2;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["nanbeige.num_loops"] = FusionKvValue::make_u32(2);
            auto res = make_arch_model(QuantArch::Nanbeige, manifest);
            if (!res.model) std::printf("nanbeige error: %s\n", res.error.c_str());
            check(res.model != nullptr, "nanbeige factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "nanbeige logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "nanbeige looped attn nodes");
                int loop_norms = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("loop_norm") != std::string::npos) ++loop_norms;
                }
                check(loop_norms == 1, "nanbeige loop norm between loops");
            }
        }
        {
            // deci: per-layer shapes — normal / attention-free / linear+FFN-free
            MockGgufWriter w;
            w.add_str("general.architecture", "deci");
            w.add_str("general.name", "mock-deci");
            w.add_u32("deci.context_length", 128);
            w.add_u32("deci.embedding_length", 32);
            w.add_u32("deci.block_count", 3);
            w.add_u32("deci.vocab_size", 50);
            w.add_u32("deci.attention.key_length", 8);
            w.add_u32("deci.attention.value_length", 8);
            w.add_u32("deci.rope.dimension_count", 8);
            w.add_f32("deci.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32_array("deci.attention.head_count", {4, 0, 4});
            w.add_u32_array("deci.attention.head_count_kv", {2, 0, 0});
            w.add_u32_array("deci.feed_forward_length", {64, 64, 0});
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            // layer 0: normal attention + FFN
            w.add_tensor("blk.0.attn_norm.weight", {32});
            w.add_tensor("blk.0.attn_q.weight", {32, 32});
            w.add_tensor("blk.0.attn_k.weight", {32, 16});
            w.add_tensor("blk.0.attn_v.weight", {32, 16});
            w.add_tensor("blk.0.attn_output.weight", {32, 32});
            w.add_tensor("blk.0.ffn_norm.weight", {32});
            w.add_tensor("blk.0.ffn_gate.weight", {32, 64});
            w.add_tensor("blk.0.ffn_up.weight", {32, 64});
            w.add_tensor("blk.0.ffn_down.weight", {64, 32});
            // layer 1: attention-free, FFN only
            w.add_tensor("blk.1.ffn_norm.weight", {32});
            w.add_tensor("blk.1.ffn_gate.weight", {32, 64});
            w.add_tensor("blk.1.ffn_up.weight", {32, 64});
            w.add_tensor("blk.1.ffn_down.weight", {64, 32});
            // layer 2: linear attention (wo only), FFN-free
            w.add_tensor("blk.2.attn_norm.weight", {32});
            w.add_tensor("blk.2.attn_output.weight", {32, 32});
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("deci error: %s\n", res.error.c_str());
            check(res.model != nullptr, "deci factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "deci logits dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "deci single attention layer");
                check(graph->node_count(FusionOp::kRope) == 2, "deci rope nodes");
                check(graph->node_count(FusionOp::kSilu) == 2, "deci ffn layers (2 of 3)");
            }
        }
        {
            // minicpm3: MLA LoRA Q/KV, shared rope key, split rope concat
            MockGgufWriter w;
            w.add_str("general.architecture", "minicpm3");
            w.add_str("general.name", "mock-minicpm3");
            w.add_u32("minicpm3.context_length", 128);
            w.add_u32("minicpm3.embedding_length", 32);
            w.add_u32("minicpm3.block_count", 2);
            w.add_u32("minicpm3.feed_forward_length", 64);
            w.add_u32("minicpm3.attention.head_count", 4);
            w.add_u32("minicpm3.attention.key_length", 8);
            w.add_u32("minicpm3.attention.value_length", 8);
            w.add_u32("minicpm3.rope.dimension_count", 4);
            w.add_f32("minicpm3.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("minicpm3.vocab_size", 50);
            w.add_u32("minicpm3.attention.q_lora_rank", 4);
            w.add_u32("minicpm3.attention.kv_lora_rank", 4);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q_a_norm.weight", {4});
                w.add_tensor(b + "attn_kv_a_norm.weight", {4});
                w.add_tensor(b + "attn_q_a.weight", {32, 4});
                w.add_tensor(b + "attn_q_b.weight", {4, 32});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 8});
                w.add_tensor(b + "attn_kv_b.weight", {4, 48});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("minicpm3 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "minicpm3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "minicpm3 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "minicpm3 attn nodes");
                check(graph->node_count(FusionOp::kRope) >= 4, "minicpm3 rope nodes (Q slice + shared K)");
                check(graph->node_count(FusionOp::kConcat) >= 4, "minicpm3 concat nodes");
                check(graph->node_count(FusionOp::kRepeat) == 2, "minicpm3 shared-key repeat nodes");
            }
        }
        {
            // plamo2: hybrid — 2 Mamba layers + 2 attention layers
            MockGgufWriter w;
            w.add_str("general.architecture", "plamo2");
            w.add_str("general.name", "mock-plamo2");
            w.add_u32("plamo2.context_length", 128);
            w.add_u32("plamo2.embedding_length", 32);
            w.add_u32("plamo2.block_count", 4);
            w.add_u32("plamo2.feed_forward_length", 16);
            w.add_u32("plamo2.attention.head_count", 4);
            w.add_u32("plamo2.attention.key_length", 8);
            w.add_u32("plamo2.attention.value_length", 8);
            w.add_u32("plamo2.rope.dimension_count", 8);
            w.add_f32("plamo2.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("plamo2.vocab_size", 50);
            w.add_u32_array("plamo2.attention.head_count_kv", {0, 0, 2, 2});
            w.add_u32("plamo2.ssm.conv_kernel", 4);
            w.add_u32("plamo2.ssm.inner_size", 32);
            w.add_u32("plamo2.ssm.state_size", 4);
            w.add_u32("plamo2.ssm.time_step_rank", 4);
            w.add_u32("plamo2.ssm.group_count", 0);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 4; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                if (i < 2) {
                    w.add_tensor(b + "ssm_in.weight", {32, 64});
                    w.add_tensor(b + "ssm_conv1d.weight", {4, 32});
                    w.add_tensor(b + "ssm_x.weight", {32, 72});
                    w.add_tensor(b + "ssm_dt.weight", {64, 4});
                    w.add_tensor(b + "ssm_dt.bias", {4});
                    w.add_tensor(b + "ssm_a", {4});
                    w.add_tensor(b + "ssm_d", {4});
                    w.add_tensor(b + "ssm_out.weight", {32, 32});
                    w.add_tensor(b + "ssm_dt_norm", {64});
                    w.add_tensor(b + "ssm_b_norm", {4});
                    w.add_tensor(b + "ssm_c_norm", {4});
                } else {
                    w.add_tensor(b + "attn_qkv.weight", {32, 64});
                    w.add_tensor(b + "attn_q_norm.weight", {8, 4});
                    w.add_tensor(b + "attn_k_norm.weight", {8, 2});
                    w.add_tensor(b + "attn_output.weight", {32, 32});
                }
                w.add_tensor(b + "attn_post_norm", {32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_up.weight", {32, 32});
                w.add_tensor(b + "ffn_down.weight", {16, 32});
                w.add_tensor(b + "ffn_post_norm", {32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("plamo2 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "plamo2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "plamo2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "plamo2 attention layers");
                check(graph->node_count(FusionOp::kSsmConv) == 2, "plamo2 mamba conv layers");
                check(graph->node_count(FusionOp::kSsmScan) == 2, "plamo2 mamba scan layers");
                check(graph->node_count(FusionOp::kRope) >= 4, "plamo2 rope nodes");
                check(graph->node_count(FusionOp::kSwigluSplit) >= 6, "plamo2 swiglu nodes (mamba z + FFN)");
            }
        }

        {
            // chatglm: fused split-SwiGLU sequential FFN
            MockArchSpec spec;
            spec.wire = "chatglm";
            spec.seq_ffn = true;
            spec.ffn_up_fused = true;
            spec.n_head_kv = spec.n_head;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("chatglm error: %s\n", res.error.c_str());
            check(res.model != nullptr, "chatglm factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "chatglm logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "chatglm attn nodes");
                check(graph->node_count(FusionOp::kSwigluSplit) == 2, "chatglm swiglu split nodes");
            }
        }
        {
            // glm4: pre+post norms, fused SwiGLU, NextN layers excluded
            MockArchSpec spec;
            spec.wire = "glm4";
            spec.seq_ffn = true;
            spec.ffn_up_fused = true;
            spec.extra_post_norms = true;
            spec.n_layer = 3;
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["glm4.nextn_predict_layers"] = FusionKvValue::make_u32(1);
            auto res = make_arch_model(QuantArch::Glm4, manifest);
            if (!res.model) std::printf("glm4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "glm4 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "glm4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "glm4 effective attn nodes (nextn excluded)");
                check(graph->node_count(FusionOp::kSwigluSplit) == 2, "glm4 swiglu split nodes");
                check(graph->node_count(FusionOp::kRmsNorm) >= 9, "glm4 pre/post norm nodes");
            }
        }
        {
            // mistral3: dense SILU parallel FFN (core path)
            MockArchSpec spec;
            spec.wire = "mistral3";
            spec.wo_bias = true;
            spec.ff_bias = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("mistral3 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mistral3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "mistral3 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "mistral3 attn nodes");
                check(graph->node_count(FusionOp::kSilu) >= 2, "mistral3 silu nodes");
            }
            // temperature-scaled files record per-token Q scaling params
            auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest.kv["mistral3.attention.temperature_scale"] = FusionKvValue::make_f32(0.5f);
            manifest.kv["mistral3.rope.scaling.original_context_length"] = FusionKvValue::make_u32(2048);
            auto res2 = make_arch_model(QuantArch::Mistral3, manifest);
            check(res2.model != nullptr, "mistral3 temperature scale loads");
            if (res2.model) {
                check(res2.model->hparams().f_attn_temp_scale == 0.5f &&
                          res2.model->hparams().n_attn_temp_floor_scale == 2048,
                      "mistral3 temperature params recorded");
            }
            // temperature scaling without a floor length fails loudly
            auto manifest2 = parse_mock_gguf(build_mock_dense_bytes(spec));
            manifest2.kv["mistral3.attention.temperature_scale"] = FusionKvValue::make_f32(0.5f);
            auto res3 = make_arch_model(QuantArch::Mistral3, manifest2);
            check(res3.model == nullptr &&
                      res3.error.find("temperature") != std::string::npos,
                  "mistral3 temperature without floor fails loudly");
        }

        {
            // llada: non-causal stateless attention on the shared backbone
            MockArchSpec spec;
            spec.wire = "llada";
            spec.wo_bias = true;
            spec.ff_bias = true;
            spec.ff_gate_bias = true;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            if (!res.model) std::printf("llada error: %s\n", res.error.c_str());
            check(res.model != nullptr, "llada factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "llada logits dims");
                check(graph->node_count(FusionOp::kAttnNoCache) == 2, "llada no-cache attn nodes");
                check(graph->node_count(FusionOp::kAttn) == 0, "llada no cached attn nodes");
                check(!res.model->hparams().causal_attn, "llada non-causal");
            }
        }
        {
            // bitnet: sub-norms after attention core and SwiGLU activation
            MockGgufWriter w;
            w.add_str("general.architecture", "bitnet");
            w.add_str("general.name", "mock-bitnet");
            w.add_u32("bitnet.context_length", 128);
            w.add_u32("bitnet.embedding_length", 32);
            w.add_u32("bitnet.block_count", 2);
            w.add_u32("bitnet.feed_forward_length", 64);
            w.add_u32("bitnet.attention.head_count", 4);
            w.add_u32("bitnet.attention.head_count_kv", 2);
            w.add_u32("bitnet.attention.key_length", 8);
            w.add_u32("bitnet.attention.value_length", 8);
            w.add_u32("bitnet.rope.dimension_count", 8);
            w.add_f32("bitnet.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("bitnet.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_sub_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_sub_norm.weight", {64});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("bitnet error: %s\n", res.error.c_str());
            check(res.model != nullptr, "bitnet factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "bitnet logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "bitnet attn nodes");
                int sub_norms = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("sub_norm") != std::string::npos) ++sub_norms;
                }
                check(sub_norms == 4, "bitnet sub-norm nodes (attn+ffn per layer)");
                check(graph->node_count(FusionOp::kSilu) == 2, "bitnet silu nodes");
            }
        }
        {
            // arctic: dense FFN (width n_embd) + parallel MoE branch
            MockGgufWriter w;
            w.add_str("general.architecture", "arctic");
            w.add_str("general.name", "mock-arctic");
            w.add_u32("arctic.context_length", 128);
            w.add_u32("arctic.embedding_length", 32);
            w.add_u32("arctic.block_count", 2);
            w.add_u32("arctic.feed_forward_length", 64);
            w.add_u32("arctic.attention.head_count", 4);
            w.add_u32("arctic.attention.head_count_kv", 2);
            w.add_u32("arctic.attention.key_length", 8);
            w.add_u32("arctic.attention.value_length", 8);
            w.add_u32("arctic.rope.dimension_count", 8);
            w.add_f32("arctic.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("arctic.vocab_size", 50);
            w.add_u32("arctic.expert_count", 4);
            w.add_u32("arctic.expert_used_count", 2);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 32});
                w.add_tensor(b + "ffn_down.weight", {32, 32});
                w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                w.add_tensor(b + "ffn_norm_exps.weight", {32});
                w.add_tensor(b + "ffn_gate_exps.weight", {32, 64, 4});
                w.add_tensor(b + "ffn_up_exps.weight", {32, 64, 4});
                w.add_tensor(b + "ffn_down_exps.weight", {64, 32, 4});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("arctic error: %s\n", res.error.c_str());
            check(res.model != nullptr, "arctic factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "arctic logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "arctic attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "arctic moe expert nodes (1 per layer)");
                int moe_norms = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("ffn_norm_exps") != std::string::npos) ++moe_norms;
                }
                check(moe_norms == 2, "arctic moe input norms");
            }
        }

        {
            // domynedge: per-layer SWA head/rope geometry + weightless Q norm
            MockGgufWriter w;
            w.add_str("general.architecture", "domynedge");
            w.add_str("general.name", "mock-domynedge");
            w.add_u32("domynedge.context_length", 128);
            w.add_u32("domynedge.embedding_length", 32);
            w.add_u32("domynedge.block_count", 4);
            w.add_u32("domynedge.feed_forward_length", 64);
            w.add_u32("domynedge.attention.head_count", 4);
            w.add_u32("domynedge.attention.head_count_kv", 2);
            w.add_u32("domynedge.attention.key_length", 8);
            w.add_u32("domynedge.attention.value_length", 8);
            w.add_u32("domynedge.rope.dimension_count", 8);
            w.add_f32("domynedge.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("domynedge.vocab_size", 50);
            w.add_u32("domynedge.attention.sliding_window", 16);
            w.add_u32("domynedge.rope.dimension_count_swa", 2);
            w.add_u32("domynedge.attention.key_length_swa", 4);
            w.add_u32("domynedge.attention.value_length_swa", 4);
            w.add_u32_array("domynedge.attention.sliding_window_pattern", {1, 0, 1, 0});
            w.add_u32_array("domynedge.attention.rope_pattern", {1, 0, 1, 0});
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 4; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                const int64_t hk = (i % 2 == 0) ? 4 : 8;
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_post_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, hk * 4});
                w.add_tensor(b + "attn_k.weight", {32, hk * 2});
                w.add_tensor(b + "attn_v.weight", {32, hk * 2});
                w.add_tensor(b + "attn_output.weight", {hk * 4, 32});
                w.add_tensor(b + "attn_k_norm.weight", {hk});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("domynedge error: %s\n", res.error.c_str());
            check(res.model != nullptr, "domynedge factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "domynedge logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "domynedge attn nodes");
                int swa = 0, full = 0, rope_nodes = 0;
                bool rope_dims_ok = true;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn) {
                        if (n.iparams[0] == 16) ++swa; else ++full;
                    }
                    if (n.op == FusionOp::kRope) {
                        ++rope_nodes;
                        if (n.iparams[0] != 2) rope_dims_ok = false;
                    }
                }
                check(swa == 2 && full == 2, "domynedge per-layer windows");
                check(rope_nodes == 4 && rope_dims_ok, "domynedge SWA rope dims on SWA layers only");
            }
        }
        {
            // ricursive: SWA-only rope, attn gate + value residual, clamp
            MockGgufWriter w;
            w.add_str("general.architecture", "ricursive");
            w.add_str("general.name", "mock-ricursive");
            w.add_u32("ricursive.context_length", 128);
            w.add_u32("ricursive.embedding_length", 32);
            w.add_u32("ricursive.block_count", 5);
            w.add_u32("ricursive.feed_forward_length", 64);
            w.add_u32("ricursive.attention.head_count", 4);
            w.add_u32("ricursive.attention.head_count_kv", 2);
            w.add_u32("ricursive.attention.key_length", 8);
            w.add_u32("ricursive.attention.value_length", 8);
            w.add_u32("ricursive.rope.dimension_count", 8);
            w.add_f32("ricursive.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("ricursive.vocab_size", 50);
            w.add_u32("ricursive.attention.sliding_window", 32);
            w.add_f32("ricursive.swiglu_clamp", 2.0f);
            w.add_u32_array("ricursive.attention.sliding_window_pattern", {1, 1, 1, 1, 0});
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 5; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "attn_gate.weight", {32, 32});
                w.add_tensor(b + "attn_vres_lambda.weight", {1});
                w.add_tensor(b + "attn_post_norm.weight", {32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("ricursive error: %s\n", res.error.c_str());
            check(res.model != nullptr, "ricursive factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "ricursive logits dims");
                check(graph->node_count(FusionOp::kAttn) == 5, "ricursive attn nodes");
                check(graph->node_count(FusionOp::kRope) == 8, "ricursive rope only on SWA layers");
                check(graph->node_count(FusionOp::kSwigluClamp) == 5, "ricursive swiglu clamp nodes");
                int gates = 0, vres = 0, swa = 0;
                bool clamp_ok = true;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("attn_gate@") != std::string::npos) ++gates;
                    if (n.label.find("vres_in@") != std::string::npos) ++vres;
                    if (n.op == FusionOp::kAttn && n.iparams[0] == 32) ++swa;
                    if (n.op == FusionOp::kSwigluClamp && n.fparams[0] != 2.0f) clamp_ok = false;
                }
                check(gates == 5, "ricursive attn gate per layer");
                check(vres == 5, "ricursive value residual per layer");
                check(swa == 4 && clamp_ok, "ricursive windows + clamp limit");
            }
        }

        {
            // hy_v3: leading dense block then MoE + shared expert, qk norms
            MockGgufWriter w;
            w.add_str("general.architecture", "hy_v3");
            w.add_str("general.name", "mock-hy_v3");
            w.add_u32("hy_v3.context_length", 128);
            w.add_u32("hy_v3.embedding_length", 32);
            w.add_u32("hy_v3.block_count", 3);
            w.add_u32("hy_v3.feed_forward_length", 64);
            w.add_u32("hy_v3.attention.head_count", 4);
            w.add_u32("hy_v3.attention.head_count_kv", 2);
            w.add_u32("hy_v3.attention.key_length", 8);
            w.add_u32("hy_v3.attention.value_length", 8);
            w.add_u32("hy_v3.rope.dimension_count", 8);
            w.add_f32("hy_v3.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("hy_v3.vocab_size", 50);
            w.add_u32("hy_v3.expert_count", 4);
            w.add_u32("hy_v3.expert_used_count", 2);
            w.add_u32("hy_v3.expert_feed_forward_length", 32);
            w.add_u32("hy_v3.feed_forward_length_shexp", 32);
            w.add_u32("hy_v3.leading_dense_block_count", 1);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 3; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_down_shexp.weight", {32, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("hy_v3 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "hy_v3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "hy_v3 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 3, "hy_v3 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "hy_v3 moe layers (2 of 3)");
                check(graph->node_count(FusionOp::kRmsNorm) >= 11, "hy_v3 qk norm nodes");
                int shexp = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.label.find("ffn_shexp@") != std::string::npos) ++shexp;
                }
                check(shexp == 2, "hy_v3 shared expert per MoE layer");
            }
        }

        {
            // grok: GELU MoE + dense blend, attn out norm, scale/softcap defaults
            MockGgufWriter w;
            w.add_str("general.architecture", "grok");
            w.add_str("general.name", "mock-grok");
            w.add_u32("grok.context_length", 128);
            w.add_u32("grok.embedding_length", 32);
            w.add_u32("grok.block_count", 2);
            w.add_u32("grok.feed_forward_length", 64);
            w.add_u32("grok.attention.head_count", 4);
            w.add_u32("grok.attention.head_count_kv", 2);
            w.add_u32("grok.attention.key_length", 8);
            w.add_u32("grok.attention.value_length", 8);
            w.add_u32("grok.rope.dimension_count", 8);
            w.add_f32("grok.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("grok.vocab_size", 50);
            w.add_u32("grok.expert_count", 4);
            w.add_u32("grok.expert_used_count", 2);
            w.add_u32("grok.expert_feed_forward_length", 64);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_output_norm.weight", {32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                w.add_tensor(b + "ffn_gate_exps.weight", {32, 64, 4});
                w.add_tensor(b + "ffn_up_exps.weight", {32, 64, 4});
                w.add_tensor(b + "ffn_down_exps.weight", {64, 32, 4});
                w.add_tensor(b + "layer_output_norm.weight", {32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("grok error: %s\n", res.error.c_str());
            check(res.model != nullptr, "grok factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "grok logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "grok attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "grok moe nodes");
                check(graph->node_count(FusionOp::kGelu) == 2, "grok dense gelu nodes");
                bool scale_ok = true, softcap_ok = true;
                int shexp = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn) {
                        if (!(n.fparams[0] > 0.08f && n.fparams[0] < 0.09f)) scale_ok = false;
                        if (n.fparams[1] != 30.0f) softcap_ok = false;
                    }
                    if (n.label.find("ffn_shexp@") != std::string::npos) ++shexp;
                }
                check(scale_ok, "grok attn out scale recorded");
                check(softcap_ok, "grok attn logit softcap 30 recorded");
                check(shexp == 2, "grok dense blend per layer");
            }
        }

        {
            // limite: value embeddings, XSA, MUDD taps, SWA-only RoPE, sigmoid cap
            MockGgufWriter w;
            w.add_str("general.architecture", "limite");
            w.add_str("general.name", "mock-limite");
            w.add_u32("limite.context_length", 128);
            w.add_u32("limite.embedding_length", 32);
            w.add_u32("limite.block_count", 2);
            w.add_u32("limite.feed_forward_length", 64);
            w.add_u32("limite.attention.head_count", 4);
            w.add_u32("limite.attention.head_count_kv", 2);
            w.add_u32("limite.attention.key_length", 8);
            w.add_u32("limite.attention.value_length", 8);
            w.add_u32("limite.rope.dimension_count", 8);
            w.add_f32("limite.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("limite.vocab_size", 50);
            w.add_f32("limite.attention.scale", 0.35355339f);
            w.add_f32("limite.attention.xsa_epsilon", 1e-6f);
            w.add_u32("limite.attention.sliding_window", 16);
            w.add_u32("limite.attention.sliding_window_pattern", 4);
            w.add_u32("limite.mudd.tap_count", 2);
            w.add_u32("limite.mudd.feed_forward_length", 16);
            w.add_i32_array("limite.mudd.tap_indices", {0, 0, 0, 1});
            w.add_f32_array("limite.final_logit_sigmoid_capping", {10.0f, 0.25f, 2.0f});
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("value_embd", {16, 50});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_gate.weight", {32, 4});
                w.add_tensor(b + "attn_ve_gate.weight", {32, 2});
                w.add_tensor(b + "attn_xsa_alpha.weight", {4});
                w.add_tensor(b + "attn_resid_scale.weight", {1});
                w.add_tensor(b + "ffn_resid_scale.weight", {1});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "mudd_down.weight", {32, 16});
                w.add_tensor(b + "mudd_up.weight", {16, 4});
                w.add_tensor(b + "mudd_up.bias", {4});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("limite error: %s\n", res.error.c_str());
            check(res.model != nullptr, "limite factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "limite logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "limite attn nodes");
                check(graph->node_count(FusionOp::kL2Norm) == 2, "limite xsa l2 norm nodes");
                check(graph->node_count(FusionOp::kScaleBias) == 1, "limite final sigmoid cap scale_bias");
                check(graph->node_count(FusionOp::kSigmoid) == 5, "limite ve+attn gates + final sigmoid");
            }
        }

        {
            // eagle3: draft head — encoder fc fusion + decoder with inp_g input
            MockGgufWriter w;
            w.add_str("general.architecture", "eagle3");
            w.add_str("general.name", "mock-eagle3");
            w.add_u32("eagle3.context_length", 128);
            w.add_u32("eagle3.embedding_length", 32);
            w.add_u32("eagle3.block_count", 1);
            w.add_u32("eagle3.feed_forward_length", 64);
            w.add_u32("eagle3.attention.head_count", 4);
            w.add_u32("eagle3.attention.head_count_kv", 2);
            w.add_u32("eagle3.attention.key_length", 8);
            w.add_u32("eagle3.attention.value_length", 8);
            w.add_u32("eagle3.rope.dimension_count", 8);
            w.add_f32("eagle3.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("eagle3.vocab_size", 50);
            w.add_u32_array("eagle3.target_layers", {2, 5, 9});
            w.add_u32("eagle3.target_hidden_size", 32);
            w.add_bool("eagle3.norm_before_fc", true);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            w.add_tensor("fc.weight", {96, 32});
            w.add_tensor("enc.output_norm", {96});
            const std::string b = "blk.0.";
            w.add_tensor(b + "attn_norm.weight", {32});
            w.add_tensor(b + "attn_norm_2.weight", {32});
            w.add_tensor(b + "attn_q.weight", {64, 32});
            w.add_tensor(b + "attn_k.weight", {64, 16});
            w.add_tensor(b + "attn_v.weight", {64, 16});
            w.add_tensor(b + "attn_output.weight", {32, 32});
            w.add_tensor(b + "ffn_norm.weight", {32});
            w.add_tensor(b + "ffn_gate.weight", {32, 64});
            w.add_tensor(b + "ffn_up.weight", {32, 64});
            w.add_tensor(b + "ffn_down.weight", {64, 32});
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("eagle3 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "eagle3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "eagle3 logits dims");
                check(graph->t_embd.ne_dim(0) == 32, "eagle3 prenorm state dims");
                check(graph->node_count(FusionOp::kAttn) == 1, "eagle3 attn nodes");
                FusionArchCparams cp;
                cp.encoder_graph = true;
                auto enc = res.model->build_arch_graph(ub, cp);
                check(enc->t_embd.ne_dim(0) == 32, "eagle3 encoder fc out dims");
                check(enc->node_count(FusionOp::kMulMat) >= 1, "eagle3 encoder fc mulmat");
            }
        }

        {
            // raon1: HC streams + RDA/MLA hybrid + SITU (dense lead 1, MoE layer 1)
            MockGgufWriter w;
            w.add_str("general.architecture", "raon1");
            w.add_str("general.name", "mock-raon1");
            w.add_u32("raon1.context_length", 128);
            w.add_u32("raon1.embedding_length", 32);
            w.add_u32("raon1.block_count", 2);
            w.add_u32("raon1.feed_forward_length", 64);
            // layer0 RDA (n_head_kv 0), layer1 MLA (n_head_kv 1)
            w.add_u32("raon1.attention.head_count", 2);
            w.add_u32_array("raon1.attention.head_count_kv", {0, 1});
            w.add_u32("raon1.attention.key_length", 32);
            w.add_u32("raon1.attention.value_length", 32);
            w.add_u32("raon1.rope.dimension_count", 16);
            w.add_f32("raon1.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("raon1.attention.key_length_mla", 32);
            w.add_u32("raon1.attention.value_length_mla", 16);
            w.add_u32("raon1.attention.q_lora_rank", 16);
            w.add_u32("raon1.attention.kv_lora_rank", 16);
            w.add_u32("raon1.ssm.conv_kernel", 4);
            w.add_u32("raon1.kda.head_dim", 16);
            w.add_u32("raon1.vocab_size", 50);
            w.add_u32_array("raon1.expert_feed_forward_length", {64, 64});
            w.add_u32("raon1.expert_shared_count", 0);
            w.add_u32("raon1.leading_dense_block_count", 1);
            w.add_f32("raon1.expert_weights_scale", 1.0f);
            w.add_bool("raon1.expert_weights_norm", true);
            w.add_u32("raon1.expert_gating_func", 0);
            w.add_u32("raon1.expert_count", 4);
            w.add_u32("raon1.expert_used_count", 2);
            w.add_f32("raon1.attention.latent_norm_rms_epsilon", 1e-5f);
            w.add_u32("raon1.ssm.time_step_rank", 4);
            w.add_u32("raon1.hyper_connection.count", 2);
            w.add_f32("raon1.hyper_connection.epsilon", 1e-6f);
            w.add_f32("raon1.hyper_connection.magnitude", 1.0f);
            w.add_f32("raon1.activation.situ_beta", 1.0f);
            w.add_f32("raon1.activation.situ_linear_beta", 1.0f);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            // hc=2 -> mix_dim = 4 + 1 = 5
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "hc_attn_fn.weight", {64, 5});
                w.add_tensor(b + "hc_attn_base.weight", {5});
                w.add_tensor(b + "hc_attn_scale.weight", {4});
                w.add_tensor(b + "hc_ffn_fn.weight", {64, 5});
                w.add_tensor(b + "hc_ffn_base.weight", {5});
                w.add_tensor(b + "hc_ffn_scale.weight", {4});
            }
            {
                const std::string b = "blk.0.";
                // RDA layer: head_dim 16, n_head 2 -> d_inner 32
                w.add_tensor(b + "ssm_conv1d_q.weight", {4, 1, 32, 1});
                w.add_tensor(b + "ssm_conv1d_k.weight", {4, 1, 32, 1});
                w.add_tensor(b + "ssm_conv1d_v.weight", {4, 1, 32, 1});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 32});
                w.add_tensor(b + "attn_v.weight", {32, 32});
                w.add_tensor(b + "ssm_f_a.weight", {32, 4});
                w.add_tensor(b + "ssm_f_b.weight", {4, 32});
                w.add_tensor(b + "ssm_beta.weight", {32, 2});
                w.add_tensor(b + "ssm_rda.weight", {32, 2});
                w.add_tensor(b + "ssm_a", {2});
                w.add_tensor(b + "ssm_dt.bias", {32});
                w.add_tensor(b + "ssm_g.weight", {32, 32});
                w.add_tensor(b + "ssm_norm.weight", {16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
            }
            {
                const std::string b = "blk.1.";
                // MLA layer: nk 32, nr 16 -> nn 16; nv = kv_lora 16
                w.add_tensor(b + "attn_q_a_norm.weight", {16});
                w.add_tensor(b + "attn_kv_a_norm.weight", {16});
                w.add_tensor(b + "attn_q_a.weight", {32, 16});
                w.add_tensor(b + "attn_q_b.weight", {16, 64});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 32});
                w.add_tensor(b + "attn_k_b.weight", {16, 16, 2});
                w.add_tensor(b + "attn_v_b.weight", {16, 16, 2});
                w.add_tensor(b + "attn_gate.weight", {32, 32});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                w.add_tensor(b + "exp_probs_b.bias", {4});
                w.add_tensor(b + "ffn_gate_exps.weight", {32, 64, 4});
                w.add_tensor(b + "ffn_up_exps.weight", {32, 64, 4});
                w.add_tensor(b + "ffn_down_exps.weight", {64, 32, 4});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("raon1 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "raon1 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "raon1 logits dims");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "raon1 situ moe node");
                check(graph->node_count(FusionOp::kFill) == 6, "raon1 hc constant fills");
            }
        }

        {
            // llama4: chunked SWA default, no-rope step 4, MoE interleave 2
            MockGgufWriter w;
            w.add_str("general.architecture", "llama4");
            w.add_str("general.name", "mock-llama4");
            w.add_u32("llama4.context_length", 128);
            w.add_u32("llama4.embedding_length", 32);
            w.add_u32("llama4.block_count", 4);
            w.add_u32("llama4.feed_forward_length", 64);
            w.add_u32("llama4.attention.head_count", 4);
            w.add_u32("llama4.attention.head_count_kv", 2);
            w.add_u32("llama4.attention.key_length", 8);
            w.add_u32("llama4.attention.value_length", 8);
            w.add_u32("llama4.rope.dimension_count", 8);
            w.add_f32("llama4.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("llama4.vocab_size", 50);
            w.add_u32("llama4.expert_count", 4);
            w.add_u32("llama4.expert_used_count", 2);
            w.add_u32("llama4.expert_feed_forward_length", 32);
            w.add_u32("llama4.interleave_moe_layer_step", 2);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 4; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                if ((i + 1) % 2 == 0) {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_down_shexp.weight", {32, 32});
                } else {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("llama4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "llama4 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "llama4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "llama4 attn nodes");
                check(graph->node_count(FusionOp::kRope) == 6, "llama4 rope on 3 of 4 layers");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "llama4 interleaved MoE layers");
                int chunked = 0, full = 0;
                bool temp_last = false, temp_first = true;
                int seen = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op != FusionOp::kAttn) continue;
                    if (n.iparams[3] == 1 && n.iparams[0] == 8192) ++chunked; else ++full;
                    if (seen == 0 && n.fparams_ext[2] != 0.0f) temp_first = false;
                    if (seen == 3) temp_last = n.fparams_ext[2] == 0.1f;
                    ++seen;
                }
                check(chunked == 3 && full == 1, "llama4 chunked layers (pattern 4)");
                check(temp_first && temp_last, "llama4 temp scale only on no-rope layer");
            }
        }

        {
            // glm-dsa: decompressed MLA + lightning indexer on every layer
            MockGgufWriter w;
            w.add_str("general.architecture", "glm-dsa");
            w.add_str("general.name", "mock-glm-dsa");
            w.add_u32("glm-dsa.context_length", 128);
            w.add_u32("glm-dsa.embedding_length", 32);
            w.add_u32("glm-dsa.block_count", 3);
            w.add_u32("glm-dsa.feed_forward_length", 64);
            w.add_u32("glm-dsa.attention.head_count", 4);
            w.add_u32("glm-dsa.attention.key_length", 8);
            w.add_u32("glm-dsa.attention.value_length", 8);
            w.add_u32("glm-dsa.rope.dimension_count", 8);
            w.add_f32("glm-dsa.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("glm-dsa.vocab_size", 50);
            w.add_u32("glm-dsa.attention.q_lora_rank", 8);
            w.add_u32("glm-dsa.attention.kv_lora_rank", 8);
            w.add_u32("glm-dsa.attention.key_length_mla", 16);
            w.add_u32("glm-dsa.attention.value_length_mla", 16);
            w.add_u32("glm-dsa.attention.indexer_head_count", 2);
            w.add_u32("glm-dsa.attention.indexer_key_length", 8);
            w.add_u32("glm-dsa.attention.indexer_top_k", 2);
            w.add_u32("glm-dsa.expert_count", 4);
            w.add_u32("glm-dsa.expert_used_count", 2);
            w.add_u32("glm-dsa.expert_shared_count", 1);
            w.add_u32("glm-dsa.expert_feed_forward_length", 32);
            w.add_u32("glm-dsa.leading_dense_block_count", 1);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 3; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q_a_norm.weight", {8});
                w.add_tensor(b + "attn_kv_a_norm.weight", {8});
                w.add_tensor(b + "attn_q_a.weight", {32, 8});
                w.add_tensor(b + "attn_q_b.weight", {8, 64});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 16});
                w.add_tensor(b + "attn_k_b.weight", {8, 8, 4});
                w.add_tensor(b + "attn_v_b.weight", {8, 16, 4});
                w.add_tensor(b + "attn_output.weight", {64, 32});
                w.add_tensor(b + "indexer.k_norm.weight", {8});
                w.add_tensor(b + "indexer.k_norm.bias", {8});
                w.add_tensor(b + "indexer.proj.weight", {32, 2});
                w.add_tensor(b + "indexer.attn_k.weight", {32, 8});
                w.add_tensor(b + "indexer.attn_q_b.weight", {8, 16});
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_down_shexp.weight", {32, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("glm-dsa error: %s\n", res.error.c_str());
            check(res.model != nullptr, "glm-dsa factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "glm-dsa logits dims");
                check(graph->node_count(FusionOp::kAttn) == 3, "glm-dsa attn nodes");
                check(graph->node_count(FusionOp::kLightningIndexer) == 3, "glm-dsa indexer nodes");
                check(graph->node_count(FusionOp::kTopK) == 3, "glm-dsa topk nodes");
                check(graph->node_count(FusionOp::kHadamardRot) == 6, "glm-dsa hadamard nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "glm-dsa moe layers");
                bool rows_ok = true;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn && n.iparams[4] != 1) rows_ok = false;
                }
                check(rows_ok, "glm-dsa kv_rows recorded on all attn nodes");
            }
        }

        {
            // deepseek32: decompressed MLA + indexer on every layer
            MockGgufWriter w;
            w.add_str("general.architecture", "deepseek32");
            w.add_str("general.name", "mock-deepseek32");
            w.add_u32("deepseek32.context_length", 128);
            w.add_u32("deepseek32.embedding_length", 32);
            w.add_u32("deepseek32.block_count", 3);
            w.add_u32("deepseek32.feed_forward_length", 64);
            w.add_u32("deepseek32.attention.head_count", 4);
            w.add_u32("deepseek32.attention.key_length", 16);
            w.add_u32("deepseek32.attention.value_length", 16);
            w.add_u32("deepseek32.rope.dimension_count", 8);
            w.add_f32("deepseek32.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("deepseek32.vocab_size", 50);
            w.add_u32("deepseek32.attention.q_lora_rank", 8);
            w.add_u32("deepseek32.attention.kv_lora_rank", 8);
            w.add_u32("deepseek32.attention.key_length_mla", 16);
            w.add_u32("deepseek32.attention.value_length_mla", 16);
            w.add_u32("deepseek32.attention.indexer_head_count", 2);
            w.add_u32("deepseek32.attention.indexer_key_length", 8);
            w.add_u32("deepseek32.attention.indexer_top_k", 2);
            w.add_u32("deepseek32.expert_count", 4);
            w.add_u32("deepseek32.expert_used_count", 2);
            w.add_u32("deepseek32.expert_shared_count", 1);
            w.add_u32("deepseek32.expert_feed_forward_length", 32);
            w.add_u32("deepseek32.leading_dense_block_count", 1);
            w.add_u32("deepseek32.expert_gating_func", 2);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 3; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q_a_norm.weight", {8});
                w.add_tensor(b + "attn_kv_a_norm.weight", {8});
                w.add_tensor(b + "attn_q_a.weight", {32, 8});
                w.add_tensor(b + "attn_q_b.weight", {8, 64});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 16});
                w.add_tensor(b + "attn_k_b.weight", {8, 8, 4});
                w.add_tensor(b + "attn_v_b.weight", {8, 16, 4});
                w.add_tensor(b + "attn_output.weight", {64, 32});
                w.add_tensor(b + "indexer.k_norm.weight", {8});
                w.add_tensor(b + "indexer.k_norm.bias", {8});
                w.add_tensor(b + "indexer.proj.weight", {32, 2});
                w.add_tensor(b + "indexer.attn_k.weight", {32, 8});
                w.add_tensor(b + "indexer.attn_q_b.weight", {8, 16});
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_down_shexp.weight", {32, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("deepseek32 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "deepseek32 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "deepseek32 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 3, "deepseek32 attn nodes");
                check(graph->node_count(FusionOp::kLightningIndexer) == 3, "deepseek32 indexer nodes");
                check(graph->node_count(FusionOp::kTopK) == 3, "deepseek32 topk nodes");
                check(graph->node_count(FusionOp::kHadamardRot) == 6, "deepseek32 hadamard nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "deepseek32 moe layers");
            }
        }

        {
            // qwen35 (gated-delta layer + full-attention layer + dense FFN)
            {
                const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
                const int64_t d_state = 8, dt_rank = 4, n_group = 2, d_conv = 4;
                const int64_t d_inner = d_state * dt_rank;
                const int64_t key_dim = d_state * n_group;
                const int64_t value_dim = d_state * dt_rank;
                const int64_t conv_dim = key_dim * 2 + value_dim;
                const int64_t n_head = 4, n_embd_head = 8;
                const int64_t n_ff = 64;
                const int64_t n_embd_gqa = n_embd_head * n_head;

                quant::MockGgufWriter w;
                const std::string a = "qwen35";
                w.add_str("general.architecture", a);
                w.add_str("general.name", "mock-qwen35");
                w.add_u32(a + ".context_length", 128);
                w.add_u32(a + ".embedding_length", n_embd);
                w.add_u32(a + ".block_count", n_layer);
                w.add_u32(a + ".feed_forward_length", n_ff);
                w.add_u32(a + ".attention.head_count", n_head);
                w.add_u32(a + ".attention.head_count_kv", n_head);
                w.add_u32(a + ".attention.key_length", n_embd_head);
                w.add_u32(a + ".attention.value_length", n_embd_head);
                w.add_u32(a + ".rope.dimension_count", n_embd_head);
                w.add_u32_array(a + ".rope.dimension_sections", {4, 4, 0, 0});
                w.add_u32(a + ".vocab_size", n_vocab);
                w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
                w.add_u32(a + ".ssm.conv_kernel", d_conv);
                w.add_u32(a + ".ssm.inner_size", d_inner);
                w.add_u32(a + ".ssm.state_size", d_state);
                w.add_u32(a + ".ssm.time_step_rank", dt_rank);
                w.add_u32(a + ".ssm.group_count", n_group);
                w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

                w.add_tensor("token_embd.weight", {n_embd, n_vocab});
                w.add_tensor("output_norm.weight", {n_embd});
                w.add_tensor("output.weight", {n_embd, n_vocab});
                for (int i = 0; i < n_layer; ++i) {
                    const std::string b = "blk." + std::to_string(i) + ".";
                    w.add_tensor(b + "attn_norm.weight", {n_embd});
                    w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                    if (i == 0) {
                        w.add_tensor(b + "attn_qkv_gate.weight", {n_embd, conv_dim + value_dim});
                        w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                        w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                        w.add_tensor(b + "ssm_a", {dt_rank});
                        w.add_tensor(b + "ssm_beta_alpha_cat.weight", {n_embd, 2 * dt_rank});
                        w.add_tensor(b + "ssm_norm.weight", {d_state});
                        w.add_tensor(b + "ssm_out.weight", {value_dim, n_embd});
                    } else {
                        w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head * 2});
                        w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                        w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                        w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                        w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                        w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                    }
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                }

                auto res = make_arch_model_from_bytes(w.build());
                if (!res.model) std::printf("qwen35 factory error: %s\n", res.error.c_str());
                check(res.model != nullptr, "qwen35 factory creates model");
                check(std::string(arch_wire_name(QuantArch::Qwen35)) == "qwen35", "wire name qwen35");
                if (res.model) {
                    check(res.model->hparams().rope_mode == 40, "qwen35 IMROPE rope mode");
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "qwen35 logits dims");
                    check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "qwen35 delta node");
                    check(graph->node_count(FusionOp::kSsmConv) == 1, "qwen35 conv node");
                    check(graph->node_count(FusionOp::kAttn) == 1, "qwen35 full attn node");
                    check(graph->node_count(FusionOp::kRepeat) == 2, "qwen35 head repeat interleave");
                    check(graph->node_count(FusionOp::kMulMatId) == 0, "qwen35 dense (no moe)");
                }
            }
        }

        {
            // qwen35moe (gated-delta layer + full-attention layer + MoE/shared)
            {
                const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
                const int64_t d_state = 8, dt_rank = 4, n_group = 2, d_conv = 4;
                const int64_t d_inner = d_state * dt_rank;
                const int64_t key_dim = d_state * n_group;
                const int64_t value_dim = d_state * dt_rank;
                const int64_t conv_dim = key_dim * 2 + value_dim;
                const int64_t n_head = 4, n_embd_head = 8;
                const int64_t n_ff = 64, n_expert = 4, n_ff_exp = 32;
                const int64_t n_embd_gqa = n_embd_head * n_head;

                quant::MockGgufWriter w;
                const std::string a = "qwen35moe";
                w.add_str("general.architecture", a);
                w.add_str("general.name", "mock-qwen35moe");
                w.add_u32(a + ".context_length", 128);
                w.add_u32(a + ".embedding_length", n_embd);
                w.add_u32(a + ".block_count", n_layer);
                w.add_u32(a + ".feed_forward_length", n_ff);
                w.add_u32(a + ".feed_forward_length_shexp", n_ff_exp);
                w.add_u32(a + ".attention.head_count", n_head);
                w.add_u32(a + ".attention.head_count_kv", n_head);
                w.add_u32(a + ".attention.key_length", n_embd_head);
                w.add_u32(a + ".attention.value_length", n_embd_head);
                w.add_u32(a + ".rope.dimension_count", n_embd_head);
                w.add_u32_array(a + ".rope.dimension_sections", {4, 4, 0, 0});
                w.add_u32(a + ".vocab_size", n_vocab);
                w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
                w.add_u32(a + ".ssm.conv_kernel", d_conv);
                w.add_u32(a + ".ssm.inner_size", d_inner);
                w.add_u32(a + ".ssm.state_size", d_state);
                w.add_u32(a + ".ssm.time_step_rank", dt_rank);
                w.add_u32(a + ".ssm.group_count", n_group);
                w.add_u32(a + ".expert_count", n_expert);
                w.add_u32(a + ".expert_used_count", 2);
                w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
                w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});

                w.add_tensor("token_embd.weight", {n_embd, n_vocab});
                w.add_tensor("output_norm.weight", {n_embd});
                w.add_tensor("output.weight", {n_embd, n_vocab});
                for (int i = 0; i < n_layer; ++i) {
                    const std::string b = "blk." + std::to_string(i) + ".";
                    w.add_tensor(b + "attn_norm.weight", {n_embd});
                    w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                    if (i == 0) {
                        w.add_tensor(b + "attn_qkv.weight", {n_embd, conv_dim});
                        w.add_tensor(b + "attn_gate.weight", {n_embd, value_dim});
                        w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                        w.add_tensor(b + "ssm_dt.bias", {dt_rank});
                        w.add_tensor(b + "ssm_a", {dt_rank});
                        w.add_tensor(b + "ssm_beta.weight", {n_embd, dt_rank});
                        w.add_tensor(b + "ssm_alpha.weight", {n_embd, dt_rank});
                        w.add_tensor(b + "ssm_norm.weight", {d_state});
                        w.add_tensor(b + "ssm_out.weight", {value_dim, n_embd});
                    } else {
                        w.add_tensor(b + "attn_q.weight", {n_embd, n_embd_head * n_head * 2});
                        w.add_tensor(b + "attn_k.weight", {n_embd, n_embd_gqa});
                        w.add_tensor(b + "attn_v.weight", {n_embd, n_embd_gqa});
                        w.add_tensor(b + "attn_q_norm.weight", {n_embd_head});
                        w.add_tensor(b + "attn_k_norm.weight", {n_embd_head});
                        w.add_tensor(b + "attn_output.weight", {n_embd_head * n_head, n_embd});
                    }
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_inp_shexp.weight", {n_embd});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_exp, n_embd});
                }

                auto res = make_arch_model_from_bytes(w.build());
                if (!res.model) std::printf("qwen35moe factory error: %s\n", res.error.c_str());
                check(res.model != nullptr, "qwen35moe factory creates model");
                check(std::string(arch_wire_name(QuantArch::Qwen35moe)) == "qwen35moe", "wire name qwen35moe");
                if (res.model) {
                    check(res.model->hparams().rope_mode == 40, "qwen35moe IMROPE rope mode");
                    auto graph = res.model->build_arch_graph(ub, {});
                    check(graph->t_logits.ne_dim(0) == 50 && graph->t_logits.ne_dim(1) == 3, "qwen35moe logits dims");
                    check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "qwen35moe delta node");
                    check(graph->node_count(FusionOp::kSsmConv) == 1, "qwen35moe conv node");
                    check(graph->node_count(FusionOp::kAttn) == 1, "qwen35moe full attn node");
                    check(graph->node_count(FusionOp::kMulMatId) == 2, "qwen35moe moe nodes");
                    int shexp = 0;
                    for (const auto& n : graph->nodes()) {
                        if (n.label.find("ffn_shexp@") != std::string::npos) ++shexp;
                    }
                    check(shexp == 2, "qwen35moe shared expert per layer");
                }
            }
        }

        {
            // dots3note: full layers run the indexer, SWA layers attend densely
            MockGgufWriter w;
            w.add_str("general.architecture", "dots3note");
            w.add_str("general.name", "mock-dots3note");
            w.add_u32("dots3note.context_length", 128);
            w.add_u32("dots3note.embedding_length", 32);
            w.add_u32("dots3note.block_count", 4);
            w.add_u32("dots3note.feed_forward_length", 64);
            w.add_u32("dots3note.attention.head_count", 4);
            w.add_u32("dots3note.attention.key_length", 16);
            w.add_u32("dots3note.attention.value_length", 16);
            w.add_u32("dots3note.rope.dimension_count", 8);
            w.add_f32("dots3note.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("dots3note.vocab_size", 50);
            w.add_u32("dots3note.attention.q_lora_rank", 8);
            w.add_u32("dots3note.attention.kv_lora_rank", 8);
            w.add_u32("dots3note.attention.kv_lora_rank_swa", 8);
            w.add_u32("dots3note.attention.key_length_mla", 16);
            w.add_u32("dots3note.attention.value_length_mla", 16);
            w.add_u32("dots3note.attention.key_length_mla_swa", 12);
            w.add_u32("dots3note.attention.value_length_mla_swa", 12);
            w.add_u32("dots3note.attention.sliding_window", 16);
            w.add_f32("dots3note.rope.freq_base_swa", 10000.0f);
            w.add_u32_array("dots3note.attention.sliding_window_pattern", {0, 1, 0, 1});
            w.add_u32("dots3note.attention.indexer_head_count", 2);
            w.add_u32("dots3note.attention.indexer_key_length", 8);
            w.add_u32("dots3note.attention.indexer_top_k", 2);
            w.add_u32("dots3note.expert_count", 4);
            w.add_u32("dots3note.expert_used_count", 2);
            w.add_u32("dots3note.expert_shared_count", 1);
            w.add_u32("dots3note.expert_feed_forward_length", 32);
            w.add_u32("dots3note.leading_dense_block_count", 1);
            w.add_u32("dots3note.expert_gating_func", 2);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 4; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                const bool swa = (i % 2 == 1);
                const int64_t hk = swa ? 12 : 16;
                const int64_t hv = swa ? 12 : 16;
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q_a_norm.weight", {8});
                w.add_tensor(b + "attn_kv_a_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "attn_q_a.weight", {32, 8});
                w.add_tensor(b + "attn_q_b.weight", {8, 4 * hk});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 16});
                w.add_tensor(b + "attn_k_b.weight", {hk - 8, 8, 4});
                w.add_tensor(b + "attn_v_b.weight", {8, hv, 4});
                w.add_tensor(b + "attn_output.weight", {4 * hv, 32});
                w.add_tensor(b + "attn_gate.weight", {32, 4});
                if (!swa) {
                    w.add_tensor(b + "indexer.k_norm.weight", {8});
                    w.add_tensor(b + "indexer.k_norm.bias", {8});
                    w.add_tensor(b + "indexer.proj.weight", {32, 2});
                    w.add_tensor(b + "indexer.attn_k.weight", {32, 8});
                    w.add_tensor(b + "indexer.attn_q_b.weight", {8, 16});
                }
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {32, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 32});
                    w.add_tensor(b + "ffn_down_shexp.weight", {32, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("dots3note error: %s\n", res.error.c_str());
            check(res.model != nullptr, "dots3note factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "dots3note logits dims");
                check(graph->node_count(FusionOp::kAttn) == 4, "dots3note attn nodes");
                check(graph->node_count(FusionOp::kLightningIndexer) == 2, "dots3note indexer on full layers only");
                check(graph->node_count(FusionOp::kTopK) == 2, "dots3note topk on full layers only");
                check(graph->node_count(FusionOp::kMulMatId) == 3, "dots3note moe layers");
                int swa = 0, gated = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kAttn && n.iparams[0] == 16) ++swa;
                    if (n.label.find("attn_gated@") != std::string::npos) ++gated;
                }
                check(swa == 2, "dots3note sliding windows on SWA layers");
                check(gated == 4, "dots3note head-wise gate per layer");
            }
        }

        {
            // zaya1: CCA block (conv state + grouped conv + delayed v)
            // plus router-MLP MoE with skip-class keep mask per layer.
            MockGgufWriter w;
            w.add_str("general.architecture", "zaya1");
            w.add_str("general.name", "mock-zaya1");
            w.add_u32("zaya1.context_length", 128);
            w.add_u32("zaya1.embedding_length", 32);
            w.add_u32("zaya1.block_count", 2);
            w.add_u32("zaya1.feed_forward_length", 64);
            w.add_u32("zaya1.attention.head_count", 4);
            w.add_u32("zaya1.attention.head_count_kv", 2);
            w.add_u32("zaya1.attention.key_length", 8);
            w.add_u32("zaya1.attention.value_length", 8);
            w.add_u32("zaya1.rope.dimension_count", 8);
            w.add_f32("zaya1.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("zaya1.vocab_size", 50);
            w.add_u32("zaya1.ssm.conv_kernel", 2);
            w.add_u32("zaya1.router_hidden_size", 8);
            w.add_u32("zaya1.expert_count", 4);
            w.add_u32("zaya1.expert_used_count", 1);
            w.add_u32("zaya1.expert_feed_forward_length", 16);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("res_scale_in.weight", {32});
            w.add_tensor("res_scale_in.bias", {32});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "ssm_conv1d.weight", {2, 48});
                w.add_tensor(b + "ssm_conv1d.bias", {48});
                w.add_tensor(b + "cca_conv_grp.weight", {8, 8, 6, 2});
                w.add_tensor(b + "cca_conv_grp.bias", {48});
                w.add_tensor(b + "cca_temp.weight", {2});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_res_scale_hs.weight", {32});
                w.add_tensor(b + "attn_resid_scale.weight", {32});
                w.add_tensor(b + "attn_resid_scale.bias", {32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate_inp.weight", {32, 8});
                w.add_tensor(b + "ffn_gate_inp.bias", {8});
                if (i >= 1) {
                    w.add_tensor(b + "ffn_router_eda.weight", {8});
                }
                w.add_tensor(b + "ffn_router_norm.weight", {8});
                w.add_tensor(b + "ffn_router_fc1.weight", {8, 8});
                w.add_tensor(b + "ffn_router_fc1.bias", {8});
                w.add_tensor(b + "ffn_router_fc2.weight", {8, 8});
                w.add_tensor(b + "ffn_router_fc2.bias", {8});
                w.add_tensor(b + "ffn_router_out.weight", {8, 5});
                w.add_tensor(b + "exp_probs_b.bias", {5});
                w.add_tensor(b + "ffn_gate_up_exps.weight", {32, 32, 4});
                w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                w.add_tensor(b + "ffn_res_scale_hs.weight", {32});
                w.add_tensor(b + "ffn_resid_scale.weight", {32});
                w.add_tensor(b + "ffn_resid_scale.bias", {32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("zaya1 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "zaya1 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(FusionUbatch{2, 2, 1}, {});
                check(graph->t_logits.ne_dim(0) == 50, "zaya1 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "zaya1 attn nodes");
                check(graph->node_count(FusionOp::kSsmConv) == 2, "zaya1 depthwise conv per layer");
                check(graph->node_count(FusionOp::kGeluErf) == 4, "zaya1 router gelu_erf per layer");
                check(graph->node_count(FusionOp::kArgsortTopK) == 2, "zaya1 router argsort per layer");
                check(graph->node_count(FusionOp::kStep) == 2, "zaya1 keep-mask step per layer");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "zaya1 moe layers");
                int explicit_ids = 0, grouped_taps = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId && n.fparams_ext[3] > 0.5f) ++explicit_ids;
                    if (n.label.find("attn_output@") != std::string::npos) ++grouped_taps;
                }
                check(explicit_ids == 2, "zaya1 moe uses explicit expert ids");
            }
        }

        {
            // mistral4: DeepSeek2 reuse (same loader/graph upstream)
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t q_lora = 16, kv_lora = 16;
            const int64_t n_ff = 64, n_expert = 4;
            quant::MockGgufWriter w;
            const std::string a = "mistral4";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-mistral4");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.q_lora_rank", q_lora);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff);
            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q_a.weight", {n_embd, q_lora});
                w.add_tensor(b + "attn_q_a_norm.weight", {q_lora});
                w.add_tensor(b + "attn_q_b.weight", {q_lora, n_head * head_k});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff, n_embd, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff, n_embd});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("mistral4 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mistral4 factory creates model");
            check(std::string(arch_wire_name(QuantArch::Mistral4)) == "mistral4", "wire name mistral4");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "mistral4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "mistral4 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "mistral4 moe node");
            }
        }

        {
            // pangu-embedded: dense pre-norm decoder; rope_freqs tensor in
            // the file is ignored upstream (factors nulled), so rope
            // nodes must carry no freqs input.
            MockGgufWriter w;
            w.add_str("general.architecture", "pangu-embedded");
            w.add_str("general.name", "mock-pangu-embed");
            w.add_u32("pangu-embedded.context_length", 128);
            w.add_u32("pangu-embedded.embedding_length", 32);
            w.add_u32("pangu-embedded.block_count", 2);
            w.add_u32("pangu-embedded.feed_forward_length", 64);
            w.add_u32("pangu-embedded.attention.head_count", 4);
            w.add_u32("pangu-embedded.attention.head_count_kv", 2);
            w.add_u32("pangu-embedded.attention.key_length", 8);
            w.add_u32("pangu-embedded.attention.value_length", 8);
            w.add_u32("pangu-embedded.rope.dimension_count", 8);
            w.add_f32("pangu-embedded.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("pangu-embedded.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            w.add_tensor("blk.0.rope_freqs.weight", {4});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_output.bias", {32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("pangu-embedded error: %s\n", res.error.c_str());
            check(res.model != nullptr, "pangu-embedded factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "pangu-embedded logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "pangu-embedded attn nodes");
                int rope_with_freqs = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kRope && n.inputs.size() > 2) ++rope_with_freqs;
                }
                check(rope_with_freqs == 0, "pangu-embedded rope ignores rope_freqs tensor");
            }
        }

        {
            // hrm_text: lps=2, h_cycles=2, l_cycles=1 -> 8 cache slots,
            // only 4 physical blocks (2 low + 2 high) in the file; the
            // graph runs 4 stacks x 2 layers = 8 attention layers.
            MockGgufWriter w;
            w.add_str("general.architecture", "hrm_text");
            w.add_str("general.name", "mock-hrm-text");
            w.add_u32("hrm_text.context_length", 128);
            w.add_u32("hrm_text.embedding_length", 32);
            w.add_u32("hrm_text.block_count", 8);
            w.add_u32("hrm_text.feed_forward_length", 32);
            w.add_u32("hrm_text.attention.head_count", 4);
            w.add_u32("hrm_text.attention.head_count_kv", 2);
            w.add_u32("hrm_text.attention.key_length", 8);
            w.add_u32("hrm_text.attention.value_length", 8);
            w.add_u32("hrm_text.rope.dimension_count", 8);
            w.add_f32("hrm_text.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("hrm_text.vocab_size", 50);
            w.add_u32("hrm_text.hrm.layers_per_stack", 2);
            w.add_u32("hrm_text.hrm.h_cycles", 2);
            w.add_u32("hrm_text.hrm.l_cycles", 1);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output.weight", {32, 50});
            w.add_tensor("hrm.z_l_init", {32});
            for (int i = 0; i < 4; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_gate.weight", {32, 32});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_gate.weight", {32, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 32});
                w.add_tensor(b + "ffn_down.weight", {32, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("hrm_text error: %s\n", res.error.c_str());
            check(res.model != nullptr, "hrm_text factory");
            if (res.model) {
                check(res.model->hparams().n_hrm_layers_per_stack == 2, "hrm_text layers per stack");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "hrm_text logits dims");
                check(graph->node_count(FusionOp::kAttn) == 8, "hrm_text stack layer invocations");
                check(graph->node_count(FusionOp::kSigmoid) == 8, "hrm_text attn gates");
            }
        }

        {
            // k2-horizon: 1 dense lead + 2 MoE layers; MoVA routed
            // values on MoE layers, output gate only on layer 1.
            MockGgufWriter w;
            w.add_str("general.architecture", "k2-horizon");
            w.add_str("general.name", "mock-k2-horizon");
            w.add_u32("k2-horizon.context_length", 128);
            w.add_u32("k2-horizon.embedding_length", 32);
            w.add_u32("k2-horizon.block_count", 3);
            w.add_u32("k2-horizon.feed_forward_length", 64);
            w.add_u32("k2-horizon.attention.head_count", 4);
            w.add_u32("k2-horizon.attention.head_count_kv", 2);
            w.add_u32("k2-horizon.attention.key_length", 8);
            w.add_u32("k2-horizon.attention.value_length", 8);
            w.add_u32("k2-horizon.rope.dimension_count", 8);
            w.add_f32("k2-horizon.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("k2-horizon.attention.group_norm_groups", 2);
            w.add_u32("k2-horizon.vocab_size", 50);
            w.add_u32("k2-horizon.leading_dense_block_count", 1);
            w.add_u32("k2-horizon.expert_count", 4);
            w.add_u32("k2-horizon.expert_used_count", 2);
            w.add_u32("k2-horizon.expert_feed_forward_length", 16);
            w.add_u32("k2-horizon.expert_shared_count", 1);
            w.add_bool("k2-horizon.expert_weights_norm", true);
            w.add_u32("k2-horizon.expert_gating_func", 1);
            w.add_u32("k2-horizon.attention.value_expert_count", 3);
            w.add_u32("k2-horizon.attention.value_expert_used_count", 1);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 3; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_q_norm.weight", {32});
                w.add_tensor(b + "attn_k_norm.weight", {16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                if (i == 1) {
                    w.add_tensor(b + "attn_gate.weight", {32, 32});
                }
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "attn_v.weight", {32, 16});
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "attn_v_gate.weight", {32, 3});
                    w.add_tensor(b + "attn_v_gate.bias", {3});
                    w.add_tensor(b + "attn_v_exps.weight", {32, 16, 3});
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_down_shexp.weight", {16, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("k2-horizon error: %s\n", res.error.c_str());
            check(res.model != nullptr, "k2-horizon factory");
            if (res.model) {
                check(res.model->hparams().n_norm_groups == 2, "k2-horizon group norm slices");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "k2-horizon logits dims");
                check(graph->node_count(FusionOp::kAttn) == 3, "k2-horizon attn nodes");
                check(graph->node_count(FusionOp::kSoftplus) == 1, "k2-horizon output gate on one layer");
                int raw_id = 0, moe_id = 0;
                for (const auto& n : graph->nodes()) {
                    if (n.op == FusionOp::kMulMatId && n.iparams[7] == 2) ++raw_id;
                    if (n.op == FusionOp::kMulMatId && n.iparams[7] == 0) ++moe_id;
                }
                check(raw_id == 2, "k2-horizon MoVA raw mul_mat_id per MoE layer");
                check(moe_id == 2, "k2-horizon moe layers");
            }
        }

        // muse-glimmer: weightless embd norm + sigmoid attn gate + post norms
        // (segment-6; head_dim 8, n_head 4, n_head_kv 2, SWA-only rope)
        {
            quant::MockGgufWriter w;
            const std::string a = "muse-glimmer";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-muse-glimmer");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".block_count", 2);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 2);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".attention.sliding_window", 16);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});
            w.add_f32(a + ".logit_scale", 1.5f);
            w.add_f32(a + ".final_logit_softcapping", 30.0f);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_post_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "attn_gate.weight", {32, 32});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "attn_gate.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("muse-glimmer error: %s\n", res.error.c_str());
            check(res.model != nullptr, "muse-glimmer factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "muse-glimmer logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "muse-glimmer attn nodes");
                check(graph->node_count(FusionOp::kSigmoid) == 2, "muse-glimmer attn gates (sigmoid per layer)");
                check(graph->node_count(FusionOp::kMulMat) >= 2, "muse-glimmer gate projections");
            }
        }

        {
            // mistral-large4: absorbed MLA + DSA indexer; layer 0 full
            // indexer, layer 1 shared; 1 dense lead + 1 MoE layer.
            MockGgufWriter w;
            w.add_str("general.architecture", "mistral-large4");
            w.add_str("general.name", "mock-mistral-large4");
            w.add_u32("mistral-large4.context_length", 128);
            w.add_u32("mistral-large4.embedding_length", 32);
            w.add_u32("mistral-large4.block_count", 2);
            w.add_u32("mistral-large4.feed_forward_length", 64);
            w.add_u32("mistral-large4.attention.head_count", 4);
            w.add_u32("mistral-large4.attention.head_count_kv", 1);
            w.add_u32("mistral-large4.attention.key_length", 16);
            w.add_u32("mistral-large4.attention.value_length", 8);
            w.add_u32("mistral-large4.rope.dimension_count", 8);
            w.add_f32("mistral-large4.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32("mistral-large4.attention.layer_norm_epsilon", 1e-5f);
            w.add_u32("mistral-large4.attention.kv_lora_rank", 16);
            w.add_u32("mistral-large4.attention.key_length_mla", 16);
            w.add_u32("mistral-large4.attention.value_length_mla", 8);
            w.add_u32("mistral-large4.attention.indexer_head_count", 2);
            w.add_u32("mistral-large4.attention.indexer_key_length", 8);
            w.add_u32("mistral-large4.attention.indexer_top_k", 2);
            w.add_u32_array("mistral-large4.attention.indexer_types", {1, 0});
            w.add_u32_array("mistral-large4.attention.rope_pattern", {1, 1});
            w.add_u32_array("mistral-large4.attention.kv_source_map", {0, 0});
            w.add_u32("mistral-large4.leading_dense_block_count", 1);
            w.add_u32("mistral-large4.expert_count", 4);
            w.add_u32("mistral-large4.expert_used_count", 2);
            w.add_u32("mistral-large4.expert_feed_forward_length", 16);
            w.add_u32("mistral-large4.expert_shared_count", 1);
            w.add_u32("mistral-large4.expert_gating_func", 2);
            w.add_u32("mistral-large4.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "rope_freqs.weight", {4});
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 64});
                if (i == 0) {
                    w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 24});
                    w.add_tensor(b + "attn_kv_a_norm.weight", {16});
                }
                // head_k=16, rope=8 => nope=8: wk_b [8,16,4], wv_b [16,8,4].
                w.add_tensor(b + "attn_k_b.weight", {8, 16, 4});
                w.add_tensor(b + "attn_v_b.weight", {16, 8, 4});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_ssmax.weight", {4});
                w.add_tensor(b + "attn_ssmax.bias", {4});
                if (i == 0) {
                    w.add_tensor(b + "indexer.q_norm.weight", {32});
                    w.add_tensor(b + "indexer.q_norm.bias", {32});
                    w.add_tensor(b + "indexer.attn_q_b.weight", {32, 16});
                    w.add_tensor(b + "indexer.attn_k.weight", {32, 8});
                    w.add_tensor(b + "indexer.k_norm.weight", {8});
                    w.add_tensor(b + "indexer.k_norm.bias", {8});
                    w.add_tensor(b + "indexer.proj.weight", {32, 2});
                    w.add_tensor(b + "indexer.ssmax.weight", {2});
                    w.add_tensor(b + "indexer.ssmax.bias", {2});
                }
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_down_shexp.weight", {16, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("mistral-large4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "mistral-large4 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "mistral-large4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "mistral-large4 attn nodes");
                check(graph->node_count(FusionOp::kLightningIndexer) == 1, "mistral-large4 indexer on full layer only");
                check(graph->node_count(FusionOp::kTopK) == 1, "mistral-large4 top-k on full layer only");
                check(graph->node_count(FusionOp::kHadamardRot) == 2, "mistral-large4 indexer hadamard rotations");
            }
        }


        {
            // deepseek4: HC streams (hc=2), layer0 raw ratio0 with hash
            // routing, layer1 CSA ratio4; grouped output LoRA.
            MockGgufWriter w;
            w.add_str("general.architecture", "deepseek4");
            w.add_str("general.name", "mock-deepseek4");
            w.add_u32("deepseek4.context_length", 128);
            w.add_u32("deepseek4.embedding_length", 32);
            w.add_u32("deepseek4.block_count", 2);
            w.add_u32("deepseek4.feed_forward_length", 64);
            w.add_u32("deepseek4.attention.head_count", 4);
            w.add_u32("deepseek4.attention.head_count_kv", 1);
            w.add_u32("deepseek4.attention.key_length", 8);
            w.add_u32("deepseek4.attention.value_length", 8);
            w.add_u32("deepseek4.rope.dimension_count", 4);
            w.add_f32("deepseek4.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("deepseek4.attention.q_lora_rank", 16);
            w.add_u32("deepseek4.attention.sliding_window", 16);
            w.add_u32("deepseek4.attention.indexer_head_count", 2);
            w.add_u32("deepseek4.attention.indexer_key_length", 8);
            w.add_u32("deepseek4.attention.indexer_top_k", 2);
            w.add_u32("deepseek4.attention.output_group_count", 2);
            w.add_u32("deepseek4.attention.output_lora_rank", 8);
            w.add_f32("deepseek4.attention.compress_rope_freq_base", 10000.0f);
            w.add_u32("deepseek4.hyper_connection_count", 2);
            w.add_u32("deepseek4.hyper_connection_sinkhorn_iterations", 2);
            w.add_f32("deepseek4.hyper_connection_epsilon", 1e-6f);
            w.add_u32("deepseek4.hash_layer_count", 1);
            w.add_u32_array("deepseek4.attention.compress_ratios", {0, 4});
            w.add_u32("deepseek4.expert_count", 4);
            w.add_u32("deepseek4.expert_used_count", 2);
            w.add_u32("deepseek4.expert_feed_forward_length", 16);
            w.add_u32("deepseek4.expert_shared_count", 1);
            w.add_u32("deepseek4.expert_gating_func", 4);
            w.add_f32("deepseek4.expert_weights_scale", 1.0f);
            w.add_bool("deepseek4.expert_weights_norm", true);
            w.add_f32_array("deepseek4.swiglu_clamp_exp", {0.0f, 0.0f});
            w.add_u32("deepseek4.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            w.add_tensor("output_hc_fn.weight", {64, 2});
            w.add_tensor("output_hc_base.weight", {2});
            w.add_tensor("output_hc_scale.weight", {1});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_sinks.weight", {4});
                w.add_tensor(b + "attn_q_a.weight", {32, 16});
                w.add_tensor(b + "attn_q_a_norm.weight", {16});
                w.add_tensor(b + "attn_q_b.weight", {16, 32});
                w.add_tensor(b + "attn_kv.weight", {32, 8});
                w.add_tensor(b + "attn_kv_norm.weight", {8});
                w.add_tensor(b + "attn_output_a.weight", {16, 8, 2});
                w.add_tensor(b + "attn_output_b.weight", {16, 32});
                w.add_tensor(b + "hc_attn_fn.weight", {64, 8});
                w.add_tensor(b + "hc_attn_base.weight", {8});
                w.add_tensor(b + "hc_attn_scale.weight", {3});
                w.add_tensor(b + "hc_ffn_fn.weight", {64, 8});
                w.add_tensor(b + "hc_ffn_base.weight", {8});
                w.add_tensor(b + "hc_ffn_scale.weight", {3});
                if (i == 1) {
                    w.add_tensor(b + "attn_compressor_kv.weight", {32, 16});
                    w.add_tensor(b + "attn_compressor_gate.weight", {32, 16});
                    w.add_tensor(b + "attn_compressor_ape.weight", {16, 4});
                    w.add_tensor(b + "attn_compressor_norm.weight", {8});
                    w.add_tensor(b + "indexer_proj.weight", {32, 2});
                    w.add_tensor(b + "indexer_attn_q_b.weight", {16, 16});
                    w.add_tensor(b + "indexer_compressor_kv.weight", {32, 16});
                    w.add_tensor(b + "indexer_compressor_gate.weight", {32, 16});
                    w.add_tensor(b + "indexer_compressor_ape.weight", {16, 4});
                    w.add_tensor(b + "indexer_compressor_norm.weight", {8});
                }
                w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate_tid2eid.weight", {2, 50}, quant::ArchElemType::I32);
                } else {
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                }
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate_exps.weight", {32, 16, 4});
                w.add_tensor(b + "ffn_up_exps.weight", {32, 16, 4});
                w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                w.add_tensor(b + "ffn_gate_shexp.weight", {32, 16});
                w.add_tensor(b + "ffn_up_shexp.weight", {32, 16});
                w.add_tensor(b + "ffn_down_shexp.weight", {16, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("deepseek4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "deepseek4 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "deepseek4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "deepseek4 attn nodes");
                check(graph->node_count(FusionOp::kLightningIndexer) == 1, "deepseek4 lid indexer on CSA layer");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "deepseek4 moe layers");
            }
        }

        {
            // deepseek41: kv/index source layers on CSA layer 1 only;
            // no hc head, no hash routing, plain exp_probs_b everywhere.
            MockGgufWriter w;
            w.add_str("general.architecture", "deepseek41");
            w.add_str("general.name", "mock-deepseek41");
            w.add_u32("deepseek41.context_length", 128);
            w.add_u32("deepseek41.embedding_length", 32);
            w.add_u32("deepseek41.block_count", 2);
            w.add_u32("deepseek41.feed_forward_length", 64);
            w.add_u32("deepseek41.attention.head_count", 4);
            w.add_u32("deepseek41.attention.head_count_kv", 1);
            w.add_u32("deepseek41.attention.key_length", 8);
            w.add_u32("deepseek41.attention.value_length", 8);
            w.add_u32("deepseek41.rope.dimension_count", 4);
            w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("deepseek41.attention.q_lora_rank", 16);
            w.add_u32("deepseek41.attention.sliding_window", 16);
            w.add_u32("deepseek41.attention.indexer_head_count", 2);
            w.add_u32("deepseek41.attention.indexer_key_length", 8);
            w.add_u32("deepseek41.attention.indexer_top_k", 2);
            w.add_u32("deepseek41.attention.output_group_count", 2);
            w.add_u32("deepseek41.attention.output_lora_rank", 8);
            w.add_f32("deepseek41.attention.compress_rope_freq_base", 10000.0f);
            w.add_u32("deepseek41.hyper_connection_count", 2);
            w.add_u32("deepseek41.hyper_connection_sinkhorn_iterations", 2);
            w.add_f32("deepseek41.hyper_connection_epsilon", 1e-6f);
            w.add_u32("deepseek41.hash_layer_count", 0);
            w.add_u32_array("deepseek41.attention.compress_ratios", {2, 2});
            w.add_u32_array("deepseek41.attention.kv_source_layers", {0});
            w.add_u32_array("deepseek41.attention.indexer_source_layers", {0});
            w.add_u32("deepseek41.expert_count", 4);
            w.add_u32("deepseek41.expert_used_count", 2);
            w.add_u32("deepseek41.expert_feed_forward_length", 16);
            w.add_u32("deepseek41.expert_shared_count", 1);
            w.add_u32("deepseek41.expert_gating_func", 4);
            w.add_f32("deepseek41.expert_weights_scale", 1.0f);
            w.add_bool("deepseek41.expert_weights_norm", true);
            w.add_u32("deepseek41.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_sinks.weight", {4});
                w.add_tensor(b + "attn_q_a.weight", {32, 16});
                w.add_tensor(b + "attn_q_a_norm.weight", {16});
                w.add_tensor(b + "attn_q_b.weight", {16, 32});
                w.add_tensor(b + "attn_kv.weight", {32, 8});
                w.add_tensor(b + "attn_kv_norm.weight", {8});
                w.add_tensor(b + "attn_output_a.weight", {16, 8, 2});
                w.add_tensor(b + "attn_output_b.weight", {16, 32});
                w.add_tensor(b + "hc_attn_fn.weight", {64, 8});
                w.add_tensor(b + "hc_attn_base.weight", {8});
                w.add_tensor(b + "hc_attn_scale.weight", {3});
                w.add_tensor(b + "hc_ffn_fn.weight", {64, 8});
                w.add_tensor(b + "hc_ffn_base.weight", {8});
                w.add_tensor(b + "hc_ffn_scale.weight", {3});
                if (i == 0) {
                    w.add_tensor(b + "attn_compressor_kv.weight", {32, 8});
                    w.add_tensor(b + "attn_compressor_gate.weight", {32, 8});
                    w.add_tensor(b + "attn_compressor_norm.weight", {8});
                    w.add_tensor(b + "indexer_attn_k.weight", {8, 8});
                    w.add_tensor(b + "indexer_k_norm.weight", {8});
                    w.add_tensor(b + "indexer_attn_q_b.weight", {16, 16});
                    w.add_tensor(b + "indexer_proj.weight", {32, 2});
                }
                w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                w.add_tensor(b + "exp_probs_b.bias", {4});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate_exps.weight", {32, 16, 4});
                w.add_tensor(b + "ffn_up_exps.weight", {32, 16, 4});
                w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                w.add_tensor(b + "ffn_gate_shexp.weight", {32, 16});
                w.add_tensor(b + "ffn_up_shexp.weight", {32, 16});
                w.add_tensor(b + "ffn_down_shexp.weight", {16, 32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("deepseek41 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "deepseek41 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "deepseek41 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "deepseek41 attn nodes");
            }
        }


        {
            // hy_v4 (hy-v4 wire): iHC streams (hc=2), absorbed MLA,
            // gated output; layer0 dense lead, layer1 MoE+shared.
            // DSA indexer absent (top_k 0) on this mock.
            MockGgufWriter w;
            w.add_str("general.architecture", "hy_v4");
            w.add_str("general.name", "mock-hy_v4");
            w.add_u32("hy_v4.context_length", 128);
            w.add_u32("hy_v4.embedding_length", 32);
            w.add_u32("hy_v4.block_count", 2);
            w.add_u32("hy_v4.feed_forward_length", 64);
            w.add_u32("hy_v4.attention.head_count", 4);
            w.add_u32("hy_v4.attention.head_count_kv", 1);
            w.add_u32("hy_v4.attention.key_length", 16);
            w.add_u32("hy_v4.attention.value_length", 8);
            w.add_u32("hy_v4.rope.dimension_count", 8);
            w.add_f32("hy_v4.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("hy_v4.attention.q_lora_rank", 16);
            w.add_u32("hy_v4.attention.kv_lora_rank", 16);
            w.add_u32("hy_v4.attention.key_length_mla", 16);
            w.add_u32("hy_v4.attention.value_length_mla", 8);
            w.add_u32("hy_v4.leading_dense_block_count", 1);
            w.add_u32("hy_v4.expert_count", 4);
            w.add_u32("hy_v4.expert_used_count", 2);
            w.add_u32("hy_v4.expert_feed_forward_length", 16);
            w.add_u32("hy_v4.expert_shared_count", 1);
            w.add_u32("hy_v4.expert_gating_func", 2);
            w.add_f32("hy_v4.expert_weights_scale", 1.0f);
            w.add_bool("hy_v4.expert_weights_norm", true);
            w.add_f32_array("hy_v4.swiglu_clamp_exp", {0.0f, 0.0f});
            w.add_u32("hy_v4.hyper_connection_count", 2);
            w.add_f32("hy_v4.hyper_connection_epsilon", 1e-6f);
            w.add_f32("hy_v4.hyper_connection_magnitude", 2.0f);
            w.add_u32("hy_v4.attention.indexer_top_k", 0);
            w.add_u32("hy_v4.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            w.add_tensor("output_hc_fn.weight", {64, 2});
            w.add_tensor("output_hc_base.weight", {2});
            w.add_tensor("output_hc_scale.weight", {1});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_sinks.weight", {4});
                w.add_tensor(b + "attn_q_a.weight", {32, 16});
                w.add_tensor(b + "attn_q_a_norm.weight", {16});
                w.add_tensor(b + "attn_q_b.weight", {16, 64});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 24});
                w.add_tensor(b + "attn_kv_a_norm.weight", {16});
                w.add_tensor(b + "attn_k_b.weight", {8, 16, 4});
                w.add_tensor(b + "attn_v_b.weight", {16, 8, 4});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_gate.weight", {32, 32});
                w.add_tensor(b + "hc_attn_fn.weight", {64, 4});
                w.add_tensor(b + "hc_attn_base.weight", {4});
                w.add_tensor(b + "hc_attn_scale.weight", {2});
                w.add_tensor(b + "hc_ffn_fn.weight", {64, 4});
                w.add_tensor(b + "hc_ffn_base.weight", {4});
                w.add_tensor(b + "hc_ffn_scale.weight", {2});
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_down_shexp.weight", {16, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("hy-v4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "hy-v4 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "hy-v4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "hy-v4 attn nodes");
                check(graph->node_count(FusionOp::kSigmoid) >= 2, "hy-v4 attn gates");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "hy-v4 moe layer");
            }
        }


        {
            // xing4_0: MHC streams (hc=4), absorbed MLA; layer0 dense
            // lead, layer1 MoE+shared.
            MockGgufWriter w;
            w.add_str("general.architecture", "xing4_0");
            w.add_str("general.name", "mock-xing4_0");
            w.add_u32("xing4_0.context_length", 128);
            w.add_u32("xing4_0.embedding_length", 32);
            w.add_u32("xing4_0.block_count", 2);
            w.add_u32("xing4_0.feed_forward_length", 64);
            w.add_u32("xing4_0.attention.head_count", 4);
            w.add_u32("xing4_0.attention.head_count_kv", 1);
            w.add_u32("xing4_0.attention.key_length", 16);
            w.add_u32("xing4_0.attention.value_length", 8);
            w.add_u32("xing4_0.rope.dimension_count", 8);
            w.add_f32("xing4_0.attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32("xing4_0.attention.q_lora_rank", 16);
            w.add_u32("xing4_0.attention.kv_lora_rank", 16);
            w.add_u32("xing4_0.attention.key_length_mla", 16);
            w.add_u32("xing4_0.attention.value_length_mla", 8);
            w.add_u32("xing4_0.leading_dense_block_count", 1);
            w.add_u32("xing4_0.expert_count", 4);
            w.add_u32("xing4_0.expert_used_count", 2);
            w.add_u32("xing4_0.expert_feed_forward_length", 16);
            w.add_u32("xing4_0.expert_shared_count", 1);
            w.add_u32("xing4_0.expert_gating_func", 1);
            w.add_f32("xing4_0.expert_weights_scale", 1.0f);
            w.add_bool("xing4_0.expert_weights_norm", true);
            w.add_u32("xing4_0.hyper_connection_count", 4);
            w.add_u32("xing4_0.hyper_connection_sinkhorn_iterations", 2);
            w.add_f32("xing4_0.hyper_connection_epsilon", 1e-6f);
            w.add_u32("xing4_0.vocab_size", 50);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q_a_norm.weight", {16});
                w.add_tensor(b + "attn_kv_a_norm.weight", {16});
                w.add_tensor(b + "attn_q_a.weight", {32, 16});
                w.add_tensor(b + "attn_q_b.weight", {16, 64});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {32, 24});
                w.add_tensor(b + "attn_k_b.weight", {8, 16, 4});
                w.add_tensor(b + "attn_v_b.weight", {16, 8, 4});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "hc_attn_fn.weight", {128, 24});
                w.add_tensor(b + "hc_attn_base.weight", {24});
                w.add_tensor(b + "hc_attn_scale.weight", {3});
                w.add_tensor(b + "hc_ffn_fn.weight", {128, 24});
                w.add_tensor(b + "hc_ffn_base.weight", {24});
                w.add_tensor(b + "hc_ffn_scale.weight", {3});
                w.add_tensor(b + "ffn_norm.weight", {32});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {32, 64});
                    w.add_tensor(b + "ffn_up.weight", {32, 64});
                    w.add_tensor(b + "ffn_down.weight", {64, 32});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {32, 4});
                    w.add_tensor(b + "exp_probs_b.bias", {4});
                    w.add_tensor(b + "ffn_gate_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_up_exps.weight", {32, 16, 4});
                    w.add_tensor(b + "ffn_down_exps.weight", {16, 32, 4});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_up_shexp.weight", {32, 16});
                    w.add_tensor(b + "ffn_down_shexp.weight", {16, 32});
                }
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("xing4_0 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "xing4_0 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "xing4_0 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "xing4_0 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "xing4_0 moe layer");
            }
        }

        // kimi-k3 (KDA layer + MLA layer (no rope) + dense lead + latent MoE)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t head_dim = 8, d_inner = 32, d_conv = 4;
            const int64_t n_head = 4, head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t kv_lora = 16;
            const int64_t n_ff = 64, n_expert = 4, n_ff_exp = 32, n_latent = 16;

            quant::MockGgufWriter w;
            const std::string a = "kimi-k3";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-kimi-k3");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".feed_forward_length_shexp", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            w.add_u32(a + ".attention.q_lora_rank", 0);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".kda.head_dim", head_dim);
            w.add_f32(a + ".kda.gate_lower_bound", -5.0f);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_u32(a + ".expert_gating_func", 2);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".expert_weights_scale", 2.446f);
            w.add_u32(a + ".expert_latent_length", n_latent);
            w.add_u32(a + ".attention.res_block_size", 2);
            w.add_f32(a + ".activation.situ_beta", 1.0f);
            w.add_f32(a + ".activation.situ_linear_beta", 1.0f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            w.add_tensor("output_res_score.weight", {n_embd});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_res_score.weight", {n_embd});
                w.add_tensor(b + "ffn_res_score.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_conv1d_q.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_k.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_v.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "attn_q.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_k.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_v.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_f_a.weight", {n_embd, head_dim});
                    w.add_tensor(b + "ssm_f_b.weight", {head_dim, d_inner});
                    w.add_tensor(b + "ssm_beta.weight", {n_embd, n_head});
                    w.add_tensor(b + "ssm_a", {n_head});
                    w.add_tensor(b + "ssm_dt.bias", {d_inner});
                    w.add_tensor(b + "ssm_g.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_norm.weight", {head_dim});
                    w.add_tensor(b + "attn_output.weight", {d_inner, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_head * head_k});
                    w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                    w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                    w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                    w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, n_head * head_v});
                    w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                }
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_latent, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_latent, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_latent, n_expert});
                    w.add_tensor(b + "ffn_routed_down.weight", {n_embd, n_latent});
                    w.add_tensor(b + "ffn_routed_up.weight", {n_latent, n_embd});
                    w.add_tensor(b + "ffn_routed_norm.weight", {n_latent});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_exp, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("kimi-k3 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "kimi-k3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "kimi-k3 logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "kimi-k3 delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 3, "kimi-k3 conv nodes");
                check(graph->node_count(FusionOp::kAttn) == 1, "kimi-k3 mla attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "kimi-k3 latent moe node");
                check(graph->node_count(FusionOp::kSigmoid) >= 1, "kimi-k3 mla gate nodes");
            }
        }

        // minimax-m3 (GQA dense lead + swiglu-oai MoE/shared + MSA indexer)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 2, head_dim = 16, rope_dim = 8;
            const int64_t n_ff = 64, n_expert = 4, n_ff_exp = 16;
            const int64_t idx_heads = 2, idx_dim = 16, idx_topk = 2, idx_blk = 8, idx_local = 1;

            quant::MockGgufWriter w;
            const std::string a = "minimax-m3";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-minimax-m3");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", head_dim);
            w.add_u32(a + ".attention.value_length", head_dim);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_gating_func", 0);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_u32(a + ".attention.indexer_head_count", idx_heads);
            w.add_u32(a + ".attention.indexer_key_length", idx_dim);
            w.add_u32(a + ".attention.indexer_top_k", idx_topk);
            w.add_u32(a + ".attention.indexer_block_size", idx_blk);
            w.add_u32(a + ".attention.indexer_local_blocks", idx_local);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_head * head_dim});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_head_kv * head_dim});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_head_kv * head_dim});
                w.add_tensor(b + "attn_output.weight", {n_head * head_dim, n_embd});
                w.add_tensor(b + "attn_q_norm.weight", {head_dim});
                w.add_tensor(b + "attn_k_norm.weight", {head_dim});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_exp, n_embd});
                    // MSA indexer (sparse layer only)
                    w.add_tensor(b + "indexer_q_proj.weight", {n_embd, idx_heads * idx_dim});
                    w.add_tensor(b + "indexer_k_proj.weight", {n_embd, idx_dim});
                    w.add_tensor(b + "indexer_q_norm.weight", {idx_dim});
                    w.add_tensor(b + "indexer_k_norm.weight", {idx_dim});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("minimax-m3 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "minimax-m3 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "minimax-m3 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "minimax-m3 attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "minimax-m3 moe layer");
                check(graph->node_count(FusionOp::kLightningIndexer) == 1, "minimax-m3 indexer nodes");
                check(graph->node_count(FusionOp::kTopK) == 1, "minimax-m3 topk nodes");
            }
        }

        // dflash (plain draft trunk: GQA + per-head norms + dense FFN)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 2, head_dim = 16, rope_dim = 8;
            const int64_t n_ff = 64;

            quant::MockGgufWriter w;
            const std::string a = "dflash";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-dflash");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", head_dim);
            w.add_u32(a + ".attention.value_length", head_dim);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_str(a + ".hidden_activation", "silu");
            w.add_u32_array(a + ".target_layers", {0, 1});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            w.add_tensor("blk.0.token_embd_norm.weight", {n_embd});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_q.weight", {n_embd, n_head * head_dim});
                w.add_tensor(b + "attn_k.weight", {n_embd, n_head_kv * head_dim});
                w.add_tensor(b + "attn_v.weight", {n_embd, n_head_kv * head_dim});
                w.add_tensor(b + "attn_output.weight", {n_head * head_dim, n_embd});
                w.add_tensor(b + "attn_q_norm.weight", {head_dim});
                w.add_tensor(b + "attn_k_norm.weight", {head_dim});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("dflash factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "dflash factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "dflash logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "dflash attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 0, "dflash dense ffn (no moe)");
            }
        }

        // glm5-next (mHC hc=4 trunk: KDA layer + nope-MLA layer + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2, hc = 4;
            const int64_t hc_mix = (2 + hc) * hc;
            const int64_t head_dim = 8, d_inner = 32, d_conv = 4;
            const int64_t n_head = 4, head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t kv_lora = 16, q_lora = 16;
            const int64_t n_ff = 64, n_expert = 4, n_ff_exp = 32;
            const int64_t idx_heads = 2, idx_dim = 16, idx_topk = 8, idx_kpool = 4;

            quant::MockGgufWriter w;
            const std::string a = "glm5-next";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-glm5-next");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            w.add_u32(a + ".attention.q_lora_rank", q_lora);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".attention.layer_norm_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".kda.head_dim", head_dim);
            w.add_f32(a + ".kda.gate_lower_bound", -5.0f);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_u32(a + ".expert_gating_func", 1);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_u32(a + ".attention.indexer_head_count", idx_heads);
            w.add_u32(a + ".attention.indexer_key_length", idx_dim);
            w.add_u32(a + ".attention.indexer_top_k", idx_topk);
            w.add_u32(a + ".attention.indexer_kpool", idx_kpool);
            w.add_bool(a + ".attention.indexer_kpool_select_tail", false);
            w.add_u32(a + ".hyper_connection_count", hc);
            w.add_u32(a + ".hyper_connection_sinkhorn_iterations", 2);
            w.add_f32(a + ".hyper_connection_epsilon", 1e-6f);
            w.add_f32_array(a + ".swiglu_clamp_exp", {0.0f, 7.0f});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "hc_attn_fn.weight", {hc * n_embd, hc_mix});
                w.add_tensor(b + "hc_attn_base.weight", {hc_mix});
                w.add_tensor(b + "hc_attn_scale.weight", {3});
                w.add_tensor(b + "hc_ffn_fn.weight", {hc * n_embd, hc_mix});
                w.add_tensor(b + "hc_ffn_base.weight", {hc_mix});
                w.add_tensor(b + "hc_ffn_scale.weight", {3});
                if (i == 0) {
                    w.add_tensor(b + "ssm_conv1d_q.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_k.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "ssm_conv1d_v.weight", {d_conv, 1, d_inner, 1});
                    w.add_tensor(b + "attn_q.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_k.weight", {n_embd, d_inner});
                    w.add_tensor(b + "attn_v.weight", {n_embd, d_inner});
                    w.add_tensor(b + "ssm_f_a.weight", {n_embd, head_dim});
                    w.add_tensor(b + "ssm_f_b.weight", {head_dim, d_inner});
                    w.add_tensor(b + "ssm_beta.weight", {n_embd, n_head});
                    w.add_tensor(b + "ssm_a", {n_head});
                    w.add_tensor(b + "ssm_dt.bias", {d_inner});
                    w.add_tensor(b + "ssm_g_a.weight", {n_embd, head_dim});
                    w.add_tensor(b + "ssm_g_b.weight", {head_dim, d_inner});
                    w.add_tensor(b + "ssm_norm.weight", {head_dim});
                    w.add_tensor(b + "attn_output.weight", {d_inner, n_embd});
                } else {
                    w.add_tensor(b + "attn_q_a.weight", {n_embd, q_lora});
                    w.add_tensor(b + "attn_q_a_norm.weight", {q_lora});
                    w.add_tensor(b + "attn_q_b.weight", {q_lora, n_head * head_k});
                    w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                    w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                    w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                    w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                    w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                    w.add_tensor(b + "indexer_attn_q_b.weight", {q_lora, idx_heads * idx_dim});
                    w.add_tensor(b + "indexer_attn_k.weight", {n_embd, idx_dim});
                    w.add_tensor(b + "indexer_k_norm.weight", {idx_dim});
                    w.add_tensor(b + "indexer_k_norm.bias", {idx_dim});
                    w.add_tensor(b + "indexer_proj.weight", {n_embd, idx_heads});
                    w.add_tensor(b + "indexer_kpool_gate.weight", {n_embd, idx_dim});
                    w.add_tensor(b + "indexer_kpool_ape.weight", {idx_dim, idx_kpool});
                }
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_exp, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("glm5-next factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "glm5-next factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "glm5-next logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "glm5-next delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 3, "glm5-next conv nodes");
                check(graph->node_count(FusionOp::kAttn) == 1, "glm5-next mla attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "glm5-next moe layer");
                check(graph->node_count(FusionOp::kLightningIndexer) == 1, "glm5-next indexer nodes");
                check(graph->node_count(FusionOp::kTopK) == 1, "glm5-next topk nodes");
            }
        }

        // metis16 (2 passes over 2 physical layers: SSM + attention + latent MoE)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_phys = 2, n_pass = 2;
            const int64_t n_s = 2, n_mem = 4, n_r = 4;
            const int64_t d_conv = 4, d_inner = 32, d_state = 8, n_ssm_head = 2, n_group = 2;
            const int64_t n_head = 4, n_head_kv = 2, head_dim = 16, rope_dim = 8;
            const int64_t n_qkv = head_dim * (n_head + 2 * n_head_kv);
            const int64_t pass_rank = 4;
            const int64_t n_expert = 4, n_ff_exp = 32, n_latent = 16, n_ff_shexp = 16;
            const int64_t d_in = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;
            const int64_t conv_ch = d_inner + 2 * n_group * d_state;

            quant::MockGgufWriter w;
            const std::string a = "metis16";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-metis16");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_phys * n_pass);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32_array(a + ".attention.head_count_kv", {0, n_head_kv, 0, n_head_kv});
            w.add_u32(a + ".attention.key_length", head_dim);
            w.add_u32(a + ".attention.value_length", head_dim);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", d_inner);
            w.add_u32(a + ".ssm.state_size", d_state);
            w.add_u32(a + ".ssm.time_step_rank", n_ssm_head);
            w.add_u32(a + ".ssm.group_count", n_group);
            w.add_f32(a + ".ssm.norm_epsilon", 1e-5f);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_u32(a + ".expert_shared_feed_forward_length", n_ff_shexp);
            w.add_u32(a + ".moe_latent_size", n_latent);
            w.add_u32(a + ".hyper_connection_count", n_s);
            w.add_u32(a + ".metis.pass_count", n_pass);
            w.add_u32(a + ".metis.memory_length", n_mem);
            w.add_u32(a + ".metis.route_length", n_r);
            w.add_u32(a + ".attention.pass_lora_rank", pass_rank);
            w.add_f32(a + ".metis.continuation_logit_limit", 10.0f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            w.add_tensor("stream_embd.weight", {n_s, n_embd});
            w.add_tensor("depth_mem_state_write.weight", {n_embd, n_mem});
            w.add_tensor("depth_mem_meta_write.weight", {n_r + 3, n_mem});
            w.add_tensor("depth_mem_entry_bias.weight", {n_mem, n_pass * 8});
            w.add_tensor("depth_mem_query.weight", {n_embd, n_mem});
            w.add_tensor("depth_mem_query.bias", {n_mem});
            w.add_tensor("depth_mem_key.weight", {n_mem, n_mem});
            w.add_tensor("depth_mem_key.bias", {n_mem});
            w.add_tensor("depth_mem_value.weight", {n_mem, n_mem});
            w.add_tensor("depth_mem_value.bias", {n_mem});
            w.add_tensor("depth_mem_out.weight", {n_mem, n_embd});
            w.add_tensor("depth_mem_out.bias", {n_embd});
            w.add_tensor("depth_mem_route_state.weight", {n_embd, n_r});
            w.add_tensor("depth_mem_route_retr.weight", {n_embd, n_r});
            w.add_tensor("depth_mem_route_diff.weight", {n_embd, n_r});
            w.add_tensor("depth_mem_route_hist.weight", {n_r, n_r});
            w.add_tensor("depth_mem_route.bias", {n_r});
            w.add_tensor("depth_mem_stream_gate.weight", {n_embd, n_s});
            w.add_tensor("depth_mem_stream_gate.bias", {n_s});
            w.add_tensor("cont_hidden_state.weight", {n_embd, n_r});
            w.add_tensor("cont_hidden_retr.weight", {n_embd, n_r});
            w.add_tensor("cont_hidden_diff.weight", {n_embd, n_r});
            w.add_tensor("cont_hidden_route.weight", {n_r, n_r});
            w.add_tensor("cont_hidden.bias", {n_r});
            w.add_tensor("cont_output.weight", {n_r, 1});
            w.add_tensor("cont_output.bias", {1});
            for (int i = 0; i < n_phys; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "hc_attn_mix.weight", {n_s, n_s, n_pass});
                w.add_tensor(b + "hc_attn_read.weight", {n_s, n_pass});
                w.add_tensor(b + "hc_attn_write.weight", {n_s, n_pass});
                w.add_tensor(b + "hc_ffn_mix.weight", {n_s, n_s, n_pass});
                w.add_tensor(b + "hc_ffn_read.weight", {n_s, n_pass});
                w.add_tensor(b + "hc_ffn_write.weight", {n_s, n_pass});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ssm_in.weight", {n_embd, d_in});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_ch});
                    w.add_tensor(b + "ssm_conv1d.bias", {conv_ch});
                    w.add_tensor(b + "ssm_dt.bias", {n_ssm_head});
                    w.add_tensor(b + "ssm_norm.weight", {d_inner / n_group, n_group});
                    w.add_tensor(b + "ssm_out.weight", {d_inner, n_embd});
                    w.add_tensor(b + "ssm_a", {1, n_ssm_head});
                    w.add_tensor(b + "ssm_d", {1, n_ssm_head});
                } else {
                    w.add_tensor(b + "attn_qkv.weight", {n_embd, n_qkv});
                    w.add_tensor(b + "attn_output.weight", {n_head * head_dim, n_embd});
                    w.add_tensor(b + "attn_pass_lora_down.weight", {n_embd, pass_rank});
                    w.add_tensor(b + "attn_pass_lora_up.weight", {pass_rank, n_qkv});
                    w.add_tensor(b + "attn_pass_gate.weight", {n_pass});
                }
                w.add_tensor(b + "ffn_latent_down.weight", {n_embd, n_latent});
                w.add_tensor(b + "ffn_latent_up.weight", {n_latent, n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_latent + n_r, n_expert});
                w.add_tensor(b + "ffn_gate_inp.bias", {n_expert});
                w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                w.add_tensor(b + "ffn_exp_embd.weight", {n_r, n_expert});
                w.add_tensor(b + "ffn_gate_up_exps.weight", {n_latent, 2 * n_ff_exp, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_latent, n_expert});
                w.add_tensor(b + "ffn_gate_shexp.weight", {n_latent, n_ff_shexp});
                w.add_tensor(b + "ffn_up_shexp.weight", {n_latent, n_ff_shexp});
                w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_shexp, n_latent});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("metis16 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "metis16 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "metis16 logits dims");
                check(graph->node_count(FusionOp::kAttn) == n_pass, "metis16 attn nodes (per pass)");
                check(graph->node_count(FusionOp::kSsmScan) == n_pass, "metis16 ssm nodes (per pass)");
                check(graph->node_count(FusionOp::kMulMatId) == n_phys * n_pass, "metis16 moe layers");
            }
        }

        // hy_v4_flash (iHC + sandwich norms + latent MoE, DSA+engram off)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2, hc = 2;
            const int64_t head_k = 16, head_v = 16, rope_dim = 8;
            const int64_t nope_dim = head_k - rope_dim;
            const int64_t kv_lora = 16, q_lora = 16;
            const int64_t n_head = 4, n_ff = 64, n_expert = 4, n_ff_exp = 32, n_latent = 16;

            quant::MockGgufWriter w;
            const std::string a = "hy_v4_flash";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-hy-v4-flash");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head);
            w.add_u32(a + ".attention.key_length", head_k);
            w.add_u32(a + ".attention.value_length", head_v);
            w.add_u32(a + ".attention.key_length_mla", head_k);
            w.add_u32(a + ".attention.value_length_mla", head_v);
            w.add_u32(a + ".attention.kv_lora_rank", kv_lora);
            w.add_u32(a + ".attention.q_lora_rank", q_lora);
            w.add_u32(a + ".rope.dimension_count", rope_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_u32(a + ".expert_shared_count", 1);
            w.add_u32(a + ".expert_gating_func", 1);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_u32(a + ".expert_latent_length", n_latent);
            w.add_u32(a + ".hyper_connection_count", hc);
            w.add_f32(a + ".hyper_connection_epsilon", 1e-6f);
            w.add_f32(a + ".hyper_connection_magnitude", 0.5f);
            w.add_u32(a + ".attention.sliding_window", 0);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            w.add_tensor("output_hc_fn.weight", {hc * n_embd, hc});
            w.add_tensor("output_hc_base.weight", {hc});
            w.add_tensor("output_hc_scale.weight", {1});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {n_embd});
                w.add_tensor(b + "attn_sinks.weight", {n_head});
                w.add_tensor(b + "attn_q_a.weight", {n_embd, q_lora});
                w.add_tensor(b + "attn_q_a_norm.weight", {q_lora});
                w.add_tensor(b + "attn_q_b.weight", {q_lora, n_head * head_k});
                w.add_tensor(b + "attn_kv_a_mqa.weight", {n_embd, kv_lora + rope_dim});
                w.add_tensor(b + "attn_kv_a_norm.weight", {kv_lora});
                w.add_tensor(b + "attn_k_b.weight", {nope_dim, kv_lora, n_head});
                w.add_tensor(b + "attn_v_b.weight", {kv_lora, head_v, n_head});
                w.add_tensor(b + "attn_output.weight", {n_head * head_v, n_embd});
                w.add_tensor(b + "attn_gate.weight", {n_embd, n_head * head_v});
                w.add_tensor(b + "attn_post_norm.weight", {n_embd});
                w.add_tensor(b + "hc_attn_fn.weight", {hc * n_embd, 2 * hc});
                w.add_tensor(b + "hc_attn_base.weight", {2 * hc});
                w.add_tensor(b + "hc_attn_scale.weight", {2});
                w.add_tensor(b + "hc_ffn_fn.weight", {hc * n_embd, 2 * hc});
                w.add_tensor(b + "hc_ffn_base.weight", {2 * hc});
                w.add_tensor(b + "hc_ffn_scale.weight", {2});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_post_norm.weight", {n_embd});
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_latent, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_latent, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_latent, n_expert});
                    w.add_tensor(b + "ffn_routed_down.weight", {n_embd, n_latent});
                    w.add_tensor(b + "ffn_routed_up.weight", {n_latent, n_embd});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_exp});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_exp, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("hy-v4-flash factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "hy-v4-flash factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "hy-v4-flash logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "hy-v4-flash attn nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "hy-v4-flash latent moe layer");
            }
        }

        // inkling2 (SWA layer + full layer, rel bias, short convs, SITU MoE)
        {
            const int64_t n_embd = 32, n_vocab_pad = 64, n_vocab_unpad = 50, n_layer = 2;
            const int64_t n_head = 4, n_head_kv = 2, head_dim = 16;
            const int64_t n_expert = 4, n_ff_exp = 32;
            const int64_t n_rel = 8, n_conv = 4, ext_full = 16, win = 8;

            quant::MockGgufWriter w;
            const std::string a = "inkling2";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-inkling2");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", head_dim);
            w.add_u32(a + ".attention.value_length", head_dim);
            w.add_u32(a + ".rope.dimension_count", head_dim);
            w.add_u32(a + ".vocab_size", n_vocab_pad);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".attention.qk_clip", 30.0f);
            w.add_u32(a + ".attention.res_block_size", 2);
            w.add_u32(a + ".shortconv_l_cache", n_conv);
            w.add_u32(a + ".attention.relative_length", n_rel);
            w.add_u32(a + ".attention.relative_extent", ext_full);
            w.add_f32(a + ".attention.relative_clip", 30.0f);
            w.add_u32(a + ".attention.log_scale_floor", 1);
            w.add_f32(a + ".attention.log_scale_alpha", 1.0f);
            w.add_u32(a + ".vocab_size_padded", n_vocab_pad);
            w.add_u32(a + ".vocab_size_unpadded", n_vocab_unpad);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_f32(a + ".activation.situ_beta", 1.0f);
            w.add_f32(a + ".activation.situ_linear_beta", 1.0f);
            w.add_f32(a + ".expert_weights_scale", 1.0f);
            w.add_u32(a + ".attention.sliding_window", win);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 0});

            w.add_tensor("token_embd.weight", {n_embd, n_vocab_pad});
            w.add_tensor("blk.0.token_embd_norm.weight", {n_embd});
            w.add_tensor("output.weight", {n_embd, n_vocab_pad});
            w.add_tensor("output_norm.weight", {n_embd});
            w.add_tensor("output_res_query.weight", {n_embd});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                const int64_t extent = (i == 0 ? win : ext_full);
                w.add_tensor(b + "attn_q.weight", {n_embd, head_dim * n_head});
                w.add_tensor(b + "attn_k.weight", {n_embd, head_dim * n_head_kv});
                w.add_tensor(b + "attn_v.weight", {n_embd, head_dim * n_head_kv});
                w.add_tensor(b + "attn_output.weight", {head_dim * n_head, n_embd});
                w.add_tensor(b + "attn_gate.weight", {n_embd, head_dim * n_head});
                w.add_tensor(b + "attn_q_clip.weight", {head_dim, n_head});
                w.add_tensor(b + "attn_sink_proj.weight", {n_embd, n_head});
                w.add_tensor(b + "attn_rel.weight", {n_embd, n_rel * n_head});
                w.add_tensor(b + "attn_rel_bias.weight", {n_rel, extent});
                w.add_tensor(b + "attn_rel_clip.weight", {n_rel, n_head});
                w.add_tensor(b + "attn_k_conv.weight", {n_conv, head_dim * n_head_kv});
                w.add_tensor(b + "attn_v_conv.weight", {n_conv, head_dim * n_head_kv});
                w.add_tensor(b + "attn_post_conv.weight", {n_conv, n_embd});
                w.add_tensor(b + "ffn_post_conv.weight", {n_conv, n_embd});
                if (i == 0) {
                    w.add_tensor(b + "attn_norm.weight", {n_embd});
                } else {
                    w.add_tensor(b + "attn_q_inp_norm.weight", {n_embd});
                    w.add_tensor(b + "attn_k_inp_norm.weight", {n_embd});
                    w.add_tensor(b + "attn_v_inp_norm.weight", {n_embd});
                    w.add_tensor(b + "attn_k_conv_proj.weight", {n_embd, n_conv * n_head_kv});
                    w.add_tensor(b + "attn_v_conv_proj.weight", {n_embd, n_conv * n_head_kv});
                    w.add_tensor(b + "attn_res_query.weight", {n_embd, 3});
                }
                w.add_tensor(b + "ffn_res_query.weight", {n_embd});
                w.add_tensor(b + "ffn_norm.weight", {n_embd});
                w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                w.add_tensor(b + "ffn_gate_up_exps.weight", {n_embd, 2 * n_ff_exp, n_expert});
                w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_expert});
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("inkling2 factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "inkling2 factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "inkling2 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "inkling2 attn nodes");
                check(graph->node_count(FusionOp::kSsmConv) >= 8, "inkling2 short conv nodes");
                check(graph->node_count(FusionOp::kMulMatId) == 2, "inkling2 situ moe layers");
            }
        }

        // qwen4exp (low-rank HC trunk: linear layer + full layer + dense lead + MoE/shared)
        {
            const int64_t n_embd = 32, n_vocab = 50, n_layer = 2, hc = 2;
            const int64_t hc_lr = 8, hc_dim = hc * n_embd;
            const int64_t head_k_dim = 8, n_k_heads = 2, n_v_heads = 4;
            const int64_t key_dim = head_k_dim * n_k_heads, value_dim = head_k_dim * n_v_heads;
            const int64_t conv_dim = key_dim * 2 + value_dim, d_conv = 4;
            const int64_t n_head = 4, n_head_kv = 2, head_dim = 8;
            const int64_t n_ff = 64, n_expert = 4, n_ff_exp = 32, n_ff_shexp = 32;
            const int64_t idx_heads = 2, idx_dim = 16, idx_topk = 8;

            quant::MockGgufWriter w;
            const std::string a = "qwen4exp";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-qwen4exp");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", n_embd);
            w.add_u32(a + ".block_count", n_layer);
            w.add_u32(a + ".feed_forward_length", n_ff);
            w.add_u32(a + ".attention.head_count", n_head);
            w.add_u32(a + ".attention.head_count_kv", n_head_kv);
            w.add_u32(a + ".attention.key_length", head_dim);
            w.add_u32(a + ".attention.value_length", head_dim);
            w.add_u32(a + ".rope.dimension_count", head_dim);
            w.add_u32(a + ".vocab_size", n_vocab);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".ssm.conv_kernel", d_conv);
            w.add_u32(a + ".ssm.inner_size", value_dim);
            w.add_u32(a + ".ssm.state_size", head_k_dim);
            w.add_u32(a + ".ssm.time_step_rank", n_v_heads);
            w.add_u32(a + ".ssm.group_count", n_k_heads);
            w.add_u32(a + ".hyper_connection_count", hc);
            w.add_u32(a + ".hyper_connection_low_rank", hc_lr);
            w.add_u32(a + ".attention.indexer_head_count", idx_heads);
            w.add_u32(a + ".attention.indexer_key_length", idx_dim);
            w.add_u32(a + ".attention.indexer_top_k", idx_topk);
            w.add_u32_array(a + ".attention.compress_ratios", {4, 4});
            w.add_u32_array(a + ".attention.recurrent_layers", {1, 0});
            w.add_u32(a + ".leading_dense_block_count", 1);
            w.add_u32(a + ".expert_count", n_expert);
            w.add_u32(a + ".expert_used_count", 2);
            w.add_u32(a + ".expert_feed_forward_length", n_ff_exp);
            w.add_u32(a + ".expert_shared_feed_forward_length", n_ff_shexp);
            w.add_u32(a + ".expert_gating_func", 1);
            w.add_bool(a + ".expert_weights_norm", true);
            w.add_f32(a + ".expert_weights_scale", 1.0f);

            w.add_tensor("token_embd.weight", {n_embd, n_vocab});
            w.add_tensor("output.weight", {n_embd, n_vocab});
            w.add_tensor("hc_head_norm.weight", {n_embd, hc});
            w.add_tensor("hc_head_down.weight", {hc_dim, hc_lr});
            w.add_tensor("hc_head_up.weight", {hc_lr, hc_dim});
            for (int i = 0; i < n_layer; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "hc_attn_norm.weight", {n_embd, hc});
                w.add_tensor(b + "hc_attn_up.weight", {hc_lr, hc_dim});
                w.add_tensor(b + "hc_attn_down.weight", {hc_dim, hc_lr});
                w.add_tensor(b + "hc_attn_inject.weight", {hc_dim, hc});
                w.add_tensor(b + "hc_ffn_norm.weight", {n_embd, hc});
                w.add_tensor(b + "hc_ffn_up.weight", {hc_lr, hc_dim});
                w.add_tensor(b + "hc_ffn_down.weight", {hc_dim, hc_lr});
                w.add_tensor(b + "hc_ffn_inject.weight", {hc_dim, hc});
                if (i == 0) {
                    w.add_tensor(b + "attn_q.weight", {n_embd, key_dim});
                    w.add_tensor(b + "attn_k.weight", {n_embd, key_dim});
                    w.add_tensor(b + "attn_v.weight", {n_embd, value_dim});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, value_dim});
                    w.add_tensor(b + "ssm_conv1d.weight", {d_conv, conv_dim});
                    w.add_tensor(b + "ssm_dt.bias", {n_v_heads});
                    w.add_tensor(b + "ssm_a", {n_v_heads});
                    w.add_tensor(b + "ssm_beta.weight", {n_embd, n_v_heads});
                    w.add_tensor(b + "ssm_alpha.weight", {n_embd, n_v_heads});
                    w.add_tensor(b + "ssm_norm.weight", {head_k_dim});
                    w.add_tensor(b + "ssm_out.weight", {value_dim, n_embd});
                } else {
                    w.add_tensor(b + "attn_q.weight", {n_embd, n_head * head_dim});
                    w.add_tensor(b + "attn_k.weight", {n_embd, n_head_kv * head_dim});
                    w.add_tensor(b + "attn_v.weight", {n_embd, n_head_kv * head_dim});
                    w.add_tensor(b + "attn_gate.weight", {n_embd, n_head * head_dim});
                    w.add_tensor(b + "attn_output.weight", {n_head * head_dim, n_embd});
                    w.add_tensor(b + "attn_q_norm.weight", {head_dim});
                    w.add_tensor(b + "attn_k_norm.weight", {head_dim});
                    w.add_tensor(b + "indexer_q_proj.weight", {n_embd, idx_heads * idx_dim});
                    w.add_tensor(b + "indexer_k_proj.weight", {n_embd, idx_dim});
                    w.add_tensor(b + "index_q_norm.weight", {idx_dim});
                    w.add_tensor(b + "index_k_norm.weight", {idx_dim});
                }
                if (i == 0) {
                    w.add_tensor(b + "ffn_gate.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_up.weight", {n_embd, n_ff});
                    w.add_tensor(b + "ffn_down.weight", {n_ff, n_embd});
                } else {
                    w.add_tensor(b + "ffn_gate_inp.weight", {n_embd, n_expert});
                    w.add_tensor(b + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_expert});
                    w.add_tensor(b + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_expert});
                    w.add_tensor(b + "exp_probs_b.bias", {n_expert});
                    w.add_tensor(b + "ffn_gate_inp_shexp.weight", {n_embd});
                    w.add_tensor(b + "ffn_gate_shexp.weight", {n_embd, n_ff_shexp});
                    w.add_tensor(b + "ffn_up_shexp.weight", {n_embd, n_ff_shexp});
                    w.add_tensor(b + "ffn_down_shexp.weight", {n_ff_shexp, n_embd});
                }
            }

            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("qwen4exp factory error: %s\n", res.error.c_str());
            check(res.model != nullptr, "qwen4exp factory");
            if (res.model) {
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "qwen4exp logits dims");
                check(graph->node_count(FusionOp::kGatedDeltaNet) == 1, "qwen4exp delta node");
                check(graph->node_count(FusionOp::kSsmConv) == 1, "qwen4exp ssm conv nodes");
                check(graph->node_count(FusionOp::kAttn) == 1, "qwen4exp full attn node");
                check(graph->node_count(FusionOp::kMulMatId) == 1, "qwen4exp moe layer");
                check(graph->node_count(FusionOp::kLightningIndexer) == 1, "qwen4exp indexer nodes");
                check(graph->node_count(FusionOp::kTopK) == 1, "qwen4exp topk nodes");
            }
        }

        // gemma4-assistant: nextn stack, Q-only attention, h_nextn stream
        {
            quant::MockGgufWriter w;
            const std::string a = "gemma4-assistant";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-gemma4-assistant");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".embedding_length_out", 48);
            w.add_u32(a + ".block_count", 2);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 2);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".attention.key_length_swa", 8);
            w.add_u32(a + ".attention.value_length_swa", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".attention.sliding_window", 16);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("nextn.pre_projection", {80, 32});
            w.add_tensor("nextn.post_projection", {32, 48});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_post_norm.weight", {32});
                w.add_tensor(b + "layer_output_scale", {1});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("gemma4-assistant error: %s\n", res.error.c_str());
            check(res.model != nullptr, "gemma4-assistant factory");
            if (res.model) {
                check(res.model->hparams().n_embd_out() == 48, "gemma4-assistant backbone width");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "gemma4-assistant logits dims");
                check(graph->node_count(FusionOp::kConcat) >= 1, "gemma4-assistant xh concat");
                check(graph->node_count(FusionOp::kAttnNoCache) == 0, "gemma4-assistant attn uses cache op");
                check(graph->node_count(FusionOp::kAttn) == 2, "gemma4-assistant Q-only attn nodes");
            }
        }

        // gemma4: PLE path + shared-KV tail (2 own-KV of 4 layers, SWA pat 5)
        {
            quant::MockGgufWriter w;
            const std::string a = "gemma4";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-gemma4");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".embedding_length_per_layer_input", 16);
            w.add_u32(a + ".block_count", 4);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 2);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32(a + ".attention.sliding_window", 16);
            w.add_u32_array(a + ".attention.sliding_window_pattern", {1, 1, 1, 1});
            w.add_u32(a + ".attention.shared_kv_layers", 2);
            w.add_f32(a + ".final_logit_softcapping", 30.0f);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            w.add_tensor("per_layer_token_embd.weight", {64, 50});
            w.add_tensor("per_layer_model_proj.weight", {32, 64});
            w.add_tensor("per_layer_proj_norm.weight", {16});
            for (int i = 0; i < 4; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                if (i < 2) {
                    w.add_tensor(b + "attn_k.weight", {32, 16});
                    w.add_tensor(b + "attn_v.weight", {32, 16});
                    w.add_tensor(b + "attn_k_norm.weight", {8});
                }
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_post_norm.weight", {32});
                w.add_tensor(b + "layer_output_scale", {1});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "ffn_post_norm.weight", {32});
                w.add_tensor(b + "inp_gate.weight", {32, 16});
                w.add_tensor(b + "proj.weight", {16, 32});
                w.add_tensor(b + "post_norm.weight", {32});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("gemma4 error: %s\n", res.error.c_str());
            check(res.model != nullptr, "gemma4 factory");
            if (res.model) {
                check(res.model->hparams().n_embd_per_layer == 16, "gemma4 PLE width");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "gemma4 logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "gemma4 own-KV attn nodes");
                check(graph->node_count(FusionOp::kAttnNoCache) == 2, "gemma4 shared-KV attn nodes");
                check(graph->node_count(FusionOp::kGetRows) == 2, "gemma4 PLE gather + embd gather");
            }
        }

        // qwen2vl: M-RoPE text decoder (vision tower rows via inp_embd path)
        {
            quant::MockGgufWriter w;
            const std::string a = "qwen2vl";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-qwen2vl");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".block_count", 2);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 2);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_u32_array(a + ".rope.dimension_sections", {4, 2, 1, 1});
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("qwen2vl error: %s\n", res.error.c_str());
            check(res.model != nullptr, "qwen2vl factory");
            if (res.model) {
                check(res.model->hparams().rope_mode == 8, "qwen2vl mrope mode");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "qwen2vl logits dims");
                check(graph->node_count(FusionOp::kRope) == 4, "qwen2vl rope nodes");
                check(graph->node_count(FusionOp::kAttn) == 2, "qwen2vl attn nodes");
            }
        }

        // paddleocr: M-RoPE text decoder, optional-bias qkv probe
        {
            quant::MockGgufWriter w;
            const std::string a = "paddleocr";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-paddleocr");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".block_count", 2);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 2);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("paddleocr error: %s\n", res.error.c_str());
            check(res.model != nullptr, "paddleocr factory");
            if (res.model) {
                check(res.model->hparams().rope_mode == 8, "paddleocr mrope mode");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "paddleocr logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "paddleocr attn nodes");
            }
        }

        // hunyuan-vl: XDRoPE base scaling + post-rope Q/K norms
        {
            quant::MockGgufWriter w;
            const std::string a = "hunyuan_vl";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-hunyuan-vl");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".block_count", 2);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 2);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_f32(a + ".rope.freq_base", 10000.0f);
            w.add_f32(a + ".rope.scaling.alpha", 2.0f);
            w.add_u32_array(a + ".rope.dimension_sections", {4, 2, 1, 1});
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_q.weight", {32, 32});
                w.add_tensor(b + "attn_k.weight", {32, 16});
                w.add_tensor(b + "attn_v.weight", {32, 16});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "attn_q_norm.weight", {8});
                w.add_tensor(b + "attn_k_norm.weight", {8});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("hunyuan-vl error: %s\n", res.error.c_str());
            check(res.model != nullptr, "hunyuan-vl factory");
            if (res.model) {
                check(res.model->hparams().rope_mode == 8, "hunyuan-vl mrope mode");
                const double want_base = 10000.0 * std::pow(2.0, 8.0 / 6.0);
                check(std::abs(static_cast<double>(res.model->hparams().rope_freq_base_train) - want_base) < 1.0,
                      "hunyuan-vl xd-rope base scaling");
                auto graph = res.model->build_arch_graph(ub, {});
                check(graph->t_logits.ne_dim(0) == 50, "hunyuan-vl logits dims");
                check(graph->node_count(FusionOp::kAttn) == 2, "hunyuan-vl attn nodes");
            }
        }

        // cogvlm: dual text/visexp weight sets selected by input mode
        {
            quant::MockGgufWriter w;
            const std::string a = "cogvlm";
            w.add_str("general.architecture", a);
            w.add_str("general.name", "mock-cogvlm");
            w.add_u32(a + ".context_length", 128);
            w.add_u32(a + ".embedding_length", 32);
            w.add_u32(a + ".block_count", 2);
            w.add_u32(a + ".feed_forward_length", 64);
            w.add_u32(a + ".attention.head_count", 4);
            w.add_u32(a + ".attention.head_count_kv", 4);
            w.add_u32(a + ".attention.key_length", 8);
            w.add_u32(a + ".attention.value_length", 8);
            w.add_u32(a + ".vocab_size", 50);
            w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
            w.add_tensor("token_embd.weight", {32, 50});
            w.add_tensor("output_norm.weight", {32});
            w.add_tensor("output.weight", {32, 50});
            for (int i = 0; i < 2; ++i) {
                const std::string b = "blk." + std::to_string(i) + ".";
                w.add_tensor(b + "attn_norm.weight", {32});
                w.add_tensor(b + "attn_qkv.weight", {32, 96});
                w.add_tensor(b + "attn_output.weight", {32, 32});
                w.add_tensor(b + "vis_attn_qkv.weight", {32, 96});
                w.add_tensor(b + "vis_attn_output.weight", {32, 32});
                w.add_tensor(b + "ffn_norm.weight", {32});
                w.add_tensor(b + "ffn_gate.weight", {32, 64});
                w.add_tensor(b + "ffn_down.weight", {64, 32});
                w.add_tensor(b + "ffn_up.weight", {32, 64});
                w.add_tensor(b + "vis_gate.weight", {32, 64});
                w.add_tensor(b + "vis_down.weight", {64, 32});
                w.add_tensor(b + "vis_up.weight", {32, 64});
            }
            auto res = make_arch_model_from_bytes(w.build());
            if (!res.model) std::printf("cogvlm error: %s\n", res.error.c_str());
            check(res.model != nullptr, "cogvlm factory");
            if (res.model) {
                auto text_graph = res.model->build_arch_graph(ub, {});
                check(text_graph->t_logits.ne_dim(0) == 50, "cogvlm text logits dims");
                quant::FusionArchCparams embd_cp;
                embd_cp.inp_embd = true;
                auto embd_graph = res.model->build_arch_graph(ub, embd_cp);
                check(embd_graph->t_logits.ne_dim(0) == 50, "cogvlm image logits dims");
                // Image mode drops the token gather + weight-node records
                // (inp_embd input replaces get_rows(tok_embd)), so its
                // graph is strictly smaller than the text graph.
                check(embd_graph->nodes().size() < text_graph->nodes().size(), "cogvlm dual-set node delta");
            }
        }

        // unsupported archs resolve honestly (no fake model)
        {
            MockArchSpec spec;
            spec.wire = "llama";
            const auto manifest = parse_mock_gguf(build_mock_dense_bytes(spec));
            auto res = make_arch_model(QuantArch::Gemma3n, manifest);
            check(res.model == nullptr, "unsupported gemma3n has no model");
            check(res.error.find("wave=3") != std::string::npos, "unsupported error carries wave");
            check(res.entry != nullptr && res.entry->status == ArchStatus::kPending, "unsupported entry pending");
            auto excl = make_arch_model(QuantArch::Deepseek2ocr, manifest);
            check(excl.model == nullptr && excl.entry->status == ArchStatus::kExcludedUpstreamTest,
                  "excluded arch entry tagged");
        }
        // graph-build timing (perf-pass baseline printed for the record)
        {
            MockArchSpec spec;
            spec.wire = "llama";
            spec.n_layer = 8;
            auto res = make_arch_model_from_bytes(build_mock_dense_bytes(spec));
            check(res.model != nullptr, "perf-baseline llama model");
            if (res.model) {
                const auto t0 = std::chrono::steady_clock::now();
                size_t total_nodes = 0;
                for (int i = 0; i < 200; ++i) {
                    auto graph = res.model->build_arch_graph(ub, {});
                    total_nodes += graph->nodes().size();
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("perf: 200 llama graph builds (8 layers) = %.3f ms, avg %.1f nodes/build\n",
                            ms, static_cast<double>(total_nodes) / 200.0);
            }
        }
    } catch (const std::exception& ex) {
        std::printf("FAIL: W2/registry threw: %s\n", ex.what());
        ++failures;
    }

    if (failures != 0) {
        std::printf("test_arch_models: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_arch_models: all checks passed\n");
    return 0;
}
