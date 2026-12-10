// hrm_text.cpp - HRM-Text hierarchical recurrent decoder (W6).
//
// Change notice: ported from the pinned upstream model definition
// (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843, hrm-text). Changed:
// Fusion naming (FusionHrmTextModel); loaders over FusionArchLoader;
// graph recorded faithfully: alternating low/high stacks over the
// same token stream, weight-shared across cycles (loader aliases
// cache slots to first-pass physical layers, block_count in the
// file is the expanded slot count), parameterless RMS norms,
// sigmoid-gated attention (gate applied to the attention core
// before o-proj), learned zL state seeded from hrm.z_l_init and
// carried across cycles within one forward. Causal attention only
// (hrm.prefix_lm is recorded but prefix-LM prefill is not
// implemented upstream either); C++20.

#include <quant/arch_models.h>

#include <cmath>
#include <stdexcept>

namespace quant {
namespace {

class FusionHrmTextModelGraph final : public FusionArchGraphContext {
public:
    FusionHrmTextModelGraph(const FusionArchModelBase& model, FusionUbatch ubatch, FusionArchCparams cparams)
        : FusionArchGraphContext(model, ubatch, cparams) {
        build();
    }

private:
    // One stack invocation: layers_per_stack pre-norm decoder layers
    // over cache slots [slot_base, slot_base + lps), then the
    // parameterless stack-final norm.
    FusionTensor build_stack(FusionTensor cur, FusionTensor inp_pos, int slot_base) {
        const auto& hp = model().hparams();
        const int64_t head = hp.n_embd_head_k();
        const int64_t n_head = hp.n_head();
        const int64_t n_kv = hp.n_head_kv(0);
        const float kq_scale = 1.0f / std::sqrt(static_cast<float>(head));
        const int lps = static_cast<int>(hp.n_hrm_layers_per_stack);

        for (int il = 0; il < lps; ++il) {
            const int s = slot_base + il;
            const auto& layer = model().layer(s);
            if (s < static_cast<int>(t_layer_inp.size())) {
                t_layer_inp.at(static_cast<size_t>(s)) = cur;
            }

            FusionTensor inpSA = cur;
            cur = build_norm(cur, FusionTensor::absent(), FusionTensor::absent(), FusionNormType::kRms, s);
            cb(cur, "attn_norm", s);

            FusionTensor gate = build_lora_mm(layer.t("wqkv_gate"), cur);
            cb(gate, "attn_gate_proj", s);
            auto qkv = build_qkv(layer, cur, head, n_head, n_kv, s);
            FusionTensor Qcur = build_rope(qkv.q, inp_pos, il);
            cb(Qcur, "Qcur", s);
            FusionTensor Kcur = build_rope(qkv.k, inp_pos, il);
            cb(Kcur, "Kcur", s);
            cur = build_attn(FusionTensor::absent(), FusionTensor::absent(), Qcur, Kcur, qkv.v, kq_scale, s, true);
            cb(cur, "attn_pregate", s);
            gate = sigmoid(gate);
            cb(gate, "attn_gate_sigmoid", s);
            cur = mul(cur, gate);
            cb(cur, "attn_gated", s);
            cur = build_lora_mm(layer.t("wo"), cur);
            cb(cur, "attn_out", s);

            cur = add(cur, inpSA);
            cb(cur, "attn_add", s);

            inpSA = cur;
            cur = build_norm(cur, FusionTensor::absent(), FusionTensor::absent(), FusionNormType::kRms, s);
            cb(cur, "ffn_norm", s);
            cur = build_ffn(cur, layer.t("ffn_up"), FusionTensor::absent(), layer.t("ffn_gate"),
                            FusionTensor::absent(), layer.t("ffn_down"), FusionTensor::absent(),
                            FusionFfnAct::kSilu, s);
            cb(cur, "ffn_out", s);
            cur = add(cur, inpSA);
            cb(cur, "ffn_add", s);
            cur = build_cvec(cur, s);
            cb(cur, "l_out", s);
        }

        cur = build_norm(cur, FusionTensor::absent(), FusionTensor::absent(), FusionNormType::kRms, slot_base);
        cb(cur, "stack_norm", slot_base);
        return cur;
    }

    void build() {
        const auto& hp = model().hparams();
        const int lps = static_cast<int>(hp.n_hrm_layers_per_stack);
        const int h_cycles = static_cast<int>(hp.n_hrm_h_cycles);
        const int l_cycles = static_cast<int>(hp.n_hrm_l_cycles);

        FusionTensor zH = build_inp_embd(model().tok_embd());
        if (hp.f_embedding_scale != 0.0f) {
            zH = scale(zH, hp.f_embedding_scale);
        }
        FusionTensor inp_pos = build_inp_pos();
        FusionTensor zL = model().hrm_z_l_init();

        for (int h = 0; h < h_cycles; ++h) {
            for (int l = 0; l < l_cycles; ++l) {
                const int slot_base = (h * (l_cycles + 1) + l) * lps;
                zL = build_stack(add(zH, zL), inp_pos, slot_base);
            }
            const int slot_base = (h * (l_cycles + 1) + l_cycles) * lps;
            zH = build_stack(add(zH, zL), inp_pos, slot_base);
        }

        t_embd = zH;
        cb(t_embd, "result_norm", -1);
        t_logits = build_lora_mm(model().output(), zH);
        cb(t_logits, "result_output", -1);
    }
};

} // namespace

void FusionHrmTextModel::load_arch_hparams(FusionArchLoader& ml) {
    auto& hp = hparams_;
    ml.get_f32("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, true);
    ml.get_f32("embedding_scale", hp.f_embedding_scale, false);
    ml.get_u32("hrm.layers_per_stack", hp.n_hrm_layers_per_stack, true);
    ml.get_u32("hrm.h_cycles", hp.n_hrm_h_cycles, true);
    ml.get_u32("hrm.l_cycles", hp.n_hrm_l_cycles, true);
    ml.get_bool("hrm.prefix_lm", hp.hrm_prefix_lm, false);

    if (hp.n_hrm_layers_per_stack == 0 || hp.n_hrm_h_cycles == 0 || hp.n_hrm_l_cycles == 0) {
        throw std::runtime_error("hrm-text: layers_per_stack, h_cycles and l_cycles must be > 0");
    }
    // The GGUF block count is the expanded cache-slot count.
    const uint64_t n_slot = static_cast<uint64_t>(hp.n_hrm_layers_per_stack) * hp.n_hrm_h_cycles *
                            (static_cast<uint64_t>(hp.n_hrm_l_cycles) + 1);
    if (hp.n_hrm_layers_per_stack >= hp.n_layer() || n_slot != hp.n_layer()) {
        throw std::runtime_error("hrm-text: cache-slot count (layers_per_stack * h_cycles * "
                                 "(l_cycles + 1)) does not match block_count");
    }
    switch (hp.n_embd) {
        case 1536: set_size_label("1B"); break;
        default: set_size_label("unknown"); break;
    }
}

void FusionHrmTextModel::load_arch_tensors(FusionArchLoader& /*ml*/) {
    const auto& hp = hparams_;
    const int64_t n_embd = hp.n_embd;
    const int64_t n_vocab = hp.n_vocab;
    const int64_t n_head = hp.n_head();
    const int64_t n_head_kv = hp.n_head_kv();
    const int64_t head = hp.n_embd_head_k();
    const int64_t head_v = hp.n_embd_head_v();
    const int64_t n_ff = hp.n_ff;
    const int lps = static_cast<int>(hp.n_hrm_layers_per_stack);
    const int h_cycles = static_cast<int>(hp.n_hrm_h_cycles);
    const int l_cycles = static_cast<int>(hp.n_hrm_l_cycles);

    tok_embd_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorRequired);
    output_ = create_tensor(tn("output", "weight"), {n_embd, n_vocab}, kTensorNotRequired);
    if (!output_.present) {
        output_ = create_tensor(tn("token_embd", "weight"), {n_embd, n_vocab}, kTensorDuplicated);
    }
    hrm_z_l_init_ = create_tensor(tn("hrm.z_l_init", ""), {n_embd}, kTensorRequired);

    // Blocks [0, lps) hold the low stack, [lps, 2*lps) the high stack.
    // First low pass (h=0,l=0) creates low layers at slots [0, lps);
    // first high pass (h=0,l=l_cycles) creates high layers at slots
    // [l_cycles*lps, (l_cycles+1)*lps). Later passes alias them.
    const int l_first = 0;
    const int h_first = l_cycles * lps;
    for (int h = 0; h < h_cycles; ++h) {
        for (int l = 0; l < l_cycles + 1; ++l) {
            const int slot_base = (h * (l_cycles + 1) + l) * lps;
            const int blk_base = (l == l_cycles) ? lps : 0;
            const bool alias_pass = (h > 0) || (l > 0 && l < l_cycles);
            if (alias_pass) {
                const int src_base = (l == l_cycles) ? h_first : l_first;
                for (int il = 0; il < lps; ++il) {
                    layers_.at(static_cast<size_t>(slot_base + il)) =
                        layers_.at(static_cast<size_t>(src_base + il));
                }
                continue;
            }
            for (int il = 0; il < lps; ++il) {
                auto& layer = layers_.at(static_cast<size_t>(slot_base + il));
                const int bid = blk_base + il;
                create_qkv_tensors(layer, bid, n_embd, head * n_head, head * n_head_kv,
                                   head_v * n_head_kv, kTensorRequired);
                layer.set("wqkv_gate", create_tensor(tn("attn_gate", "weight", bid),
                                                     {n_embd, head * n_head}, kTensorRequired));
                layer.set("wo", create_tensor(tn("attn_output", "weight", bid), {head * n_head, n_embd},
                                              kTensorRequired));
                layer.set("ffn_gate", create_tensor(tn("ffn_gate", "weight", bid), {n_embd, n_ff},
                                                    kTensorRequired));
                layer.set("ffn_down", create_tensor(tn("ffn_down", "weight", bid), {n_ff, n_embd},
                                                    kTensorRequired));
                layer.set("ffn_up", create_tensor(tn("ffn_up", "weight", bid), {n_embd, n_ff},
                                                  kTensorRequired));
            }
        }
    }
}

std::unique_ptr<FusionArchGraphContext> FusionHrmTextModel::build_arch_graph(FusionUbatch ubatch,
                                                                             FusionArchCparams cparams) const {
    return std::make_unique<FusionHrmTextModelGraph>(*this, ubatch, cparams);
}

} // namespace quant
