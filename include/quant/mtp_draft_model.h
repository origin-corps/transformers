#pragma once
// ============================================================================
// mtp_draft_model.h — Multi-Token-Prediction (NextN) draft model for
// quant::SpeculativeDecoder
// ============================================================================
// Wires the DeepSeek-V3 / Qwen3.5-style MTP draft head — `blk.<N>.nextn.*`
// GGUF tensors — into `quant::SpeculativeDecoder` as a `quant::DraftModel`.
//
// Tensor names consumed (GGUF; `.weight` suffix; F32 / F16 / Q4_0 / Q2_0
// dequantized to FP32 by load_gguf_nextn; block N = num_layers for a single
// `qwen35.nextn_predict_layers=1` head, e.g. blk.64.nextn.* on a 65-block
// model; NOT Inferno; NOT a training head — inference-time drafting only):
//
//   blk.<N>.nextn.eh_proj.weight          [hidden][2*hidden]  required
//   blk.<N>.nextn.enorm.weight            [hidden]            required
//   blk.<N>.nextn.hnorm.weight            [hidden]            required
//   blk.<N>.nextn.shared_head_norm.weight [hidden]            optional
//                                         (falls back to output_norm.weight)
//   blk.<N>.nextn.embed_tokens.weight     [vocab][hidden]     optional
//                                         (falls back to token_embd.weight)
//   blk.<N>.nextn.shared_head_head.weight [vocab][hidden]     optional
//                                         (falls back to output.weight; if
//                                          neither exists, tied to embedding)
//
// The block-<N> full-attention transformer sub-layer of the MTP block
// (`blk.<N>.attn_*` + `blk.<N>.ffn_*` + `blk.<N>.*norm`) is applied through an
// injected LayerFn so this component does not silently re-implement the host
// model's attention/RoPE; with no LayerFn the sub-layer is a no-op. The math
// wired here (RMSNorm(enorm) || RMSNorm(hnorm) -> eh_proj -> [LayerFn] ->
// RMSNorm(shared_head_norm) -> shared head) mirrors reference
// llama.cpp `qwen35::graph_mtp` (`LLM_GRAPH_TYPE_DECODER_MTP`) exactly;
// concat order is [e_norm ; h_norm], embedding FIRST.
//
// `propose()` does greedy self-speculation: it needs the target model's last
// hidden state h_t. `quant::DraftModel::propose` only receives token ids, so a
// HiddenFn must be injected. h fed to hnorm is the POST-`output_norm` hidden
// (reference main graph exposes `res->t_h_nextn` = RMSNorm(output_norm)(h)).
// Chained drafting feeds back this model's own post-shared_head_norm output.
// ============================================================================

#include "quant/speculative_decoder.h"   // quant::DraftModel
#include "quant/model.h"                 // quant::Model
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace quant {

// Tensors read from `blk.<N>.nextn.*` (+ shared head/norm + embedding).
struct MtpNextN {
    int hidden = 0;                          // n_embd
    int vocab  = 0;                          // n_vocab
    std::vector<float> eh_proj;              // [hidden][2*hidden] row-major
    std::vector<float> enorm;                // [hidden]
    std::vector<float> hnorm;                // [hidden]
    std::vector<float> shared_head_norm;     // [hidden]; empty -> output_norm
    std::vector<float> output_norm;          // [hidden] fallback for shared_head_norm
    std::vector<float> shared_head_head;     // [vocab][hidden]; empty -> output_head
    std::vector<float> output_head;          // [vocab][hidden] (output.weight); empty -> tied embd
    std::vector<float> embed_tokens;         // [vocab][hidden] (token_embd.weight)
    std::vector<float> nextn_embed_tokens;   // [vocab][hidden] (nextn.embed_tokens; optional)
    float norm_eps = 1e-6f;                  // qwen35.layer_norm_rms_epsilon
};

// Load `blk.<layer>.nextn.*` + shared tensors from a GGUF v2/v3 file.
// Dequantizes F32(0)/F16(1)/Q4_0(2)/Q2_0(42); honest hard error on any missing
// required tensor, wrong size, unsupported type, or truncated data. Never
// partially succeeds. Hadamard-unrotate NOT applied here (block-N MTP tensors
// in this model are not in prism.hadamard.weight_names; caller's responsibility
// otherwise). `layer` = MTP block index (e.g. 64).
// `load_shared`: also read shared head + embedding tensors (output.weight /
// nextn.shared_head_head + token_embd/nextn.embed_tokens) into FP32. On a 27B
// model these are large; hidden/vocab are always read from token_embd dims.
// With load_shared=false only blk.<layer>.nextn.* + output_norm are read.
bool load_gguf_nextn(const std::string& gguf_path, int layer, MtpNextN& out,
                     std::string* err = nullptr, bool load_shared = true);

class MtpDraftModel : public quant::DraftModel {
public:
    // target hidden state at the LAST position of `context`
    // (POST-`output_norm`, see header note); empty -> no drafting.
    using HiddenFn = std::function<std::vector<float>(const std::vector<int>& context)>;
    // block-<N> transformer sub-layer applied to eh_proj output; identity if unset.
    using LayerFn  = std::function<std::vector<float>(const std::vector<float>& x)>;
    // hidden[hidden] -> logits[vocab]; overrides shared-head weights if set.
    using HeadFn   = std::function<std::vector<float>(const std::vector<float>& x)>;

    MtpDraftModel() = default;
    explicit MtpDraftModel(const MtpNextN& nextn) : n_(nextn) {}

    // --- quant::DraftModel -------------------------------------------------
    std::vector<int> propose(const std::vector<int>& context,
                             std::size_t num_tokens) override;
    int vocab_size() const override { return n_.vocab; }

    // --- wiring ------------------------------------------------------------
    void set_nextn(const MtpNextN& nextn) { n_ = nextn; }
    const MtpNextN& nextn() const { return n_; }
    void set_hidden_fn(HiddenFn fn) { hidden_fn_ = std::move(fn); }
    void set_layer_fn(LayerFn fn)  { layer_fn_  = std::move(fn); }
    void set_head_fn(HeadFn fn)    { head_fn_   = std::move(fn); }
    bool ready() const;   // required tensors present + hidden_fn set

    // Core single-step MTP forward, exposed for verification.
    //   h      : hidden [hidden] (post-output_norm; hnorm applied inside)
    //   e_tok  : embedding of the current token [hidden] (enorm applied inside)
    // returns  : draft logits [vocab]; *h_out (if set) = post-shared_head_norm
    //            hidden fed back for chained drafting.
    std::vector<float> step(const std::vector<float>& h,
                            const std::vector<float>& e_tok,
                            std::vector<float>* h_out = nullptr) const;

private:
    std::vector<float> embed(int token) const;   // embedding row for token
    int argmax(const std::vector<float>& v) const;

    MtpNextN n_;
    HiddenFn hidden_fn_;
    LayerFn  layer_fn_;
    HeadFn   head_fn_;
};

// quant::TargetModel adapter over any quant::Model (logits-only wrapping).
// `logits(ctx)` = last-position logits of model->forward(ctx). Fresh KV per
// call. NOTE: `quant::Model` exposes no hidden state, so use a separate
// HiddenFn for `MtpDraftModel::set_hidden_fn` (e.g. quant::Qwen35Engine::
// last_h, which is POST-output_norm). NOT Inferno.
class ModelTargetAdapter : public quant::TargetModel {
public:
    explicit ModelTargetAdapter(quant::Model* model) : model_(model) {}
    std::vector<float> logits(const std::vector<int>& context) override;
    int vocab_size() const override;
private:
    quant::Model* model_;
};

} // namespace quant
