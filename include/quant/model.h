#pragma once
#include "quant/codebook.h"
#include "quant/kv_cache.h"
#include "quant/qckpt_format.h"
#include "quant/quant_format.h"
#include "quant/tensor.h"
#include "quant/transformer.h"
#include "quant/types.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

class Model {
public:
    virtual ~Model() = default;

    virtual Tensor forward(const Tensor & input_ids, const Tensor & positions, KVCache * cache = nullptr) = 0;
    virtual void load(const std::string & quant_path);
    virtual void save(const std::string & quant_path) const;
    virtual int64_t param_count() const = 0;
    virtual int64_t vocab_size() const = 0;

    TransformerConfig config;
};

class DenseModel : public Model {
public:
    DenseModel() = default;
    explicit DenseModel(const TransformerConfig & cfg);

    Tensor forward(const Tensor & input_ids, const Tensor & positions, KVCache * cache = nullptr) override;
    void load(const std::string & quant_path) override;
    // Strict-assign a name -> Tensor map (native .quant names, e.g.
    // "layers.0.attention.q_proj.weight") onto the already-built layers.
    // Shared by load() and the adapters GGUF runtime loader. Throws with
    // every missing/shape-mismatched required tensor listed.
    void load_weights_from_map(const std::unordered_map<std::string, Tensor> & weights);
    void save(const std::string & quant_path) const override;
    void save_quantized(const std::string & quant_path, Format fmt) const;
    // Per-tensor-format BPW save (canonical block codec, 256-weight
    // blocks). Policy per tensor, derived from the planner/registry
    // single-format ladder {Q_2=2, Q_4=4, Q_8=8, Q_32=32}:
    //   * norms and biases stay Q_32 (lossless; small sensitive tensors);
    //   * tensors with < 32 weights stay Q_32 (lattice/codebook floor);
    //   * other matrices take the largest format at/under target_bpw;
    //   * tok_embeddings/lm_head take one tier above that (capped Q_8):
    //     embedding quality is disproportionately sensitive, mirroring
    //     planner tier spreads that spare the embedding at higher BPW.
    // Targets below 1.75 BPW throw std::invalid_argument by name
    // (native single formats for this path start at Q_2 = 2.00 BPW;
    // targets in [1.75, 2.00) map to that floor and report achieved
    // BPW honestly above target; deeper sub-2 targets are the
    // planned/mixed hub territory, not this writer). Returns the
    // achieved wire BPW over tensor payloads (indices bytes only;
    // lattice formats carry no codebook blob).
    float save_quantized_bpw(const std::string & quant_path, float target_bpw) const;
    // .qckpt training checkpoint (D-63): native low-bit blocks (no FP
    // master copies) + caller sections (e.g. optimizer.adamw). load_qckpt
    // strict-assigns params and returns the file's sections. See
    // qckpt_format.h / docs/qckpt-format.md.
    void save_qckpt(const std::string & path, Format fmt, const std::vector<QckptSection> & sections) const;
    std::map<std::string, std::vector<uint8_t>> load_qckpt(const std::string & path);
    int64_t param_count() const override;
    int64_t vocab_size() const override;

    void init_weights();
    // Seeded variant (BUGFIX bug census round-14): init_weights() used
    // std::random_device, so every call produced different weights — the
    // convergence test compared FP32 vs Q8 from DIFFERENT inits and went
    // flaky (delta 0.19 one run, 0.42 the next). seed=0 keeps legacy entropy;
    // tests pass an explicit seed for identical inits.
    void init_weights(uint64_t seed);
    void get_parameters(std::vector<Tensor *> & params);

    // MTP: forward returning per-head logits (head 0 = next-token, head 1+ = future tokens)
    std::vector<Tensor> mtp_forward(const Tensor & input_ids, const Tensor & positions, KVCache * cache = nullptr);
    // MTP backbone sharing (D-96 item 3): forward() that also hands back the
    // normed hidden state it computed, and a heads-only pass from that
    // hidden. micro_step used to run the FULL backbone twice (once for the
    // main logits, once inside mtp_forward with identical inputs/positions)
    // — the second pass is pure duplicate compute. Callers that need both
    // logits now call forward_with_hidden() and mtp_from_hidden(), and the
    // backbone runs once.
    Tensor forward_with_hidden(const Tensor & input_ids,
                               const Tensor & positions,
                               Tensor & hidden_out,
                               KVCache * cache = nullptr);
    // logits0: already-computed lm_head logits from the same hidden (reused,
    // not recomputed); pass a default Tensor to compute them here.
    std::vector<Tensor> mtp_from_hidden(const Tensor & hidden, const Tensor & logits0 = Tensor()) const;
    float mtp_loss(const std::vector<Tensor> & mtp_logits, const Tensor & labels) const;

    std::unique_ptr<Embedding> tok_embeddings;
    std::vector<std::unique_ptr<TransformerBlock>> layers;
    std::unique_ptr<RMSNorm> norm;
    std::unique_ptr<Linear> lm_head;

    // MTP prediction heads (one per future token position)
    std::vector<std::unique_ptr<Linear>> mtp_heads;

private:
    void build_layers();
};

}  // namespace quant
