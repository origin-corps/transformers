#pragma once
#include "quant/model.h"
#include "quant/hybrid_scheduler.h"
#include "quant/moe_variants.h"
#include "quant/transformer.h"
#include "quant/kv_cache.h"

namespace quant {

class HybridMoeBlock {
public:
    RMSNorm attention_norm;
    RMSNorm ffn_norm;
    HybridAttnKind kind = HybridAttnKind::STD;
    Attention attn;
    std::unique_ptr<moe::SparseMoE> moe;
    std::unique_ptr<moe::ExpertFFN> shared_expert;
    moe::MoEAllConfig moe_cfg;

    HybridMoeBlock() = default;
    HybridMoeBlock(const TransformerConfig& cfg, const moe::MoEAllConfig& mcfg,
                   HybridAttnKind k);

    Tensor forward(const Tensor& x, const Tensor& positions,
                   const Tensor& mask, KVCache& cache, int layer_idx) const;

    int64_t param_count() const;
};

class HybridMoeModel : public Model {
public:
    HybridMoeModel() = default;
    HybridMoeModel(const TransformerConfig& cfg, const moe::MoEAllConfig& mcfg,
                   HybridSchedule sched);

    Tensor forward(const Tensor& input_ids, const Tensor& positions,
                   KVCache* cache = nullptr) override;
    // Native .quant persistence (no GGUF involved). The container is
    // the landed Quant format (quant/quant_format.h): header config
    // blob = TransformerConfig followed by a hybrid extension
    // (magic "HMQ1", version, full MoEAllConfig, per-layer attention
    // kinds), then the format/tensor tables and FP32 blocks.
    // Tensor names mirror MoeModel's mapping, one entry per block:
    //   tok_embeddings.weight
    //   layers.{i}.attention_norm.weight, layers.{i}.ffn_norm.weight
    //   layers.{i}.attention.{q,k,v,o}_proj.{weight,bias}
    //   layers.{i}.moe.router.{weight,bias}
    //   layers.{i}.moe.expert.{e}.{gate,up,down}_proj.{weight,bias}
    //   layers.{i}.shared_expert.{gate,up,down}_proj.{weight,bias}
    //     (only when use_shared_expert)
    //   norm.weight, lm_head.{weight,bias}
    // load() is strict: a missing hybrid extension, an unrecognized
    // extension version/enum, a non-STD attention kind, a missing or
    // shape-mismatched tensor, or a stored tensor with no hybrid
    // mapping fails loudly by name instead of loading partial weights.
    void load(const std::string& p) override;
    void save(const std::string& p) const override;
    int64_t param_count() const override;
    int64_t vocab_size() const override { return config.vocab_size; }
    int64_t stored_param_count() const { return param_count(); }

    HybridSchedule schedule_;
    std::vector<HybridMoeBlock> blocks;
    std::unique_ptr<Embedding> tok_embeddings;
    std::unique_ptr<RMSNorm> norm;
    std::unique_ptr<Linear> lm_head;
    moe::MoEAllConfig moe_config;
};

} // namespace quant
