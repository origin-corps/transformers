#include "quant/hybrid_moe_model.h"
#include "quant/quant_format.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace quant {
namespace {

// ---------------------------------------------------------------------
// .quant hybrid extension (appended to the TransformerConfig blob):
//   char[4] "HMQ1" | u32 version(1) | u32 n_layers |
//   MoEAllConfig fields in declaration order (enums as u32, bool as
//   u8 0/1) | u32 attention kind per layer (0 = STD, the only kind
//   HybridAttnKind can currently hold; anything else is unmappable).
// Fields are serialized explicitly (no struct-layout dependency).
// ---------------------------------------------------------------------

void ext_put_u8(std::vector<uint8_t> & b, uint8_t v) { b.push_back(v); }
void ext_put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
}
void ext_put_i64(std::vector<uint8_t> & b, int64_t v) {
    const uint64_t u = static_cast<uint64_t>(v);
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((u >> (8 * i)) & 0xFF));
}
void ext_put_f32(std::vector<uint8_t> & b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    ext_put_u32(b, u);
}

struct ExtReader {
    const uint8_t * p = nullptr;
    size_t n = 0;
    size_t off = 0;
    void need(size_t k, const char * what) const {
        if (off + k > n) {
            throw Error(std::string("HybridMoeModel::load: truncated hybrid extension reading ") +
                        what);
        }
    }
    uint8_t u8(const char * what) {
        need(1, what);
        return p[off++];
    }
    uint32_t u32(const char * what) {
        need(4, what);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[off + i]) << (8 * i);
        off += 4;
        return v;
    }
    int64_t i64(const char * what) {
        need(8, what);
        uint64_t u = 0;
        for (int i = 0; i < 8; ++i) u |= static_cast<uint64_t>(p[off + i]) << (8 * i);
        off += 8;
        return static_cast<int64_t>(u);
    }
    float f32(const char * what) {
        const uint32_t u = u32(what);
        float v = 0.0f;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    }
};

std::vector<uint8_t> build_hybrid_extension(const HybridMoeModel & m) {
    const auto & cfg = m.moe_config;
    const int variant = static_cast<int>(cfg.variant);
    // MoEVariant enumerators run SPARSE_TOP1(0)..Q4_MOE(26) today; bound
    // here so a future out-of-range cast fails by name at save time.
    if (variant < 0 || variant > 26) {
        throw Error("HybridMoeModel::save: unmappable MoE variant " + std::to_string(variant));
    }
    const int capacity = static_cast<int>(cfg.capacity_strategy);
    if (capacity < 0 || capacity > 2) {
        throw Error("HybridMoeModel::save: unmappable MoE capacity strategy " +
                    std::to_string(capacity));
    }
    std::vector<uint8_t> b;
    b.insert(b.end(), {'H', 'M', 'Q', '1'});
    ext_put_u32(b, 1);
    ext_put_u32(b, static_cast<uint32_t>(m.blocks.size()));
    ext_put_u32(b, static_cast<uint32_t>(variant));
    ext_put_i64(b, cfg.num_experts);
    ext_put_i64(b, cfg.top_k);
    ext_put_i64(b, cfg.expert_hidden_size);
    ext_put_f32(b, cfg.load_balance_coef);
    ext_put_f32(b, cfg.z_loss_coef);
    ext_put_i64(b, cfg.num_groups);
    ext_put_i64(b, cfg.experts_per_group);
    ext_put_i64(b, cfg.top_groups);
    ext_put_i64(b, cfg.top_experts_per_group);
    ext_put_f32(b, cfg.group_load_balance_coef);
    ext_put_i64(b, cfg.num_slots_per_expert);
    ext_put_f32(b, cfg.capacity_factor);
    ext_put_i64(b, cfg.hash_bucket_size);
    ext_put_i64(b, cfg.num_shared_layers);
    ext_put_i64(b, cfg.num_tasks);
    ext_put_i64(b, cfg.num_shared_experts);
    ext_put_i64(b, cfg.num_routed_experts);
    ext_put_u8(b, cfg.use_shared_expert ? 1 : 0);
    ext_put_u32(b, static_cast<uint32_t>(capacity));
    ext_put_i64(b, cfg.text_experts);
    ext_put_i64(b, cfg.vision_experts);
    ext_put_i64(b, cfg.image_gen_experts);
    ext_put_i64(b, cfg.video_gen_experts);
    ext_put_i64(b, cfg.audio_experts);
    ext_put_i64(b, cfg.ocr_experts);
    ext_put_i64(b, cfg.cross_modal_experts);
    for (const auto & blk : m.blocks) {
        ext_put_u32(b, static_cast<uint32_t>(static_cast<int>(blk.kind)));
    }
    return b;
}

// Named-tensor mapping shared by save (const) and load. Biases are
// included whenever the destination Linear actually has one, so a
// save/load round-trip is exact for every tensor the model holds.
template <typename ModelT>
auto collect_hybrid_named_tensors(ModelT & m) {
    using T = typename std::remove_const_t<decltype(m.tok_embeddings->weight)>;
    std::vector<std::pair<std::string, T *>> tensors;
    auto add = [&](const std::string & name, const T & t) {
        tensors.emplace_back(name, const_cast<T *>(&t));
    };
    add("tok_embeddings.weight", m.tok_embeddings->weight);
    for (size_t i = 0; i < m.blocks.size(); ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        auto & blk = m.blocks[i];
        add(p + "attention_norm.weight", blk.attention_norm.weight);
        add(p + "ffn_norm.weight", blk.ffn_norm.weight);
        auto add_lin = [&](const std::string & suffix, auto & lin) {
            tensors.emplace_back(p + suffix + ".weight",
                                 const_cast<T *>(static_cast<const T *>(&lin.weight)));
            if (lin.bias.numel() > 0) {
                tensors.emplace_back(p + suffix + ".bias",
                                     const_cast<T *>(static_cast<const T *>(&lin.bias)));
            }
        };
        add_lin("attention.q_proj", blk.attn.q_proj);
        add_lin("attention.k_proj", blk.attn.k_proj);
        add_lin("attention.v_proj", blk.attn.v_proj);
        add_lin("attention.o_proj", blk.attn.o_proj);
        add_lin("moe.router", blk.moe->router_weight);
        for (size_t e = 0; e < blk.moe->experts.size(); ++e) {
            const std::string ep = p + "moe.expert." + std::to_string(e) + ".";
            auto & ex = blk.moe->experts[e];
            tensors.emplace_back(ep + "gate_proj.weight", const_cast<T *>(static_cast<const T *>(&ex.gate_proj.weight)));
            if (ex.gate_proj.bias.numel() > 0) tensors.emplace_back(ep + "gate_proj.bias", const_cast<T *>(static_cast<const T *>(&ex.gate_proj.bias)));
            tensors.emplace_back(ep + "up_proj.weight", const_cast<T *>(static_cast<const T *>(&ex.up_proj.weight)));
            if (ex.up_proj.bias.numel() > 0) tensors.emplace_back(ep + "up_proj.bias", const_cast<T *>(static_cast<const T *>(&ex.up_proj.bias)));
            tensors.emplace_back(ep + "down_proj.weight", const_cast<T *>(static_cast<const T *>(&ex.down_proj.weight)));
            if (ex.down_proj.bias.numel() > 0) tensors.emplace_back(ep + "down_proj.bias", const_cast<T *>(static_cast<const T *>(&ex.down_proj.bias)));
        }
        if (blk.shared_expert) {
            const std::string sp = p + "shared_expert.";
            auto & se = *blk.shared_expert;
            tensors.emplace_back(sp + "gate_proj.weight", const_cast<T *>(static_cast<const T *>(&se.gate_proj.weight)));
            if (se.gate_proj.bias.numel() > 0) tensors.emplace_back(sp + "gate_proj.bias", const_cast<T *>(static_cast<const T *>(&se.gate_proj.bias)));
            tensors.emplace_back(sp + "up_proj.weight", const_cast<T *>(static_cast<const T *>(&se.up_proj.weight)));
            if (se.up_proj.bias.numel() > 0) tensors.emplace_back(sp + "up_proj.bias", const_cast<T *>(static_cast<const T *>(&se.up_proj.bias)));
            tensors.emplace_back(sp + "down_proj.weight", const_cast<T *>(static_cast<const T *>(&se.down_proj.weight)));
            if (se.down_proj.bias.numel() > 0) tensors.emplace_back(sp + "down_proj.bias", const_cast<T *>(static_cast<const T *>(&se.down_proj.bias)));
        }
    }
    add("norm.weight", m.norm->weight);
    tensors.emplace_back("lm_head.weight", const_cast<T *>(static_cast<const T *>(&m.lm_head->weight)));
    if (m.lm_head->bias.numel() > 0) {
        tensors.emplace_back("lm_head.bias", const_cast<T *>(static_cast<const T *>(&m.lm_head->bias)));
    }
    return tensors;
}

void validate_hybrid_for_save(const HybridMoeModel & m, const std::string & path) {
    if (m.blocks.empty()) {
        throw Error("HybridMoeModel::save: model has no blocks to map to .quant: " + path);
    }
    if (m.blocks.size() != m.schedule_.layers.size()) {
        throw Error("HybridMoeModel::save: block count " + std::to_string(m.blocks.size()) +
                    " does not match hybrid schedule layer count " +
                    std::to_string(m.schedule_.layers.size()));
    }
    for (size_t i = 0; i < m.blocks.size(); ++i) {
        const auto & blk = m.blocks[i];
        if (static_cast<int>(blk.kind) != static_cast<int>(HybridAttnKind::STD)) {
            throw Error("HybridMoeModel::save: unmappable attention kind " +
                        std::to_string(static_cast<int>(blk.kind)) + " at layer " +
                        std::to_string(i));
        }
        if (!blk.moe) {
            throw Error("HybridMoeModel::save: layer " + std::to_string(i) +
                        " has no MoE block to map");
        }
        if (static_cast<int64_t>(blk.moe->experts.size()) != m.moe_config.num_experts) {
            throw Error("HybridMoeModel::save: layer " + std::to_string(i) + " expert count " +
                        std::to_string(blk.moe->experts.size()) +
                        " does not match moe_config.num_experts " +
                        std::to_string(m.moe_config.num_experts));
        }
        const bool has_shared = blk.shared_expert != nullptr;
        if (has_shared != m.moe_config.use_shared_expert) {
            throw Error("HybridMoeModel::save: layer " + std::to_string(i) +
                        " shared-expert presence does not match moe_config.use_shared_expert");
        }
    }
}

} // namespace

HybridMoeBlock::HybridMoeBlock(const TransformerConfig& cfg,
                               const moe::MoEAllConfig& mcfg,
                               HybridAttnKind k)
    : attention_norm(cfg.hidden_size, cfg.norm_eps),
      ffn_norm(cfg.hidden_size, cfg.norm_eps),
      kind(k),
      moe_cfg(mcfg) {
    attn = Attention(cfg);
    moe = std::make_unique<moe::SparseMoE>(cfg.hidden_size, mcfg);
    if (mcfg.use_shared_expert) shared_expert = std::make_unique<moe::ExpertFFN>(cfg.hidden_size, mcfg.expert_hidden_size);
}

Tensor HybridMoeBlock::forward(const Tensor& x, const Tensor& positions,
                               const Tensor& mask, KVCache& cache, int layer_idx) const {
    Tensor h_norm = attention_norm.forward(x);
    Tensor attn_out = attn.forward(h_norm, positions, mask, cache, layer_idx);
    Tensor h1(x.shape(), DType::F32);
    for (int64_t i = 0; i < x.numel(); ++i) h1.data<float>()[i] = x.data<float>()[i] + attn_out.data<float>()[i];
    Tensor h1n = ffn_norm.forward(h1);
    auto moe_out = moe->forward(h1n);
    Tensor moe_res = moe_out.output;
    if (shared_expert) {
        Tensor shared = shared_expert->forward(h1n);
        Tensor combined(moe_res.shape(), DType::F32);
        for (int64_t i = 0; i < moe_res.numel(); ++i) combined.data<float>()[i] = moe_res.data<float>()[i] + shared.data<float>()[i];
        moe_res = combined;
    }
    Tensor out(x.shape(), DType::F32);
    for (int64_t i = 0; i < x.numel(); ++i) out.data<float>()[i] = h1.data<float>()[i] + moe_res.data<float>()[i];
    return out;
}

int64_t HybridMoeBlock::param_count() const {
    int64_t n = attention_norm.weight.numel() + ffn_norm.weight.numel();
    n += (int64_t)attn.q_proj.param_count() + (int64_t)attn.k_proj.param_count() + (int64_t)attn.v_proj.param_count() + (int64_t)attn.o_proj.param_count();
    if (moe) {
        for (auto &e : moe->experts) n += e.gate_proj.param_count() + e.up_proj.param_count() + e.down_proj.param_count();
        n += moe->router_weight.param_count();
    }
    if (shared_expert) n += shared_expert->gate_proj.param_count() + shared_expert->up_proj.param_count() + shared_expert->down_proj.param_count();
    return n;
}

HybridMoeModel::HybridMoeModel(const TransformerConfig& cfg, const moe::MoEAllConfig& mcfg,
                               HybridSchedule sched)
    : schedule_(std::move(sched)), moe_config(mcfg) {
    this->config = cfg;
    tok_embeddings = std::make_unique<Embedding>(cfg.vocab_size, cfg.hidden_size);
    for (auto k : schedule_.layers) blocks.emplace_back(cfg, mcfg, k);
    norm = std::make_unique<RMSNorm>(cfg.hidden_size, cfg.norm_eps);
    lm_head = std::make_unique<Linear>(cfg.hidden_size, cfg.vocab_size);
}

Tensor HybridMoeModel::forward(const Tensor& input_ids, const Tensor& positions, KVCache* cache) {
    int64_t B = input_ids.dim(0), S = input_ids.dim(1);
    Tensor h = tok_embeddings->forward(input_ids.reshape(Shape{B * S}));
    h = h.reshape(Shape{B, S, this->config.hidden_size});
    KVCache local;
    KVCache* c = cache ? cache : &local;
    if (!cache) c->init((int)this->blocks.size(), this->config.max_seq_len, this->config.num_heads, this->config.head_dim);
    Tensor pos = positions.numel() ? positions : Tensor();
    Tensor mask;
    for (size_t i = 0; i < this->blocks.size(); ++i) h = this->blocks[i].forward(h, pos, mask, *c, (int)i);
    h = norm->forward(h);
    return lm_head->forward(h.reshape(Shape{B * S, this->config.hidden_size})).reshape(Shape{B, S, this->config.vocab_size});
}

int64_t HybridMoeModel::param_count() const {
    int64_t s = tok_embeddings->weight.numel() + norm->weight.numel() + lm_head->param_count();
    for (auto &b : this->blocks) s += b.param_count();
    return s;
}

void HybridMoeModel::save(const std::string & quant_path) const {
    validate_hybrid_for_save(*this, quant_path);
    const auto named = collect_hybrid_named_tensors(*this);
    const std::vector<uint8_t> ext = build_hybrid_extension(*this);

    std::vector<uint8_t> config_blob(sizeof(TransformerConfig) + ext.size());
    std::memcpy(config_blob.data(), &config, sizeof(TransformerConfig));
    if (!ext.empty()) {
        std::memcpy(config_blob.data() + sizeof(TransformerConfig), ext.data(), ext.size());
    }

    std::vector<FormatBlockEntry> ft;
    std::vector<TensorEntry> te;
    std::vector<std::string> names;
    std::vector<BlockData> blocks;
    uint32_t block_id = 0;
    uint32_t block_start = 0;
    for (const auto & [name, t] : named) {
        const int64_t numel = t->numel();
        if (numel == 0) continue;
        names.push_back(name);
        const float * td = t->data<float>();
        uint32_t block_count = 0;
        const uint32_t bs = block_start;
        for (int64_t offset = 0; offset < numel;) {
            const uint32_t blk_size =
                static_cast<uint32_t>(std::min<int64_t>(32768, numel - offset));
            BlockData bd;
            bd.format = Format::Q_32;
            bd.num_weights = blk_size;
            bd.indices.resize(static_cast<size_t>(blk_size) * 4);
            std::memcpy(bd.indices.data(), td + offset, static_cast<size_t>(blk_size) * 4);
            blocks.push_back(std::move(bd));
            FormatBlockEntry fbe;
            fbe.block_id = block_id++;
            fbe.format = static_cast<uint8_t>(Format::Q_32);
            fbe.cb_bytes = 0;
            ft.push_back(fbe);
            ++block_count;
            offset += blk_size;
        }
        TensorEntry entry;
        entry.block_start = bs;
        entry.num_blocks = block_count;
        te.push_back(entry);
        block_start = block_id;
    }

    QuantWriter writer(quant_path);
    QuantHeader hdr;
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = static_cast<uint32_t>(config_blob.size());
    writer.write_header(hdr, config_blob.data());
    writer.write_format_table(ft);
    writer.write_tensor_table(te, names);
    for (const auto & bd : blocks) writer.write_block(bd);
    writer.close();
}

void HybridMoeModel::load(const std::string & quant_path) {
    if (quant_path.size() < 6 || quant_path.substr(quant_path.size() - 6) != ".quant") {
        throw Error("HybridMoeModel::load: only .quant files are supported: " + quant_path);
    }
    QuantReader reader(quant_path);
    if (!reader.valid()) {
        throw Error("HybridMoeModel::load: cannot open valid .quant file: " + quant_path);
    }
    const std::vector<uint8_t> cfg_data = reader.read_config();
    if (cfg_data.size() < sizeof(TransformerConfig)) {
        throw Error("HybridMoeModel::load: config blob too small for TransformerConfig (" +
                    std::to_string(cfg_data.size()) + " bytes) in " + quant_path);
    }
    TransformerConfig file_cfg;
    std::memcpy(&file_cfg, cfg_data.data(), sizeof(TransformerConfig));
    const uint8_t * ext_ptr = cfg_data.data() + sizeof(TransformerConfig);
    const size_t ext_size = cfg_data.size() - sizeof(TransformerConfig);
    if (ext_size == 0) {
        throw Error("HybridMoeModel::load: '" + quant_path +
                    "' has no hybrid extension (missing op: hybrid MoE config extension; "
                    "file was not written by HybridMoeModel::save)");
    }
    ExtReader r{ext_ptr, ext_size, 0};
    r.need(4, "extension magic");
    const bool magic_ok = r.p[0] == 'H' && r.p[1] == 'M' && r.p[2] == 'Q' && r.p[3] == '1';
    r.off += 4;
    if (!magic_ok) {
        throw Error("HybridMoeModel::load: '" + quant_path +
                    "' config extension magic is not the hybrid MoE extension "
                    "(missing op: hybrid MoE config extension)");
    }
    const uint32_t ext_version = r.u32("extension version");
    if (ext_version != 1) {
        throw Error("HybridMoeModel::load: unsupported hybrid extension version " +
                    std::to_string(ext_version) + " in " + quant_path);
    }
    const uint32_t ext_layers = r.u32("layer count");
    moe::MoEAllConfig file_moe;
    const uint32_t variant = r.u32("MoE variant");
    if (variant > 26) {
        throw Error("HybridMoeModel::load: unmappable MoE variant " +
                    std::to_string(variant) + " in " + quant_path);
    }
    file_moe.variant = static_cast<moe::MoEVariant>(variant);
    file_moe.num_experts = r.i64("num_experts");
    file_moe.top_k = r.i64("top_k");
    file_moe.expert_hidden_size = r.i64("expert_hidden_size");
    file_moe.load_balance_coef = r.f32("load_balance_coef");
    file_moe.z_loss_coef = r.f32("z_loss_coef");
    file_moe.num_groups = r.i64("num_groups");
    file_moe.experts_per_group = r.i64("experts_per_group");
    file_moe.top_groups = r.i64("top_groups");
    file_moe.top_experts_per_group = r.i64("top_experts_per_group");
    file_moe.group_load_balance_coef = r.f32("group_load_balance_coef");
    file_moe.num_slots_per_expert = r.i64("num_slots_per_expert");
    file_moe.capacity_factor = r.f32("capacity_factor");
    file_moe.hash_bucket_size = r.i64("hash_bucket_size");
    file_moe.num_shared_layers = r.i64("num_shared_layers");
    file_moe.num_tasks = r.i64("num_tasks");
    file_moe.num_shared_experts = r.i64("num_shared_experts");
    file_moe.num_routed_experts = r.i64("num_routed_experts");
    const uint8_t shared_flag = r.u8("use_shared_expert");
    if (shared_flag > 1) {
        throw Error("HybridMoeModel::load: invalid use_shared_expert flag " +
                    std::to_string(shared_flag) + " in " + quant_path);
    }
    file_moe.use_shared_expert = shared_flag != 0;
    const uint32_t capacity = r.u32("capacity strategy");
    if (capacity > 2) {
        throw Error("HybridMoeModel::load: unmappable MoE capacity strategy " +
                    std::to_string(capacity) + " in " + quant_path);
    }
    file_moe.capacity_strategy = static_cast<moe::CapacityStrategy>(capacity);
    file_moe.text_experts = r.i64("text_experts");
    file_moe.vision_experts = r.i64("vision_experts");
    file_moe.image_gen_experts = r.i64("image_gen_experts");
    file_moe.video_gen_experts = r.i64("video_gen_experts");
    file_moe.audio_experts = r.i64("audio_experts");
    file_moe.ocr_experts = r.i64("ocr_experts");
    file_moe.cross_modal_experts = r.i64("cross_modal_experts");
    if (file_moe.num_experts <= 0 || file_moe.top_k < 1 ||
        file_moe.top_k > file_moe.num_experts || file_moe.expert_hidden_size <= 0) {
        throw Error("HybridMoeModel::load: invalid MoE routing config in " + quant_path +
                    " (num_experts=" + std::to_string(file_moe.num_experts) +
                    ", top_k=" + std::to_string(file_moe.top_k) +
                    ", expert_hidden_size=" + std::to_string(file_moe.expert_hidden_size) + ")");
    }
    if (static_cast<int64_t>(ext_layers) != file_cfg.num_layers) {
        throw Error("HybridMoeModel::load: hybrid extension layer count " +
                    std::to_string(ext_layers) + " does not match TransformerConfig num_layers " +
                    std::to_string(file_cfg.num_layers) + " in " + quant_path);
    }
    HybridSchedule file_sched;
    file_sched.layers.assign(ext_layers, HybridAttnKind::STD);
    file_sched.num_std = static_cast<int>(ext_layers);
    for (uint32_t i = 0; i < ext_layers; ++i) {
        const uint32_t kind = r.u32("attention kind");
        if (kind != static_cast<uint32_t>(static_cast<int>(HybridAttnKind::STD))) {
            throw Error("HybridMoeModel::load: unmappable attention kind " +
                        std::to_string(kind) + " at layer " + std::to_string(i) + " in " +
                        quant_path);
        }
    }
    if (r.off != r.n) {
        throw Error("HybridMoeModel::load: trailing " + std::to_string(r.n - r.off) +
                    " bytes in hybrid extension of " + quant_path);
    }

    // Rebuild the in-memory model exactly as the constructor would.
    config = file_cfg;
    moe_config = file_moe;
    schedule_ = file_sched;
    tok_embeddings = std::make_unique<Embedding>(config.vocab_size, config.hidden_size);
    blocks.clear();
    for (auto k : schedule_.layers) blocks.emplace_back(config, moe_config, k);
    norm = std::make_unique<RMSNorm>(config.hidden_size, config.norm_eps);
    lm_head = std::make_unique<Linear>(config.hidden_size, config.vocab_size);

    const std::vector<std::string> tensor_names = reader.tensor_names();
    std::unordered_map<std::string, Tensor> loaded;
    loaded.reserve(tensor_names.size());
    for (const auto & n : tensor_names) {
        loaded[n] = reader.read_tensor(n);
    }

    const auto expected = collect_hybrid_named_tensors(*this);
    std::unordered_set<std::string> expected_names;
    std::vector<std::string> load_errors;
    for (const auto & [name, dst] : expected) {
        expected_names.insert(name);
        auto it = loaded.find(name);
        if (it == loaded.end()) {
            load_errors.push_back("missing: " + name);
            continue;
        }
        if (it->second.numel() != dst->numel()) {
            load_errors.push_back("shape mismatch: " + name + " file=" +
                                  std::to_string(it->second.numel()) + " model=" +
                                  std::to_string(dst->numel()));
            continue;
        }
        dst->copy_from(it->second);
    }
    for (const auto & n : tensor_names) {
        if (!expected_names.count(n)) {
            load_errors.push_back("unmappable tensor '" + n + "' (no hybrid block mapping)");
        }
    }
    if (!load_errors.empty()) {
        std::string msg = "HybridMoeModel::load corrupt/incomplete .quant (" +
                          std::to_string(load_errors.size()) + " errors): ";
        for (size_t i = 0; i < load_errors.size() && i < 8; ++i) {
            if (i) msg += "; ";
            msg += load_errors[i];
        }
        throw Error(msg);
    }
}

} // namespace quant
