#include "quant/model.h"

#include "quant/autograd.h"
#include "quant/block_codec.h"
#include "quant/transformer.h"

#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace quant {

DenseModel::DenseModel(const TransformerConfig & cfg) {
    config = cfg;
    build_layers();
}

void DenseModel::build_layers() {
    tok_embeddings = std::make_unique<Embedding>(config.vocab_size, config.hidden_size);
    layers.clear();
    for (int64_t i = 0; i < config.num_layers; i++) {
        layers.push_back(std::make_unique<TransformerBlock>(config));
    }
    norm = std::make_unique<RMSNorm>(config.hidden_size, config.norm_eps);
    lm_head = std::make_unique<Linear>(config.hidden_size, config.vocab_size);
    mtp_heads.clear();
    for (int i = 0; i < config.mtp_num_heads; i++) {
        mtp_heads.push_back(std::make_unique<Linear>(config.hidden_size, config.vocab_size));
    }
}

int64_t DenseModel::vocab_size() const {
    return config.vocab_size;
}

int64_t DenseModel::param_count() const {
    int64_t count = tok_embeddings->param_count();
    for (auto & l : layers) {
        count += l->attention.q_proj.param_count();
        count += l->attention.k_proj.param_count();
        count += l->attention.v_proj.param_count();
        count += l->attention.o_proj.param_count();
        count += l->ffn.gate_proj.param_count();
        count += l->ffn.up_proj.param_count();
        count += l->ffn.down_proj.param_count();
        count += l->attention_norm.weight.numel();
        count += l->ffn_norm.weight.numel();
        if (l->attention.q_norm)
            count += l->attention.q_norm->weight.numel();
        if (l->attention.k_norm)
            count += l->attention.k_norm->weight.numel();
    }
    count += norm->weight.numel();
    count += lm_head->param_count();
    for (auto & h : mtp_heads)
        count += (int64_t) h->param_count();
    return count;
}

void DenseModel::init_weights() {
    init_weights(0);  // 0 = legacy entropy (std::random_device)
}

void DenseModel::init_weights(uint64_t seed) {
    if (layers.empty())
        build_layers();
    std::mt19937 rng(seed != 0 ? (uint32_t) seed : std::random_device{}());
    auto rand_fill = [&](Tensor & t) {
        float * d = t.data<float>();
        int64_t fan_in = (t.rank() >= 2) ? t.dim(t.rank() - 1) : t.numel();
        float std_dev = std::sqrt(2.0f / fan_in);
        std::normal_distribution<float> dist(0.0f, std_dev);
        for (int64_t i = 0; i < t.numel(); i++)
            d[i] = dist(rng);
    };
    for (auto & l : layers) {
        rand_fill(l->attention.q_proj.weight);
        rand_fill(l->attention.k_proj.weight);
        rand_fill(l->attention.v_proj.weight);
        rand_fill(l->attention.o_proj.weight);
        rand_fill(l->ffn.gate_proj.weight);
        rand_fill(l->ffn.up_proj.weight);
        rand_fill(l->ffn.down_proj.weight);
        l->attention_norm.weight.fill(1.0f);
        l->ffn_norm.weight.fill(1.0f);
    }
    // EXPERIMENTAL depth attention (R-17): keep the identity gate init
    // (weight 0, bias -8) across random re-init so enabling the feature
    // never perturbs a checkpoint; training moves it off identity.
    for (auto & l : layers) {
        if (l->depth_attention.enabled) {
            l->depth_attention.gate_proj.weight.zero_();
            l->depth_attention.gate_proj.bias.fill(-8.0f);
        }
    }
    rand_fill(lm_head->weight);
    for (auto & h : mtp_heads)
        rand_fill(h->weight);
    norm->weight.fill(1.0f);
    rand_fill(tok_embeddings->weight);
}

void DenseModel::get_parameters(std::vector<Tensor *> & params) {
    params.clear();
    params.push_back(&tok_embeddings->weight);
    for (auto & l : layers) {
        // EXPERIMENTAL depth gate (R-17) trains with the model when enabled.
        if (l->depth_attention.enabled) {
            params.push_back(&l->depth_attention.gate_proj.weight);
            params.push_back(&l->depth_attention.gate_proj.bias);
        }
        params.push_back(&l->attention.q_proj.weight);
        params.push_back(&l->attention.k_proj.weight);
        params.push_back(&l->attention.v_proj.weight);
        params.push_back(&l->attention.o_proj.weight);
        params.push_back(&l->ffn.gate_proj.weight);
        params.push_back(&l->ffn.up_proj.weight);
        params.push_back(&l->ffn.down_proj.weight);
        params.push_back(&l->attention_norm.weight);
        params.push_back(&l->ffn_norm.weight);
    }
    params.push_back(&norm->weight);
    params.push_back(&lm_head->weight);
    for (auto & h : mtp_heads)
        params.push_back(&h->weight);
}

Tensor DenseModel::forward(const Tensor & input_ids, const Tensor & positions, KVCache * cache) {
    Tensor hidden;
    return forward_with_hidden(input_ids, positions, hidden, cache);
}

Tensor DenseModel::forward_with_hidden(const Tensor & input_ids,
                                       const Tensor & positions,
                                       Tensor & hidden_out,
                                       KVCache * cache) {
    int64_t B = input_ids.dim(0);
    int64_t S = input_ids.dim(1);

    Tensor h = tok_embeddings->forward(input_ids.reshape(Shape{ B * S }));
    h = h.reshape(Shape{ B, S, config.hidden_size });

    KVCache local_cache;
    KVCache * active_cache = cache;
    if (!active_cache) {
        // GQA/KV completion: the throwaway cache must be sized by the KV
        // head count (Attention appends num_kv_heads), not num_heads -
        // GQA full forwards previously wrote out-of-shape rows into it
        // (same sizing rule as generator.cpp's kv_heads_for; DEFECTS I-3).
        const int64_t kv_heads = config.num_kv_heads > 0 ? config.num_kv_heads : config.num_heads;
        // EXPERIMENTAL 4M path (R-18): a declared window opts into the lazy
        // grow-by-doubling cache (never pre-allocates the full window,
        // never compacts). Legacy configs keep the dense init untouched.
        if (config.declared_max_tokens > 0) {
            local_cache.init_lazy((int) config.num_layers, config.kv_max_tokens(), kv_heads, config.head_dim,
                                  config.kv_initial_capacity());
        } else {
            local_cache.init((int) config.num_layers, config.max_seq_len, kv_heads, config.head_dim);
        }
        active_cache = &local_cache;
    }

    Tensor causal_mask(Shape{ 1, 1, S, S });
    float * md = causal_mask.data<float>();
    for (int64_t s = 0; s < S; s++) {
        for (int64_t t = 0; t < S; t++) {
            md[s * S + t] = (t > s) ? -INFINITY : 0.0f;
        }
    }

    // EXPERIMENTAL depth attention (R-17): retain each layer's output
    // stream so layer i can blend with layer (i - lookback). History is
    // only materialized when the feature is on; otherwise the loop below
    // is the legacy path, bit-identical.
    std::vector<Tensor> depth_history;
    const bool depth_on = config.use_depth_attention;
    if (depth_on)
        depth_history.reserve((size_t) config.num_layers + 1);

    for (int64_t i = 0; i < config.num_layers; i++) {
        h = layers[i]->forward(h, positions, causal_mask, *active_cache, (int) i);
        if (depth_on) {
            auto & blk = *layers[i];
            if (blk.depth_attention.enabled) {
                const int64_t src = i - blk.depth_attention.lookback;
                if (src >= 0 && src < (int64_t) depth_history.size()) {
                    h = blk.depth_blend(h, depth_history[(size_t) src]);
                }
                // src < 0 (lookback past the embedding stream): identity —
                // the block output passes through unchanged (documented
                // no-op, never a blend with a fabricated tensor).
                if (blk.depth_attention.after_norm) {
                    // Post-FFN stream recorded below is already the blended
                    // block output; nothing extra to do.
                }
            }
            depth_history.push_back(h);
        }
    }

    h = norm->forward(h);
    hidden_out = h;
    return lm_head->forward(h);
}

// ========================================================================
// REAL save: write all named weight tensors to Quant format
// ========================================================================

static std::vector<std::pair<std::string, Tensor>> collect_named_tensors(const DenseModel & m) {
    std::vector<std::pair<std::string, Tensor>> tensors;
    tensors.emplace_back("tok_embeddings.weight", m.tok_embeddings->weight);
    for (size_t i = 0; i < m.layers.size(); i++) {
        std::string p = "layers." + std::to_string(i) + ".";
        const auto & l = *m.layers[i];
        tensors.emplace_back(p + "attention_norm.weight", l.attention_norm.weight);
        tensors.emplace_back(p + "ffn_norm.weight", l.ffn_norm.weight);
        tensors.emplace_back(p + "attention.q_proj.weight", l.attention.q_proj.weight);
        if (l.attention.q_proj.bias.numel() > 0)
            tensors.emplace_back(p + "attention.q_proj.bias", l.attention.q_proj.bias);
        tensors.emplace_back(p + "attention.k_proj.weight", l.attention.k_proj.weight);
        if (l.attention.k_proj.bias.numel() > 0)
            tensors.emplace_back(p + "attention.k_proj.bias", l.attention.k_proj.bias);
        tensors.emplace_back(p + "attention.v_proj.weight", l.attention.v_proj.weight);
        if (l.attention.v_proj.bias.numel() > 0)
            tensors.emplace_back(p + "attention.v_proj.bias", l.attention.v_proj.bias);
        tensors.emplace_back(p + "attention.o_proj.weight", l.attention.o_proj.weight);
        if (l.attention.o_proj.bias.numel() > 0)
            tensors.emplace_back(p + "attention.o_proj.bias", l.attention.o_proj.bias);
        if (l.attention.q_norm)
            tensors.emplace_back(p + "attention.q_norm.weight", l.attention.q_norm->weight);
        if (l.attention.k_norm)
            tensors.emplace_back(p + "attention.k_norm.weight", l.attention.k_norm->weight);
        tensors.emplace_back(p + "ffn.gate_proj.weight", l.ffn.gate_proj.weight);
        tensors.emplace_back(p + "ffn.up_proj.weight", l.ffn.up_proj.weight);
        tensors.emplace_back(p + "ffn.down_proj.weight", l.ffn.down_proj.weight);
    }
    tensors.emplace_back("norm.weight", m.norm->weight);
    tensors.emplace_back("lm_head.weight", m.lm_head->weight);
    if (m.lm_head->bias.numel() > 0)
        tensors.emplace_back("lm_head.bias", m.lm_head->bias);
    for (size_t i = 0; i < m.mtp_heads.size(); i++) {
        tensors.emplace_back("mtp_heads." + std::to_string(i) + ".weight", m.mtp_heads[i]->weight);
        if (m.mtp_heads[i]->bias.numel() > 0)
            tensors.emplace_back("mtp_heads." + std::to_string(i) + ".bias", m.mtp_heads[i]->bias);
    }
    return tensors;
}

void DenseModel::save(const std::string & quant_path) const {
    auto named = collect_named_tensors(*this);

    // First pass: build format table, tensor table, and block data in memory
    std::vector<FormatBlockEntry> ft;
    std::vector<TensorEntry> te;
    std::vector<std::string> names;
    std::vector<BlockData> blocks;
    uint32_t block_id = 0;
    uint32_t block_start = 0;

    for (auto & [name, t] : named) {
        int64_t numel = t.numel();
        if (numel == 0)
            continue;
        names.push_back(name);

        const float * td = t.data<float>();
        uint32_t block_count = 0;
        uint32_t bs = block_start;

        for (int64_t offset = 0; offset < numel;) {
            uint32_t blk_size = (uint32_t) std::min((int64_t) 32768, numel - offset);
            BlockData bd;
            bd.format = Format::Q_32;
            bd.num_weights = blk_size;
            bd.indices.resize(blk_size * 4);
            std::memcpy(bd.indices.data(), td + offset, blk_size * 4);
            blocks.push_back(bd);

            FormatBlockEntry fbe;
            fbe.block_id = block_id++;
            fbe.format = 9;  // FP32 (Q32)
            fbe.cb_bytes = 0;
            ft.push_back(fbe);
            block_count++;
            offset += blk_size;
        }

        TensorEntry entry;
        entry.block_start = bs;
        entry.num_blocks = block_count;
        te.push_back(entry);
        block_start = block_id;
    }

    // Write: header → format table → tensor table → block data
    QuantWriter writer(quant_path);
    QuantHeader hdr;
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = sizeof(TransformerConfig);
    writer.write_header(hdr, (const uint8_t *) &config);
    writer.write_format_table(ft);
    writer.write_tensor_table(te, names);
    for (auto & bd : blocks)
        writer.write_block(bd);
    writer.close();
}

void DenseModel::save_quantized(const std::string & quant_path, Format fmt) const {
    auto named = collect_named_tensors(*this);

    std::vector<FormatBlockEntry> ft;
    std::vector<TensorEntry> te;
    std::vector<std::string> names;
    std::vector<BlockData> blocks;
    uint32_t block_id = 0;
    uint32_t block_start = 0;

    int codebook_size = 0;
    Format quant_fmt = fmt;
    if (fmt == Format::Q_8)
        codebook_size = 256;
    else if (fmt == Format::Q_4)
        codebook_size = 16;
    else if (fmt == Format::Q_2)
        codebook_size = 4;

    for (auto & [name, t] : named) {
        int64_t numel = t.numel();
        if (numel == 0)
            continue;
        names.push_back(name);

        const float * td = t.data<float>();
        uint32_t block_count = 0;
        uint32_t bs = block_start;

        if (codebook_size > 0) {
            CodebookQ8 cb;
            if (codebook_size == 16) {
                CodebookQ4 cb4;
                cb4.train(td, (size_t) numel);
                std::vector<uint8_t> indices(numel);
                for (int64_t i = 0; i < numel; i++)
                    indices[i] = cb4.quantize(td[i]);
                BlockData bd;
                bd.format = quant_fmt;
                bd.num_weights = (uint32_t) numel;
                bd.indices = indices;
                std::vector<uint8_t> cb_raw(cb4.serialized_size());
                cb4.serialize(cb_raw.data());
                bd.codebook = cb_raw;
                blocks.push_back(bd);
                FormatBlockEntry fbe;
                fbe.block_id = block_id++;
                fbe.format = (uint32_t) quant_fmt;
                fbe.cb_bytes = (uint32_t) cb_raw.size();
                ft.push_back(fbe);
                block_count++;
            } else {
                cb.train(td, (size_t) numel);
                std::vector<uint8_t> indices(numel);
                for (int64_t i = 0; i < numel; i++)
                    indices[i] = cb.quantize(td[i]);
                BlockData bd;
                bd.format = quant_fmt;
                bd.num_weights = (uint32_t) numel;
                bd.indices = indices;
                std::vector<uint8_t> cb_raw(cb.serialized_size());
                cb.serialize(cb_raw.data());
                bd.codebook = cb_raw;
                blocks.push_back(bd);
                FormatBlockEntry fbe;
                fbe.block_id = block_id++;
                fbe.format = (uint32_t) quant_fmt;
                fbe.cb_bytes = (uint32_t) cb_raw.size();
                ft.push_back(fbe);
                block_count++;
            }
        } else {
            for (int64_t offset = 0; offset < numel;) {
                uint32_t blk_size = (uint32_t) std::min((int64_t) 32768, numel - offset);
                BlockData bd;
                bd.format = Format::Q_32;
                bd.num_weights = blk_size;
                bd.indices.resize(blk_size * 4);
                std::memcpy(bd.indices.data(), td + offset, blk_size * 4);
                blocks.push_back(bd);
                FormatBlockEntry fbe;
                fbe.block_id = block_id++;
                fbe.format = 9;
                fbe.cb_bytes = 0;
                ft.push_back(fbe);
                block_count++;
                offset += blk_size;
            }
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
    hdr.config_size = sizeof(TransformerConfig);
    writer.write_header(hdr, (const uint8_t *) &config);
    writer.write_format_table(ft);
    writer.write_tensor_table(te, names);
    for (auto & bd : blocks)
        writer.write_block(bd);
    writer.close();
}

float DenseModel::save_quantized_bpw(const std::string & quant_path, float target_bpw) const {
    // Floor 1.75: targets at/above it map to the Q_2 native floor
    // (achieved BPW is reported by the caller and may exceed such
    // targets); below 1.75 even the Q_1_K_H-class mixed tier is out
    // of reach for native singles, so fail loudly by name.
    if (!(target_bpw >= 1.75f) || target_bpw > 32.0f) {
        throw std::invalid_argument("save_quantized_bpw: target BPW " + std::to_string(target_bpw) +
                                    " unsupported (native single formats start at Q_2 = 2.00 BPW, lowest "
                                    "supported target 1.75, max Q_32 = 32)");
    }
    // Per-tensor policy (see model.h). Candidates ordered high->low.
    const Format ladder[] = { Format::Q_32, Format::Q_8, Format::Q_4, Format::Q_2 };
    const auto largest_at_under = [&](float bpw) {
        for (Format f : ladder) {
            if (format_bpw(f) <= bpw + 1e-6f)
                return f;
        }
        return Format::Q_2;  // target in [1.75, 2.00): native floor, achieved reported honestly
    };
    const auto tier_up = [&](Format f) {
        switch (f) {
            case Format::Q_2:
                return Format::Q_4;
            case Format::Q_4:
                return Format::Q_8;
            default:
                return f;  // Q_8/Q_32 capped
        }
    };
    const auto choose = [&](const std::string & name, int64_t numel) {
        const bool is_norm_or_bias =
            name.find("_norm") != std::string::npos || name.find(".bias") != std::string::npos || name == "norm.weight";
        if (is_norm_or_bias || numel < 32)
            return Format::Q_32;
        Format f = largest_at_under(target_bpw);
        if (name == "tok_embeddings.weight" || name == "lm_head.weight")
            f = tier_up(f);
        return f;
    };

    auto named = collect_named_tensors(*this);
    std::vector<FormatBlockEntry> ft;
    std::vector<TensorEntry> te;
    std::vector<std::string> names;
    std::vector<BlockData> blocks;
    uint32_t block_id = 0;
    int64_t total_weights = 0;
    int64_t total_payload_bytes = 0;

    for (auto & [name, t] : named) {
        const int64_t numel = t.numel();
        if (numel == 0)
            continue;
        names.push_back(name);
        const float * td = t.data<float>();
        const Format fmt = choose(name, numel);
        TensorEntry entry;
        entry.name_len = (uint16_t) name.size();
        entry.block_start = block_id;
        entry.num_blocks = 0;
        // Canonical codec per 256-weight chunk (never spanning tensors),
        // exactly like the hub converter: decode is dequantize_block_all.
        for (int64_t offset = 0; offset < numel; offset += 256) {
            const int chunk = (int) std::min<int64_t>(256, numel - offset);
            BlockData bd;
            bd.format = fmt;
            bd.num_weights = (uint32_t) chunk;
            if (!quantize_block_all(fmt, td + offset, chunk, bd.indices, bd.codebook)) {
                throw std::runtime_error("save_quantized_bpw: quantize_block_all failed for " + name);
            }
            total_payload_bytes += (int64_t) (bd.indices.size() + bd.codebook.size());
            FormatBlockEntry fbe;
            fbe.block_id = block_id++;
            fbe.format = (uint8_t) fmt;
            fbe.cb_bytes = (uint32_t) bd.codebook.size();
            ft.push_back(fbe);
            blocks.push_back(std::move(bd));
            entry.num_blocks++;
        }
        total_weights += numel;
        te.push_back(entry);
    }

    QuantWriter writer(quant_path);
    QuantHeader hdr;
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = sizeof(TransformerConfig);
    writer.write_header(hdr, (const uint8_t *) &config);
    writer.write_format_table(ft);
    writer.write_tensor_table(te, names);
    for (auto & bd : blocks)
        writer.write_block(bd);
    writer.close();
    return total_weights > 0 ? (float) (total_payload_bytes * 8.0 / (double) total_weights) : 0.0f;
}

void DenseModel::save_qckpt(const std::string & path, Format fmt, const std::vector<QckptSection> & sections) const {
    auto named_all = collect_named_tensors(*this);
    std::vector<std::pair<std::string, Tensor>> named;
    for (auto & [name, t] : named_all) {
        if (t.numel() == 0)
            continue;
        named.emplace_back(name, t);
    }
    QckptHeader hdr{};
    std::memcpy(hdr.magic, "QCK1", 4);
    hdr.version = QCKPT_VERSION;
    hdr.flags = 0;
    hdr.num_tensors = static_cast<uint32_t>(named.size());
    hdr.num_sections = static_cast<uint32_t>(sections.size());
    hdr.config_size = static_cast<uint32_t>(sizeof(TransformerConfig));
    QckptWriter writer(path);
    writer.write_header(hdr, reinterpret_cast<const uint8_t *>(&config));
    std::string error;
    if (!qckpt_encode_tensors_into(writer, named, fmt, error))
        throw Error("DenseModel::save_qckpt: " + error);
    writer.write_sections(sections);
    writer.close();
}

std::map<std::string, std::vector<uint8_t>> DenseModel::load_qckpt(const std::string & path) {
    QckptReader reader(path);
    if (!reader.valid())
        throw Error("DenseModel::load_qckpt: cannot open valid .qckpt: " + reader.error());
    if (!reader.verify_integrity())
        throw Error("DenseModel::load_qckpt: .qckpt SHA256 integrity check failed: " + path);
    if (reader.header().config_size >= sizeof(TransformerConfig)) {
        auto cfg_data = reader.read_config();
        if (cfg_data.size() >= sizeof(TransformerConfig))
            std::memcpy(&config, cfg_data.data(), sizeof(TransformerConfig));
    }
    build_layers();
    std::unordered_map<std::string, Tensor> loaded_weights;
    for (const auto & n : reader.tensor_names()) {
        Tensor t = reader.read_tensor(n);
        if (t.numel() > 0)
            loaded_weights[n] = std::move(t);
    }
    load_weights_from_map(loaded_weights);
    return reader.sections();
}

// ========================================================================
// REAL load: read named tensors from Quant format and assign to model
// ========================================================================

void DenseModel::load(const std::string & quant_path) {
    if (quant_path.size() < 6 || quant_path.substr(quant_path.size() - 6) != ".quant") {
        throw std::runtime_error(
            "DenseModel::load reads .quant files only. For GGUF models use "
            "adapters::load_model_any / load_dense_from_gguf (runtime GGUF "
            "support), or convert to .quant with the quant_import tool.");
    }
    QuantReader reader(quant_path);
    if (!reader.valid())
        throw std::runtime_error("Cannot open or corrupt .quant: " + quant_path);
    if (reader.header().config_size >= sizeof(TransformerConfig)) {
        auto cfg_data = reader.read_config();
        if (cfg_data.size() >= sizeof(TransformerConfig)) {
            std::memcpy(&config, cfg_data.data(), sizeof(TransformerConfig));
        }
    }
    build_layers();

    // Collect weight map from reader
    auto tensor_names = reader.tensor_names();
    std::unordered_map<std::string, Tensor> loaded_weights;
    for (const auto & n : tensor_names) {
        loaded_weights[n] = reader.read_tensor(n);
    }

    load_weights_from_map(loaded_weights);
}

void DenseModel::load_weights_from_map(const std::unordered_map<std::string, Tensor> & loaded_weights) {
    // Build weight assign map (strict: missing or shape-mismatched weights throw)
    std::vector<std::string> load_errors;
    auto assign = [&](const std::string & name, Tensor & dst) {
        auto it = loaded_weights.find(name);
        if (it == loaded_weights.end()) {
            load_errors.push_back("missing: " + name);
            return;
        }
        if (it->second.numel() != dst.numel()) {
            load_errors.push_back("shape mismatch: " + name + " file=" + std::to_string(it->second.numel()) +
                                  " model=" + std::to_string(dst.numel()));
            return;
        }
        dst.copy_from(it->second);
    };

    // Optional tensors (qwen2/qwen3 biases + QK norms): assigned when the
    // map carries them; a present-but-mismatched tensor is a loud error.
    auto assign_opt = [&](const std::string & name, Tensor & dst) {
        auto it = loaded_weights.find(name);
        if (it == loaded_weights.end())
            return;
        if (it->second.numel() != dst.numel()) {
            load_errors.push_back("shape mismatch: " + name + " file=" + std::to_string(it->second.numel()) +
                                  " model=" + std::to_string(dst.numel()));
            return;
        }
        dst.copy_from(it->second);
    };
    auto assign_qk_norm = [&](const std::string & name, std::optional<RMSNorm> & dst) {
        auto it = loaded_weights.find(name);
        if (it == loaded_weights.end())
            return;
        if (it->second.numel() != config.head_dim) {
            load_errors.push_back("shape mismatch: " + name + " file=" + std::to_string(it->second.numel()) +
                                  " model=" + std::to_string(config.head_dim));
            return;
        }
        dst.emplace(config.head_dim, config.norm_eps);
        dst->weight.copy_from(it->second);
    };

    assign("tok_embeddings.weight", tok_embeddings->weight);
    for (size_t i = 0; i < layers.size(); i++) {
        std::string p = "layers." + std::to_string(i) + ".";
        auto & l = *layers[i];
        assign(p + "attention_norm.weight", l.attention_norm.weight);
        assign(p + "ffn_norm.weight", l.ffn_norm.weight);
        assign(p + "attention.q_proj.weight", l.attention.q_proj.weight);
        assign(p + "attention.k_proj.weight", l.attention.k_proj.weight);
        assign(p + "attention.v_proj.weight", l.attention.v_proj.weight);
        assign(p + "attention.o_proj.weight", l.attention.o_proj.weight);
        assign_opt(p + "attention.q_proj.bias", l.attention.q_proj.bias);
        assign_opt(p + "attention.k_proj.bias", l.attention.k_proj.bias);
        assign_opt(p + "attention.v_proj.bias", l.attention.v_proj.bias);
        assign_opt(p + "attention.o_proj.bias", l.attention.o_proj.bias);
        assign_qk_norm(p + "attention.q_norm.weight", l.attention.q_norm);
        assign_qk_norm(p + "attention.k_norm.weight", l.attention.k_norm);
        assign(p + "ffn.gate_proj.weight", l.ffn.gate_proj.weight);
        assign(p + "ffn.up_proj.weight", l.ffn.up_proj.weight);
        assign(p + "ffn.down_proj.weight", l.ffn.down_proj.weight);
    }
    assign("norm.weight", norm->weight);
    assign("lm_head.weight", lm_head->weight);
    for (size_t i = 0; i < mtp_heads.size(); i++) {
        assign("mtp_heads." + std::to_string(i) + ".weight", mtp_heads[i]->weight);
    }
    if (!load_errors.empty()) {
        std::string msg = "DenseModel::load_weights_from_map incomplete weights (" +
                          std::to_string(load_errors.size()) + " errors): ";
        for (size_t i = 0; i < load_errors.size() && i < 8; ++i) {
            if (i)
                msg += "; ";
            msg += load_errors[i];
        }
        throw std::runtime_error(msg);
    }
}

void Model::load(const std::string & quant_path) {
    throw std::runtime_error(
        "Model::load() base class cannot load weights — use DenseModel::load() "
        "which reads config + weights from Quant blocks.");
}

void Model::save(const std::string & quant_path) const {
    QuantWriter writer(quant_path);
    QuantHeader hdr;
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = sizeof(TransformerConfig);
    writer.write_header(hdr, (const uint8_t *) &config);
    writer.close();
}

// MTP: run backbone, then produce one logit tensor per head
std::vector<Tensor> DenseModel::mtp_forward(const Tensor & input_ids, const Tensor & positions, KVCache * cache) {
    // Backbone-sharing refactor: this used to re-run the whole backbone
    // (identical inputs/positions as the caller's main forward) just to get
    // the normed hidden. Now it calls the one forward and only the heads
    // differ — mtp_forward remains for callers that genuinely need a
    // standalone pass; micro_step uses forward_with_hidden + mtp_from_hidden.
    Tensor hidden;
    Tensor logits0 = forward_with_hidden(input_ids, positions, hidden, cache);
    std::vector<Tensor> logits;
    logits.reserve(mtp_heads.size() + 1);
    logits.push_back(logits0);
    const int64_t rows = hidden.dim(0) * hidden.dim(1);
    for (auto & h : mtp_heads)
        logits.push_back(h->forward(hidden.reshape(Shape{ rows, config.hidden_size })));
    return logits;
}

std::vector<Tensor> DenseModel::mtp_from_hidden(const Tensor & hidden, const Tensor & logits0) const {
    std::vector<Tensor> logits;
    logits.reserve(mtp_heads.size() + 1);
    const int64_t rows = hidden.dim(0) * hidden.dim(1);
    if (logits0.numel() > 0)
        logits.push_back(logits0);
    else
        logits.push_back(lm_head->forward(hidden.reshape(Shape{ rows, config.hidden_size })));
    for (auto & h : mtp_heads)
        logits.push_back(h->forward(hidden.reshape(Shape{ rows, config.hidden_size })));
    return logits;
}

float DenseModel::mtp_loss(const std::vector<Tensor> & mtp_logits, const Tensor & labels) const {
    if (mtp_logits.empty())
        throw std::runtime_error("mtp_loss: empty mtp_logits (no heads to score)");
    int64_t B = labels.dim(0), S = labels.dim(1);
    if (B <= 0 || S <= 0)
        throw std::runtime_error("mtp_loss: empty labels (no valid tokens)");
    const float * ld = labels.data<float>();
    double weighted_sum = 0.0;
    int64_t total_valid = 0;
    for (size_t h = 0; h < mtp_logits.size(); h++) {
        int64_t k = (int64_t) (h + 1);  // head h predicts k steps ahead
        int64_t valid = S - k;          // positions [0, valid) valid; tail [S-k, S) masked
        if (valid <= 0)
            continue;          // fully-masked head: no valid positions
        int64_t rows = B * S;  // mtp_forward emits one row per (b, s)
        int64_t C = mtp_logits[h].numel() / rows;
        // Gather contiguous valid-only tensors (invalid tails are interleaved
        // per batch row, so a flat prefix slice would be wrong for B > 1).
        Tensor vlogits(Shape{ B * valid, C }, DType::F32);
        Tensor vlabels(Shape{ B * valid }, DType::F32);
        float * vl = vlogits.data<float>();
        float * vs = vlabels.data<float>();
        const float * hl = mtp_logits[h].data<float>();
        for (int64_t b = 0; b < B; b++) {
            for (int64_t s = 0; s < valid; s++) {
                vs[b * valid + s] = ld[b * S + s + k];
                std::memcpy(vl + (b * valid + s) * C, hl + (b * S + s) * C, (size_t) C * sizeof(float));
            }
        }
        Tensor ce = AutogradEngine::cross_entropy_op(vlogits, vlabels);
        float ce_val = *(const float *) ce.data();
        weighted_sum += (double) ce_val * (double) (B * valid);
        total_valid += B * valid;
    }
    if (total_valid == 0)
        throw std::runtime_error("mtp_loss: no valid tokens (sequence too short for all heads)");
    return (float) (weighted_sum / (double) total_valid);
}

}  // namespace quant
