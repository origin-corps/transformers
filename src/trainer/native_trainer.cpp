#include "quant/native_trainer.h"
#include "quant/qckpt_format.h"
#include "quant/tensor.h"
#include "quant/optimizer.h"
#include "quant/autograd.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <memory>

namespace quant {
namespace native {

NativeQuantTrainer::NativeQuantTrainer(DenseModel* model, const NativeTrainConfig& cfg)
    : model_(model), cfg_(cfg) {
    quant::collect_dense_params(model_, model_params_);
    total_params_ = 0;
    for (auto* p : model_params_) total_params_ += (size_t)p->numel();

    auto& engine = AutogradEngine::instance();
    for (auto* p : model_params_) {
        p->requires_grad(true);
        engine.register_parameter(p);
    }

    weight_store_ = std::make_unique<NativeQWeightStore>(total_params_, cfg_.block_size);
    grad_buffer_ = std::make_unique<float[]>(total_params_);
    sensitivity_ = std::make_unique<float[]>(total_params_);
    temp_weight_buffer_ = std::make_unique<float[]>(total_params_);
    std::memset(grad_buffer_.get(), 0, total_params_ * sizeof(float));
    std::memset(sensitivity_.get(), 0, total_params_ * sizeof(float));
    std::memset(temp_weight_buffer_.get(), 0, total_params_ * sizeof(float));
    size_t num_blocks = weight_store_->num_blocks();
    scale_m_ = std::make_unique<float[]>(num_blocks);
    scale_v_ = std::make_unique<float[]>(num_blocks);
    std::memset(scale_m_.get(), 0, num_blocks * sizeof(float));
    std::memset(scale_v_.get(), 0, num_blocks * sizeof(float));
    sens_step_ = 0;
    step_ = 0;
    best_eval_loss_ = 1e30;
}

void NativeQuantTrainer::push_weights_to_model() {
    weight_store_->dequantize(temp_weight_buffer_.get());
    size_t offset = 0;
    for (auto* p : model_params_) {
        size_t n = (size_t)p->numel();
        std::memcpy(p->data<float>(), temp_weight_buffer_.get() + offset, n * sizeof(float));
        offset += n;
    }
}

void NativeQuantTrainer::pull_gradients_from_model() {
    size_t offset = 0;
    for (auto* p : model_params_) {
        size_t n = (size_t)p->numel();
        if (p->has_grad()) {
            const float* g = p->grad().data<float>();
            for (size_t i = 0; i < n; i++) {
                grad_buffer_[offset + i] += g[i];
            }
        }
        offset += n;
    }
}

void NativeQuantTrainer::update_sensitivity() {
    float alpha = 2.0f / (float)(cfg_.sens_window + 1);
    for (size_t i = 0; i < total_params_; i++) {
        float g_abs = std::abs(grad_buffer_[i]);
        sensitivity_[i] = (1.0f - alpha) * sensitivity_[i] + alpha * g_abs;
        if (sensitivity_[i] < 1e-12f) sensitivity_[i] = 1e-12f;
    }
    sens_step_++;
}

void NativeQuantTrainer::allocate_formats() {
    weight_store_->reallocate_by_sensitivity(sensitivity_.get(),
                                              cfg_.frac_quant8,
                                              cfg_.frac_quant);
    weight_store_->dequantize(temp_weight_buffer_.get());
    weight_store_->convert_from_fp32(temp_weight_buffer_.get());
}

void NativeQuantTrainer::apply_two_timescale_sgd() {
    float lr_s = cfg_.lr_scale;
    float lr_w = cfg_.lr_weight;
    if (cfg_.lr_decay > 0.0f) {
        lr_s *= (1.0f / (1.0f + cfg_.lr_decay * (float)step_));
        lr_w *= (1.0f / (1.0f + cfg_.lr_decay * (float)step_));
    }
    size_t num_blocks = weight_store_->num_blocks();
    // Adam step for each block's scale
    for (size_t b = 0; b < num_blocks; b++) {
        size_t start = b * cfg_.block_size;
        size_t end = std::min(total_params_, start + cfg_.block_size);
        float grad_scale_sum = 0.0f;
        for (size_t i = start; i < end; i++) {
            float cv;
            NativeFormat fmt = weight_store_->get_format(i);
            uint8_t idx = weight_store_->get_index(i);
            switch (fmt) {
                case NativeFormat::Q1: cv = quant1_value(idx); break;
                case NativeFormat::Q4:    cv = NativeQWeightStore::global_quant4_codebook().centroid(idx); break;
                case NativeFormat::Q8:    cv = NativeQWeightStore::global_codebook().centroid(idx); break;
                default: cv = 0.0f;
            }
            grad_scale_sum += grad_buffer_[i] * cv;
        }
        float m = scale_m_[b];
        float v = scale_v_[b];
        m = cfg_.beta1 * m + (1.0f - cfg_.beta1) * grad_scale_sum;
        v = cfg_.beta2 * v + (1.0f - cfg_.beta2) * grad_scale_sum * grad_scale_sum;
        scale_m_[b] = m;
        scale_v_[b] = v;
        float m_hat = m / (1.0f - std::pow(cfg_.beta1, (float)step_ + 1));
        float v_hat = v / (1.0f - std::pow(cfg_.beta2, (float)step_ + 1));
        float lr_adjusted = lr_s / (float)cfg_.block_size;
        float update_s = -lr_adjusted * m_hat / (std::sqrt(v_hat) + cfg_.epsilon);
        update_s -= lr_adjusted * cfg_.weight_decay * weight_store_->get_scale(start);
        float new_scale = weight_store_->get_scale(start) + update_s;
        if (new_scale < 1e-10f) new_scale = 1e-10f;
        weight_store_->block_scales_data()[b] = new_scale;
    }
    // Apply index update only (Theorem 5d.3) — scale already updated via Adam above
    // Pass lr_scale=0 so apply_quant_update skips its own scale update
    weight_store_->apply_quant_update(grad_buffer_.get(), 0.0f, lr_w);
}

NativeTrainMetrics NativeQuantTrainer::train_step(const float* input, const float* target,
                                                  size_t batch_size, size_t seq_len) {
    NativeTrainMetrics metrics;
    push_weights_to_model();
    AutogradEngine::set_enabled(true);
    Tensor inp(Shape{(int64_t)batch_size, (int64_t)seq_len});
    std::memcpy(inp.data<float>(), input, (size_t)(batch_size * seq_len) * sizeof(float));
    Tensor tgt(Shape{(int64_t)batch_size, (int64_t)seq_len});
    std::memcpy(tgt.data<float>(), target, (size_t)(batch_size * seq_len) * sizeof(float));
    Tensor pos(Shape{(int64_t)batch_size, (int64_t)seq_len});
    for (int64_t i = 0; i < (int64_t)(batch_size * seq_len); i++)
        pos.data<float>()[i] = (float)(i % (int64_t)seq_len);
    Tensor logits = model_->forward(inp, pos);
    Tensor loss_t = AutogradEngine::cross_entropy_op(logits, tgt);
    // Reset parameter gradients so backward() accumulates only this step's
    // gradients (AutogradEngine::clear() preserves registered parameters).
    for (auto* p : model_params_)
        if (p->has_grad()) p->zero_grad();
    auto& engine = AutogradEngine::instance();
    engine.backward(loss_t);
    engine.clear();
    AutogradEngine::set_enabled(false);
    std::memset(grad_buffer_.get(), 0, total_params_ * sizeof(float));
    pull_gradients_from_model();
    update_sensitivity();
    apply_two_timescale_sgd();
    step_++;
    metrics.loss = *(const float*)loss_t.data();
    metrics.scale_lr = cfg_.lr_scale;
    metrics.weight_lr = cfg_.lr_weight;
    float grad_norm = 0.0f;
    for (size_t i = 0; i < total_params_; i++) grad_norm += grad_buffer_[i] * grad_buffer_[i];
    metrics.grad_norm = std::sqrt(grad_norm / (float)total_params_);
    size_t frozen = 0, quant8 = 0, quant = 0, quant1 = 0;
    double avg_s = 0.0;
    for (size_t i = 0; i < total_params_; i++) {
        NativeFormat fmt = weight_store_->get_format(i);
        if (fmt == NativeFormat::Q8) quant8++;
        else if (fmt == NativeFormat::Q1) quant1++;
        else quant++;
        float dz = dead_zone_radius(fmt, weight_store_->get_scale(i));
        if (std::abs(grad_buffer_[i]) * cfg_.lr_weight < dz) frozen++;
        avg_s += weight_store_->get_scale(i);
    }
    metrics.frozen_fraction = (double)frozen / (double)std::max((size_t)1, total_params_);
    metrics.quant8_count = quant8;
    metrics.quant1_count = quant1;
    metrics.quant_count = quant;
    metrics.avg_scale = avg_s / (double)total_params_;
    return metrics;
}

void NativeQuantTrainer::warmup_phase(const std::vector<std::vector<float>>& data) {
    if (data.empty()) return;
    std::cout << "[NativeQuant] Warmup: " << cfg_.warmup_steps << " FP32 steps\n";
    size_t offset = 0;
    for (auto* p : model_params_) {
        size_t n = (size_t)p->numel();
        std::memcpy(temp_weight_buffer_.get() + offset, p->data<float>(), n * sizeof(float));
        offset += n;
    }
    weight_store_->initialize(temp_weight_buffer_.get(), sensitivity_.get(),
                               cfg_.frac_quant8, cfg_.frac_quant);
    for (size_t step = 0; step < cfg_.warmup_steps; step++) {
        size_t idx = step % data.size();
        std::vector<float> seq = data[idx];
        if (seq.empty()) continue;
        push_weights_to_model();
        AutogradEngine::set_enabled(true);
        Tensor inp(Shape{1, (int64_t)seq.size()});
        std::memcpy(inp.data<float>(), seq.data(), seq.size() * sizeof(float));
        Tensor tgt(Shape{1, (int64_t)seq.size()});
        std::memcpy(tgt.data<float>(), seq.data(), seq.size() * sizeof(float));
        Tensor pos(Shape{1, (int64_t)seq.size()});
        for (int64_t i = 0; i < (int64_t)seq.size(); i++) pos.data<float>()[i] = (float)i;
        Tensor logits = model_->forward(inp, pos);
        Tensor loss = AutogradEngine::cross_entropy_op(logits, tgt);
        for (auto* p : model_params_)
            if (p->has_grad()) p->zero_grad();
        auto& engine = AutogradEngine::instance();
        engine.backward(loss);
        engine.clear();
        AutogradEngine::set_enabled(false);
        std::memset(grad_buffer_.get(), 0, total_params_ * sizeof(float));
        pull_gradients_from_model();
        update_sensitivity();
        push_weights_to_model();
        if ((step + 1) % 10 == 0) {
            std::cout << "  Step " << (step + 1) << "/" << cfg_.warmup_steps
                      << " loss=" << *(const float*)loss.data() << "\n";
        }
    }
    allocate_formats();
    std::cout << "[NativeQuant] CID: Q8=" << (cfg_.frac_quant8 * 100.0f)
              << "% T=" << (cfg_.frac_quant * 100.0f)
              << "% B=" << ((1.0f - cfg_.frac_quant8 - cfg_.frac_quant) * 100.0f) << "%\n";
}

void NativeQuantTrainer::train(const std::vector<std::vector<float>>& train_data,
                              const std::vector<std::vector<float>>& eval_data) {
    if (train_data.empty()) return;
    warmup_phase(train_data);
    std::cout << "\n[NativeQuant] Training (" << cfg_.max_steps << " steps)\n";
    for (size_t step = 0; step < cfg_.max_steps; step++) {
        size_t idx = step % train_data.size();
        std::vector<float> seq = train_data[idx];
        NativeTrainMetrics m = train_step(seq.data(), seq.data(), 1, seq.size());
        if ((step + 1) % cfg_.log_interval == 0) {
            std::cout << "Step " << (step + 1) << "/" << cfg_.max_steps
                      << " loss=" << m.loss
                      << " |g|=" << m.grad_norm
                      << " frozen=" << (m.frozen_fraction * 100.0f) << "%"
                      << " O8=" << m.quant8_count << " SP=" << m.quant_count
                      << " O1=" << m.quant1_count << " s=" << m.avg_scale << "\n";
        }
        if ((step + 1) % cfg_.eval_interval == 0 && !eval_data.empty()) {
            double eval_loss = evaluate(eval_data);
            std::cout << "  Eval loss=" << eval_loss;
            if (eval_loss < best_eval_loss_) { best_eval_loss_ = eval_loss; std::cout << " (best)"; }
            std::cout << "\n";
        }
        if ((step + 1) % cfg_.save_interval == 0) {
            save_checkpoint(cfg_.output_dir + "/native_quant_step_" + std::to_string(step + 1) + ".quant");
        }
    }
}

double NativeQuantTrainer::evaluate(const std::vector<std::vector<float>>& eval_data) {
    if (eval_data.empty()) return 0.0;
    push_weights_to_model();
    AutogradEngine::set_enabled(false);
    double total = 0.0;
    for (size_t ei = 0; ei < eval_data.size(); ei++) {
        std::vector<float> seq = eval_data[ei];
        if (seq.empty()) continue;
        Tensor inp(Shape{1, (int64_t)seq.size()});
        std::memcpy(inp.data<float>(), seq.data(), seq.size() * sizeof(float));
        Tensor tgt(Shape{1, (int64_t)seq.size()});
        std::memcpy(tgt.data<float>(), seq.data(), seq.size() * sizeof(float));
        Tensor pos(Shape{1, (int64_t)seq.size()});
        for (int64_t pi = 0; pi < (int64_t)seq.size(); pi++) pos.data<float>()[pi] = (float)pi;
        Tensor logits = model_->forward(inp, pos);
        Tensor loss = AutogradEngine::cross_entropy_op(logits, tgt);
        total += loss.data<float>()[0];
    }
    return total / (double)std::max((size_t)1, eval_data.size());
}

namespace {

bool ends_with_qckpt_path(const std::string& path) {
    return path.size() >= 6 && path.compare(path.size() - 6, 6, ".qckpt") == 0;
}

} // namespace

void NativeQuantTrainer::save_checkpoint(const std::string& path) {
    if (ends_with_qckpt_path(path)) {
        // .qckpt (D-63): native store sections are authoritative and
        // verbatim (trained codes, never re-quantized from an FP copy);
        // dequantized Q_32 mirror blocks under model param names come last
        // so generic .qckpt readers and DenseModel-style loads still work.
        QckptNativeStore store;
        store.total_params = total_params_;
        store.block_size = cfg_.block_size;
        store.num_blocks = weight_store_->num_blocks();
        const NativeFormat* fmts = weight_store_->formats_data();
        store.formats.assign(reinterpret_cast<const uint8_t*>(fmts),
                             reinterpret_cast<const uint8_t*>(fmts) + store.num_blocks);
        store.indices.assign(weight_store_->indices_data(),
                             weight_store_->indices_data() + total_params_);
        store.block_scales.assign(weight_store_->block_scales_data(),
                                  weight_store_->block_scales_data() + store.num_blocks);
        store.scale_m.assign(scale_m_.get(), scale_m_.get() + store.num_blocks);
        store.scale_v.assign(scale_v_.get(), scale_v_.get() + store.num_blocks);
        const float* q4 = NativeQWeightStore::global_quant4_codebook().data();
        const float* q8 = NativeQWeightStore::global_codebook().data();
        store.q4_codebook.assign(q4, q4 + 16);
        store.q8_codebook.assign(q8, q8 + 256);
        std::vector<uint8_t> store_bytes, state_bytes;
        std::string error;
        if (!qckpt_serialize_native_store(store, store_bytes, error))
            throw std::runtime_error("NativeQuantTrainer::save_checkpoint: " + error);

        QckptNativeState nstate;
        nstate.step = step_;
        nstate.sens_step = sens_step_;
        nstate.best_eval_loss = best_eval_loss_;
        const bool* frozen_src = weight_store_->frozen_data();
        nstate.frozen.assign(reinterpret_cast<const uint8_t*>(frozen_src),
                             reinterpret_cast<const uint8_t*>(frozen_src) + total_params_);
        nstate.sensitivity.assign(sensitivity_.get(), sensitivity_.get() + total_params_);
        if (!qckpt_serialize_native_state(nstate, state_bytes, error))
            throw std::runtime_error("NativeQuantTrainer::save_checkpoint: " + error);

        std::vector<std::pair<std::string, Tensor>> named;
        {
            // Dequantized mirror under native .quant tensor names (same
            // collection DenseModel::save_qckpt uses, built inline here:
            // collect_named_tensors is file-local to model.cpp).
            auto& dm = *model_;
            auto add = [&](const std::string& name, const Tensor& t) {
                if (t.numel() > 0) named.emplace_back(name, t.clone());
            };
            add("tok_embeddings.weight", dm.tok_embeddings->weight);
            for (size_t i = 0; i < dm.layers.size(); ++i) {
                auto& l = *dm.layers[i];
                const std::string p = "layers." + std::to_string(i) + ".";
                add(p + "attention_norm.weight", l.attention_norm.weight);
                add(p + "ffn_norm.weight", l.ffn_norm.weight);
                add(p + "attention.q_proj.weight", l.attention.q_proj.weight);
                if (l.attention.q_proj.bias.numel() > 0)
                    add(p + "attention.q_proj.bias", l.attention.q_proj.bias);
                add(p + "attention.k_proj.weight", l.attention.k_proj.weight);
                if (l.attention.k_proj.bias.numel() > 0)
                    add(p + "attention.k_proj.bias", l.attention.k_proj.bias);
                add(p + "attention.v_proj.weight", l.attention.v_proj.weight);
                if (l.attention.v_proj.bias.numel() > 0)
                    add(p + "attention.v_proj.bias", l.attention.v_proj.bias);
                add(p + "attention.o_proj.weight", l.attention.o_proj.weight);
                if (l.attention.o_proj.bias.numel() > 0)
                    add(p + "attention.o_proj.bias", l.attention.o_proj.bias);
                if (l.attention.q_norm)
                    add(p + "attention.q_norm.weight", l.attention.q_norm->weight);
                if (l.attention.k_norm)
                    add(p + "attention.k_norm.weight", l.attention.k_norm->weight);
                add(p + "ffn.gate_proj.weight", l.ffn.gate_proj.weight);
                add(p + "ffn.up_proj.weight", l.ffn.up_proj.weight);
                add(p + "ffn.down_proj.weight", l.ffn.down_proj.weight);
            }
            add("norm.weight", dm.norm->weight);
            add("lm_head.weight", dm.lm_head->weight);
            if (dm.lm_head->bias.numel() > 0) add("lm_head.bias", dm.lm_head->bias);
        }
        QckptHeader hdr{};
        std::memcpy(hdr.magic, "QCK1", 4);
        hdr.version = QCKPT_VERSION;
        hdr.flags = 0;
        hdr.num_tensors = static_cast<uint32_t>(named.size());
        hdr.num_sections = 3; // native.store + native.state + optimizer.adamw
        hdr.config_size = static_cast<uint32_t>(sizeof(TransformerConfig));
        QckptWriter writer(path);
        writer.write_header(hdr, reinterpret_cast<const uint8_t*>(&model_->config));
        if (!qckpt_encode_tensors_into(writer, named, Format::Q_32, error))
            throw std::runtime_error("NativeQuantTrainer::save_checkpoint: " + error);
        QckptOptimizerState ostate;
        ostate.step = step_;
        ostate.lr = cfg_.lr_scale;
        ostate.weight_decay = cfg_.weight_decay;
        {
            QckptOptimizerEntry e;
            e.name = "native.scale";
            e.m = Tensor(Shape{static_cast<int64_t>(store.num_blocks)}, DType::F32);
            e.v = Tensor(Shape{static_cast<int64_t>(store.num_blocks)}, DType::F32);
            std::memcpy(e.m.data<float>(), scale_m_.get(),
                        store.num_blocks * sizeof(float));
            std::memcpy(e.v.data<float>(), scale_v_.get(),
                        store.num_blocks * sizeof(float));
            ostate.entries.push_back(std::move(e));
        }
        std::vector<uint8_t> opt_bytes;
        if (!qckpt_serialize_optimizer(ostate, opt_bytes, error))
            throw std::runtime_error("NativeQuantTrainer::save_checkpoint: " + error);
        writer.write_sections({{"native.store", std::move(store_bytes)},
                               {"native.state", std::move(state_bytes)},
                               {"optimizer.adamw", std::move(opt_bytes)}});
        writer.close();
        return;
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) { throw std::runtime_error("Cannot write " + path); }
    uint32_t magic = 0x4F494C4E;
    uint32_t version = 1;
    f.write((const char*)&magic, 4);
    f.write((const char*)&version, 4);
    f.write((const char*)&total_params_, sizeof(total_params_));
    size_t bs = cfg_.block_size;
    f.write((const char*)&bs, sizeof(bs));
    size_t nb = weight_store_->num_blocks();
    f.write((const char*)&nb, sizeof(nb));
    f.write((const char*)weight_store_->formats_data(), nb);
    f.write((const char*)weight_store_->indices_data(), total_params_);
    f.write((const char*)weight_store_->block_scales_data(), nb * sizeof(float));
    f.write((const char*)scale_m_.get(), nb * sizeof(float));
    f.write((const char*)scale_v_.get(), nb * sizeof(float));
    f.write((const char*)&step_, sizeof(step_));
    if (!f.good()) {
        f.close();
        throw std::runtime_error("Failed to write full checkpoint data to " + path);
    }
    f.close();
}

void NativeQuantTrainer::load_checkpoint(const std::string& path) {
    if (ends_with_qckpt_path(path)) {
        QckptReader reader(path);
        if (!reader.valid())
            throw std::runtime_error("NativeQuantTrainer::load_checkpoint: cannot open valid "
                                     ".qckpt: " +
                                     reader.error());
        if (!reader.verify_integrity())
            throw std::runtime_error(
                "NativeQuantTrainer::load_checkpoint: .qckpt SHA256 integrity check failed: " +
                path);
        const auto sections = reader.sections();
        std::string error;
        if (!qckpt_require_sections(
                sections, {"native.store", "native.state", "optimizer.adamw", "trainer.meta"},
                error))
            throw std::runtime_error("NativeQuantTrainer::load_checkpoint: " + error);
        const auto store_it = sections.find("native.store");
        if (store_it == sections.end())
            throw std::runtime_error(
                "NativeQuantTrainer::load_checkpoint: missing required section "
                "'native.store' in " +
                path);
        QckptNativeStore store;
        if (!qckpt_parse_native_store(store_it->second.data(), store_it->second.size(), store,
                                      error))
            throw std::runtime_error("NativeQuantTrainer::load_checkpoint: " + error);
        if (store.total_params != total_params_ || store.block_size != cfg_.block_size ||
            store.num_blocks != weight_store_->num_blocks()) {
            throw std::runtime_error(
                "NativeQuantTrainer::load_checkpoint: store geometry mismatch "
                "(file total=" +
                std::to_string(store.total_params) + " bs=" + std::to_string(store.block_size) +
                " blocks=" + std::to_string(store.num_blocks) + "; trainer total=" +
                std::to_string(total_params_) + " bs=" + std::to_string(cfg_.block_size) +
                " blocks=" + std::to_string(weight_store_->num_blocks()) + ")");
        }
        // Verbatim restore: trained codes/scales/codebooks copied as-is.
        std::memcpy(weight_store_->formats_data_mut(), store.formats.data(), store.num_blocks);
        std::memcpy(weight_store_->indices_data(), store.indices.data(), total_params_);
        std::memcpy(weight_store_->block_scales_data(), store.block_scales.data(),
                    store.num_blocks * sizeof(float));
        std::memcpy(scale_m_.get(), store.scale_m.data(), store.num_blocks * sizeof(float));
        std::memcpy(scale_v_.get(), store.scale_v.data(), store.num_blocks * sizeof(float));
        weight_store_->set_global_codebooks(store.q4_codebook.data(),
                                            store.q8_codebook.data());

        const auto state_it = sections.find("native.state");
        if (state_it == sections.end())
            throw std::runtime_error(
                "NativeQuantTrainer::load_checkpoint: missing required section "
                "'native.state' in " +
                path);
        QckptNativeState nstate;
        if (!qckpt_parse_native_state(state_it->second.data(), state_it->second.size(), nstate,
                                      error))
            throw std::runtime_error("NativeQuantTrainer::load_checkpoint: " + error);
        if (nstate.frozen.size() != total_params_ ||
            nstate.sensitivity.size() != total_params_)
            throw std::runtime_error(
                "NativeQuantTrainer::load_checkpoint: native.state size mismatch");
        std::memcpy(weight_store_->frozen_data_mut(), nstate.frozen.data(), total_params_);
        std::memcpy(sensitivity_.get(), nstate.sensitivity.data(),
                    total_params_ * sizeof(float));
        step_ = static_cast<size_t>(nstate.step);
        sens_step_ = static_cast<size_t>(nstate.sens_step);
        best_eval_loss_ = nstate.best_eval_loss;

        // adamw mirror cross-check (loud on disagreement, never silent).
        const auto opt_it = sections.find("optimizer.adamw");
        if (opt_it != sections.end()) {
            QckptOptimizerState ostate;
            if (!qckpt_parse_optimizer(opt_it->second.data(), opt_it->second.size(), ostate,
                                       error))
                throw std::runtime_error("NativeQuantTrainer::load_checkpoint: " + error);
            const bool mirror_ok =
                ostate.entries.size() == 1 && ostate.entries[0].name == "native.scale" &&
                ostate.step == nstate.step &&
                ostate.entries[0].m.data<float>() != nullptr &&
                ostate.entries[0].m.numel() == static_cast<int64_t>(store.num_blocks) &&
                std::memcmp(ostate.entries[0].m.data<float>(), store.scale_m.data(),
                            store.num_blocks * sizeof(float)) == 0;
            if (!mirror_ok) {
                throw std::runtime_error(
                    "NativeQuantTrainer::load_checkpoint: optimizer.adamw mirror disagrees "
                    "with native.store");
            }
        }
        push_weights_to_model();
        return;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { throw std::runtime_error("Cannot read " + path); }
    uint32_t magic, version;
    f.read((char*)&magic, 4); f.read((char*)&version, 4);
    if (magic != 0x4F494C4E) { throw std::runtime_error("Bad checkpoint magic in " + path); }
    size_t saved_params, bs, nb;
    f.read((char*)&saved_params, sizeof(saved_params));
    f.read((char*)&bs, sizeof(bs));
    f.read((char*)&nb, sizeof(nb));
    if (saved_params != total_params_) { throw std::runtime_error("Param count mismatch in checkpoint " + path); }
    if (bs != cfg_.block_size || nb != weight_store_->num_blocks()) {
        throw std::runtime_error("Block size or block count mismatch in checkpoint " + path);
    }
    f.read((char*)weight_store_->formats_data(), nb);
    f.read((char*)weight_store_->indices_data(), total_params_);
    f.read((char*)weight_store_->block_scales_data(), nb * sizeof(float));
    f.read((char*)scale_m_.get(), nb * sizeof(float));
    f.read((char*)scale_v_.get(), nb * sizeof(float));
    f.read((char*)&step_, sizeof(step_));
    if (!f.good()) {
        f.close();
        throw std::runtime_error("Failed to read full checkpoint data from " + path);
    }
    f.close();
}

} // namespace native
} // namespace quant
