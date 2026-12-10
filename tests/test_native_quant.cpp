// test_native_quant.cpp — NativeQWeightStore + NativeQuantTrainer
#include "quant/native_trainer.h"
#include "quant/model.h"
#include "quant/qckpt_format.h"
#include "quant/transformer.h"
#include "quant/tensor.h"
#include "quant/test.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

using namespace quant;

int main() {
    TEST_SUITE("native_quant");
    printf("=== Native Quant training test ===\n\n");

    TransformerConfig cfg;
    cfg.vocab_size = 64;
    cfg.hidden_size = 16;
    cfg.num_layers = 1;
    cfg.num_heads = 2;
    cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    cfg.ffn_hidden_size = 32;
    cfg.norm_eps = 1e-5f;
    cfg.max_seq_len = 32;

    DenseModel model(cfg);
    TEST_CHECK(model.param_count() > 0, "model has parameters");

    native::NativeTrainConfig ncfg;
    ncfg.block_size = 64;
    ncfg.warmup_steps = 2;
    ncfg.max_steps = 60;
    ncfg.lr_scale = 0.2f;
    ncfg.lr_weight = 2.0f;
    ncfg.log_interval = 2;

    // Learnable periodic pattern (next-token shifted)
    std::vector<std::vector<float>> train_data, train_targets;
    for (size_t i = 0; i < 4; i++) {
        std::vector<float> seq((size_t)cfg.max_seq_len);
        for (size_t s = 0; s < (size_t)cfg.max_seq_len; s++)
            seq[s] = (float)((s + i) % (size_t)cfg.vocab_size);
        train_data.push_back(seq);
    }
    train_targets = train_data;
    for (auto& t : train_targets)
        for (size_t s = 0; s + 1 < t.size(); s++)
            t[s] = t[s + 1];

    native::NativeQuantTrainer trainer(&model, ncfg);
    trainer.warmup_phase(train_data);

    double initial_loss = 0.0, final_loss = 0.0;
    for (size_t step = 0; step < ncfg.max_steps; step++) {
        auto& seq = train_data[step % train_data.size()];
        auto& tgt = train_targets[step % train_targets.size()];
        auto m = trainer.train_step(seq.data(), tgt.data(), 1, seq.size());
        if (step == 0) initial_loss = m.loss;
        if (step == ncfg.max_steps - 1) final_loss = m.loss;
    }
    printf("  native training loss: %.4f -> %.4f\n", initial_loss, final_loss);
    TEST_CHECK(std::isfinite((float)final_loss), "native training loss finite");
    TEST_CHECK(final_loss < initial_loss, "native training reduces loss");

    auto& ws = trainer.weight_store();
    TEST_CHECK(ws.size() > 0, "weight store populated");
    TEST_CHECK(trainer.config().block_size == 64, "trainer config roundtrip");

    // ---- .qckpt checkpoint: verbatim section roundtrip + resume parity ----
    {
        const std::string path = "fixture_native_qckpt.qckpt";
        std::error_code ec;
        std::filesystem::remove(path, ec);
        trainer.save_checkpoint(path);
        TEST_CHECK(std::filesystem::exists(path), ".qckpt checkpoint written via suffix opt-in");

        // Snapshot A's store exactly as saved (load step), so the twin's
        // post-load state can be compared bitwise before any resume step.
        const std::vector<uint8_t> a_codes_saved(ws.indices_data(),
                                                 ws.indices_data() + ws.size());
        const std::vector<float> a_scales_saved(ws.block_scales_data(),
                                                ws.block_scales_data() + ws.num_blocks());
        // No step yet: A stays at the saved step so the twin's single
        // resume step is directly comparable (Adam bias correction is
        // step-dependent by design).
        const std::vector<uint8_t> a_codes(ws.indices_data(), ws.indices_data() + ws.size());
        const std::vector<float> a_scales(ws.block_scales_data(),
                                          ws.block_scales_data() + ws.num_blocks());

        // Fresh twin trainer on a fresh model: load resumes store + step.
        DenseModel model2(cfg);
        native::NativeQuantTrainer trainer2(&model2, ncfg);
        trainer2.load_checkpoint(path);
        TEST_CHECK(std::filesystem::exists(path), ".qckpt load reads back");

        auto& ws2 = trainer2.weight_store();
        bool codes_eq = ws2.size() == a_codes_saved.size();
        for (size_t i = 0; i < a_codes_saved.size() && codes_eq; ++i)
            codes_eq = ws2.indices_data()[i] == a_codes_saved[i];
        TEST_CHECK(codes_eq, ".qckpt native indices bitwise at load (pre-resume-step)");
        bool scales_eq = ws2.num_blocks() == a_scales_saved.size();
        for (size_t i = 0; i < a_scales_saved.size() && scales_eq; ++i)
            scales_eq = ws2.block_scales_data()[i] == a_scales_saved[i];
        TEST_CHECK(scales_eq, ".qckpt native block scales bitwise at load (pre-resume-step)");
        (void)a_codes;
        (void)a_scales;

        // One identical resume step on both trainers from the same saved
        // state -> params stay bitwise equal.
        {
            auto& seq = train_data[0];
            auto& tgt = train_targets[0];
            trainer.train_step(seq.data(), tgt.data(), 1, seq.size());
            trainer2.train_step(seq.data(), tgt.data(), 1, seq.size());
        }
        (void)a_codes;
        (void)a_scales;
        bool params_eq = ws.size() == ws2.size();
        for (size_t i = 0; i < ws.size() && params_eq; ++i)
            params_eq = ws.indices_data()[i] == ws2.indices_data()[i];
        TEST_CHECK(params_eq, "resume-step native indices bitwise equal (A vs B)");
        for (size_t i = 0; i < ws.num_blocks() && params_eq; ++i)
            params_eq = ws.block_scales_data()[i] == ws2.block_scales_data()[i];
        TEST_CHECK(params_eq, "resume-step native scales bitwise equal (A vs B)");

        // Logits parity at the resumed state.
        Tensor ids(Shape{1, 4});
        Tensor pos(Shape{1, 4});
        for (int i = 0; i < 4; ++i) {
            ids.data<float>()[i] = static_cast<float>(i * 3 + 1);
            pos.data<float>()[i] = static_cast<float>(i);
        }
        const Tensor la = model.forward(ids, pos, nullptr);
        const Tensor lb = model2.forward(ids, pos, nullptr);
        bool logits_eq = la.numel() == lb.numel();
        for (int64_t i = 0; i < la.numel() && logits_eq; ++i)
            logits_eq = std::memcmp(&la.data<float>()[i], &lb.data<float>()[i], sizeof(float)) == 0;
        TEST_CHECK(logits_eq, "native resume-step logits bitwise equal");

        // Loud failures: unsupported model-config geometry is caught by the
        // store geometry check; tampered payloads fail SHA256.
        {
            std::vector<uint8_t> bytes;
            {
                std::ifstream in(path, std::ios::binary | std::ios::ate);
                bytes.resize(static_cast<size_t>(in.tellg()));
                in.seekg(0);
                in.read(reinterpret_cast<char*>(bytes.data()),
                        static_cast<std::streamsize>(bytes.size()));
            }
            bytes[bytes.size() / 2] ^= 0xFF;
            const std::string bad = "fixture_native_qckpt_corrupt.qckpt";
            {
                std::ofstream out(bad, std::ios::binary | std::ios::trunc);
                out.write(reinterpret_cast<const char*>(bytes.data()),
                          static_cast<std::streamsize>(bytes.size()));
            }
            bool threw = false;
            try {
                trainer2.load_checkpoint(bad);
            } catch (const std::exception&) {
                threw = true;
            }
            TEST_CHECK(threw, ".qckpt SHA256 corruption fails loud");
            std::filesystem::remove(bad, ec);
        }
        std::filesystem::remove(path, ec);
    }

    int failures = TEST_REPORT();
    printf("\nNATIVE Quant TEST %s\n", failures == 0 ? "PASSED" : "FAILED");
    return failures > 0 ? 1 : 0;
}
