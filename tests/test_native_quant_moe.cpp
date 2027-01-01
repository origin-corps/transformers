// test_native_quant_moe.cpp — NativeQuantMoEModel forward + training step
#include "quant/native_quant_moe.h"
#include "quant/tensor.h"
#include "quant/test.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace quant;
using namespace quant::native;

int main() {
    TEST_SUITE("native_quant_moe");
    printf("=== NativeQUANT MoE model test ===\n\n");

    NativeMoEConfig ncfg;
    ncfg.hidden_size = 32;
    ncfg.num_heads = 2;
    ncfg.ffn_hidden = 64;
    ncfg.num_layers = 1;
    ncfg.num_experts = 4;
    ncfg.top_k = 2;
    ncfg.block_size = 32;
    ncfg.vocab_size = 64;
    ncfg.max_seq_len = 32;

    NativeQuantMoEModel model(ncfg);
    TEST_CHECK(model.total_params() > 0, "model has parameters");
    model.init_from_fp32();

    // Forward on random ids
    const int64_t B = 1, S = 16;
    Tensor ids(Shape{B, S}, DType::F32);
    unsigned int seed = 11;
    for (int64_t i = 0; i < B * S; i++) {
        seed = seed * 1103515245u + 12345u;
        ids.data<float>()[i] = (float)((seed >> 16) % (size_t)ncfg.vocab_size);
    }
    Tensor logits = model.forward(ids);
    TEST_CHECK(logits.numel() == B * S * ncfg.vocab_size, "logits shape B*S*V");
    bool finite = true;
    for (int64_t i = 0; i < logits.numel(); i++)
        if (!std::isfinite(logits.data<float>()[i])) { finite = false; break; }
    TEST_CHECK(finite, "logits finite");

    // One training step with learnable periodic targets
    std::vector<float> inp(B * S), tgt(B * S);
    for (int64_t s = 0; s < S; s++) {
        inp[(size_t)s] = (float)((s + 1) % (size_t)ncfg.vocab_size);
        tgt[(size_t)s] = (float)((s + 2) % (size_t)ncfg.vocab_size);
    }
    auto freeze = model.step(inp.data(), tgt.data(), (size_t)B, (size_t)S, 0.0f, 0.0f);
    auto m0 = model.step(inp.data(), tgt.data(), (size_t)B, (size_t)S, 0.2f, 1.0f);
    auto m1 = model.step(inp.data(), tgt.data(), (size_t)B, (size_t)S, 0.2f, 1.0f);
    printf("  step loss: %.4f -> %.4f (grad_norm %.4f)\n", m0.loss, m1.loss, m1.grad_norm);
    TEST_CHECK(std::isfinite(m1.loss), "training loss finite");
    TEST_CHECK(freeze.loss == m0.loss, "zero learning rates leave the model unchanged");
    TEST_CHECK(std::isfinite(m0.grad_norm) && m0.grad_norm > 0, "native training has real gradients");
    TEST_CHECK(m1.loss < m0.loss, "a nonzero update learns from the repeated batch");

    model.print_memory_report();

    // Non-aligned tensors (including the router bias) pay for their own tails.
    ncfg.hidden_size = 128;
    ncfg.num_heads = 4;
    ncfg.ffn_hidden = 256;
    ncfg.vocab_size = 128;
    ncfg.num_experts = 76;
    ncfg.top_k = 3;
    ncfg.use_packed_ternary();
    ncfg.loop_groups = 1;
    ncfg.passes_per_group = 2;
    NativeQuantMoEModel packed(ncfg);
    packed.init_from_fp32();
    TEST_CHECK(packed.weight_bytes() * 4 <= packed.total_params(), "packed weights and scales fit 2 BPW");
    TEST_CHECK(packed.weight_bytes() >= (packed.total_params() + 4) / 5 +
               (packed.total_params() + 127) / 128 * sizeof(float), "payload includes indices and scales");
    Tensor before = packed.forward(ids);
    // An index step below every dead zone still unpacks and repacks the state.
    auto tiny = packed.step(inp.data(), tgt.data(), B, S, 0.0f, 1e-20f);
    Tensor after = packed.forward(ids);
    TEST_CHECK(std::memcmp(before.data(), after.data(), before.size_bytes()) == 0, "packed round trip preserves logits");
    auto first = packed.step(inp.data(), tgt.data(), B, S, 0.2f, 1.0f);
    auto next = packed.step(inp.data(), tgt.data(), B, S, 0, 0);
    printf("  packed top-3: loss %.7f -> %.7f, gradient norm %.7f, %zu bytes for %zu weights\n",
           first.loss, next.loss, first.grad_norm, packed.weight_bytes(), packed.total_params());
    TEST_CHECK(tiny.loss == first.loss && tiny.grad_norm == first.grad_norm, "packed replay preserves loss and gradient norm");
    TEST_CHECK(first.grad_norm > 0 && next.loss < first.loss, "packed top-3 training updates the model");
    TEST_CHECK(first.active_params < first.total_params, "inactive experts not counted as active");
    TEST_CHECK(first.layer_executions == 2, "both passes execute");
    ncfg.passes_per_group = 1;
    NativeQuantMoEModel single(ncfg);
    TEST_CHECK(single.total_params() == packed.total_params(), "passes do not clone parameters");
    ncfg.loop_groups = 2;
    bool rejected = false;
    try { NativeQuantMoEModel invalid(ncfg); } catch (const std::exception&) { rejected = true; }
    TEST_CHECK(rejected, "groups must divide the layer count");

    // Exercise the full group schedule at reduced width, not flagship scale.
    ncfg.hidden_size = 16;
    ncfg.num_heads = 2;
    ncfg.ffn_hidden = 32;
    ncfg.num_layers = 128;
    ncfg.loop_groups = 8;
    ncfg.passes_per_group = 2;
    NativeQuantMoEModel looped(ncfg);
    auto stats = looped.step(inp.data(), tgt.data(), 1, 8, 0.01f, 0.05f);
    TEST_CHECK(stats.layer_executions == 256, "each of eight groups of sixteen layers runs twice");
    TEST_CHECK(stats.grad_norm > 0 && std::isfinite(stats.loss), "full group schedule backpropagates");
    TEST_CHECK(looped.weight_bytes() * 4 <= stats.total_params, "looped weight payload stays under two BPW");

    int failures = TEST_REPORT();
    printf("\nNATIVE Quant MOE TEST %s\n", failures == 0 ? "PASSED" : "FAILED");
    return failures > 0 ? 1 : 0;
}
