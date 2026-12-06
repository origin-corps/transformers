// test_arch_models.cpp - mock-file verification for arch translation.
//
// Change notice: new Fusion test for the pinned upstream architecture
// wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Verifies mock
// container round-trip + hyperparameter rules; registry/base/arch
// cases are added with their waves below as they land.

#include <quant/mock_gguf.h>

#include <cmath>
#include <cstdio>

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

} // namespace

int main() {
    using namespace quant;

    // mock writer -> parser round-trip (metadata + tensor table)
    {
        MockArchSpec spec;
        spec.wire = "llama";
        const auto bytes = build_mock_llama_bytes(spec);
        const auto manifest = parse_mock_gguf(bytes);
        check(manifest.kv.count("general.architecture") == 1, "mock llama architecture kv");
        check(manifest.kv.count("llama.embedding_length") == 1, "mock llama embd kv");
        check(manifest.tensors.count("token_embd.weight") == 1, "mock llama tok_embd tensor");
        check(manifest.tensors.count("blk.0.attn_q.weight") == 1, "mock llama blk0 attn_q");
        check(manifest.tensors.count("blk.1.ffn_down.weight") == 1, "mock llama blk1 ffn_down");
        const auto dims = manifest.tensors.at("token_embd.weight");
        check(dims[0] == 32 && dims[1] == 50, "mock llama tok_embd dims survive wire round-trip");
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

    if (failures != 0) {
        std::printf("test_arch_models: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_arch_models: all checks passed\n");
    return 0;
}
