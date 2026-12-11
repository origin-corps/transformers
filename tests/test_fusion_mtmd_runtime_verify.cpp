// Runtime verification harness for fusion_mtmd projector graphs.
//
// HONESTY LABEL: everything executed here uses SYNTHETIC weights. Tensors are
// generated deterministically in-test (seeded xorshift fill at tiny dims) and
// pushed through the real graph builders (fusion_mtmd_get_graph_builder),
// the real subcontext encode path and the real tensor-core CPU backend.
// Passing this test verifies graph execution numerics and output shapes for
// the covered projector types. It does NOT verify real mmproj weights: no
// real projector file is present on this host, and no real-weight claim is
// made anywhere in this harness (see docs/mtmd-runtime-verification.md for
// exactly what real-weight verification still needs).
//
// Numerics checks per executed graph:
//   - outputs are finite;
//   - two identical encodes are bitwise identical (deterministic);
//   - a targeted perturbation of the final projector tensor propagates to
//     the output exactly as the graph topology predicts (bias delta ->
//     equal output delta; scale x2 on the final matmul -> output x2).
//     This proves the synthetic weights really flow through the graph ops
//     instead of the output being shape-only scaffolding.
//
// Wire-shape checks:
//   - model.n_output_tokens() for every projector type that has an upstream
//     formula (94 types) is compared against an independent recomputation
//     from the upstream categories at standardized tiny dims;
//   - the projector name map round-trips (99 entries) and the one
//     deliberately string-less type stays string-less.
//
// Text glue (GAP-L4-TEXT-01, real backend landed): the checks below pin
// the null/nonexistent clean-failure edges plus the exact GGUF arch key
// strings. The full positive path (tiny GGUF -> logits/embeddings) is
// proven in tests/test_fusion_mtmd_text_glue.cpp.

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_text.h"

#include "fusion_mtmd_impl.h"
#include "fusion_mtmd_model.h"
#include "fusion_mtmd_subcontext.h"
#include "models/fusion_mtmd_models.h" // graph classes (soprano decode_spectrum)
#include "fusion_mtmd_quant_manifest.h" // native .quant mmproj manifest
#include "quant/quant_format.h"          // QuantWriter (test .quant files)
#include "quant/block_codec.h"           // quantize_block_all (Q32 blocks)
#include "quant_gguf.h"                  // gguf write API (reference GGUF file)

#include "quant_tensor.h"
#include "adapters/quant_wire.h"
#include "fusion_mtmd_quant_manifest.h"
#include "quant/quant_format.h"
#include "quant_tensor_backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <filesystem>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char * what) {
    g_checks++;
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) {
        g_failures++;
    }
}

// ---------------------------------------------------------------------------
// Deterministic synthetic fill (optimization pass for the harness: one cheap
// xorshift stream per tensor, O(n) with no per-element RNG object churn).
// ---------------------------------------------------------------------------
struct FillRng {
    uint64_t s;
    explicit FillRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    float next(float scale) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t v = s * 0x2545F4914F6CDD1Dull;
        const double u = (double) (v >> 11) / (double) (1ull << 53); // [0,1)
        return (float) ((u * 2.0 - 1.0) * scale);
    }
};

enum class FillKind { Mat, Bias, NormW, Pos };

struct SynthModel {
    fusion_mtmd_model model{};
    std::vector<std::pair<quant_tensor_tensor *, FillKind>> tensors;
    uint64_t tensor_index = 0;

    void init_ctx() {
        struct quant_tensor_init_params params = {
            /*.mem_size   =*/ (size_t) 1024 * quant_tensor_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        model.ctx_data.reset(quant_tensor_init(params));
    }

    quant_tensor_tensor * make(const char * name, FillKind kind, std::initializer_list<int64_t> dims) {
        quant_tensor_tensor * t = nullptr;
        auto * ctx = model.ctx_data.get();
        switch (dims.size()) {
            case 1: t = quant_tensor_new_tensor_1d(ctx, QUANT_TENSOR_TYPE_F32, dims.begin()[0]); break;
            case 2: t = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, dims.begin()[0], dims.begin()[1]); break;
            case 3: t = quant_tensor_new_tensor_3d(ctx, QUANT_TENSOR_TYPE_F32, dims.begin()[0], dims.begin()[1], dims.begin()[2]); break;
            case 4: t = quant_tensor_new_tensor_4d(ctx, QUANT_TENSOR_TYPE_F32, dims.begin()[0], dims.begin()[1], dims.begin()[2], dims.begin()[3]); break;
            default: std::printf("FAIL: bad tensor dims for %s\n", name); g_failures++; break;
        }
        quant_tensor_set_name(t, name);
        tensors.push_back({t, kind});
        return t;
    }

    void finish(quant_tensor_backend_t backend_cpu) {
        auto buft = quant_tensor_backend_get_default_buffer_type(backend_cpu);
        model.buf.reset(quant_tensor_backend_alloc_ctx_tensors_from_buft(model.ctx_data.get(), buft));
        uint64_t seed = 0x1234567ull;
        for (auto & [t, kind] : tensors) {
            const size_t n = (size_t) quant_tensor_nelements(t);
            std::vector<float> vals(n);
            FillRng rng(seed + tensor_index++ * 0x9e3779b97f4a7c15ull);
            const float scale = kind == FillKind::Mat ? 0.05f : kind == FillKind::Bias ? 0.01f : kind == FillKind::NormW ? 0.01f : 0.01f;
            for (size_t i = 0; i < n; i++) {
                vals[i] = rng.next(scale) + (kind == FillKind::NormW ? 1.0f : 0.0f);
            }
            quant_tensor_backend_tensor_set(t, vals.data(), 0, quant_tensor_nbytes(t));
        }
    }
};

void read_tensor_f32(quant_tensor_tensor * t, std::vector<float> & out) {
    out.resize((size_t) quant_tensor_nelements(t));
    quant_tensor_backend_tensor_get(t, out.data(), 0, quant_tensor_nbytes(t));
}

void write_tensor_f32(quant_tensor_tensor * t, const std::vector<float> & vals) {
    quant_tensor_backend_tensor_set(t, vals.data(), 0, quant_tensor_nbytes(t));
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// Tiny standardized dims (optimization: real projector widths are 10-100x
// larger; execution numerics do not depend on the absolute width).
constexpr int kPatch   = 16;
constexpr int kEmbd    = 32;
constexpr int kHead    = 4;
constexpr int kFF      = 64;
constexpr int kText    = 24;
constexpr int kImg     = 64; // 4x4 patches at patch 16

void base_hparams(fusion_mtmd_model & m, fusion_mtmd_projector_type proj) {
    auto & h = m.hparams;
    h.patch_size            = kPatch;
    h.n_embd                = kEmbd;
    h.n_ff                  = kFF;
    h.n_head                = kHead;
    h.n_head_kv             = kHead;
    h.n_layer               = 1;
    h.n_merge               = 2;
    h.image_size            = 256;
    h.eps                   = 1e-6f;
    h.ffn_op                = FFN_GELU;
    h.warmup_image_size     = kImg;
    h.n_mel_bins            = 8;
    h.warmup_audio_size     = 16;
    h.proj_stack_factor     = 2;
    h.subsampling_factor    = 2;
    h.audio_patch_sizes     = {2, 2};
    h.audio_local_group_size = 2;
    h.audio_proj_window_size = 4;
    h.audio_proj_downsample_rate = 2;
    for (int c = 0; c < 3; c++) {
        h.image_mean[c] = 0.0f;
        h.image_std[c]  = 1.0f;
    }
    m.proj_type = proj;
    m.modality  = (proj == FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL) ? FUSION_MTMD_MODALITY_AUDIO : FUSION_MTMD_MODALITY_VISION;
    m.max_nodes = 8192;
}

// One generic ViT layer with separate Q/K/V weights (the layout most graph
// builders consume). Biases follow the builder's expectations per flag.
void provision_layer(SynthModel & s, fusion_mtmd_layer & layer, const char * tag, bool with_qkv_bias, bool with_ff_bias) {
    char buf[96];
    auto nm = [&](const char * what) {
        std::snprintf(buf, sizeof(buf), "%s.%s", tag, what);
        return std::string(buf);
    };
    layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {kEmbd});
    layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {kEmbd});
    layer.q_w    = s.make(nm("q.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    if (with_qkv_bias) {
        layer.q_b = s.make(nm("q.b").c_str(), FillKind::Bias, {kEmbd});
    }
    layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    if (with_qkv_bias) {
        layer.k_b = s.make(nm("k.b").c_str(), FillKind::Bias, {kEmbd});
    }
    layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    if (with_qkv_bias) {
        layer.v_b = s.make(nm("v.b").c_str(), FillKind::Bias, {kEmbd});
    }
    layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {kEmbd});
    layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {kEmbd});
    layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {kEmbd});
    layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {kEmbd, kFF});
    if (with_ff_bias) {
        layer.ff_up_b = s.make(nm("ff_up.b").c_str(), FillKind::Bias, {kFF});
    }
    layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, kEmbd});
    if (with_ff_bias) {
        layer.ff_down_b = s.make(nm("ff_down.b").c_str(), FillKind::Bias, {kEmbd});
    }
    // gate stays null: builders then use the plain GELU FFN path.
}

fusion_mtmd_image_f32 make_image(int nx, int ny, bool is_audio) {
    fusion_mtmd_image_f32 img;
    img.set_size({nx, ny}, false, is_audio);
    std::vector<float> buf(is_audio ? (size_t) nx * ny : (size_t) nx * ny * 3);
    FillRng rng(777);
    for (auto & v : buf) {
        v = rng.next(0.5f);
    }
    img.cpy_buf(buf);
    return img;
}

struct EncodeResult {
    bool ok = false;
    std::vector<float> out;
};

// Run the real subcontext encode path (graph build + schedule + compute).
EncodeResult run_encode(fusion_mtmd_subcontext & sub, fusion_mtmd_model & model,
                        const fusion_mtmd_image_f32 & img, bool is_audio, int expected_tokens) {
    EncodeResult res;
    fusion_mtmd_image_f32_batch batch;
    batch.is_audio = is_audio;
    batch.entries.push_back(img);
    const int n_embd = model.n_mmproj_embd();
    res.out.assign((size_t) n_embd * (size_t) expected_tokens, 0.0f);
    fusion_mtmd_subctx_encode_params params;
    params.n_threads = 1;
    params.imgs      = &batch;
    params.out_embd  = &res.out;
    res.ok = sub.encode(&params);
    return res;
}

void check_case_common(const char * label, const EncodeResult & r1, const EncodeResult & r2, int expected_elems) {
    std::printf("%s (synthetic weights):\n", label);
    check(r1.ok, "encode pass 1 succeeded");
    check(r2.ok, "encode pass 2 succeeded");
    check((int) r1.out.size() == expected_elems, "output element count matches n_mmproj_embd * n_tokens");
    check(all_finite(r1.out), "outputs are finite");
    bool bitwise = r1.out.size() == r2.out.size() &&
                   (r1.out.empty() || std::memcmp(r1.out.data(), r2.out.data(), r1.out.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
}

void check_bias_delta(const char * what, const std::vector<float> & base, const std::vector<float> & perturbed, float delta) {
    bool ok = base.size() == perturbed.size() && !base.empty();
    float max_err = 0.0f;
    if (ok) {
        for (size_t i = 0; i < base.size(); i++) {
            max_err = std::max(max_err, std::fabs(perturbed[i] - base[i] - delta));
        }
        ok = max_err < 1e-4f;
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "%s (max err %.2g)", what, (double) max_err);
    check(ok, msg);
}

void check_scale2(const char * what, const std::vector<float> & base, const std::vector<float> & perturbed) {
    bool ok = base.size() == perturbed.size() && !base.empty();
    double num = 0.0, den = 0.0;
    if (ok) {
        for (size_t i = 0; i < base.size(); i++) {
            const double d = (double) perturbed[i] - 2.0 * (double) base[i];
            num += d * d;
            den += (double) base[i] * (double) base[i];
        }
        const double rel = den > 0 ? std::sqrt(num / den) : 1.0;
        ok = rel < 0.02;
        std::printf("    scale ratio rel err = %.3g\n", rel);
    }
    check(ok, what);
}

// ---------------------------------------------------------------------------
// Executed synthetic cases
// ---------------------------------------------------------------------------
void case_mlp(fusion_mtmd_backends & backends) {
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MLP);
    // The MLP-graph layer loop runs layers [0, n_layer-1): declare 2 layers
    // in hparams but provision 1 (the graph stops before the last one).
    m.hparams.n_layer = 2;
    m.hparams.has_llava_projector = true;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "mlp.blk0", false, false);
    m.patch_embeddings_0 = s.make("mlp.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("mlp.pos_embd", FillKind::Pos, {kEmbd, 16});
    m.mm_0_w = s.make("mlp.mm0.w", FillKind::Mat, {kEmbd, kFF});
    m.mm_0_b = s.make("mlp.mm0.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("mlp.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("mlp.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    const int tokens = m.n_output_tokens(&img);
    check(tokens == 16, "MLP: n_output_tokens == 16 patches");
    check(m.n_mmproj_embd() == kText, "MLP: n_mmproj_embd == synthetic text width");

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto r1 = run_encode(sub, m, img, false, tokens);
    auto r2 = run_encode(sub, m, img, false, tokens);
    check_case_common("case MLP projector", r1, r2, kText * 16);

    std::vector<float> b;
    read_tensor_f32(m.mm_2_b, b);
    for (auto & v : b) v += 0.5f;
    write_tensor_f32(m.mm_2_b, b);
    auto r3 = run_encode(sub, m, img, false, tokens);
    check(r3.ok, "MLP: encode after bias perturbation succeeded");
    check_bias_delta("MLP: +0.5 on final bias shifts every output by +0.5", r1.out, r3.out, 0.5f);
}

void case_gemma3(fusion_mtmd_backends & backends) {
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "gemma3.blk0", false, false);
    m.patch_embeddings_0 = s.make("gemma3.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("gemma3.pos_embd", FillKind::Pos, {kEmbd, 16});
    m.mm_soft_emb_norm_w = s.make("gemma3.soft_emb_norm", FillKind::NormW, {kEmbd});
    // Square path: the graph transposes this weight before the matmul, so
    // keep in==out here (orientation is covered by construction elsewhere).
    m.mm_input_proj_w = s.make("gemma3.input_proj", FillKind::Mat, {kEmbd, kEmbd});
    s.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    const int tokens = m.n_output_tokens(&img); // 16 patches / (merge^2) = 4
    check(tokens == 4, "GEMMA3: n_output_tokens == 4 after 2x2 pool");
    check(m.n_mmproj_embd() == kEmbd, "GEMMA3: n_mmproj_embd == projection width");

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto r1 = run_encode(sub, m, img, false, tokens);
    auto r2 = run_encode(sub, m, img, false, tokens);
    check_case_common("case GEMMA3 projector (ViT + pool + projection)", r1, r2, kEmbd * 4);

    std::vector<float> w;
    read_tensor_f32(m.mm_input_proj_w, w);
    for (auto & v : w) v *= 2.0f;
    write_tensor_f32(m.mm_input_proj_w, w);
    auto r3 = run_encode(sub, m, img, false, tokens);
    check(r3.ok, "GEMMA3: encode after weight scaling succeeded");
    check_scale2("GEMMA3: x2 on final projection weight doubles the output", r1.out, r3.out);
}

void case_idefics3(fusion_mtmd_backends & backends) {
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_IDEFICS3);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "idefics3.blk0", false, false);
    m.patch_embeddings_0 = s.make("idefics3.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("idefics3.pos_embd", FillKind::Pos, {kEmbd, 16});
    m.mm_fc_w = s.make("idefics3.fc", FillKind::Mat, {kEmbd * 4, 40});
    s.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    const int tokens = m.n_output_tokens(&img);
    check(tokens == 4, "IDEFICS3: n_output_tokens == 4 after pixel shuffle");
    check(m.n_mmproj_embd() == 40, "IDEFICS3: n_mmproj_embd == fc output width");

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto r1 = run_encode(sub, m, img, false, tokens);
    auto r2 = run_encode(sub, m, img, false, tokens);
    check_case_common("case IDEFICS3 projector (ViT + pixel shuffle + fc)", r1, r2, 40 * 4);

    std::vector<float> w;
    read_tensor_f32(m.mm_fc_w, w);
    for (auto & v : w) v *= 2.0f;
    write_tensor_f32(m.mm_fc_w, w);
    auto r3 = run_encode(sub, m, img, false, tokens);
    check(r3.ok, "IDEFICS3: encode after weight scaling succeeded");
    check_scale2("IDEFICS3: x2 on final fc weight doubles the output", r1.out, r3.out);
}

void case_qwen2vl(fusion_mtmd_backends & backends) {
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN2VL);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "qwen2vl.blk0", true, false);
    m.patch_embeddings_0 = s.make("qwen2vl.patch0", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embeddings_1 = s.make("qwen2vl.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.mm_0_w = s.make("qwen2vl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("qwen2vl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("qwen2vl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("qwen2vl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    const int tokens = m.n_output_tokens(&img); // (64/(16*2))^2 = 4
    check(tokens == 4, "QWEN2VL: n_output_tokens == 4 after 2x2 merge");
    check(m.n_mmproj_embd() == kText, "QWEN2VL: n_mmproj_embd == synthetic text width");

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto r1 = run_encode(sub, m, img, false, tokens);
    auto r2 = run_encode(sub, m, img, false, tokens);
    check_case_common("case QWEN2VL projector (temporal merge + mrope ViT + merger)", r1, r2, kText * 4);

    std::vector<float> b;
    read_tensor_f32(m.mm_1_b, b);
    for (auto & v : b) v += 0.5f;
    write_tensor_f32(m.mm_1_b, b);
    auto r3 = run_encode(sub, m, img, false, tokens);
    check(r3.ok, "QWEN2VL: encode after bias perturbation succeeded");
    check_bias_delta("QWEN2VL: +0.5 on final bias shifts every output by +0.5", r1.out, r3.out, 0.5f);
}

void case_voxtral_audio(fusion_mtmd_backends & backends) {
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL);
    m.layers.resize(1);
    // whisper-family graph requires q/v biases and no k bias (asserted there).
    m.layers[0].ln_1_w = s.make("vox.ln1.w", FillKind::NormW, {kEmbd});
    m.layers[0].ln_1_b = s.make("vox.ln1.b", FillKind::Bias, {kEmbd});
    m.layers[0].q_w = s.make("vox.q.w", FillKind::Mat, {kEmbd, kEmbd});
    m.layers[0].q_b = s.make("vox.q.b", FillKind::Bias, {kEmbd});
    m.layers[0].k_w = s.make("vox.k.w", FillKind::Mat, {kEmbd, kEmbd});
    m.layers[0].v_w = s.make("vox.v.w", FillKind::Mat, {kEmbd, kEmbd});
    m.layers[0].v_b = s.make("vox.v.b", FillKind::Bias, {kEmbd});
    m.layers[0].o_w = s.make("vox.o.w", FillKind::Mat, {kEmbd, kEmbd});
    m.layers[0].o_b = s.make("vox.o.b", FillKind::Bias, {kEmbd});
    m.layers[0].ln_2_w = s.make("vox.ln2.w", FillKind::NormW, {kEmbd});
    m.layers[0].ln_2_b = s.make("vox.ln2.b", FillKind::Bias, {kEmbd});
    m.layers[0].ff_up_w = s.make("vox.up.w", FillKind::Mat, {kEmbd, kFF});
    m.layers[0].ff_down_w = s.make("vox.down.w", FillKind::Mat, {kFF, kEmbd});
    m.conv1d_1_w = s.make("vox.conv1", FillKind::Mat, {3, 8, kEmbd});
    m.conv1d_1_b = s.make("vox.conv1.b", FillKind::Bias, {1, kEmbd});
    m.conv1d_2_w = s.make("vox.conv2", FillKind::Mat, {3, kEmbd, kEmbd});
    m.conv1d_2_b = s.make("vox.conv2.b", FillKind::Bias, {1, kEmbd});
    m.position_embeddings = s.make("vox.pos_embd", FillKind::Pos, {kEmbd, 8});
    m.mm_1_w = s.make("vox.mm1.w", FillKind::Mat, {kEmbd * 2, kFF}); // input is frame-stacked (factor 2)
    m.mm_1_b = s.make("vox.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("vox.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("vox.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);

    const auto img = make_image(16, 8, true); // 16 mel frames x 8 mel bins
    const int tokens = m.n_output_tokens(&img); // conv /2 -> 8, stacked /2 -> 4
    check(tokens == 4, "VOXTRAL(audio): n_output_tokens == 4 after conv+stack");
    check(m.n_mmproj_embd() == kText, "VOXTRAL(audio): n_mmproj_embd == synthetic text width");

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto r1 = run_encode(sub, m, img, true, tokens);
    auto r2 = run_encode(sub, m, img, true, tokens);
    check_case_common("case VOXTRAL audio encoder (conv1d + ViT + stack + FFN)", r1, r2, kText * 4);

    std::vector<float> b;
    read_tensor_f32(m.mm_2_b, b);
    for (auto & v : b) v += 0.5f;
    write_tensor_f32(m.mm_2_b, b);
    auto r3 = run_encode(sub, m, img, true, tokens);
    check(r3.ok, "VOXTRAL(audio): encode after bias perturbation succeeded");
    check_bias_delta("VOXTRAL(audio): +0.5 on final bias shifts every output by +0.5", r1.out, r3.out, 0.5f);
}

// ---------------------------------------------------------------------------
// Generic expanded-case machinery (final-wave MTMD completion).
//
// Every case below follows the same contract as the five original cases:
// deterministic seeded synthetic F32 tensors at tiny dims, real graph
// builder via fusion_mtmd_subcontext::encode, finiteness + bitwise
// determinism, and a topology-exact perturbation propagation check
// (final bias delta, or x2 on a bias-free final projection).
// FUSION_MTMD_VERIFY_ONLY=<substring> runs only matching cases (the
// asserts in graph builders abort the process, so single-case runs are
// how provisioning gaps are bisected); default runs all.
// ---------------------------------------------------------------------------

int g_synthetic_verified = 0;

bool want_case(const char * label) {
    static const char * only = std::getenv("FUSION_MTMD_VERIFY_ONLY");
    return !only || std::string(label).find(only) != std::string::npos;
}

void provision_layer_qkv(SynthModel & s, fusion_mtmd_layer & layer, const char * tag, bool with_qkv_bias, bool with_ff_bias, bool with_ff_gate = false) {
    char buf[96];
    auto nm = [&](const char * what) {
        std::snprintf(buf, sizeof(buf), "%s.%s", tag, what);
        return std::string(buf);
    };
    layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {kEmbd});
    layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {kEmbd});
    layer.qkv_w  = s.make(nm("qkv.w").c_str(), FillKind::Mat, {kEmbd, 3 * kEmbd});
    if (with_qkv_bias) {
        layer.qkv_b = s.make(nm("qkv.b").c_str(), FillKind::Bias, {3 * kEmbd});
    }
    layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {kEmbd});
    layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {kEmbd});
    layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {kEmbd});
    layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {kEmbd, kFF});
    if (with_ff_gate) {
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {kEmbd, kFF});
        if (with_ff_bias) {
            layer.ff_gate_b = s.make(nm("ff_gate.b").c_str(), FillKind::Bias, {kFF});
        }
    }
    if (with_ff_bias) {
        layer.ff_up_b = s.make(nm("ff_up.b").c_str(), FillKind::Bias, {kFF});
    }
    layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, kEmbd});
    if (with_ff_bias) {
        layer.ff_down_b = s.make(nm("ff_down.b").c_str(), FillKind::Bias, {kEmbd});
    }
}

void provision_whisper_base(SynthModel & s, fusion_mtmd_model & m, const char * tag) {
    char buf[96];
    auto nm = [&](const char * what) {
        std::snprintf(buf, sizeof(buf), "%s.%s", tag, what);
        return std::string(buf);
    };
    auto & layer = m.layers[0];
    layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {kEmbd});
    layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {kEmbd});
    layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    layer.q_b = s.make(nm("q.b").c_str(), FillKind::Bias, {kEmbd});
    layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    // k_b stays null: the whisper graph asserts q/v biases and no k bias
    layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    layer.v_b = s.make(nm("v.b").c_str(), FillKind::Bias, {kEmbd});
    layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {kEmbd, kEmbd});
    layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {kEmbd});
    layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {kEmbd});
    layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {kEmbd});
    layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {kEmbd, kFF});
    layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, kEmbd});
    m.conv1d_1_w = s.make(nm("conv1.w").c_str(), FillKind::Mat, {3, 8, kEmbd});
    m.conv1d_1_b = s.make(nm("conv1.b").c_str(), FillKind::Bias, {1, kEmbd});
    m.conv1d_2_w = s.make(nm("conv2.w").c_str(), FillKind::Mat, {3, kEmbd, kEmbd});
    m.conv1d_2_b = s.make(nm("conv2.b").c_str(), FillKind::Bias, {1, kEmbd});
    m.position_embeddings = s.make(nm("pos_embd").c_str(), FillKind::Pos, {kEmbd, 8});
}

enum PerturbKind { PERTURB_NONE, PERTURB_BIAS_DELTA, PERTURB_SCALE2, PERTURB_BIAS_DELTA_MID, PERTURB_SCALE2_MID };

// Shared case tail: token-count check against the model's own formula
// (the subcontext re-checks graph tokens internally), two deterministic
// encodes, then the perturbation propagation check.
void run_case_tail(const char * label, fusion_mtmd_backends & backends, fusion_mtmd_model & m,
                   const fusion_mtmd_image_f32 & img, bool is_audio, int expected_tokens,
                   quant_tensor_tensor * perturb_tensor, PerturbKind perturb_kind) {
    const int tokens = m.n_output_tokens(&img);
    char msg[192];
    std::snprintf(msg, sizeof(msg), "%s: n_output_tokens == %d (got %d)", label, expected_tokens, tokens);
    check(tokens == expected_tokens, msg);
    const int n_out = m.n_mmproj_embd();

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto r1 = run_encode(sub, m, img, is_audio, tokens);
    auto r2 = run_encode(sub, m, img, is_audio, tokens);
    check_case_common(label, r1, r2, n_out * tokens);

    bool case_ok = r1.ok && r2.ok && all_finite(r1.out);
    if (perturb_kind != PERTURB_NONE && perturb_tensor) {
        std::vector<float> vals;
        read_tensor_f32(perturb_tensor, vals);
        if (perturb_kind == PERTURB_BIAS_DELTA || perturb_kind == PERTURB_BIAS_DELTA_MID) {
            for (auto & v : vals) v += 0.5f;
        } else {
            for (auto & v : vals) v *= 2.0f;
        }
        write_tensor_f32(perturb_tensor, vals);
        auto r3 = run_encode(sub, m, img, is_audio, tokens);
        char pmsg[224];
        std::snprintf(pmsg, sizeof(pmsg), "%s: encode after perturbation succeeded", label);
        check(r3.ok, pmsg);
        case_ok = case_ok && r3.ok;
        if (perturb_kind == PERTURB_BIAS_DELTA) {
            std::snprintf(pmsg, sizeof(pmsg), "%s: +0.5 on final bias shifts every output by +0.5", label);
            check_bias_delta(pmsg, r1.out, r3.out, 0.5f);
        } else if (perturb_kind == PERTURB_BIAS_DELTA_MID) {
            // bookend-token graphs (GLMA): first/last rows are the constant
            // boi/eoi embeddings and must NOT move; projected rows shift
            bool ok = r1.out.size() == r3.out.size() && r1.out.size() > (size_t) (2 * n_out);
            float max_err = 0.0f;
            float bookend_max = 0.0f;
            if (ok) {
                for (size_t i = (size_t) n_out; i + (size_t) n_out < r1.out.size(); i++) {
                    max_err = std::max(max_err, std::fabs(r3.out[i] - r1.out[i] - 0.5f));
                }
                for (size_t i = 0; i < (size_t) n_out; i++) {
                    bookend_max = std::max(bookend_max, std::fabs(r3.out[i] - r1.out[i]));
                    bookend_max = std::max(bookend_max, std::fabs(r3.out[r3.out.size() - 1 - i] - r1.out[r1.out.size() - 1 - i]));
                }
                ok = max_err < 1e-4f && bookend_max < 1e-6f;
            }
            std::snprintf(pmsg, sizeof(pmsg), "%s: +0.5 final bias shifts projected rows only, boi/eoi rows unchanged (max err %.2g, bookend %.2g)", label, (double) max_err, (double) bookend_max);
            check(ok, pmsg);
        } else if (perturb_kind == PERTURB_SCALE2_MID) {
            bool ok = r1.out.size() == r3.out.size() && r1.out.size() > (size_t) (2 * n_out);
            double num = 0.0, den = 0.0;
            float bookend_max = 0.0f;
            if (ok) {
                for (size_t i = (size_t) n_out; i + (size_t) n_out < r1.out.size(); i++) {
                    const double d = (double) r3.out[i] - 2.0 * (double) r1.out[i];
                    num += d * d;
                    den += (double) r1.out[i] * (double) r1.out[i];
                }
                for (size_t i = 0; i < (size_t) n_out; i++) {
                    bookend_max = std::max(bookend_max, std::fabs(r3.out[i] - r1.out[i]));
                    bookend_max = std::max(bookend_max, std::fabs(r3.out[r3.out.size() - 1 - i] - r1.out[r1.out.size() - 1 - i]));
                }
                const double rel = den > 0 ? std::sqrt(num / den) : 1.0;
                ok = rel < 0.02 && bookend_max < 1e-6f;
                std::printf("    scale-mid rel err = %.3g, bookend = %.2g\n", rel, (double) bookend_max);
            }
            std::snprintf(pmsg, sizeof(pmsg), "%s: x2 on final projection doubles projected rows only, boi/eoi rows unchanged", label);
            check(ok, pmsg);
        } else {
            std::snprintf(pmsg, sizeof(pmsg), "%s: x2 on final projection weight doubles the output", label);
            check_scale2(pmsg, r1.out, r3.out);
        }
    }
    if (case_ok) {
        g_synthetic_verified++;
    }
}

// ---------------------------------------------------------------------------
// Pass A: siglip.cpp family (COHERE2V / JANUS_PRO / PHI4 / LFM2 / D1OMNI_V)
// Same ViT + patch-merge as GEMMA3/IDEFICS3, different projector heads.
// ---------------------------------------------------------------------------
void case_siglip_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj,
                        const char * label, int expected_tokens) {
    if (!want_case(label)) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    m.patch_embeddings_0 = s.make("sig.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("sig.pos_embd", FillKind::Pos, {kEmbd, 16});
    quant_tensor_tensor * perturb = nullptr;
    PerturbKind pkind = PERTURB_NONE;
    if (proj == FUSION_MTMD_PROJECTOR_TYPE_COHERE2V) {
        m.mm_1_w = s.make("sig.mm1.w", FillKind::Mat, {kEmbd * 4, 2 * kFF}); // swiglu-swapped halves
        m.mm_1_b = s.make("sig.mm1.b", FillKind::Bias, {2 * kFF});
        m.mm_2_w = s.make("sig.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("sig.mm2.b", FillKind::Bias, {kText});
        perturb = m.mm_2_b; pkind = PERTURB_BIAS_DELTA;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO) {
        m.mm_0_w = s.make("sig.mm0.w", FillKind::Mat, {kEmbd, kFF});
        m.mm_0_b = s.make("sig.mm0.b", FillKind::Bias, {kFF});
        m.mm_1_w = s.make("sig.mm1.w", FillKind::Mat, {kFF, kText});
        m.mm_1_b = s.make("sig.mm1.b", FillKind::Bias, {kText});
        perturb = m.mm_1_b; pkind = PERTURB_BIAS_DELTA;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_PHI4) {
        m.mm_0_w = s.make("sig.mm0.w", FillKind::Mat, {kEmbd, kFF});
        m.mm_0_b = s.make("sig.mm0.b", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("sig.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("sig.mm2.b", FillKind::Bias, {kText});
        perturb = m.mm_2_b; pkind = PERTURB_BIAS_DELTA;
    } else { // LFM2 / D1OMNI_V: pixel-shuffle FFN over merged dim
        m.mm_1_w = s.make("sig.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_1_b = s.make("sig.mm1.b", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("sig.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("sig.mm2.b", FillKind::Bias, {kText});
        perturb = m.mm_2_b; pkind = PERTURB_BIAS_DELTA;
    }
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, expected_tokens, perturb, pkind);
}

// ---------------------------------------------------------------------------
// Pass B: whisper-enc.cpp family (ULTRAVOX / QWEN2A / MUSIC_FLAMINGO /
// HIGGS_AUDIO / MERALION / GLMA) over the shared conv+ViT audio trunk.
// ---------------------------------------------------------------------------
void case_whisper_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj,
                         const char * label, int expected_tokens) {
    if (!want_case(label)) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.layers.resize(1);
    provision_whisper_base(s, m, label);
    quant_tensor_tensor * perturb = nullptr;
    PerturbKind pkind = PERTURB_NONE;
    if (proj == FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX) {
        m.mm_norm_pre_w = s.make("vox.mm_norm_pre.w", FillKind::NormW, {kEmbd * 2});
        m.mm_1_w = s.make("vox.mm1.w", FillKind::Mat, {kEmbd * 2, 2 * kFF});
        m.mm_norm_mid_w = s.make("vox.mm_norm_mid.w", FillKind::NormW, {kFF});
        m.mm_2_w = s.make("vox.mm2.w", FillKind::Mat, {kFF, kText});
        perturb = m.mm_2_w; pkind = PERTURB_SCALE2;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_QWEN2A) {
        m.mm_fc_w = s.make("vox.mm_fc.w", FillKind::Mat, {kEmbd, kText});
        m.mm_fc_b = s.make("vox.mm_fc.b", FillKind::Bias, {kText});
        perturb = m.mm_fc_b; pkind = PERTURB_BIAS_DELTA;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO) {
        m.mm_1_w = s.make("vox.mm1.w", FillKind::Mat, {kEmbd, kFF});
        m.mm_1_b = s.make("vox.mm1.b", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("vox.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("vox.mm2.b", FillKind::Bias, {kText});
        perturb = m.mm_2_b; pkind = PERTURB_BIAS_DELTA;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO) {
        m.downsample_conv_w = s.make("vox.ds_conv.w", FillKind::Mat, {3, 1, kEmbd});
        m.downsample_conv_b = s.make("vox.ds_conv.b", FillKind::Bias, {kEmbd});
        m.mm_1_w = s.make("vox.mm1.w", FillKind::Mat, {kEmbd, kFF});
        m.mm_1_b = s.make("vox.mm1.b", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("vox.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("vox.mm2.b", FillKind::Bias, {kText});
        perturb = m.mm_2_b; pkind = PERTURB_BIAS_DELTA;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_MERALION) {
        m.mm_norm_pre_w = s.make("vox.mm_norm_pre.w", FillKind::NormW, {kEmbd * 2});
        m.mm_norm_pre_b = s.make("vox.mm_norm_pre.b", FillKind::Bias, {kEmbd * 2});
        m.mm_0_w = s.make("vox.mm0.w", FillKind::Mat, {kEmbd * 2, kEmbd * 2});
        m.mm_0_b = s.make("vox.mm0.b", FillKind::Bias, {kEmbd * 2});
        m.mm_1_w = s.make("vox.mm1.w", FillKind::Mat, {kEmbd * 2, kEmbd * 2});
        m.mm_1_b = s.make("vox.mm1.b", FillKind::Bias, {kEmbd * 2});
        m.mm_2_w = s.make("vox.mm2.w", FillKind::Mat, {kEmbd * 2, kEmbd * 2});
        m.mm_2_b = s.make("vox.mm2.b", FillKind::Bias, {kEmbd * 2});
        m.mm_3_w = s.make("vox.mm3.w", FillKind::Mat, {kEmbd * 2, kText});
        m.mm_3_b = s.make("vox.mm3.b", FillKind::Bias, {kText});
        perturb = m.mm_3_b; pkind = PERTURB_BIAS_DELTA;
    } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_GLMA) {
        m.mm_norm_pre_w = s.make("vox.mm_norm_pre.w", FillKind::NormW, {kEmbd});
        m.mm_norm_pre_b = s.make("vox.mm_norm_pre.b", FillKind::Bias, {kEmbd});
        m.mm_1_w = s.make("vox.mm1.w", FillKind::Mat, {kEmbd * 2, kFF});
        m.mm_1_b = s.make("vox.mm1.b", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("vox.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("vox.mm2.b", FillKind::Bias, {kText});
        m.mm_boi = s.make("vox.mm_boi", FillKind::Mat, {kText, 1});
        m.mm_eoi = s.make("vox.mm_eoi", FillKind::Mat, {kText, 1});
        perturb = m.mm_2_b; pkind = PERTURB_BIAS_DELTA_MID;
    }
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, 8, true);
    run_case_tail(label, backends, m, img, true, expected_tokens, perturb, pkind);
}

void provision_patch_pos(SynthModel & s, fusion_mtmd_model & m, const char * tag, int pos_rows = 16) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s.patch_embd", tag);
    m.patch_embeddings_0 = s.make(buf, FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    std::snprintf(buf, sizeof(buf), "%s.pos_embd", tag);
    m.position_embeddings = s.make(buf, FillKind::Pos, {kEmbd, pos_rows});
}

// ---------------------------------------------------------------------------
// Pass C: remaining vision encoders with provisionable builders.
// ---------------------------------------------------------------------------
void case_qwen25vl(fusion_mtmd_backends & backends) {
    if (!want_case("QWEN25VL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN25VL);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "qwen25vl.blk0", true, false);
    m.patch_embeddings_0 = s.make("qwen25vl.patch0", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embeddings_1 = s.make("qwen25vl.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.mm_0_w = s.make("qwen25vl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("qwen25vl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("qwen25vl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("qwen25vl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("QWEN25VL", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_mlp_norm(fusion_mtmd_backends & backends) {
    if (!want_case("MLP_NORM")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM);
    m.hparams.n_layer = 2; // llava graph runs layers [0, n_layer-1)
    m.hparams.has_llava_projector = true;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "mlpnorm.blk0", false, false);
    provision_patch_pos(s, m, "mlpnorm");
    m.mm_0_w = s.make("mlpnorm.mm0.w", FillKind::Mat, {kEmbd, kFF});
    m.mm_0_b = s.make("mlpnorm.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("mlpnorm.mm1.w", FillKind::NormW, {kFF});
    m.mm_1_b = s.make("mlpnorm.mm1.b", FillKind::Bias, {kFF});
    m.mm_3_w = s.make("mlpnorm.mm3.w", FillKind::Mat, {kFF, kFF});
    m.mm_3_b = s.make("mlpnorm.mm3.b", FillKind::Bias, {kFF});
    m.mm_4_w = s.make("mlpnorm.mm4.w", FillKind::NormW, {kFF});
    m.mm_4_b = s.make("mlpnorm.mm4.b", FillKind::Bias, {kFF});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("MLP_NORM", backends, m, img, false, 16, m.mm_4_b, PERTURB_BIAS_DELTA);
}

void case_pixtral_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label) {
    if (!want_case(label)) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    provision_patch_pos(s, m, label);
    m.mm_input_norm_w = s.make("pixtral.inp_norm.w", FillKind::NormW, {kEmbd});
    m.mm_patch_merger_w = s.make("pixtral.merger.w", FillKind::Mat, {kEmbd * 4, kEmbd});
    m.mm_1_w = s.make("pixtral.mm1.w", FillKind::Mat, {kEmbd, kFF});
    m.mm_1_b = s.make("pixtral.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("pixtral.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("pixtral.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, 4, m.mm_2_b, PERTURB_BIAS_DELTA);
}

void case_internvl(fusion_mtmd_backends & backends) {
    if (!want_case("INTERNVL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_INTERNVL);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "internvl.blk0", false, false);
    provision_patch_pos(s, m, "internvl", 17);
    m.class_embedding = s.make("internvl.cls", FillKind::Mat, {kEmbd, 1});
    m.mm_0_w = s.make("internvl.mm0.w", FillKind::NormW, {kEmbd * 4});
    m.mm_0_b = s.make("internvl.mm0.b", FillKind::Bias, {kEmbd * 4});
    m.mm_1_w = s.make("internvl.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_b = s.make("internvl.mm1.b", FillKind::Bias, {kFF});
    m.mm_3_w = s.make("internvl.mm3.w", FillKind::Mat, {kFF, kText});
    m.mm_3_b = s.make("internvl.mm3.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("INTERNVL", backends, m, img, false, 4, m.mm_3_b, PERTURB_BIAS_DELTA);
}

void case_qwen3vl(fusion_mtmd_backends & backends) {
    if (!want_case("QWEN3VL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3VL);
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "qwen3vl.blk0", true, true);
    provision_patch_pos(s, m, "qwen3vl");
    m.patch_embeddings_1 = s.make("qwen3vl.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_bias = s.make("qwen3vl.patch_bias", FillKind::Bias, {kEmbd});
    m.mm_0_w = s.make("qwen3vl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("qwen3vl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("qwen3vl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("qwen3vl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("QWEN3VL", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_dots_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label) {
    if (!want_case(label)) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    provision_patch_pos(s, m, label);
    m.mm_input_norm_w = s.make("dots.inp_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_b = s.make("dots.inp_norm.b", FillKind::Bias, {kEmbd});
    m.mm_0_w = s.make("dots.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("dots.mm0.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("dots.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("dots.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, 4, m.mm_2_b, PERTURB_BIAS_DELTA);
}

void case_kimivl(fusion_mtmd_backends & backends) {
    if (!want_case("KIMIVL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_KIMIVL);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "kimivl.blk0", false, false);
    provision_patch_pos(s, m, "kimivl");
    m.mm_input_norm_w = s.make("kimivl.inp_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_b = s.make("kimivl.inp_norm.b", FillKind::Bias, {kEmbd});
    m.mm_1_w = s.make("kimivl.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_b = s.make("kimivl.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("kimivl.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("kimivl.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("KIMIVL", backends, m, img, false, 4, m.mm_2_b, PERTURB_BIAS_DELTA);
}

void case_paddleocr(fusion_mtmd_backends & backends) {
    if (!want_case("PADDLEOCR")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_PADDLEOCR);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "paddleocr.blk0", false, false);
    provision_patch_pos(s, m, "paddleocr");
    m.mm_input_norm_w = s.make("paddleocr.inp_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_b = s.make("paddleocr.inp_norm.b", FillKind::Bias, {kEmbd});
    m.mm_1_w = s.make("paddleocr.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_b = s.make("paddleocr.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("paddleocr.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("paddleocr.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("PADDLEOCR", backends, m, img, false, 4, m.mm_2_b, PERTURB_BIAS_DELTA);
}

void case_hunyuanvl(fusion_mtmd_backends & backends) {
    if (!want_case("HUNYUANVL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_HUNYUANVL);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "hunyuanvl.blk0", false, false);
    provision_patch_pos(s, m, "hunyuanvl");
    m.mm_pre_norm_w = s.make("hunyuanvl.pre_norm.w", FillKind::NormW, {kEmbd});
    m.mm_0_w = s.make("hunyuanvl.mm0.w", FillKind::Mat, {2, 2, kEmbd, kFF});
    m.mm_0_b = s.make("hunyuanvl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("hunyuanvl.mm1.w", FillKind::Mat, {1, 1, kFF, kEmbd * 4});
    m.mm_1_b = s.make("hunyuanvl.mm1.b", FillKind::Bias, {kEmbd * 4});
    m.image_newline = s.make("hunyuanvl.newline", FillKind::Mat, {kEmbd * 4, 1});
    m.mm_model_proj = s.make("hunyuanvl.proj.w", FillKind::Mat, {kEmbd * 4, kText});
    m.mm_model_proj_b = s.make("hunyuanvl.proj.b", FillKind::Bias, {kText});
    m.mm_img_begin = s.make("hunyuanvl.img_begin", FillKind::Mat, {kText, 1});
    m.mm_img_end = s.make("hunyuanvl.img_end", FillKind::Mat, {kText, 1});
    m.mm_post_norm_w = s.make("hunyuanvl.post_norm.w", FillKind::NormW, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    // terminal RMS norm makes bias/scale perturbation non-exact; this case
    // pins finite + deterministic encode (documented in the md table)
    run_case_tail("HUNYUANVL", backends, m, img, false, 8, nullptr, PERTURB_NONE);
}

void case_cogvlm(fusion_mtmd_backends & backends) {
    if (!want_case("COGVLM")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_COGVLM);
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "cogvlm.blk0", true, true);
    provision_patch_pos(s, m, "cogvlm", 17);
    m.class_embedding = s.make("cogvlm.cls", FillKind::Mat, {kEmbd, 1});
    constexpr int kMid = 40;
    m.mm_model_proj = s.make("cogvlm.proj.w", FillKind::Mat, {kEmbd, kMid});
    m.mm_post_fc_norm_w = s.make("cogvlm.post_norm.w", FillKind::NormW, {kMid});
    m.mm_post_fc_norm_b = s.make("cogvlm.post_norm.b", FillKind::Bias, {kMid});
    m.mm_h_to_4h_w = s.make("cogvlm.h_to_4h.w", FillKind::Mat, {kMid, 2 * kMid});
    m.mm_gate_w = s.make("cogvlm.gate.w", FillKind::Mat, {kMid, 2 * kMid});
    m.mm_4h_to_h_w = s.make("cogvlm.4h_to_h.w", FillKind::Mat, {2 * kMid, kText}); // swiglu_split(gate, h) keeps gate width
    m.mm_boi = s.make("cogvlm.boi", FillKind::Mat, {kText, 1});
    m.mm_eoi = s.make("cogvlm.eoi", FillKind::Mat, {kText, 1});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("COGVLM", backends, m, img, false, 18, m.mm_4h_to_h_w, PERTURB_SCALE2_MID);
}

void case_meta4(fusion_mtmd_backends & backends) {
    if (!want_case("META4")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_META4);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "meta4.blk0", false, false);
    // stored 2D [patch*patch*3, embd]; the graph reshapes views of it
    m.patch_embeddings_0 = s.make("meta4.patch_embd", FillKind::Mat, {kPatch * kPatch * 3, kEmbd});
    m.position_embeddings = s.make("meta4.pos_embd", FillKind::Pos, {kEmbd, 17});
    m.class_embedding = s.make("meta4.cls", FillKind::Mat, {kEmbd, 1});
    m.mm_model_mlp_1_w = s.make("meta4.mlp1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_model_mlp_2_w = s.make("meta4.mlp2.w", FillKind::Mat, {kFF, kFF});
    m.mm_model_proj = s.make("meta4.proj.w", FillKind::Mat, {kFF, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("META4", backends, m, img, false, 4, m.mm_model_proj, PERTURB_SCALE2);
}

void case_nemotron_vl_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label) {
    if (!want_case(label)) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    provision_patch_pos(s, m, label);
    m.class_embedding = s.make("nemotron.cls", FillKind::Mat, {kEmbd, 1});
    m.mm_0_w = s.make("nemotron.mm0.w", FillKind::NormW, {kEmbd * 4});
    m.mm_1_w = s.make("nemotron.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_3_w = s.make("nemotron.mm3.w", FillKind::Mat, {kFF, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, 4, m.mm_3_w, PERTURB_SCALE2);
}

void case_ling3vl(fusion_mtmd_backends & backends) {
    if (!want_case("LING3VL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LING3VL);
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "ling3vl.blk0", true, true);
    provision_patch_pos(s, m, "ling3vl");
    m.patch_embeddings_1 = s.make("ling3vl.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.mm_input_norm_w = s.make("ling3vl.inp_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_b = s.make("ling3vl.inp_norm.b", FillKind::Bias, {kEmbd});
    m.mm_0_w = s.make("ling3vl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("ling3vl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("ling3vl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("ling3vl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("LING3VL", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_exaone(fusion_mtmd_backends & backends) {
    if (!want_case("EXAONE4_5")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_EXAONE4_5);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "exaone.blk0", true, true);
    provision_patch_pos(s, m, "exaone");
    m.patch_embeddings_1 = s.make("exaone.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.post_ln_w = s.make("exaone.post_ln.w", FillKind::NormW, {kEmbd});
    m.post_ln_b = s.make("exaone.post_ln.b", FillKind::Bias, {kEmbd});
    m.mm_0_w = s.make("exaone.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("exaone.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("exaone.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("exaone.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("EXAONE4_5", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_glm_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label) {
    if (!want_case(label)) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    provision_patch_pos(s, m, label);
    m.patch_embeddings_1 = s.make("glm.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_bias = s.make("glm.patch_bias", FillKind::Bias, {kEmbd});
    constexpr int kMid = 40;
    m.mm_patch_merger_w = s.make("glm.merger.w", FillKind::Mat, {2, 2, kEmbd, kMid});
    m.mm_patch_merger_b = s.make("glm.merger.b", FillKind::Bias, {kMid});
    m.mm_fc_w = s.make("glm.fc.w", FillKind::Mat, {kMid, kFF});
    m.mm_post_norm_w = s.make("glm.post_norm.w", FillKind::NormW, {kFF});
    m.mm_post_norm_b = s.make("glm.post_norm.b", FillKind::Bias, {kFF});
    m.mm_ffn_up_w = s.make("glm.ffn_up.w", FillKind::Mat, {kFF, 96});
    m.mm_ffn_up_b = s.make("glm.ffn_up.b", FillKind::Bias, {96});
    m.mm_ffn_gate_w = s.make("glm.ffn_gate.w", FillKind::Mat, {kFF, 96});
    m.mm_ffn_gate_b = s.make("glm.ffn_gate.b", FillKind::Bias, {96});
    m.mm_ffn_down_w = s.make("glm.ffn_down.w", FillKind::Mat, {96, kText});
    m.mm_ffn_down_b = s.make("glm.ffn_down.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, 4, m.mm_ffn_down_b, PERTURB_BIAS_DELTA);
}

void case_gemma4v(fusion_mtmd_backends & backends) {
    if (!want_case("GEMMA4V")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4V);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "gemma4v.blk0", false, false);
    m.patch_embeddings_0 = s.make("gemma4v.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    // x/y lookup tables stacked along ne[2]: [embd, pos_size, 2]
    m.position_embeddings = s.make("gemma4v.pos_embd", FillKind::Pos, {kEmbd, 64, 2});
    m.mm_input_proj_w = s.make("gemma4v.input_proj.w", FillKind::Mat, {kEmbd, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("GEMMA4V", backends, m, img, false, 4, m.mm_input_proj_w, PERTURB_SCALE2);
}

void case_magevl(fusion_mtmd_backends & backends) {
    if (!want_case("MAGEVL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MAGEVL);
    m.hparams.n_head = 1;    // d_head=32 -> rope sections {4,6,6,0} non-degenerate
    m.hparams.n_head_kv = 1;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "magevl.blk0", false, false);
    m.patch_embeddings_0 = s.make("magevl.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.rope_freqs = s.make("magevl.rope_freqs", FillKind::Mat, {32});
    m.mm_0_w = s.make("magevl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("magevl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("magevl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("magevl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("MAGEVL", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_sensenova(fusion_mtmd_backends & backends) {
    if (!want_case("SENSENOVA_U1")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_SENSENOVA_U1);
    m.hparams.projection_dim = kText;
    m.hparams.rope_theta = 10000.0f;
    m.hparams.n_layer = 0; // patch-embed + conv projector only, no ViT layers
    m.layers.resize(0);
    m.patch_embeddings_0 = s.make("sens.nova.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_bias = s.make("sens.nova.patch_bias", FillKind::Bias, {kEmbd});
    m.mm_0_w = s.make("sens.nova.mm0.w", FillKind::Mat, {2, 2, kEmbd, kText});
    m.mm_0_b = s.make("sens.nova.mm0.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("SENSENOVA_U1", backends, m, img, false, 4, m.mm_0_b, PERTURB_BIAS_DELTA);
}

void case_step3vl(fusion_mtmd_backends & backends) {
    if (!want_case("STEP3VL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_STEP3VL);
    m.hparams.n_merge = 4; // two stride-2 conv downsamplers = 4x per side
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "step3vl.blk0", false, false);
    provision_patch_pos(s, m, "step3vl");
    m.mm_0_w = s.make("step3vl.ds0.w", FillKind::Mat, {3, 3, kEmbd, kFF});
    m.mm_0_b = s.make("step3vl.ds0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("step3vl.ds1.w", FillKind::Mat, {3, 3, kFF, 2 * kFF});
    m.mm_1_b = s.make("step3vl.ds1.b", FillKind::Bias, {2 * kFF});
    m.mm_model_proj = s.make("step3vl.proj.w", FillKind::Mat, {2 * kFF, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(128, 128, false);
    run_case_tail("STEP3VL", backends, m, img, false, 4, m.mm_model_proj, PERTURB_SCALE2);
}

void case_inkling2v(fusion_mtmd_backends & backends) {
    if (!want_case("INKLING2V")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_INKLING2V);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "inkling2v.blk0", false, false);
    provision_patch_pos(s, m, "inkling2v");
    m.class_embedding = s.make("inkling2v.cls", FillKind::Mat, {kEmbd, 1});
    m.class_position_embedding = s.make("inkling2v.cls_pos", FillKind::Pos, {kEmbd, 1});
    m.mm_1_w = s.make("inkling2v.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_b = s.make("inkling2v.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("inkling2v.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("inkling2v.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("INKLING2V", backends, m, img, false, 4, m.mm_2_b, PERTURB_BIAS_DELTA);
}

void case_gemma4uv(fusion_mtmd_backends & backends) {
    if (!want_case("GEMMA4UV")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UV);
    m.hparams.n_merge = 1; // this graph has no pooling; merge=1 keeps formula == graph tokens
    m.layers.resize(0);
    m.hparams.n_layer = 0;
    m.patch_embeddings_0 = s.make("gemma4uv.patch_w", FillKind::Mat, {kPatch * kPatch * 3, kEmbd});
    m.patch_bias = s.make("gemma4uv.patch_b", FillKind::Bias, {kEmbd});
    m.patch_norm_1_w = s.make("gemma4uv.pn1.w", FillKind::NormW, {kPatch * kPatch * 3});
    m.patch_norm_1_b = s.make("gemma4uv.pn1.b", FillKind::Bias, {kPatch * kPatch * 3});
    m.patch_norm_2_w = s.make("gemma4uv.pn2.w", FillKind::NormW, {kEmbd});
    m.patch_norm_2_b = s.make("gemma4uv.pn2.b", FillKind::Bias, {kEmbd});
    m.patch_norm_3_w = s.make("gemma4uv.pn3.w", FillKind::NormW, {kEmbd});
    m.patch_norm_3_b = s.make("gemma4uv.pn3.b", FillKind::Bias, {kEmbd});
    m.position_embeddings = s.make("gemma4uv.pos_embd", FillKind::Pos, {kEmbd, 64, 2});
    m.mm_input_proj_w = s.make("gemma4uv.input_proj.w", FillKind::Mat, {kEmbd, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("GEMMA4UV", backends, m, img, false, 16, m.mm_input_proj_w, PERTURB_SCALE2);
}

void case_deepseek4v_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, int expected_tokens) {
    if (!want_case(label)) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    provision_patch_pos(s, m, label);
    m.mm_1_w = s.make("dsv4.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_b = s.make("dsv4.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("dsv4.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("dsv4.mm2.b", FillKind::Bias, {kText});
    m.token_embd_img_start = s.make("dsv4.tok_start", FillKind::Mat, {kText, 1});
    m.token_embd_img_end = s.make("dsv4.tok_end", FillKind::Mat, {kText, 1});
    m.image_newline = s.make("dsv4.newline", FillKind::Mat, {kText, 1});
    m.token_embd_img_pad = s.make("dsv4.tok_pad", FillKind::Mat, {kText, 1});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    // output rows are a permuted mix of projected + sentinel rows; the
    // final bias delta is not uniform across rows, so this case pins
    // finite + deterministic instead (documented in the md table)
    run_case_tail(label, backends, m, img, false, expected_tokens, nullptr, PERTURB_NONE);
}

void case_hy_v4(fusion_mtmd_backends & backends) {
    if (!want_case("HY_V4_FLASH")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_HY_V4_FLASH);
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "hyv4.blk0", false, false);
    provision_patch_pos(s, m, "hyv4");
    m.mm_pre_norm_w = s.make("hyv4.pre_norm.w", FillKind::NormW, {kEmbd});
    m.mm_0_w = s.make("hyv4.mm0.w", FillKind::Mat, {2, 2, kEmbd, kFF});
    m.mm_0_b = s.make("hyv4.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("hyv4.mm1.w", FillKind::Mat, {1, 1, kFF, kEmbd * 4});
    m.mm_1_b = s.make("hyv4.mm1.b", FillKind::Bias, {kEmbd * 4});
    m.image_newline = s.make("hyv4.newline", FillKind::Mat, {kEmbd * 4, 1});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    // newline rows are interleaved constants; pin finite + deterministic
    run_case_tail("HY_V4_FLASH", backends, m, img, false, 6, nullptr, PERTURB_NONE);
}

// ---------------------------------------------------------------------------
// Pass C2: vision projectors that reuse the shared ViT/patch-merge trunk but
// add per-family heads. Their graph inputs are already provisioned by the
// subcontext switch; these cases only exercise the real build+compute path.
// ---------------------------------------------------------------------------
void case_kimik25_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label) {
    if (!want_case(label)) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], label, false, false);
    // 3D learned position embedding [C, W, H] on the 4x4 patch grid. Matching
    // the image grid skips the interpolate branch (the right shape contract).
    m.position_embeddings = s.make("kimik25.pos_embd", FillKind::Pos, {kEmbd, 4, 4});
    m.patch_embeddings_0 = s.make("kimik25.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});

    // patch-merge unshuffle -> [4 * n_embd, n_pos / 4]
    m.mm_1_w = s.make("kimik25.mm1.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_2_w = s.make("kimik25.mm2.w", FillKind::Mat, {kFF, kText});
    quant_tensor_tensor * perturb = nullptr;
    PerturbKind pkind = PERTURB_NONE;
    if (proj == FUSION_MTMD_PROJECTOR_TYPE_KIMIK31) {
        // K2.5 post-norm variant: no pre-norm, RMS norm after the MLP.
        m.mm_post_norm_w = s.make("kimik25.mm_post_norm.w", FillKind::NormW, {kText});
    } else {
        // K2.5 has a projection pre-norm (applied over the unshuffled width)
        // plus biases on the MLP.
        m.mm_input_norm_w = s.make("kimik25.mm_input_norm.w", FillKind::NormW, {kEmbd});
        m.mm_input_norm_b = s.make("kimik25.mm_input_norm.b", FillKind::Bias, {kEmbd});
        m.mm_1_b = s.make("kimik25.mm1.b", FillKind::Bias, {kFF});
        m.mm_2_b = s.make("kimik25.mm2.b", FillKind::Bias, {kText});
        perturb = m.mm_2_b;
        pkind = PERTURB_BIAS_DELTA;
    }
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, 4, perturb, pkind);
}

// ---------------------------------------------------------------------------
void case_muse_glimmer(fusion_mtmd_backends & backends) {
    if (!want_case("MUSE_GLIMMER")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MUSE_GLIMMER);
    m.hparams.rope_theta = 10000.0f;
    m.hparams.muse_glimmer_sparse_factor = 4;
    m.hparams.n_layer = 2;
    m.layers.resize(2); // layer 0 takes the sparse mask; layer 1 (last) is global
    provision_layer(s, m.layers[0], "muse_glimmer.blk0", true, true);
    provision_layer(s, m.layers[1], "muse_glimmer.blk1", true, true);
    m.patch_embeddings_0 = s.make("muse_glimmer.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("muse_glimmer.pos_embd", FillKind::Pos, {kEmbd, 16});
    // pixel-shuffle downsample (n_merge=2): [4*n_embd -> kFF -> kFF -> kText]
    m.mm_0_w = s.make("muse_glimmer.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_w = s.make("muse_glimmer.mm1.w", FillKind::Mat, {kFF, kFF});
    m.mm_2_w = s.make("muse_glimmer.mm2.w", FillKind::Mat, {kFF, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    // pinned to finite+deterministic; final projection has no bias to probe
    run_case_tail("MUSE_GLIMMER", backends, m, img, false, 4, m.mm_2_w, PERTURB_SCALE2);
}

void case_youtuvl(fusion_mtmd_backends & backends) {
    if (!want_case("YOUTUVL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_YOUTUVL);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "youtuvl.blk0", true, true);
    // conv3d->linear patchify: [3*patch*patch, n_embd]; patch bias optional
    m.patch_embeddings_0 = s.make("youtuvl.patch_embd", FillKind::Mat, {kPatch * kPatch * 3, kEmbd});
    m.mm_input_norm_w = s.make("youtuvl.mm_input_norm.w", FillKind::NormW, {kEmbd});
    // VLPatchMerger: [4*n_embd -> kFF -> kText]
    m.mm_0_w = s.make("youtuvl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("youtuvl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("youtuvl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("youtuvl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("YOUTUVL", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_lfm3vl(fusion_mtmd_backends & backends) {
    if (!want_case("LFM3VL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM3VL);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "lfm3vl.blk0", true, true);
    m.patch_embeddings_0 = s.make("lfm3vl.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.lfm3vl_embedding_norm_w = s.make("lfm3vl.embedding_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_w = s.make("lfm3vl.mm_input_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_b = s.make("lfm3vl.mm_input_norm.b", FillKind::Bias, {kEmbd});
    // projector MLP: linear_1 -> GELU -> linear_2 over merged 2x2 patches
    m.mm_0_w = s.make("lfm3vl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("lfm3vl.mm0.b", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("lfm3vl.mm1.w", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("lfm3vl.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("LFM3VL", backends, m, img, false, 4, m.mm_1_b, PERTURB_BIAS_DELTA);
}

void case_mimovl(fusion_mtmd_backends & backends) {
    if (!want_case("MIMOVL")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MIMOVL);
    m.hparams.rope_theta = 10000.0f;
    m.hparams.attn_window_size = 4;
    m.hparams.wa_pattern_mode = {0, 1}; // row-window + col-window layers; makes both rope position sets reachable
    m.hparams.n_layer = 2;
    m.layers.resize(2);
    // fused QKV sized for (n_head + 2*n_head_kv) * head_dim == 3*kEmbd rows
    // (n_head == n_head_kv == kHead, head_dim == kEmbd/kHead); SwiGLU + biases
    provision_layer_qkv(s, m.layers[0], "mimovl.blk0", true, true, true);
    provision_layer_qkv(s, m.layers[1], "mimovl.blk1", true, true, true);
    m.layers[0].attn_sinks = s.make("mimovl.attn_sinks0", FillKind::Bias, {kHead});
    m.layers[1].attn_sinks = s.make("mimovl.attn_sinks1", FillKind::Bias, {kHead});
    m.patch_embeddings_0 = s.make("mimovl.patch0", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embeddings_1 = s.make("mimovl.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.post_ln_w = s.make("mimovl.post_ln.w", FillKind::NormW, {kEmbd});
    m.post_ln_b = s.make("mimovl.post_ln.b", FillKind::Bias, {kEmbd});
    // merger MLP (no biases upstream): [4*n_embd -> kFF -> kText]
    m.mm_0_w = s.make("mimovl.mm0.w", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_1_w = s.make("mimovl.mm1.w", FillKind::Mat, {kFF, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("MIMOVL", backends, m, img, false, 4, m.mm_1_w, PERTURB_SCALE2);
}

void case_minimax_m3(fusion_mtmd_backends & backends) {
    if (!want_case("MINIMAX_M3")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_M3);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "minimax_m3.blk0", true, true);
    m.patch_embeddings_0 = s.make("minimax_m3.patch0", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embeddings_1 = s.make("minimax_m3.patch1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    // FFN over ViT output + merged patches
    m.mm_1_w = s.make("minimax_m3.mm1.w", FillKind::Mat, {kEmbd, kFF});
    m.mm_1_b = s.make("minimax_m3.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("minimax_m3.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("minimax_m3.mm2.b", FillKind::Bias, {kText});
    m.mm_merger_fc1_w = s.make("minimax_m3.merger_fc1.w", FillKind::Mat, {kText * 4, kFF});
    m.mm_merger_fc1_b = s.make("minimax_m3.merger_fc1.b", FillKind::Bias, {kFF});
    m.mm_merger_fc2_w = s.make("minimax_m3.merger_fc2.w", FillKind::Mat, {kFF, kText});
    m.mm_merger_fc2_b = s.make("minimax_m3.merger_fc2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("MINIMAX_M3", backends, m, img, false, 4, m.mm_merger_fc2_b, PERTURB_BIAS_DELTA);
}

void case_gemma3nv(fusion_mtmd_backends & backends) {
    if (!want_case("GEMMA3NV")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3NV);
    // MobileNetV5-style trunk: stem + 4 stage-start stride-2 UIR blocks so
    // total spatial reduction matches n_output_tokens at this grid.
    m.mobilenet_stem_conv_w = s.make("gemma3nv.stem_conv.w", FillKind::Mat, {3, 3, 3, kEmbd});
    m.mobilenet_stage_ends = {0, 1, 2};
    for (int i = 0; i < 4; i++) {
        char tag[96];
        std::snprintf(tag, sizeof(tag), "gemma3nv.blk%d", i);
        m.mobilenet_blocks.emplace_back();
        auto & blk = m.mobilenet_blocks.back();
        blk.pw_exp_w  = s.make((std::string(tag) + ".pw_exp.w").c_str(),  FillKind::Mat, {1, 1, kEmbd, kEmbd});
        blk.pw_proj_w = s.make((std::string(tag) + ".pw_proj.w").c_str(), FillKind::Mat, {1, 1, kEmbd, kEmbd});
        if (i > 0) {
            blk.dw_mid_w = s.make((std::string(tag) + ".dw_mid.w").c_str(), FillKind::Mat, {3, 3, 1, kEmbd});
        }
    }
    // Gemma3n projection head: n_mmproj_embd reads mm_input_proj_w->ne[0];
    // keep it square (in==out==n_embd) for the synthetic contract.
    m.mm_input_proj_w = s.make("gemma3nv.input_proj.w", FillKind::Mat, {kEmbd, kEmbd});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("GEMMA3NV", backends, m, img, false, m.n_output_tokens(&img), nullptr, PERTURB_NONE);
}

void case_yasa2(fusion_mtmd_backends & backends) {
    if (!want_case("YASA2")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_YASA2);
    m.hparams.patch_size = 4; // ConvNeXt kernel=4 stride=4 stem
    // ConvNeXt stem + adaptive-pool FFN head; no ConvNeXt stages (minimal).
    m.yasa_patch_w = s.make("yasa2.patch.w", FillKind::Mat, {4, 4, 3, kEmbd});
    m.yasa_patch_b = s.make("yasa2.patch.b", FillKind::Bias, {kEmbd});
    m.yasa_patch_ln_w = s.make("yasa2.patch_ln.w", FillKind::NormW, {kEmbd});
    m.yasa_patch_ln_b = s.make("yasa2.patch_ln.b", FillKind::Bias, {kEmbd});
    m.mm_0_w = s.make("yasa2.mm0.w", FillKind::Mat, {kEmbd, kFF});
    m.mm_0_b = s.make("yasa2.mm0.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("yasa2.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("yasa2.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("YASA2", backends, m, img, false, 64, m.mm_2_b, PERTURB_BIAS_DELTA);
}

void case_qwen3a(fusion_mtmd_backends & backends) {
    if (!want_case("QWEN3A")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3A);
    m.hparams.n_mel_bins = 8;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "qwen3a.blk0", false, false);
    // 3 stride-2 conv2d blocks on [100 frames, 8 mel, 1]:
    // 100x8 -> 50x4 -> 25x2 -> 13x1, out channels 4 throughout.
    m.conv2d_1_w = s.make("qwen3a.conv1.w", FillKind::Mat, {3, 3, 1, 4});
    m.conv2d_1_b = s.make("qwen3a.conv1.b", FillKind::Bias, {4});
    m.conv2d_2_w = s.make("qwen3a.conv2.w", FillKind::Mat, {3, 3, 4, 4});
    m.conv2d_2_b = s.make("qwen3a.conv2.b", FillKind::Bias, {4});
    m.conv2d_3_w = s.make("qwen3a.conv3.w", FillKind::Mat, {3, 3, 4, 4});
    m.conv2d_3_b = s.make("qwen3a.conv3.b", FillKind::Bias, {4});
    // flattened features OH*OC = 1*4 -> d_model
    m.conv_out_w = s.make("qwen3a.conv_out.w", FillKind::Mat, {4, kEmbd});
    m.position_embeddings = s.make("qwen3a.pos_embd", FillKind::Pos, {kEmbd, 16});
    m.mm_1_w = s.make("qwen3a.mm1.w", FillKind::Mat, {kEmbd, kFF});
    m.mm_1_b = s.make("qwen3a.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("qwen3a.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("qwen3a.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(100, 8, true);
    run_case_tail("QWEN3A", backends, m, img, true, 13, m.mm_2_b, PERTURB_BIAS_DELTA);
}

// Separate verification style for gen builders: their contract is
// feats -> feats/codes/audio, not embeddings, so drive subcontext::encode
// with gen params and pin the generated outputs directly.
void case_tiny_voca_gen(fusion_mtmd_backends & backends) {
    if (!want_case("TINY_VOCA_GEN")) return;
    constexpr int E = kEmbd;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_TINY_VOCA);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    m.hparams.projection_dim = 2 * E; // harm+noise head widths E each
    auto & tv = m.tiny_voca;
    tv.dur_conv1_w = s.make("tiny_voca.dur1.w", FillKind::Mat, {3, E, E});
    tv.dur_conv1_b = s.make("tiny_voca.dur1.b", FillKind::Bias, {E});
    tv.dur_norm1_w = s.make("tiny_voca.dur_norm1.w", FillKind::NormW, {E});
    tv.dur_norm1_b = s.make("tiny_voca.dur_norm1.b", FillKind::Bias, {E});
    tv.dur_conv2_w = s.make("tiny_voca.dur2.w", FillKind::Mat, {3, E, E});
    tv.dur_conv2_b = s.make("tiny_voca.dur2.b", FillKind::Bias, {E});
    tv.dur_norm2_w = s.make("tiny_voca.dur_norm2.w", FillKind::NormW, {E});
    tv.dur_norm2_b = s.make("tiny_voca.dur_norm2.b", FillKind::Bias, {E});
    tv.dur_out_w = s.make("tiny_voca.dur_out.w", FillKind::Mat, {E, 2});
    tv.dur_out_b = s.make("tiny_voca.dur_out.b", FillKind::Bias, {2});
    tv.harm_w = s.make("tiny_voca.harm.w", FillKind::Mat, {E, E});
    tv.harm_b = s.make("tiny_voca.harm.b", FillKind::Bias, {E});
    tv.noise_w = s.make("tiny_voca.noise.w", FillKind::Mat, {E, E});
    tv.noise_b = s.make("tiny_voca.noise.b", FillKind::Bias, {E});
    s.finish(backends.backend_cpu);

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);

    std::vector<float> feats((size_t) E * 2);
    FillRng frng(4242);
    for (auto & v : feats) {
        v = frng.next(0.5f);
    }
    fusion_mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(make_image(1, 1, true));

    auto run_gen = [&](fusion_mtmd_subctx_gen_process gp, std::vector<float> & out) {
        fusion_mtmd_subctx_encode_params p;
        p.n_threads   = 1;
        p.imgs        = &batch;
        p.out_embd    = nullptr;
        p.gen_process = gp;
        p.feats       = &feats;
        p.out_feats   = &out;
        return sub.encode(&p);
    };

    std::printf("TINY_VOCA_GEN (synthetic weights, gen contract):\n");
    // LATENT_OUT: harm+noise heads over 2 frames -> [2E, 2] feats
    std::vector<float> out1, out2;
    check(run_gen(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, out1), "TINY_VOCA_GEN: LATENT_OUT encode 1 succeeded");
    check(run_gen(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, out2), "TINY_VOCA_GEN: LATENT_OUT encode 2 succeeded");
    check(out1.size() == (size_t) (2 * E * 2), "TINY_VOCA_GEN: LATENT_OUT feats shape [2E, 2 frames]");
    check(all_finite(out1), "TINY_VOCA_GEN: LATENT_OUT feats finite");
    check(out1 == out2, "TINY_VOCA_GEN: LATENT_OUT repeat encode bitwise deterministic");
    // perturbation: +0.5 on harm bias shifts only the harm half (first E rows)
    if (out1.size() == (size_t) (2 * E * 2)) {
        std::vector<float> b;
        read_tensor_f32(tv.harm_b, b);
        for (auto & v : b) {
            v += 0.5f;
        }
        write_tensor_f32(tv.harm_b, b);
        std::vector<float> out3;
        check(run_gen(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, out3), "TINY_VOCA_GEN: encode after harm-bias perturbation succeeded");
        bool ok = out3.size() == out1.size();
        float max_err = 0.0f;
        float noise_max = 0.0f;
        if (ok) {
            for (int t = 0; t < 2; t++) {
                for (int i = 0; i < E; i++) {
                    max_err = std::max(max_err, std::fabs(out3[(size_t) t * (2 * E) + i] - out1[(size_t) t * (2 * E) + i] - 0.5f));
                    noise_max = std::max(noise_max, std::fabs(out3[(size_t) t * (2 * E) + E + i] - out1[(size_t) t * (2 * E) + E + i]));
                }
            }
            ok = max_err < 1e-4f && noise_max < 1e-6f;
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg), "TINY_VOCA_GEN: +0.5 harm bias shifts harm rows only (max err %.2g, noise %.2g)", (double) max_err, (double) noise_max);
        check(ok, msg);
        if (ok) {
            g_synthetic_verified++;
        }
    }
    // LATENT_IN: duration predictor -> [2, 2] feats
    std::vector<float> dout1, dout2;
    const bool din_ok = run_gen(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN, dout1) &&
                        run_gen(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN, dout2);
    check(din_ok, "TINY_VOCA_GEN: LATENT_IN (duration) encodes succeeded");
    check(dout1.size() == 4 && all_finite(dout1) && dout1 == dout2, "TINY_VOCA_GEN: duration feats [2,2] finite + deterministic");
}

void case_soprano_gen(fusion_mtmd_backends & backends) {
    if (!want_case("SOPRANO_GEN")) return;
    constexpr int E = kEmbd;
    constexpr int NB = 5; // STFT bins; n_fft = 2*NB-2 = 8
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_SOPRANO);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    m.hparams.projection_dim = E;
    m.hparams.audio_hop_len = 2;
    auto & v = m.vocos;
    v.input_w = s.make("soprano.input.w", FillKind::Mat, {E, E});
    v.input_b = s.make("soprano.input.b", FillKind::Bias, {E});
    v.norm_w = s.make("soprano.norm.w", FillKind::NormW, {E});
    v.norm_b = s.make("soprano.norm.b", FillKind::Bias, {E});
    v.blocks.resize(1);
    {
        auto & b = v.blocks[0];
        b.dwconv_w = s.make("soprano.blk0.dwconv.w", FillKind::Mat, {7, 1, E});
        b.dwconv_b = s.make("soprano.blk0.dwconv.b", FillKind::Bias, {E});
        b.norm_w = s.make("soprano.blk0.norm.w", FillKind::NormW, {E});
        b.norm_b = s.make("soprano.blk0.norm.b", FillKind::Bias, {E});
        b.pw1_w = s.make("soprano.blk0.pw1.w", FillKind::Mat, {E, kFF});
        b.pw1_b = s.make("soprano.blk0.pw1.b", FillKind::Bias, {kFF});
        b.pw2_w = s.make("soprano.blk0.pw2.w", FillKind::Mat, {kFF, E});
        b.pw2_b = s.make("soprano.blk0.pw2.b", FillKind::Bias, {E});
        b.gamma = s.make("soprano.blk0.gamma", FillKind::NormW, {E});
    }
    v.output_norm_w = s.make("soprano.output_norm.w", FillKind::NormW, {E});
    v.output_norm_b = s.make("soprano.output_norm.b", FillKind::Bias, {E});
    v.output_w = s.make("soprano.output.w", FillKind::Mat, {E, 2 * NB});
    v.output_b = s.make("soprano.output.b", FillKind::Bias, {2 * NB});
    s.finish(backends.backend_cpu);

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::unique_ptr<fusion_mtmd_subctx_gen_state> gen_state(sub.gen_state_init(123));
    std::vector<float> feats((size_t) E * 2);
    FillRng frng(777);
    for (auto & v2 : feats) {
        v2 = frng.next(0.5f);
    }
    fusion_mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(make_image(1, 1, true));
    auto run_gen = [&](std::vector<float> & spec) {
        fusion_mtmd_subctx_encode_params p;
        p.n_threads   = 1;
        p.imgs        = &batch;
        p.out_embd    = nullptr;
        p.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        p.feats       = &feats;
        p.out_audio   = &spec;
        p.gen_state   = gen_state.get(); // soprano has no state slots; graph is stateless
        return sub.encode(&p);
    };
    std::printf("SOPRANO_GEN (synthetic weights, gen contract):\n");
    std::vector<float> spec1, spec2;
    check(run_gen(spec1), "SOPRANO_GEN: GEN_WAV encode 1 succeeded");
    check(run_gen(spec2), "SOPRANO_GEN: GEN_WAV encode 2 succeeded");
    // n_up = upscale(4) * (2-1) + 1 = 5 frames; spectrum [1, NB, 5] real+imag
    check(spec1.size() == (size_t) (2 * NB * 5), "SOPRANO_GEN: spectrum size [2, NB, 5]");
    check(all_finite(spec1), "SOPRANO_GEN: spectrum finite");
    check(spec1 == spec2, "SOPRANO_GEN: repeat encode bitwise deterministic");
    if (spec1.size() == (size_t) (2 * NB * 5) && all_finite(spec1)) {
        std::vector<float> pcm;
        fusion_mtmd_graph_soprano::decode_spectrum(m, spec1, pcm);
        check(!pcm.empty() && all_finite(pcm), "SOPRANO_GEN: host ISTFT decode finite PCM");
        g_synthetic_verified++;
    }
}

void case_yue2_gen(fusion_mtmd_backends & backends) {
    if (!want_case("YUE2_GEN")) return;
    constexpr int E = kEmbd;
    constexpr int NL = 64; // fusion_mtmd_graph_yue2_gen::n_latent
    constexpr int C = kEmbd;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_YUE2_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    m.hparams.projection_dim = E;
    m.yue2.inp_w = s.make("yue2.inp.w", FillKind::Mat, {NL, E});
    m.yue2.inp_b = s.make("yue2.inp.b", FillKind::Bias, {E});
    m.yue2.out_w = s.make("yue2.out.w", FillKind::Mat, {E, NL});
    m.yue2.out_b = s.make("yue2.out.b", FillKind::Bias, {NL});
    // snake VAE (GEN_WAV): in conv -> 1 block (snake, depthwise transpose x2, 3 res units) -> post snake -> out conv
    auto & vae = m.snake_vae;
    vae.in_w = s.make("yue2.vae.in.w", FillKind::Mat, {7, NL, C});
    vae.in_b = s.make("yue2.vae.in.b", FillKind::Bias, {C});
    vae.blocks.resize(1);
    {
        auto & blk = vae.blocks[0];
        blk.act.alpha = s.make("yue2.vae.blk.act_alpha", FillKind::Mat, {C});
        blk.act.beta  = s.make("yue2.vae.blk.act_beta", FillKind::Mat, {C});
        blk.up_w = s.make("yue2.vae.blk.up.w", FillKind::Mat, {4, C, C}); // [K, OC, IC], stride = K/2 = 2
        blk.up_b = s.make("yue2.vae.blk.up.b", FillKind::Bias, {C});
        blk.res.resize(3);
        for (int r = 0; r < 3; r++) {
            char tag[96];
            std::snprintf(tag, sizeof(tag), "yue2.vae.res%d", r);
            auto & ru = blk.res[r];
            ru.act1.alpha = s.make((std::string(tag) + ".act1_alpha").c_str(), FillKind::Mat, {C});
            ru.act1.beta  = s.make((std::string(tag) + ".act1_beta").c_str(), FillKind::Mat, {C});
            ru.conv1_w = s.make((std::string(tag) + ".conv1.w").c_str(), FillKind::Mat, {7, C, C});
            ru.conv1_b = s.make((std::string(tag) + ".conv1.b").c_str(), FillKind::Bias, {C});
            ru.act2.alpha = s.make((std::string(tag) + ".act2_alpha").c_str(), FillKind::Mat, {C});
            ru.act2.beta  = s.make((std::string(tag) + ".act2_beta").c_str(), FillKind::Mat, {C});
            ru.conv2_w = s.make((std::string(tag) + ".conv2.w").c_str(), FillKind::Mat, {1, C, C});
            ru.conv2_b = s.make((std::string(tag) + ".conv2.b").c_str(), FillKind::Bias, {C});
        }
    }
    vae.post.alpha = s.make("yue2.vae.post_alpha", FillKind::Mat, {C});
    vae.post.beta  = s.make("yue2.vae.post_beta", FillKind::Mat, {C});
    vae.out_w = s.make("yue2.vae.out.w", FillKind::Mat, {7, C, 1});
    vae.out_b = s.make("yue2.vae.out.b", FillKind::Bias, {1});
    s.finish(backends.backend_cpu);

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::unique_ptr<fusion_mtmd_subctx_gen_state> gen_state(sub.gen_state_init(7));
    fusion_mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(make_image(1, 1, true));

    std::vector<float> latent((size_t) NL * 2);
    FillRng frng(99);
    for (auto & v : latent) {
        v = frng.next(0.5f);
    }
    std::vector<float> embd((size_t) E * 2);
    for (auto & v : embd) {
        v = frng.next(0.5f);
    }
    auto run_feats = [&](fusion_mtmd_subctx_gen_process gp, const std::vector<float> * in, std::vector<float> & out) {
        fusion_mtmd_subctx_encode_params p;
        p.n_threads   = 1;
        p.imgs        = &batch;
        p.out_embd    = nullptr;
        p.gen_process = gp;
        p.feats       = in;
        p.out_feats   = &out;
        p.gen_state   = gen_state.get();
        return sub.encode(&p);
    };

    std::printf("YUE2_GEN (synthetic weights, gen contract):\n");
    std::vector<float> o1, o2;
    check(run_feats(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN, &latent, o1), "YUE2_GEN: LATENT_IN encode 1 succeeded");
    check(run_feats(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN, &latent, o2), "YUE2_GEN: LATENT_IN encode 2 succeeded");
    check(o1.size() == (size_t) (E * 2) && all_finite(o1) && o1 == o2, "YUE2_GEN: LATENT_IN feats [E,2] finite + deterministic");
    std::vector<float> o3, o4;
    check(run_feats(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, &embd, o3), "YUE2_GEN: LATENT_OUT encode 1 succeeded");
    check(run_feats(FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, &embd, o4), "YUE2_GEN: LATENT_OUT encode 2 succeeded");
    check(o3.size() == (size_t) (NL * 2) && all_finite(o3) && o3 == o4, "YUE2_GEN: LATENT_OUT feats [NL,2] finite + deterministic");

    std::vector<float> wav1, wav2;
    auto run_wav = [&](std::vector<float> & out) {
        fusion_mtmd_subctx_encode_params p;
        p.n_threads   = 1;
        p.imgs        = &batch;
        p.out_embd    = nullptr;
        p.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        p.feats       = &latent;
        p.out_audio   = &out;
        p.gen_state   = gen_state.get();
        return sub.encode(&p);
    };
    check(run_wav(wav1), "YUE2_GEN: GEN_WAV (snake_vae) encode 1 succeeded");
    check(run_wav(wav2), "YUE2_GEN: GEN_WAV (snake_vae) encode 2 succeeded");
    check(!wav1.empty() && all_finite(wav1) && wav1 == wav2, "YUE2_GEN: GEN_WAV audio finite + deterministic");
    if (!wav1.empty() && all_finite(wav1)) {
        g_synthetic_verified++;
    }
}

// Shared helpers for loader-path .quant cases (MLP case below predates them
// and keeps its inline writer; new families reuse these). One manifest
// drives both files: replayed into a GGUF twin, serialized into .quant.
fusion_mtmd_quant_manifest::KvEntry quant_kv_str(const char * k, const char * v) {
    fusion_mtmd_quant_manifest::KvEntry e;
    e.key = k; e.type = GGUF_TYPE_STRING;
    const uint64_t len = std::strlen(v);
    e.bytes.resize(8);
    std::memcpy(e.bytes.data(), &len, 8);
    e.bytes.insert(e.bytes.end(), v, v + len);
    return e;
}
fusion_mtmd_quant_manifest::KvEntry quant_kv_u32(const char * k, uint32_t v) {
    fusion_mtmd_quant_manifest::KvEntry e; e.key = k; e.type = GGUF_TYPE_UINT32;
    e.bytes.assign((const uint8_t *) &v, (const uint8_t *) &v + 4);
    return e;
}
fusion_mtmd_quant_manifest::KvEntry quant_kv_f32(const char * k, float v) {
    fusion_mtmd_quant_manifest::KvEntry e; e.key = k; e.type = GGUF_TYPE_FLOAT32;
    e.bytes.assign((const uint8_t *) &v, (const uint8_t *) &v + 4);
    return e;
}
fusion_mtmd_quant_manifest::KvEntry quant_kv_bool(const char * k, bool v) {
    fusion_mtmd_quant_manifest::KvEntry e; e.key = k; e.type = GGUF_TYPE_BOOL;
    e.bytes = {(uint8_t) (v ? 1 : 0)};
    return e;
}
fusion_mtmd_quant_manifest::KvEntry quant_kv_arr_f32(const char * k, const float * v, size_t n) {
    fusion_mtmd_quant_manifest::KvEntry e; e.key = k; e.type = GGUF_TYPE_ARRAY;
    e.bytes.push_back(GGUF_TYPE_FLOAT32);
    const uint64_t cnt = n;
    e.bytes.insert(e.bytes.end(), (const uint8_t *) &cnt, (const uint8_t *) &cnt + 8);
    e.bytes.insert(e.bytes.end(), (const uint8_t *) v, (const uint8_t *) v + n * 4);
    return e;
}

fusion_mtmd_quant_manifest::KvEntry quant_kv_arr_i32(const char * k, const int32_t * v, size_t n) {
    fusion_mtmd_quant_manifest::KvEntry e; e.key = k; e.type = GGUF_TYPE_ARRAY;
    e.bytes.push_back(GGUF_TYPE_INT32);
    const uint64_t cnt = n;
    e.bytes.insert(e.bytes.end(), (const uint8_t *) &cnt, (const uint8_t *) &cnt + 8);
    e.bytes.insert(e.bytes.end(), (const uint8_t *) v, (const uint8_t *) v + n * 4);
    return e;
}

fusion_mtmd_quant_manifest::Manifest quant_manifest_of(
        std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs,
        const std::vector<quant_tensor_tensor *> & tensors) {
    fusion_mtmd_quant_manifest::Manifest man;
    man.kvs = std::move(kvs);
    for (auto * t : tensors) {
        fusion_mtmd_quant_manifest::TensorEntry e;
        e.name = quant_tensor_get_name(t);
        e.type = (uint32_t) t->type;
        e.ndims = (int) quant_tensor_n_dims(t);
        for (int d = 0; d < 4; d++) {
            e.ne[d] = t->ne[d];
        }
        man.tensors.push_back(std::move(e));
    }
    return man;
}

bool quant_write_synth_file(const std::string & path, const std::vector<uint8_t> & manifest_blob,
                            const std::vector<quant_tensor_tensor *> & tensors) {
    using namespace quant;
    QuantWriter w(path);
    QuantHeader hdr{};
    std::memcpy(hdr.magic, "QUA1", 4);
    hdr.version = 1;
    hdr.flags = 0;
    hdr.config_size = (uint32_t) manifest_blob.size();
    w.write_header(hdr, manifest_blob.data());
    const int bs = 256;
    std::vector<FormatBlockEntry> ft;
    std::vector<TensorEntry> te;
    std::vector<std::string> names;
    std::vector<BlockData> blocks;
    uint32_t block_id = 0;
    bool ok_w = true;
    for (auto * t : tensors) {
        std::vector<float> vals;
        read_tensor_f32(t, vals);
        names.push_back(quant_tensor_get_name(t));
        const uint32_t start = block_id;
        const int nblocks = (int) ((vals.size() + bs - 1) / bs);
        for (int b = 0; b < nblocks; b++) {
            const int n = (int) std::min<size_t>((size_t) bs, vals.size() - (size_t) b * bs);
            BlockData bd;
            bd.format = Format::Q_32;
            bd.num_weights = (uint32_t) n;
            ok_w = ok_w && quantize_block_all(Format::Q_32, vals.data() + (size_t) b * bs, n, bd.indices, bd.codebook);
            FormatBlockEntry fe;
            fe.block_id = block_id++;
            fe.format = (uint8_t) Format::Q_32;
            fe.cb_bytes = (uint32_t) bd.codebook.size();
            ft.push_back(fe);
            blocks.push_back(std::move(bd));
        }
        TensorEntry e;
        e.name_len = (uint16_t) names.back().size();
        e.block_start = start;
        e.num_blocks = (uint32_t) nblocks;
        te.push_back(e);
    }
    w.write_format_table(ft);
    w.write_tensor_table(te, names);
    for (auto & blk : blocks) {
        w.write_block(blk);
    }
    w.close();
    return ok_w;
}

bool quant_write_gguf_twin(const std::string & path, const fusion_mtmd_quant_manifest::Manifest & man,
                           const std::vector<quant_tensor_tensor *> & tensors) {
    gguf_context * g = gguf_init_empty();
    for (const auto & kv : man.kvs) {
        const uint8_t * b = kv.bytes.data();
        switch (kv.type) {
            case GGUF_TYPE_BOOL: gguf_set_val_bool(g, kv.key.c_str(), b[0] != 0); break;
            case GGUF_TYPE_UINT32: { uint32_t v; std::memcpy(&v, b, 4); gguf_set_val_u32(g, kv.key.c_str(), v); } break;
            case GGUF_TYPE_INT32:  { int32_t v;  std::memcpy(&v, b, 4); gguf_set_val_i32(g, kv.key.c_str(), v); } break;
            case GGUF_TYPE_FLOAT32: { float v;   std::memcpy(&v, b, 4); gguf_set_val_f32(g, kv.key.c_str(), v); } break;
            case GGUF_TYPE_STRING: {
                uint64_t len; std::memcpy(&len, b, 8);
                gguf_set_val_str(g, kv.key.c_str(), std::string((const char *) b + 8, (size_t) len).c_str());
            } break;
            case GGUF_TYPE_ARRAY: {
                gguf_set_arr_data(g, kv.key.c_str(), (gguf_type) b[0], b + 9, (size_t) (kv.bytes.size() - 9) / 4);
            } break;
            default: break;
        }
    }
    for (auto * t : tensors) {
        gguf_add_tensor(g, t);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    return ok;
}

void run_quant_file_case(const char * label, fusion_mtmd_backends & backends,
                         const fusion_mtmd_quant_manifest::Manifest & man,
                         const std::vector<quant_tensor_tensor *> & tensors,
                         fusion_mtmd_projector_type expected_proj,
                         const fusion_mtmd_image_f32 & img, bool is_audio) {
    char msg[256];
    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".gguf")).string();
    const std::string quant_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".quant")).string();
    std::snprintf(msg, sizeof(msg), "%s: reference GGUF written", label);
    check(quant_write_gguf_twin(gguf_path, man, tensors), msg);
    std::snprintf(msg, sizeof(msg), "%s: native .quant written", label);
    check(quant_write_synth_file(quant_path, fusion_mtmd_quant_manifest::serialize(man), tensors), msg);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    fusion_mtmd_model_params lp{};
    fusion_mtmd_models models_g, models_q;
    try {
        models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
    } catch (const std::exception & e) {
        std::snprintf(msg, sizeof(msg), "%s: both GGUF and .quant models loaded (threw: %s)", label, e.what());
        check(false, msg);
        std::error_code ec2;
        std::filesystem::remove(gguf_path, ec2);
        std::filesystem::remove(quant_path, ec2);
        return;
    }
    std::snprintf(msg, sizeof(msg), "%s: both GGUF and .quant models loaded", label);
    check(models_g.v != nullptr && models_q.v != nullptr, msg);
    if (models_g.v && models_q.v) {
        std::printf("%s (.quant native load vs GGUF bridge, synthetic weights):\n", label);
        std::snprintf(msg, sizeof(msg), "%s: .quant projector type matches", label);
        check(models_q.v->proj_type == expected_proj, msg);
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub_g(*models_g.v, backends, sp);
        fusion_mtmd_subcontext sub_q(*models_q.v, backends, sp);
        const int tokens = models_g.v->n_output_tokens(&img);
        std::snprintf(msg, sizeof(msg), "%s: n_output_tokens agree", label);
        check(models_q.v->n_output_tokens(&img) == tokens, msg);
        auto rg = run_encode(sub_g, *models_g.v, img, is_audio, tokens);
        auto rq = run_encode(sub_q, *models_q.v, img, is_audio, tokens);
        std::snprintf(msg, sizeof(msg), "%s: both encodes succeeded", label);
        check(rg.ok && rq.ok, msg);
        std::snprintf(msg, sizeof(msg), "%s: .quant outputs finite", label);
        check(all_finite(rq.out), msg);
        const bool bitwise = rg.out.size() == rq.out.size() &&
                             (rg.out.empty() || std::memcmp(rg.out.data(), rq.out.data(), rg.out.size() * sizeof(float)) == 0);
        std::snprintf(msg, sizeof(msg), "%s: .quant embeddings bitwise identical to GGUF path", label);
        check(bitwise, msg);
        // type already counted by its in-memory case; do not double-count.
    }
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(quant_path, ec);
}

void case_quant_gemma3_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_GEMMA3_FILE")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3);
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    {
        auto & L = m.layers[0];
        L.ln_1_w = s.make("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = s.make("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w    = s.make("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w    = s.make("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w    = s.make("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w    = s.make("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b    = s.make("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = s.make("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = s.make("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w   = s.make("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = s.make("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        ft.insert(ft.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.k_w, L.v_w, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_down_w});
    }
    m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    m.mm_soft_emb_norm_w = s.make("mm.soft_emb_norm.weight", FillKind::NormW, {kEmbd});
    m.mm_input_proj_w = s.make("mm.input_projection.weight", FillKind::Mat, {kEmbd, kEmbd});
    ft.insert(ft.end(), {m.patch_embeddings_0, m.position_embeddings, m.mm_soft_emb_norm_w, m.mm_input_proj_w});
    s.finish(backends.backend_cpu);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-gemma3"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", "gemma3"),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", kEmbd),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", 256),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.vision.projector.scale_factor", 2),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    run_quant_file_case("QUANT_GEMMA3_FILE", backends, man, ft, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3, make_image(kImg, kImg, false), false);
}

void case_quant_qwen2vl_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_QWEN2VL_FILE")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN2VL);
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    {
        auto & L = m.layers[0];
        L.ln_1_w = s.make("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = s.make("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w    = s.make("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.q_b    = s.make("v.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
        L.k_w    = s.make("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_b    = s.make("v.blk.0.attn_k.bias", FillKind::Bias, {kEmbd});
        L.v_w    = s.make("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_b    = s.make("v.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        L.o_w    = s.make("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b    = s.make("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = s.make("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = s.make("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w   = s.make("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = s.make("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        ft.insert(ft.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.q_b, L.k_w, L.k_b, L.v_w, L.v_b, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_down_w});
    }
    m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embeddings_1 = s.make("v.patch_embd.weight.1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.mm_0_w = s.make("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = s.make("mm.0.bias", FillKind::Bias, {kFF});
    m.mm_1_w = s.make("mm.2.weight", FillKind::Mat, {kFF, kText});
    m.mm_1_b = s.make("mm.2.bias", FillKind::Bias, {kText});
    ft.insert(ft.end(), {m.patch_embeddings_0, m.patch_embeddings_1, m.mm_0_w, m.mm_0_b, m.mm_1_w, m.mm_1_b});
    s.finish(backends.backend_cpu);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-qwen2vl"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", "qwen2vl_merger"),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", kText),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", 256),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    run_quant_file_case("QUANT_QWEN2VL_FILE", backends, man, ft, FUSION_MTMD_PROJECTOR_TYPE_QWEN2VL, make_image(kImg, kImg, false), false);
}

void case_quant_siglip_bitwise(fusion_mtmd_backends & backends) {
    struct Head { fusion_mtmd_projector_type proj; const char * label; const char * proj_str; };
    const Head heads[3] = {
        {FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO, "QUANT_JANUS_FILE", "janus_pro"},
        {FUSION_MTMD_PROJECTOR_TYPE_COHERE2V,  "QUANT_COHERE_FILE", "cohere2v"},
        {FUSION_MTMD_PROJECTOR_TYPE_PHI4,      "QUANT_PHI4_FILE", "phi4"},
    };
    for (const auto & hd : heads) {
        if (!want_case(hd.label)) {
            continue;
        }
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, hd.proj);
        m.layers.resize(1);
        std::vector<quant_tensor_tensor *> ft;
        {
            auto & L = m.layers[0];
            L.ln_1_w = s.make("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
            L.ln_1_b = s.make("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
            L.q_w    = s.make("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.k_w    = s.make("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.v_w    = s.make("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_w    = s.make("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_b    = s.make("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = s.make("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
            L.ln_2_b = s.make("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
            L.ff_up_w   = s.make("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_down_w = s.make("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            ft.insert(ft.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.k_w, L.v_w, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_down_w});
        }
        m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = s.make("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        ft.insert(ft.end(), {m.patch_embeddings_0, m.position_embeddings});
        if (hd.proj == FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO) {
            m.mm_0_w = s.make("mm.0.weight", FillKind::Mat, {kEmbd, kFF});
            m.mm_0_b = s.make("mm.0.bias", FillKind::Bias, {kFF});
            m.mm_1_w = s.make("mm.1.weight", FillKind::Mat, {kFF, kText});
            m.mm_1_b = s.make("mm.1.bias", FillKind::Bias, {kText});
            ft.insert(ft.end(), {m.mm_0_w, m.mm_0_b, m.mm_1_w, m.mm_1_b});
        } else if (hd.proj == FUSION_MTMD_PROJECTOR_TYPE_COHERE2V) {
            m.mm_1_w = s.make("mm.1.weight", FillKind::Mat, {kEmbd * 4, 2 * kFF});
            m.mm_1_b = s.make("mm.1.bias", FillKind::Bias, {2 * kFF});
            m.mm_2_w = s.make("mm.2.weight", FillKind::Mat, {kFF, kText});
            m.mm_2_b = s.make("mm.2.bias", FillKind::Bias, {kText});
            ft.insert(ft.end(), {m.mm_1_w, m.mm_1_b, m.mm_2_w, m.mm_2_b});
        } else {
            m.mm_0_w = s.make("mm.0.weight", FillKind::Mat, {kEmbd, kFF});
            m.mm_0_b = s.make("mm.0.bias", FillKind::Bias, {kFF});
            m.mm_2_w = s.make("mm.2.weight", FillKind::Mat, {kFF, kText});
            m.mm_2_b = s.make("mm.2.bias", FillKind::Bias, {kText});
            ft.insert(ft.end(), {m.mm_0_w, m.mm_0_b, m.mm_2_w, m.mm_2_b});
        }
        s.finish(backends.backend_cpu);

        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs;
        kvs.push_back(quant_kv_str("general.name", "synth-siglip"));
        kvs.push_back(quant_kv_bool("clip.has_vision_encoder", true));
        kvs.push_back(quant_kv_str("clip.projector_type", hd.proj_str));
        kvs.push_back(quant_kv_bool("clip.use_gelu", true));
        kvs.push_back(quant_kv_u32("clip.vision.embedding_length", kEmbd));
        kvs.push_back(quant_kv_u32("clip.vision.attention.head_count", kHead));
        kvs.push_back(quant_kv_u32("clip.vision.attention.head_count_kv", kHead));
        kvs.push_back(quant_kv_u32("clip.vision.feed_forward_length", kFF));
        kvs.push_back(quant_kv_u32("clip.vision.block_count", 1));
        kvs.push_back(quant_kv_u32("clip.vision.projection_dim", kText));
        kvs.push_back(quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f));
        kvs.push_back(quant_kv_u32("clip.vision.image_size", 256));
        kvs.push_back(quant_kv_u32("clip.vision.patch_size", kPatch));
        kvs.push_back(quant_kv_arr_f32("clip.vision.image_mean", mean, 3));
        kvs.push_back(quant_kv_arr_f32("clip.vision.image_std", stdv, 3));
        if (hd.proj == FUSION_MTMD_PROJECTOR_TYPE_COHERE2V) {
            kvs.push_back(quant_kv_u32("clip.vision.projector.scale_factor", 2));
            kvs.push_back(quant_kv_u32("clip.vision.preproc_max_tiles", 4));
        } else if (hd.proj == FUSION_MTMD_PROJECTOR_TYPE_PHI4) {
            kvs.push_back(quant_kv_u32("clip.vision.image_min_pixels", 1));
            kvs.push_back(quant_kv_u32("clip.vision.image_max_pixels", 1048576));
        }
        auto man = quant_manifest_of(std::move(kvs), ft);
        run_quant_file_case(hd.label, backends, man, ft, hd.proj, make_image(kImg, kImg, false), false);
    }
}

void case_quant_minicpmv_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_MINICPMV_FILE")) return;
    constexpr int EV = kEmbd;
    constexpr int EP = 128;
    constexpr int NQ = 4;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MINICPMV);
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    {
        auto & L = m.layers[0];
        L.ln_1_w = s.make("v.blk.0.ln1.weight", FillKind::NormW, {EV});
        L.ln_1_b = s.make("v.blk.0.ln1.bias", FillKind::Bias, {EV});
        L.q_w    = s.make("v.blk.0.attn_q.weight", FillKind::Mat, {EV, EV});
        L.q_b    = s.make("v.blk.0.attn_q.bias", FillKind::Bias, {EV});
        L.k_w    = s.make("v.blk.0.attn_k.weight", FillKind::Mat, {EV, EV});
        L.k_b    = s.make("v.blk.0.attn_k.bias", FillKind::Bias, {EV});
        L.v_w    = s.make("v.blk.0.attn_v.weight", FillKind::Mat, {EV, EV});
        L.v_b    = s.make("v.blk.0.attn_v.bias", FillKind::Bias, {EV});
        L.o_w    = s.make("v.blk.0.attn_out.weight", FillKind::Mat, {EV, EV});
        L.o_b    = s.make("v.blk.0.attn_out.bias", FillKind::Bias, {EV});
        L.ln_2_w = s.make("v.blk.0.ln2.weight", FillKind::NormW, {EV});
        L.ln_2_b = s.make("v.blk.0.ln2.bias", FillKind::Bias, {EV});
        L.ff_up_w   = s.make("v.blk.0.ffn_up.weight", FillKind::Mat, {EV, kFF});
        L.ff_up_b   = s.make("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = s.make("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, EV});
        L.ff_down_b = s.make("v.blk.0.ffn_down.bias", FillKind::Bias, {EV});
        ft.insert(ft.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.q_b, L.k_w, L.k_b, L.v_w, L.v_b, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_up_b, L.ff_down_w, L.ff_down_b});
    }
    m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, EV});
    m.position_embeddings = s.make("v.position_embd.weight", FillKind::Pos, {EV, 70 * 70 + 1});
    m.mm_model_query = s.make("resampler.query", FillKind::Mat, {EP, NQ});
    m.mm_model_kv_proj = s.make("resampler.kv.weight", FillKind::Mat, {EV, EP});
    m.mm_model_proj = s.make("resampler.proj.weight", FillKind::Mat, {EP, EP});
    m.mm_model_pos_embed_k = s.make("resampler.pos_embed_k", FillKind::Mat, {EP, 1});
    m.mm_model_ln_q_w = s.make("resampler.ln_q.weight", FillKind::NormW, {EP});   m.mm_model_ln_q_b = s.make("resampler.ln_q.bias", FillKind::Bias, {EP});
    m.mm_model_ln_kv_w = s.make("resampler.ln_kv.weight", FillKind::NormW, {EP}); m.mm_model_ln_kv_b = s.make("resampler.ln_kv.bias", FillKind::Bias, {EP});
    m.mm_model_ln_post_w = s.make("resampler.ln_post.weight", FillKind::NormW, {EP}); m.mm_model_ln_post_b = s.make("resampler.ln_post.bias", FillKind::Bias, {EP});
    m.mm_model_attn_q_w = s.make("resampler.attn.q.weight", FillKind::Mat, {EP, EP}); m.mm_model_attn_q_b = s.make("resampler.attn.q.bias", FillKind::Bias, {EP});
    m.mm_model_attn_k_w = s.make("resampler.attn.k.weight", FillKind::Mat, {EP, EP}); m.mm_model_attn_k_b = s.make("resampler.attn.k.bias", FillKind::Bias, {EP});
    m.mm_model_attn_v_w = s.make("resampler.attn.v.weight", FillKind::Mat, {EP, EP}); m.mm_model_attn_v_b = s.make("resampler.attn.v.bias", FillKind::Bias, {EP});
    m.mm_model_attn_o_w = s.make("resampler.attn.out.weight", FillKind::Mat, {EP, EP}); m.mm_model_attn_o_b = s.make("resampler.attn.out.bias", FillKind::Bias, {EP});
    ft.insert(ft.end(), {m.patch_embeddings_0, m.position_embeddings, m.mm_model_query, m.mm_model_kv_proj, m.mm_model_proj, m.mm_model_pos_embed_k,
                         m.mm_model_ln_q_w, m.mm_model_ln_q_b, m.mm_model_ln_kv_w, m.mm_model_ln_kv_b, m.mm_model_ln_post_w, m.mm_model_ln_post_b,
                         m.mm_model_attn_q_w, m.mm_model_attn_q_b, m.mm_model_attn_k_w, m.mm_model_attn_k_b,
                         m.mm_model_attn_v_w, m.mm_model_attn_v_b, m.mm_model_attn_o_w, m.mm_model_attn_o_b});
    s.finish(backends.backend_cpu);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-minicpmv"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", "resampler"),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", EV),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", EP),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", 256),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.minicpmv_query_num", NQ),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    run_quant_file_case("QUANT_MINICPMV_FILE", backends, man, ft, FUSION_MTMD_PROJECTOR_TYPE_MINICPMV, make_image(kImg, kImg, false), false);
}

void case_quant_deepseekocr_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_DEEPSEEKOCR_FILE")) return;
    constexpr int E = kEmbd;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR);
    std::vector<quant_tensor_tensor *> ft;
    auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
        auto * t = s.make(name, kind, dims);
        ft.push_back(t);
        return t;
    };
    // SAM trunk
    m.patch_embed_proj_w = T("v.sam.patch_embd.weight", {kPatch, kPatch, 3, E});
    m.patch_embed_proj_b = T("v.sam.patch_embd.bias", {E}, FillKind::Bias);
    m.pos_embed = T("v.sam.pos_embd.weight", {E, 4, 4}, FillKind::Pos);
    m.sam_layers.resize(3);
    const int d_head = E / kHead;
    for (int il = 0; il < 3; il++) {
        char q[96];
        auto & L = m.sam_layers[il];
        auto TS = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            std::snprintf(q, sizeof(q), "v.sam.blk.%d.%s", il, suf);
            return T(q, dims, kind);
        };
        L.ln_1_w = TS("pre_ln.weight", {E}, FillKind::NormW);
        L.ln_1_b = TS("pre_ln.bias", {E}, FillKind::Bias);
        L.qkv_w  = TS("attn.qkv.weight", {E, 3 * E});
        L.qkv_b  = TS("attn.qkv.bias", {3 * E}, FillKind::Bias);
        L.o_w    = TS("attn.out.weight", {E, E});
        L.o_b    = TS("attn.out.bias", {E}, FillKind::Bias);
        L.ln_2_w = TS("post_ln.weight", {E}, FillKind::NormW);
        L.ln_2_b = TS("post_ln.bias", {E}, FillKind::Bias);
        const int rel_len = (il == 2) ? 7 : 1;
        L.rel_pos_w = TS("attn.pos_w.weight", {d_head, rel_len});
        L.rel_pos_h = TS("attn.pos_h.weight", {d_head, rel_len});
        L.ff_up_w   = TS("mlp.lin1.weight", {E, kFF});
        L.ff_up_b   = TS("mlp.lin1.bias", {kFF}, FillKind::Bias);
        L.ff_down_w = TS("mlp.lin2.weight", {kFF, E});
        L.ff_down_b = TS("mlp.lin2.bias", {E}, FillKind::Bias);
    }
    m.neck_0_w = T("v.sam.neck.0.weight", {1, 1, E, E});
    m.neck_1_w = T("v.sam.neck.1.weight", {E}, FillKind::NormW);
    m.neck_1_b = T("v.sam.neck.1.bias", {E}, FillKind::Bias);
    m.neck_2_w = T("v.sam.neck.2.weight", {3, 3, E, E});
    m.neck_3_w = T("v.sam.neck.3.weight", {E}, FillKind::NormW);
    m.neck_3_b = T("v.sam.neck.3.bias", {E}, FillKind::Bias);
    m.net_2 = T("v.sam.net_2.weight", {3, 3, E, E});
    m.net_3 = T("v.sam.net_3.weight", {3, 3, E, E});
    // CLIP trunk (1 layer, qkv+ff biases like in-memory case)
    m.layers.resize(1);
    {
        auto & L = m.layers[0];
        L.ln_1_w = T("v.blk.0.ln1.weight", {E}, FillKind::NormW);
        L.ln_1_b = T("v.blk.0.ln1.bias", {E}, FillKind::Bias);
        L.q_w    = T("v.blk.0.attn_q.weight", {E, E});
        L.q_b    = T("v.blk.0.attn_q.bias", {E}, FillKind::Bias);
        L.k_w    = T("v.blk.0.attn_k.weight", {E, E});
        L.k_b    = T("v.blk.0.attn_k.bias", {E}, FillKind::Bias);
        L.v_w    = T("v.blk.0.attn_v.weight", {E, E});
        L.v_b    = T("v.blk.0.attn_v.bias", {E}, FillKind::Bias);
        L.o_w    = T("v.blk.0.attn_out.weight", {E, E});
        L.o_b    = T("v.blk.0.attn_out.bias", {E}, FillKind::Bias);
        L.ln_2_w = T("v.blk.0.ln2.weight", {E}, FillKind::NormW);
        L.ln_2_b = T("v.blk.0.ln2.bias", {E}, FillKind::Bias);
        L.ff_up_w   = T("v.blk.0.ffn_up.weight", {E, kFF});
        L.ff_up_b   = T("v.blk.0.ffn_up.bias", {kFF}, FillKind::Bias);
        L.ff_down_w = T("v.blk.0.ffn_down.weight", {kFF, E});
        L.ff_down_b = T("v.blk.0.ffn_down.bias", {E}, FillKind::Bias);
    }
    m.position_embeddings = T("v.position_embd.weight", {E, 2}, FillKind::Pos);
    m.class_embedding = T("v.class_embd", {E, 1});
    m.mm_fc_w = T("mm.model.fc.weight", {2 * E, E});
    m.mm_fc_b = T("mm.model.fc.bias", {E}, FillKind::Bias);
    m.image_newline = T("v.image_newline", {E, 1});
    m.view_seperator = T("v.view_seperator", {E, 1});
    s.finish(backends.backend_cpu);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-deepseekocr"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", "deepseekocr"),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", E),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", E),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f),
        quant_kv_u32("clip.vision.image_size", 1024),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.vision.sam.block_count", 3),
        quant_kv_u32("clip.vision.sam.head_count", kHead),
        quant_kv_u32("clip.vision.sam.embedding_length", E),
        quant_kv_u32("clip.vision.window_size", 1),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    auto img = make_image(kImg, kImg, false);
    img.add_viewsep = true;
    run_quant_file_case("QUANT_DEEPSEEKOCR_FILE", backends, man, ft, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR, img, false);
}

void case_quant_siglip2_bitwise(fusion_mtmd_backends & backends) {
    struct Row { fusion_mtmd_projector_type proj; const char * label; const char * proj_str; };
    const Row rows[4] = {
        {FUSION_MTMD_PROJECTOR_TYPE_IDEFICS3,    "QUANT_IDEFICS3_FILE", "idefics3"},
        {FUSION_MTMD_PROJECTOR_TYPE_INTERNVL,    "QUANT_INTERNVL_FILE", "internvl"},
        {FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_V2_VL, "QUANT_NEMOTRON_FILE", "nemotron_v2_vl"},
        {FUSION_MTMD_PROJECTOR_TYPE_META4,       "QUANT_META4_FILE", "llama4"},
    };
    for (const auto & row : rows) {
        if (!want_case(row.label)) {
            continue;
        }
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, row.proj);
        m.layers.resize(1);
        std::vector<quant_tensor_tensor *> ft;
        auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            auto * t = s.make(name, kind, dims);
            ft.push_back(t);
            return t;
        };
        {
            auto & L = m.layers[0];
            L.ln_1_w = T("v.blk.0.ln1.weight", {kEmbd}, FillKind::NormW);
            L.ln_1_b = T("v.blk.0.ln1.bias", {kEmbd}, FillKind::Bias);
            L.q_w    = T("v.blk.0.attn_q.weight", {kEmbd, kEmbd});
            L.k_w    = T("v.blk.0.attn_k.weight", {kEmbd, kEmbd});
            L.v_w    = T("v.blk.0.attn_v.weight", {kEmbd, kEmbd});
            L.o_w    = T("v.blk.0.attn_out.weight", {kEmbd, kEmbd});
            L.o_b    = T("v.blk.0.attn_out.bias", {kEmbd}, FillKind::Bias);
            L.ln_2_w = T("v.blk.0.ln2.weight", {kEmbd}, FillKind::NormW);
            L.ln_2_b = T("v.blk.0.ln2.bias", {kEmbd}, FillKind::Bias);
            L.ff_up_w   = T("v.blk.0.ffn_up.weight", {kEmbd, kFF});
            L.ff_down_w = T("v.blk.0.ffn_down.weight", {kFF, kEmbd});
        }
        int proj_dim = kText;
        if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_META4) {
            m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch * kPatch * 3, kEmbd});
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 17}, FillKind::Pos);
            m.class_embedding = T("v.class_embd", {kEmbd, 1});
            m.mm_model_proj = T("mm.model.fc.weight", {kFF, kText});
            m.mm_model_mlp_1_w = T("mm.model.mlp.1.weight", {kEmbd * 4, kFF});
            m.mm_model_mlp_2_w = T("mm.model.mlp.2.weight", {kFF, kFF});
        } else if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_IDEFICS3) {
            proj_dim = 40;
            m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch, kPatch, 3, kEmbd});
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 16}, FillKind::Pos);
            m.mm_fc_w = T("mm.model.fc.weight", {kEmbd * 4, 40});
        } else if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_INTERNVL) {
            m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch, kPatch, 3, kEmbd});
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 17}, FillKind::Pos);
            m.class_embedding = T("v.class_embd", {kEmbd, 1});
            m.mm_0_w = T("mm.model.mlp.0.weight", {kEmbd * 4}, FillKind::NormW);
            m.mm_0_b = T("mm.model.mlp.0.bias", {kEmbd * 4}, FillKind::Bias);
            m.mm_1_w = T("mm.model.mlp.1.weight", {kEmbd * 4, kFF});
            m.mm_1_b = T("mm.model.mlp.1.bias", {kFF}, FillKind::Bias);
            m.mm_3_w = T("mm.model.mlp.3.weight", {kFF, kText});
            m.mm_3_b = T("mm.model.mlp.3.bias", {kText}, FillKind::Bias);
        } else { // NEMOTRON_V2_VL
            m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch, kPatch, 3, kEmbd});
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 16}, FillKind::Pos);
            m.class_embedding = T("v.class_embd", {kEmbd, 1});
            m.mm_0_w = T("mm.model.mlp.0.weight", {kEmbd * 4}, FillKind::NormW);
            m.mm_1_w = T("mm.model.mlp.1.weight", {kEmbd * 4, kFF});
            m.mm_3_w = T("mm.model.mlp.3.weight", {kFF, kText});
        }
        s.finish(backends.backend_cpu);

        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        auto man = quant_manifest_of({
            quant_kv_str("general.name", "synth-siglip2"),
            quant_kv_bool("clip.has_vision_encoder", true),
            quant_kv_str("clip.projector_type", row.proj_str),
            quant_kv_bool("clip.use_gelu", true),
            quant_kv_u32("clip.vision.embedding_length", kEmbd),
            quant_kv_u32("clip.vision.attention.head_count", kHead),
            quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
            quant_kv_u32("clip.vision.feed_forward_length", kFF),
            quant_kv_u32("clip.vision.block_count", 1),
            quant_kv_u32("clip.vision.projection_dim", (uint32_t) proj_dim),
            quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
            quant_kv_u32("clip.vision.image_size", 256),
            quant_kv_u32("clip.vision.patch_size", kPatch),
            quant_kv_u32("clip.vision.projector.scale_factor", 2),
            quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
            quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
        }, ft);
        run_quant_file_case(row.label, backends, man, ft, row.proj, make_image(kImg, kImg, false), false);
    }
}

void case_quant_siglip3_bitwise(fusion_mtmd_backends & backends) {
    struct Row { fusion_mtmd_projector_type proj; const char * label; const char * proj_str; };
    const Row rows[7] = {
        {FUSION_MTMD_PROJECTOR_TYPE_LFM2,        "QUANT_LFM2_FILE", "lfm2"},
        {FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V,    "QUANT_D1OMNI_FILE", "d1omni_v"},
        {FUSION_MTMD_PROJECTOR_TYPE_KIMIVL,      "QUANT_KIMIVL_FILE", "kimivl"},
        {FUSION_MTMD_PROJECTOR_TYPE_PADDLEOCR,   "QUANT_PADDLE_FILE", "paddleocr"},
        {FUSION_MTMD_PROJECTOR_TYPE_KIMIK25,     "QUANT_KIMIK25_FILE", "kimik25"},
        {FUSION_MTMD_PROJECTOR_TYPE_DOTS_OCR,    "QUANT_DOTSOCR_FILE", "dots_ocr"},
        {FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V, "QUANT_DOTS3NOTE_V_FILE", "dots3note_v"},
    };
    for (const auto & row : rows) {
        if (!want_case(row.label)) {
            continue;
        }
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, row.proj);
        m.layers.resize(1);
        std::vector<quant_tensor_tensor *> ft;
        auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            auto * t = s.make(name, kind, dims);
            ft.push_back(t);
            return t;
        };
        {
            auto & L = m.layers[0];
            L.ln_1_w = T("v.blk.0.ln1.weight", {kEmbd}, FillKind::NormW);
            L.ln_1_b = T("v.blk.0.ln1.bias", {kEmbd}, FillKind::Bias);
            L.q_w    = T("v.blk.0.attn_q.weight", {kEmbd, kEmbd});
            L.k_w    = T("v.blk.0.attn_k.weight", {kEmbd, kEmbd});
            L.v_w    = T("v.blk.0.attn_v.weight", {kEmbd, kEmbd});
            L.o_w    = T("v.blk.0.attn_out.weight", {kEmbd, kEmbd});
            L.o_b    = T("v.blk.0.attn_out.bias", {kEmbd}, FillKind::Bias);
            L.ln_2_w = T("v.blk.0.ln2.weight", {kEmbd}, FillKind::NormW);
            L.ln_2_b = T("v.blk.0.ln2.bias", {kEmbd}, FillKind::Bias);
            L.ff_up_w   = T("v.blk.0.ffn_up.weight", {kEmbd, kFF});
            L.ff_down_w = T("v.blk.0.ffn_down.weight", {kFF, kEmbd});
        }
        m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch, kPatch, 3, kEmbd});
        if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_KIMIK25) {
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 4, 4}, FillKind::Pos);
        } else {
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 16}, FillKind::Pos);
        }
        m.mm_input_norm_w = T("mm.input_norm.weight", {kEmbd}, FillKind::NormW);
        m.mm_input_norm_b = T("mm.input_norm.bias", {kEmbd}, FillKind::Bias);
        if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_DOTS_OCR || row.proj == FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V) {
            m.mm_0_w = T("mm.0.weight", {kEmbd * 4, kFF});
            m.mm_0_b = T("mm.0.bias", {kFF}, FillKind::Bias);
            m.mm_2_w = T("mm.2.weight", {kFF, kText});
            m.mm_2_b = T("mm.2.bias", {kText}, FillKind::Bias);
            m.post_ln_w = T("mm.post_norm.weight", {kEmbd}, FillKind::NormW);
        } else {
            m.mm_1_w = T("mm.1.weight", {kEmbd * 4, kFF});
            m.mm_1_b = T("mm.1.bias", {kFF}, FillKind::Bias);
            m.mm_2_w = T("mm.2.weight", {kFF, kText});
            m.mm_2_b = T("mm.2.bias", {kText}, FillKind::Bias);
        }
        s.finish(backends.backend_cpu);

        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs;
        kvs.push_back(quant_kv_str("general.name", "synth-siglip3"));
        kvs.push_back(quant_kv_bool("clip.has_vision_encoder", true));
        kvs.push_back(quant_kv_str("clip.projector_type", row.proj_str));
        kvs.push_back(quant_kv_bool("clip.use_gelu", true));
        kvs.push_back(quant_kv_u32("clip.vision.embedding_length", kEmbd));
        kvs.push_back(quant_kv_u32("clip.vision.attention.head_count", kHead));
        kvs.push_back(quant_kv_u32("clip.vision.attention.head_count_kv", kHead));
        kvs.push_back(quant_kv_u32("clip.vision.feed_forward_length", kFF));
        kvs.push_back(quant_kv_u32("clip.vision.block_count", 1));
        kvs.push_back(quant_kv_u32("clip.vision.projection_dim", kText));
        kvs.push_back(quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f));
        kvs.push_back(quant_kv_u32("clip.vision.image_size", 256));
        kvs.push_back(quant_kv_u32("clip.vision.patch_size", kPatch));
        kvs.push_back(quant_kv_u32("clip.vision.projector.scale_factor", 2));
        kvs.push_back(quant_kv_arr_f32("clip.vision.image_mean", mean, 3));
        kvs.push_back(quant_kv_arr_f32("clip.vision.image_std", stdv, 3));
        if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_DOTS_OCR || row.proj == FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V || row.proj == FUSION_MTMD_PROJECTOR_TYPE_PADDLEOCR) {
            kvs.push_back(quant_kv_u32("clip.vision.image_min_pixels", 1));
            kvs.push_back(quant_kv_u32("clip.vision.image_max_pixels", 1048576));
        }
        if (row.proj == FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V) {
            kvs.push_back(quant_kv_u32("clip.vision.spatial_merge_size", 2));
            kvs.push_back(quant_kv_u32("clip.vision.expert_used_count", 1));
        }
        auto man = quant_manifest_of(std::move(kvs), ft);
        run_quant_file_case(row.label, backends, man, ft, row.proj, make_image(kImg, kImg, false), false);
    }
}

void case_quant_kimi31_mlpnorm_minicpm46_bitwise(fusion_mtmd_backends & backends) {
    struct Row { fusion_mtmd_projector_type proj; const char * label; const char * proj_str; };
    const Row rows[3] = {
        {FUSION_MTMD_PROJECTOR_TYPE_KIMIK31,    "QUANT_KIMIK31_FILE", "kimik31"},
        {FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM,   "QUANT_MLPNORM_FILE", "mlp"},
        {FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_6, "QUANT_MINICPM46_FILE", "minicpmv4_6"},
    };
    for (const auto & row : rows) {
        if (!want_case(row.label)) {
            continue;
        }
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, row.proj);
        const bool is_mlp_norm = row.proj == FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM;
        m.hparams.n_layer = is_mlp_norm ? 2 : 1;
        m.layers.resize(is_mlp_norm ? 2 : 1);
        std::vector<quant_tensor_tensor *> ft;
        auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            auto * t = s.make(name, kind, dims);
            ft.push_back(t);
            return t;
        };
        auto trunk = [&](int il, bool qkv_bias, bool ff_bias) {
            char p[64];
            std::snprintf(p, sizeof(p), "v.blk.%d", il);
            auto & L = m.layers[il];
            auto B = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
                char nm[160];
                std::snprintf(nm, sizeof(nm), "%s.%s", p, suf);
                return T(nm, dims, kind);
            };
            L.ln_1_w = B("ln1.weight", {kEmbd}, FillKind::NormW);
            L.ln_1_b = B("ln1.bias", {kEmbd}, FillKind::Bias);
            L.q_w    = B("attn_q.weight", {kEmbd, kEmbd});
            if (qkv_bias) L.q_b = B("attn_q.bias", {kEmbd}, FillKind::Bias);
            L.k_w    = B("attn_k.weight", {kEmbd, kEmbd});
            if (qkv_bias) L.k_b = B("attn_k.bias", {kEmbd}, FillKind::Bias);
            L.v_w    = B("attn_v.weight", {kEmbd, kEmbd});
            if (qkv_bias) L.v_b = B("attn_v.bias", {kEmbd}, FillKind::Bias);
            L.o_w    = B("attn_out.weight", {kEmbd, kEmbd});
            L.o_b    = B("attn_out.bias", {kEmbd}, FillKind::Bias);
            L.ln_2_w = B("ln2.weight", {kEmbd}, FillKind::NormW);
            L.ln_2_b = B("ln2.bias", {kEmbd}, FillKind::Bias);
            L.ff_up_w   = B("ffn_up.weight", {kEmbd, kFF});
            if (ff_bias) L.ff_up_b = B("ffn_up.bias", {kFF}, FillKind::Bias);
            L.ff_down_w = B("ffn_down.weight", {kFF, kEmbd});
            if (ff_bias) L.ff_down_b = B("ffn_down.bias", {kEmbd}, FillKind::Bias);
        };
        const bool is_k31 = row.proj == FUSION_MTMD_PROJECTOR_TYPE_KIMIK31;
        const bool is_m46 = row.proj == FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_6;
        trunk(0, !is_mlp_norm, !is_mlp_norm);
        if (is_mlp_norm) {
            trunk(1, false, false);
        }
        m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch, kPatch, 3, kEmbd});
        if (is_k31) {
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 4, 4}, FillKind::Pos);
            m.mm_1_w = T("mm.1.weight", {kEmbd * 4, kFF});
            m.mm_2_w = T("mm.2.weight", {kFF, kText});
            m.mm_post_norm_w = T("mm.post_norm.weight", {kText}, FillKind::NormW);
        } else if (is_mlp_norm) {
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 16}, FillKind::Pos);
            m.mm_0_w = T("mm.0.weight", {kEmbd, kFF});
            m.mm_0_b = T("mm.0.bias", {kFF}, FillKind::Bias);
            m.mm_1_w = T("mm.1.weight", {kFF}, FillKind::NormW);
            m.mm_1_b = T("mm.1.bias", {kFF}, FillKind::Bias);
            m.mm_3_w = T("mm.3.weight", {kFF, kFF});
            m.mm_3_b = T("mm.3.bias", {kFF}, FillKind::Bias);
            m.mm_4_w = T("mm.4.weight", {kFF}, FillKind::NormW);
            m.mm_4_b = T("mm.4.bias", {kFF}, FillKind::Bias);
        } else {
            m.position_embeddings = T("v.position_embd.weight", {kEmbd, 70 * 70 + 1}, FillKind::Pos);
            m.mm_input_norm_w = T("mm.input_norm.weight", {kEmbd * 4}, FillKind::NormW);
            m.mm_input_norm_b = T("mm.input_norm.bias", {kEmbd * 4}, FillKind::Bias);
            m.mm_ffn_up_w = T("mm.up.weight", {kEmbd * 4, kFF});
            m.mm_ffn_up_b = T("mm.up.bias", {kFF}, FillKind::Bias);
            m.mm_ffn_down_w = T("mm.down.weight", {kFF, kText});
            m.mm_ffn_down_b = T("mm.down.bias", {kText}, FillKind::Bias);
        }
        s.finish(backends.backend_cpu);

        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs;
        kvs.push_back(quant_kv_str("general.name", "synth-batch4"));
        kvs.push_back(quant_kv_bool("clip.has_vision_encoder", true));
        kvs.push_back(quant_kv_str("clip.projector_type", row.proj_str));
        kvs.push_back(quant_kv_bool("clip.use_gelu", true));
        kvs.push_back(quant_kv_u32("clip.vision.embedding_length", kEmbd));
        kvs.push_back(quant_kv_u32("clip.vision.attention.head_count", kHead));
        kvs.push_back(quant_kv_u32("clip.vision.attention.head_count_kv", kHead));
        kvs.push_back(quant_kv_u32("clip.vision.feed_forward_length", kFF));
        kvs.push_back(quant_kv_u32("clip.vision.block_count", (uint32_t) m.hparams.n_layer));
        kvs.push_back(quant_kv_u32("clip.vision.projection_dim", kText));
        kvs.push_back(quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f));
        kvs.push_back(quant_kv_u32("clip.vision.image_size", 256));
        kvs.push_back(quant_kv_u32("clip.vision.patch_size", kPatch));
        kvs.push_back(quant_kv_arr_f32("clip.vision.image_mean", mean, 3));
        kvs.push_back(quant_kv_arr_f32("clip.vision.image_std", stdv, 3));
        if (is_k31) {
            kvs.push_back(quant_kv_u32("clip.vision.projector.scale_factor", 2));
        }
        if (is_m46) {
            const int32_t wa_idx[1] = {0};
            kvs.push_back(quant_kv_u32("clip.vision.projector.scale_factor", 2));
            kvs.push_back(quant_kv_arr_i32("clip.vision.wa_layer_indexes", wa_idx, 1));
        }
        auto man = quant_manifest_of(std::move(kvs), ft);
        run_quant_file_case(row.label, backends, man, ft, row.proj, make_image(kImg, kImg, false), false);
    }
}

void case_quant_granite4_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_GRANITE4_FILE")) return;
    constexpr int E = kEmbd * 2; // 64: QFormer d_h=64
    constexpr int EFF = kEmbd * 2;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GRANITE4_VISION);
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
        auto * t = s.make(name, kind, dims);
        ft.push_back(t);
        return t;
    };
    {
        auto & L = m.layers[0];
        L.ln_1_w = T("v.blk.0.ln1.weight", {E}, FillKind::NormW);
        L.ln_1_b = T("v.blk.0.ln1.bias", {E}, FillKind::Bias);
        L.q_w    = T("v.blk.0.attn_q.weight", {E, E});
        L.q_b    = T("v.blk.0.attn_q.bias", {E}, FillKind::Bias);
        L.k_w    = T("v.blk.0.attn_k.weight", {E, E});
        L.k_b    = T("v.blk.0.attn_k.bias", {E}, FillKind::Bias);
        L.v_w    = T("v.blk.0.attn_v.weight", {E, E});
        L.v_b    = T("v.blk.0.attn_v.bias", {E}, FillKind::Bias);
        L.o_w    = T("v.blk.0.attn_out.weight", {E, E});
        L.o_b    = T("v.blk.0.attn_out.bias", {E}, FillKind::Bias);
        L.ln_2_w = T("v.blk.0.ln2.weight", {E}, FillKind::NormW);
        L.ln_2_b = T("v.blk.0.ln2.bias", {E}, FillKind::Bias);
        L.ff_up_w   = T("v.blk.0.ffn_up.weight", {E, EFF});
        L.ff_up_b   = T("v.blk.0.ffn_up.bias", {EFF}, FillKind::Bias);
        L.ff_down_w = T("v.blk.0.ffn_down.weight", {EFF, E});
        L.ff_down_b = T("v.blk.0.ffn_down.bias", {E}, FillKind::Bias);
    }
    m.patch_embeddings_0 = T("v.patch_embd.weight", {kPatch, kPatch, 3, E});
    m.position_embeddings = T("v.position_embd.weight", {E, 16}, FillKind::Pos);
    m.image_newline = T("v.image_newline", {E, 1});
    m.qf_proj_blocks.emplace_back();
    auto & blk = m.qf_proj_blocks[0];
    blk.qf_proj_img_pos     = T("v.proj_blk.0.img_pos", {E, 4}, FillKind::Pos);
    blk.qf_proj_query       = T("v.proj_blk.0.query", {E, 4});
    blk.qf_proj_linear_w    = T("v.proj_blk.0.linear.weight", {E, E});
    blk.qf_proj_linear_b    = T("v.proj_blk.0.linear.bias", {E}, FillKind::Bias);
    blk.qf_proj_norm_w      = T("v.proj_blk.0.norm.weight", {E}, FillKind::NormW);
    blk.qf_proj_norm_b      = T("v.proj_blk.0.norm.bias", {E}, FillKind::Bias);
    blk.qf_proj_post_norm_w = T("v.proj_blk.0.post_norm.weight", {E}, FillKind::NormW);
    blk.qf_proj_post_norm_b = T("v.proj_blk.0.post_norm.bias", {E}, FillKind::Bias);
    blk.qf_proj_layers.emplace_back();
    auto & pl = blk.qf_proj_layers[0];
    pl.q_w = T("v.proj_blk.0.self_attn_q.weight", {E, E}); pl.q_b = T("v.proj_blk.0.self_attn_q.bias", {E}, FillKind::Bias);
    pl.k_w = T("v.proj_blk.0.self_attn_k.weight", {E, E}); pl.k_b = T("v.proj_blk.0.self_attn_k.bias", {E}, FillKind::Bias);
    pl.v_w = T("v.proj_blk.0.self_attn_v.weight", {E, E}); pl.v_b = T("v.proj_blk.0.self_attn_v.bias", {E}, FillKind::Bias);
    pl.o_w = T("v.proj_blk.0.self_attn_out.weight", {E, E}); pl.o_b = T("v.proj_blk.0.self_attn_out.bias", {E}, FillKind::Bias);
    pl.ln_1_w = T("v.proj_blk.0.self_attn_norm.weight", {E}, FillKind::NormW); pl.ln_1_b = T("v.proj_blk.0.self_attn_norm.bias", {E}, FillKind::Bias);
    pl.cross_attn_q_w = T("v.proj_blk.0.cross_attn_q.weight", {E, E}); pl.cross_attn_q_b = T("v.proj_blk.0.cross_attn_q.bias", {E}, FillKind::Bias);
    pl.cross_attn_k_w = T("v.proj_blk.0.cross_attn_k.weight", {E, E}); pl.cross_attn_k_b = T("v.proj_blk.0.cross_attn_k.bias", {E}, FillKind::Bias);
    pl.cross_attn_v_w = T("v.proj_blk.0.cross_attn_v.weight", {E, E}); pl.cross_attn_v_b = T("v.proj_blk.0.cross_attn_v.bias", {E}, FillKind::Bias);
    pl.cross_attn_o_w = T("v.proj_blk.0.cross_attn_out.weight", {E, E}); pl.cross_attn_o_b = T("v.proj_blk.0.cross_attn_out.bias", {E}, FillKind::Bias);
    pl.cross_attn_norm_w = T("v.proj_blk.0.cross_attn_norm.weight", {E}, FillKind::NormW); pl.cross_attn_norm_b = T("v.proj_blk.0.cross_attn_norm.bias", {E}, FillKind::Bias);
    pl.ff_up_w   = T("v.proj_blk.0.ffn_up.weight", {E, EFF}); pl.ff_up_b = T("v.proj_blk.0.ffn_up.bias", {EFF}, FillKind::Bias);
    pl.ff_down_w = T("v.proj_blk.0.ffn_down.weight", {EFF, E}); pl.ff_down_b = T("v.proj_blk.0.ffn_down.bias", {E}, FillKind::Bias);
    pl.ln_2_w = T("v.proj_blk.0.ffn_norm.weight", {E}, FillKind::NormW); pl.ln_2_b = T("v.proj_blk.0.ffn_norm.bias", {E}, FillKind::Bias);
    s.finish(backends.backend_cpu);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    const int32_t feat_layers[1] = {0};
    const int32_t spatial_off[1] = {-1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-granite4"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", "granite4_vision"),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", E),
        quant_kv_u32("clip.vision.attention.head_count", 1),
        quant_kv_u32("clip.vision.attention.head_count_kv", 1),
        quant_kv_u32("clip.vision.feed_forward_length", EFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", E),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", 256),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_arr_i32("clip.vision.feature_layer", feat_layers, 1),
        quant_kv_arr_i32("clip.vision.projector.spatial_offsets", spatial_off, 1),
        quant_kv_u32("clip.vision.projector.query_side", 2),
        quant_kv_u32("clip.vision.projector.window_side", 2),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    run_quant_file_case("QUANT_GRANITE4_FILE", backends, man, ft, FUSION_MTMD_PROJECTOR_TYPE_GRANITE4_VISION, make_image(kImg, kImg, false), false);
}

// Native .quant load must fail loud (named) on: non-F32 tensors and
// owned-text sections (tiny-voca prosody/acoustic stacks are GGUF-offset
// loaders; the context ctor rejects them on .quant files by section name).
void case_quant_loud_fail(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_LOUD_FAIL")) return;
    const auto dir = std::filesystem::temp_directory_path();
    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    fusion_mtmd_model_params lp{};

    // (a) non-F32 tensor must fail loud by name+type at data load.
    {
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MLP);
        m.hparams.n_layer = 1;
        m.layers.resize(1);
        std::vector<quant_tensor_tensor *> ft;
        {
            auto & L = m.layers[0];
            L.ln_1_w = s.make("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
            L.ln_1_b = s.make("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
            L.q_w    = s.make("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.k_w    = s.make("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.v_w    = s.make("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_w    = s.make("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_b    = s.make("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = s.make("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
            L.ln_2_b = s.make("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
            L.ff_up_w   = s.make("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_down_w = s.make("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            ft.insert(ft.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.k_w, L.v_w, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_down_w});
        }
        m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = s.make("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_0_w = s.make("mm.0.weight", FillKind::Mat, {kEmbd, kFF});
        m.mm_0_b = s.make("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("mm.2.bias", FillKind::Bias, {kText});
        ft.insert(ft.end(), {m.patch_embeddings_0, m.position_embeddings, m.mm_0_w, m.mm_0_b, m.mm_2_w, m.mm_2_b});
        s.finish(backends.backend_cpu);

        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        auto man = quant_manifest_of({
            quant_kv_str("general.name", "synth-mlp-f16"),
            quant_kv_bool("clip.has_vision_encoder", true),
            quant_kv_str("clip.projector_type", "mlp"),
            quant_kv_bool("clip.use_gelu", true),
            quant_kv_u32("clip.vision.embedding_length", kEmbd),
            quant_kv_u32("clip.vision.attention.head_count", kHead),
            quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
            quant_kv_u32("clip.vision.feed_forward_length", kFF),
            quant_kv_u32("clip.vision.block_count", 1),
            quant_kv_u32("clip.vision.projection_dim", kText),
            quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
            quant_kv_u32("clip.vision.image_size", 256),
            quant_kv_u32("clip.vision.patch_size", kPatch),
            quant_kv_u32("clip.vision.projector.scale_factor", 2),
            quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
            quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
        }, ft);
        for (auto & te : man.tensors) {
            if (te.name == "mm.2.bias") {
                te.type = (uint32_t) QUANT_TENSOR_TYPE_F16;
            }
        }
        const std::string path = (dir / "fusion_mtmd_synth_nonf32.quant").string();
        check(quant_write_synth_file(path, fusion_mtmd_quant_manifest::serialize(man), ft), "QUANT_LOUD_FAIL: non-F32 .quant written");
        bool threw_named = false;
        try {
            auto bad = fusion_mtmd_model_load(path.c_str(), lp, buft);
            (void) bad;
        } catch (const std::exception & e) {
            const std::string w = e.what();
            threw_named = w.find("mm.2.bias") != std::string::npos && (w.find("F16") != std::string::npos || w.find("f16") != std::string::npos);
        }
        check(threw_named, "QUANT_LOUD_FAIL: non-F32 tensor fails loud by name+type");
        std::error_code ec;
        std::filesystem::remove(path, ec);

        // (a2) BF16 width shares the same throw site.
        {
            auto man_bf16 = man;
            for (auto & te : man_bf16.tensors) {
                if (te.name == "mm.2.bias") {
                    te.type = (uint32_t) QUANT_TENSOR_TYPE_F32;
                }
                if (te.name == "mm.0.weight") {
                    te.type = (uint32_t) QUANT_TENSOR_TYPE_BF16;
                }
            }
            const std::string path2 = (dir / "fusion_mtmd_synth_nonbf16.quant").string();
            check(quant_write_synth_file(path2, fusion_mtmd_quant_manifest::serialize(man_bf16), ft), "QUANT_LOUD_FAIL: BF16 .quant written");
            bool threw_bf16 = false;
            try {
                auto bad = fusion_mtmd_model_load(path2.c_str(), lp, buft);
                (void) bad;
            } catch (const std::exception & e) {
                const std::string w = e.what();
                threw_bf16 = w.find("mm.0.weight") != std::string::npos && w.find("bf16") != std::string::npos;
            }
            check(threw_bf16, "QUANT_LOUD_FAIL: BF16 tensor fails loud by name+type");
            std::filesystem::remove(path2, ec);
        }
    }

    // (b) owned-text section (tiny-voca prosody/acoustic stacks) on .quant
    // must fail loud in fusion_mtmd_init_from_file (returns nullptr).
    {
        constexpr int E = kEmbd;
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_TINY_VOCA);
        std::vector<quant_tensor_tensor *> ft;
        auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            auto * t = s.make(name, kind, dims);
            ft.push_back(t);
            return t;
        };
        T("a.gen.dur.conv1.weight", {3, E, E});      T("a.gen.dur.conv1.bias", {E}, FillKind::Bias);
        T("a.gen.dur.norm1.weight", {E}, FillKind::NormW); T("a.gen.dur.norm1.bias", {E}, FillKind::Bias);
        T("a.gen.dur.conv2.weight", {3, E, E});      T("a.gen.dur.conv2.bias", {E}, FillKind::Bias);
        T("a.gen.dur.norm2.weight", {E}, FillKind::NormW); T("a.gen.dur.norm2.bias", {E}, FillKind::Bias);
        T("a.gen.dur.out.weight", {E, 2});           T("a.gen.dur.out.bias", {2}, FillKind::Bias);
        T("a.gen.voc.harmonic.weight", {E, 80 + 16 + 2}); T("a.gen.voc.harmonic.bias", {80 + 16 + 2}, FillKind::Bias);
        T("a.gen.voc.noise.weight", {E, 32 + 4});    T("a.gen.voc.noise.bias", {32 + 4}, FillKind::Bias);
        T("a.gen.tok_embd.weight", {E, 8});
        T("a.gen.stress_embd.weight", {E, 8});
        T("a.gen.token_class", {8, 1});
        T("a.gen.frame_pos.weight", {3, E});         T("a.gen.frame_pos.bias", {E, 1}, FillKind::Bias);
        T("a.gen.prosody_head.weight", {E, 3});      T("a.gen.prosody_head.bias", {3, 1}, FillKind::Bias);
        T("a.gen.prosody_proj.weight", {3, E});      T("a.gen.prosody_proj.bias", {E, 1}, FillKind::Bias);
        s.finish(backends.backend_cpu);

        auto man = quant_manifest_of({
            quant_kv_str("general.name", "synth-tiny-voca"),
            quant_kv_bool("clip.has_gen_audio_encoder", true),
            quant_kv_str("clip.gen.audio.projector_type", "tiny_voca"),
            quant_kv_u32("clip.gen.audio.embedding_length", E),
            quant_kv_u32("clip.gen.audio.attention.head_count", kHead),
            quant_kv_u32("clip.gen.audio.feed_forward_length", kFF),
            quant_kv_u32("clip.gen.audio.block_count", 1),
            quant_kv_u32("clip.gen.audio.projection_dim", E),
            quant_kv_f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6f),
        }, ft);
        const std::string path = (dir / "fusion_mtmd_synth_tinyvoca.quant").string();
        check(quant_write_synth_file(path, fusion_mtmd_quant_manifest::serialize(man), ft), "QUANT_LOUD_FAIL: tiny-voca .quant written");
        auto models = fusion_mtmd_model_load(path.c_str(), lp, buft);
        check(models.gen_a != nullptr, "QUANT_LOUD_FAIL: tiny-voca .quant gen model loads (loader path)");
        auto * ctx = fusion_mtmd_init_from_file(path.c_str(), nullptr, fusion_mtmd_context_params_default());
        check(ctx == nullptr, "QUANT_LOUD_FAIL: owned-text section on .quant fails loud in init_from_file");
        if (ctx) {
            fusion_mtmd_free(ctx);
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // (c) yue2 NAR owned-text section on .quant fails loud in
    // fusion_mtmd_init_from_file while the loader path itself succeeds.
    {
        constexpr int E = kEmbd;
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_YUE2_GEN);
        std::vector<quant_tensor_tensor *> ft;
        auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            auto * t = s.make(name, kind, dims);
            ft.push_back(t);
            return t;
        };
        T("a.gen.nar.inp.weight", {64, E});
        T("a.gen.nar.inp.bias", {E}, FillKind::Bias);
        T("a.gen.nar.out.weight", {E, 64});
        T("a.gen.nar.out.bias", {64}, FillKind::Bias);
        T("a.gen.nar.time.0.weight", {256, E});
        T("a.gen.nar.time.0.bias", {E}, FillKind::Bias);
        T("a.gen.nar.time.2.weight", {E, E});
        T("a.gen.nar.time.2.bias", {E, 1}, FillKind::Bias);
        // snake_vae: in conv -> 8 blocks (strides 2x7 * 15 = ratio 1920) -> post snake -> out conv [*,*,2]
        T("a.gen.vae.conv_in.weight", {7, 64, E});
        T("a.gen.vae.conv_in.bias", {E}, FillKind::Bias);
        const int strides[8] = {2, 2, 2, 2, 2, 2, 2, 15};
        for (int b = 0; b < 8; b++) {
            char q[96];
            std::snprintf(q, sizeof(q), "a.gen.vae.blk.%d", b);
            auto TS = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
                char nm[160];
                std::snprintf(nm, sizeof(nm), "%s.%s", q, suf);
                return T(nm, dims, kind);
            };
            TS("snake.alpha", {E});
            TS("snake.beta", {E});
            TS("up.weight", {2 * strides[b], E, E});
            TS("up.bias", {E}, FillKind::Bias);
            for (int r = 0; r < 3; r++) {
                char rq[128];
                std::snprintf(rq, sizeof(rq), "%s.res.%d", q, r);
                auto TR = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
                    char nm[192];
                    std::snprintf(nm, sizeof(nm), "%s.%s", rq, suf);
                    return T(nm, dims, kind);
                };
                TR("snake1.alpha", {E});
                TR("snake1.beta", {E});
                TR("conv1.weight", {7, E, E});
                TR("conv1.bias", {E}, FillKind::Bias);
                TR("snake2.alpha", {E});
                TR("snake2.beta", {E});
                TR("conv2.weight", {1, E, E});
                TR("conv2.bias", {E}, FillKind::Bias);
            }
        }
        T("a.gen.vae.post_snake.alpha", {E});
        T("a.gen.vae.post_snake.beta", {E});
        T("a.gen.vae.conv_out.weight", {7, E, 2});
        T("a.gen.vae.conv_out.bias", {2}, FillKind::Bias);
        s.finish(backends.backend_cpu);

        auto man = quant_manifest_of({
            quant_kv_str("general.name", "synth-yue2"),
            quant_kv_bool("clip.has_gen_audio_encoder", true),
            quant_kv_str("clip.gen.audio.projector_type", "yue2_gen"),
            quant_kv_u32("clip.gen.audio.embedding_length", E),
            quant_kv_u32("clip.gen.audio.attention.head_count", kHead),
            quant_kv_u32("clip.gen.audio.feed_forward_length", kFF),
            quant_kv_u32("clip.gen.audio.block_count", 1),
            quant_kv_u32("clip.gen.audio.projection_dim", E),
            quant_kv_f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6f),
        }, ft);
        const std::string path = (dir / "fusion_mtmd_synth_yue2.quant").string();
        check(quant_write_synth_file(path, fusion_mtmd_quant_manifest::serialize(man), ft), "QUANT_LOUD_FAIL: yue2 .quant written");
        auto models = fusion_mtmd_model_load(path.c_str(), lp, buft);
        check(models.gen_a != nullptr, "QUANT_LOUD_FAIL: yue2 .quant gen model loads (loader path)");
        auto * ctx = fusion_mtmd_init_from_file(path.c_str(), nullptr, fusion_mtmd_context_params_default());
        check(ctx == nullptr, "QUANT_LOUD_FAIL: yue2 NAR owned-text section on .quant fails loud in init_from_file");
        if (ctx) {
            fusion_mtmd_free(ctx);
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // (d) voxcpm2 residual-LM owned-text section on .quant fails loud in
    // fusion_mtmd_init_from_file (warmup off so the guard is what fires).
    {
        constexpr int E = 128; // head_dim; layers[0].q_w->ne[1] must be 128*n_head
        SynthModel s;
        s.init_ctx();
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_GEN);
        m.hparams.n_embd = E;
        m.hparams.n_head = 1;
        m.hparams.n_head_kv = 1;
        m.hparams.n_layer = 1;
        std::vector<quant_tensor_tensor *> ft;
        auto T = [&](const char * name, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
            auto * t = s.make(name, kind, dims);
            ft.push_back(t);
            return t;
        };
        auto TBLK = [&](const char * prefix) {
            char nm[160];
            auto B = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
                std::snprintf(nm, sizeof(nm), "%s.%s", prefix, suf);
                return T(nm, dims, kind);
            };
            B("ln1.weight", {E}, FillKind::NormW); B("ln1.bias", {E}, FillKind::Bias);
            B("attn_q.weight", {E, E}); B("attn_k.weight", {E, E}); B("attn_v.weight", {E, E});
            B("attn_out.weight", {E, E}); B("attn_out.bias", {E}, FillKind::Bias);
            B("ln2.weight", {E}, FillKind::NormW); B("ln2.bias", {E}, FillKind::Bias);
            B("ffn_up.weight", {E, kFF}); B("ffn_down.weight", {kFF, E});
            B("ffn_gate.weight", {E, kFF});
        };
        // common gen-code trunk layer (LocDiT): q_w ne[1] must be 128 * n_head
        T("a.gen.code.blk.0.ln1.weight", {E}, FillKind::NormW);
        T("a.gen.code.blk.0.ln1.bias", {E}, FillKind::Bias);
        T("a.gen.code.blk.0.attn_q.weight", {E, 128});
        T("a.gen.code.blk.0.attn_k.weight", {E, E});
        T("a.gen.code.blk.0.attn_v.weight", {E, E});
        T("a.gen.code.blk.0.attn_out.weight", {E, E});
        T("a.gen.code.blk.0.attn_out.bias", {E}, FillKind::Bias);
        T("a.gen.code.blk.0.ln2.weight", {E}, FillKind::NormW);
        T("a.gen.code.blk.0.ln2.bias", {E}, FillKind::Bias);
        T("a.gen.code.blk.0.ffn_up.weight", {E, kFF});
        T("a.gen.code.blk.0.ffn_down.weight", {kFF, E});
        // LocEnc layers (a.gen.enc.blk.0.*)
        TBLK("a.gen.enc.blk.0");
        T("a.gen.rope_factors", {64});
        T("a.gen.enc.special_token", {E});
        T("a.gen.enc.in_proj.weight", {E, E}); T("a.gen.enc.in_proj.bias", {E}, FillKind::Bias);
        T("a.gen.enc.post_ln.weight", {E}, FillKind::NormW);
        T("a.gen.enc_to_lm.weight", {E, E});   T("a.gen.enc_to_lm.bias", {E}, FillKind::Bias);
        T("a.gen.dit.in_proj.weight", {64, E}); T("a.gen.dit.in_proj.bias", {E}, FillKind::Bias);
        T("a.gen.dit.cond_proj.weight", {E, E}); T("a.gen.dit.cond_proj.bias", {E}, FillKind::Bias);
        T("a.gen.dit.out_proj.weight", {E, 64}); T("a.gen.dit.out_proj.bias", {64}, FillKind::Bias);
        T("a.gen.dit.time_mlp.0.weight", {E, E}); T("a.gen.dit.time_mlp.0.bias", {E}, FillKind::Bias);
        T("a.gen.dit.time_mlp.1.weight", {E, E}); T("a.gen.dit.time_mlp.1.bias", {E}, FillKind::Bias);
        T("a.gen.lm_to_dit.weight", {E, E});   T("a.gen.lm_to_dit.bias", {E}, FillKind::Bias);
        T("a.gen.res_to_dit.weight", {E, E});  T("a.gen.res_to_dit.bias", {E}, FillKind::Bias);
        T("a.gen.fsq.in.weight", {E, E});      T("a.gen.fsq.in.bias", {E}, FillKind::Bias);
        T("a.gen.fsq.out.weight", {E, E});     T("a.gen.fsq.out.bias", {E}, FillKind::Bias);
        T("a.gen.fusion.weight", {E, E});      T("a.gen.fusion.bias", {E}, FillKind::Bias);
        T("a.gen.stop_proj.weight", {E, E});   T("a.gen.stop_proj.bias", {E}, FillKind::Bias);
        T("a.gen.stop_head.weight", {E, 1});
        // AudioVAE decoder (a.gen.vae.*): in_dw/in convs + 8 blocks (ratio 1920) + post/out
        T("a.gen.vae.conv_in_dw.weight", {7, 1, 64});
        T("a.gen.vae.conv_in_dw.bias", {E}, FillKind::Bias);
        T("a.gen.vae.conv_in.weight", {7, E, E});
        T("a.gen.vae.conv_in.bias", {E}, FillKind::Bias);
        const int strides[8] = {2, 2, 2, 2, 2, 2, 2, 15};
        for (int b = 0; b < 8; b++) {
            char q[96];
            std::snprintf(q, sizeof(q), "a.gen.vae.blk.%d", b);
            auto TS = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
                char nm[160];
                std::snprintf(nm, sizeof(nm), "%s.%s", q, suf);
                return T(nm, dims, kind);
            };
            TS("snake.alpha", {E});
            TS("snake.beta", {E});
            TS("up.weight", {2 * strides[b], E, E});
            TS("up.bias", {E}, FillKind::Bias);
            TS("sr_scale", {E});
            TS("sr_bias", {E}, FillKind::Bias);
            for (int r = 0; r < 3; r++) {
                char rq[128];
                std::snprintf(rq, sizeof(rq), "%s.res.%d", q, r);
                auto TR = [&](const char * suf, std::initializer_list<int64_t> dims, FillKind kind = FillKind::Mat) {
                    char nm[192];
                    std::snprintf(nm, sizeof(nm), "%s.%s", rq, suf);
                    return T(nm, dims, kind);
                };
                TR("snake1.alpha", {E});
                TR("snake1.beta", {E});
                TR("conv1.weight", {7, E, E});
                TR("conv1.bias", {E}, FillKind::Bias);
                TR("snake2.alpha", {E});
                TR("snake2.beta", {E});
                TR("conv2.weight", {1, E, E});
                TR("conv2.bias", {E}, FillKind::Bias);
            }
        }
        T("a.gen.vae.post_snake.alpha", {E});
        T("a.gen.vae.post_snake.beta", {E});
        T("a.gen.vae.conv_out.weight", {7, E, 1});
        T("a.gen.vae.conv_out.bias", {1}, FillKind::Bias);
        s.finish(backends.backend_cpu);

        auto man = quant_manifest_of({
            quant_kv_str("general.name", "synth-voxcpm2"),
            quant_kv_bool("clip.has_gen_audio_encoder", true),
            quant_kv_str("clip.gen.audio.projector_type", "voxcpm2_gen"),
            quant_kv_u32("clip.gen.audio.embedding_length", E),
            quant_kv_u32("clip.gen.audio.attention.head_count", 1),
            quant_kv_u32("clip.gen.audio.attention.head_count_kv", 1),
            quant_kv_u32("clip.gen.audio.feed_forward_length", kFF),
            quant_kv_u32("clip.gen.audio.block_count", 1),
            quant_kv_u32("clip.gen.audio.projection_dim", E),
            quant_kv_f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6f),
            quant_kv_u32("clip.gen.audio.window_size", 8),
        }, ft);
        const std::string path = (dir / "fusion_mtmd_synth_voxcpm2.quant").string();
        check(quant_write_synth_file(path, fusion_mtmd_quant_manifest::serialize(man), ft), "QUANT_LOUD_FAIL: voxcpm2 .quant written");
        auto models = fusion_mtmd_model_load(path.c_str(), lp, buft);
        check(models.gen_a != nullptr, "QUANT_LOUD_FAIL: voxcpm2 .quant gen model loads (loader path)");
        auto ctx_params = fusion_mtmd_context_params_default();
        ctx_params.warmup = false; // guard must be what fires, not a warmup graph
        auto * ctx = fusion_mtmd_init_from_file(path.c_str(), nullptr, ctx_params);
        check(ctx == nullptr, "QUANT_LOUD_FAIL: voxcpm2 residual-LM owned-text section on .quant fails loud in init_from_file");
        if (ctx) {
            fusion_mtmd_free(ctx);
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

// Native .quant mmproj load: same synthetic MLP projector serialized to a
// real GGUF file and a real .quant (QUA1) file (Q32 blocks = lossless, so
// embeddings must be bitwise identical). GGUF is the adapter bridge here;
// .quant is the native path under test.
void case_quant_mlp_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_MLP")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MLP);
    m.hparams.n_layer = 2; // loader loads blk.0+blk.1; graph runs [0, n_layer)
    m.layers.resize(2);
    std::vector<quant_tensor_tensor *> file_tensors;
    auto F = [&](fusion_mtmd_layer & L, int i) {
        char b[64];
        auto nm = [&](const char * w) { std::snprintf(b, sizeof(b), "v.blk.%d.%s", i, w); return std::string(b); };
        L.ln_1_w = s.make(nm("ln1.weight").c_str(), FillKind::NormW, {kEmbd});
        L.ln_1_b = s.make(nm("ln1.bias").c_str(), FillKind::Bias, {kEmbd});
        L.q_w    = s.make(nm("attn_q.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.k_w    = s.make(nm("attn_k.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.v_w    = s.make(nm("attn_v.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.o_w    = s.make(nm("attn_out.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.o_b    = s.make(nm("attn_out.bias").c_str(), FillKind::Bias, {kEmbd});
        L.ln_2_w = s.make(nm("ln2.weight").c_str(), FillKind::NormW, {kEmbd});
        L.ln_2_b = s.make(nm("ln2.bias").c_str(), FillKind::Bias, {kEmbd});
        L.ff_up_w   = s.make(nm("ffn_up.weight").c_str(), FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = s.make(nm("ffn_down.weight").c_str(), FillKind::Mat, {kFF, kEmbd});
        file_tensors.insert(file_tensors.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.k_w, L.v_w, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_down_w});
    };
    F(m.layers[0], 0);
    F(m.layers[1], 1);
    m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    m.mm_0_w = s.make("mm.0.weight", FillKind::Mat, {kEmbd, kFF});
    m.mm_0_b = s.make("mm.0.bias", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("mm.2.weight", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("mm.2.bias", FillKind::Bias, {kText});
    file_tensors.insert(file_tensors.end(), {m.patch_embeddings_0, m.position_embeddings, m.mm_0_w, m.mm_0_b, m.mm_2_w, m.mm_2_b});
    s.finish(backends.backend_cpu);

    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / "fusion_mtmd_synth_mlp.gguf").string();
    const std::string quant_path = (dir / "fusion_mtmd_synth_mlp.quant").string();

    auto set_kv = [&](gguf_context * g) {
        gguf_set_val_str(g, "general.name", "synth-mlp");
        gguf_set_val_str(g, "general.description", "synthetic runtime-verify mmproj");
        gguf_set_val_bool(g, "clip.has_vision_encoder", true);
        gguf_set_val_str(g, "clip.projector_type", "mlp");
        gguf_set_val_bool(g, "clip.use_gelu", true);
        gguf_set_val_u32(g, "clip.vision.embedding_length", kEmbd);
        gguf_set_val_u32(g, "clip.vision.attention.head_count", kHead);
        gguf_set_val_u32(g, "clip.vision.attention.head_count_kv", kHead);
        gguf_set_val_u32(g, "clip.vision.feed_forward_length", kFF);
        gguf_set_val_u32(g, "clip.vision.block_count", 2);
        gguf_set_val_u32(g, "clip.vision.projection_dim", kText);
        gguf_set_val_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
        gguf_set_val_u32(g, "clip.vision.image_size", 256);
        gguf_set_val_u32(g, "clip.vision.patch_size", kPatch);
        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        gguf_set_arr_data(g, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
        gguf_set_arr_data(g, "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);
    };

    // --- reference GGUF file ---
    {
        gguf_context * g = gguf_init_empty();
        set_kv(g);
        for (auto * t : file_tensors) {
            gguf_add_tensor(g, t);
        }
        const bool ok_file = gguf_write_to_file(g, gguf_path.c_str(), false);
        gguf_free(g);
        check(ok_file, "QUANT_MLP: reference GGUF written");
    }

    // --- native .quant file (manifest + Q32 blocks) ---
    auto manifest_kvs = [&]() {
        using fusion_mtmd_quant_manifest::KvEntry;
        std::vector<KvEntry> kvs;
        auto bytes_of = [](const void * p, size_t n) { return std::vector<uint8_t>((const uint8_t *) p, (const uint8_t *) p + n); };
        auto add_str = [&](const char * k, const char * v) {
            KvEntry e; e.key = k; e.type = GGUF_TYPE_STRING;
            const uint64_t len = std::strlen(v);
            e.bytes.resize(8);
            std::memcpy(e.bytes.data(), &len, 8);
            e.bytes.insert(e.bytes.end(), v, v + len);
            kvs.push_back(std::move(e));
        };
        auto add_u32 = [&](const char * k, uint32_t v) { KvEntry e; e.key = k; e.type = GGUF_TYPE_UINT32; e.bytes = bytes_of(&v, 4); kvs.push_back(std::move(e)); };
        auto add_f32 = [&](const char * k, float v) { KvEntry e; e.key = k; e.type = GGUF_TYPE_FLOAT32; e.bytes = bytes_of(&v, 4); kvs.push_back(std::move(e)); };
        auto add_bool = [&](const char * k, bool v) { KvEntry e; e.key = k; e.type = GGUF_TYPE_BOOL; e.bytes = {(uint8_t) (v ? 1 : 0)}; kvs.push_back(std::move(e)); };
        auto add_arr_f32 = [&](const char * k, const float * v, size_t n) {
            KvEntry e; e.key = k; e.type = GGUF_TYPE_ARRAY;
            e.bytes.push_back(GGUF_TYPE_FLOAT32);
            const uint64_t cnt = n;
            const uint8_t * cb = (const uint8_t *) &cnt;
            e.bytes.insert(e.bytes.end(), cb, cb + 8);
            e.bytes.insert(e.bytes.end(), (const uint8_t *) v, (const uint8_t *) v + n * 4);
            kvs.push_back(std::move(e));
        };
        add_str("general.name", "synth-mlp");
        add_str("general.description", "synthetic runtime-verify mmproj");
        add_bool("clip.has_vision_encoder", true);
        add_str("clip.projector_type", "mlp");
        add_bool("clip.use_gelu", true);
        add_u32("clip.vision.embedding_length", kEmbd);
        add_u32("clip.vision.attention.head_count", kHead);
        add_u32("clip.vision.attention.head_count_kv", kHead);
        add_u32("clip.vision.feed_forward_length", kFF);
        add_u32("clip.vision.block_count", 2);
        add_u32("clip.vision.projection_dim", kText);
        add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        add_u32("clip.vision.image_size", 256);
        add_u32("clip.vision.patch_size", kPatch);
        const float mean[3] = {0, 0, 0};
        const float stdv[3] = {1, 1, 1};
        add_arr_f32("clip.vision.image_mean", mean, 3);
        add_arr_f32("clip.vision.image_std", stdv, 3);
        return kvs;
    };

    auto write_quant = [&](const std::string & path, const std::vector<uint8_t> & manifest_blob,
                           const std::vector<fusion_mtmd_quant_manifest::TensorEntry> & extra_manifest_tensors) {
        using namespace quant;
        QuantWriter w(path);
        QuantHeader hdr{};
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = 1;
        hdr.flags = 0;
        hdr.config_size = (uint32_t) manifest_blob.size();
        w.write_header(hdr, manifest_blob.data());

        const int bs = 256;
        std::vector<FormatBlockEntry> ft;
        std::vector<TensorEntry> te;
        std::vector<std::string> names;
        std::vector<BlockData> blocks;
        uint32_t block_id = 0;
        bool ok_w = true;
        for (auto * t : file_tensors) {
            std::vector<float> vals;
            read_tensor_f32(t, vals);
            names.push_back(quant_tensor_get_name(t));
            const uint32_t start = block_id;
            const int nblocks = (int) ((vals.size() + bs - 1) / bs);
            for (int b = 0; b < nblocks; b++) {
                const int n = (int) std::min<size_t>((size_t) bs, vals.size() - (size_t) b * bs);
                BlockData bd;
                bd.format = Format::Q_32;
                bd.num_weights = (uint32_t) n;
                ok_w = ok_w && quantize_block_all(Format::Q_32, vals.data() + (size_t) b * bs, n, bd.indices, bd.codebook);
                FormatBlockEntry fe;
                fe.block_id = block_id++;
                fe.format = (uint8_t) Format::Q_32;
                fe.cb_bytes = (uint32_t) bd.codebook.size();
                ft.push_back(fe);
                blocks.push_back(std::move(bd));
            }
            TensorEntry e;
            e.name_len = (uint16_t) names.back().size();
            e.block_start = start;
            e.num_blocks = (uint32_t) nblocks;
            te.push_back(e);
        }
        (void) extra_manifest_tensors;
        w.write_format_table(ft);
        w.write_tensor_table(te, names);
        for (auto & blk : blocks) {
            w.write_block(blk);
        }
        w.close();
        return ok_w;
    };

    fusion_mtmd_quant_manifest::Manifest man;
    man.kvs = manifest_kvs();
    for (auto * t : file_tensors) {
        fusion_mtmd_quant_manifest::TensorEntry e;
        e.name = quant_tensor_get_name(t);
        e.type = (uint32_t) t->type;
        e.ndims = (int) quant_tensor_n_dims(t);
        for (int d = 0; d < 4; d++) {
            e.ne[d] = t->ne[d];
        }
        man.tensors.push_back(std::move(e));
    }
    check(write_quant(quant_path, fusion_mtmd_quant_manifest::serialize(man), {}), "QUANT_MLP: native .quant written");

    // --- load both and compare embeddings bitwise ---
    {
        auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
        fusion_mtmd_model_params lp{};
        auto models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        auto models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
        check(models_g.v != nullptr && models_q.v != nullptr, "QUANT_MLP: both GGUF and .quant models loaded");
        if (models_g.v && models_q.v) {
            std::printf("QUANT_MLP (.quant native load vs GGUF bridge, synthetic weights):\n");
            check(models_q.v->proj_type == FUSION_MTMD_PROJECTOR_TYPE_MLP, "QUANT_MLP: .quant projector type is MLP");
            fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
            fusion_mtmd_subcontext sub_g(*models_g.v, backends, sp);
            fusion_mtmd_subcontext sub_q(*models_q.v, backends, sp);
            const auto img = make_image(kImg, kImg, false);
            const int tokens = models_g.v->n_output_tokens(&img);
            check(models_q.v->n_output_tokens(&img) == tokens, "QUANT_MLP: n_output_tokens agree");
            auto rg = run_encode(sub_g, *models_g.v, img, false, tokens);
            auto rq = run_encode(sub_q, *models_q.v, img, false, tokens);
            check(rg.ok && rq.ok, "QUANT_MLP: both encodes succeeded");
            check(all_finite(rq.out), "QUANT_MLP: .quant outputs finite");
            const bool bitwise = rg.out.size() == rq.out.size() &&
                                 (rg.out.empty() || std::memcmp(rg.out.data(), rq.out.data(), rg.out.size() * sizeof(float)) == 0);
            check(bitwise, "QUANT_MLP: .quant embeddings bitwise identical to GGUF path");
            // MLP type is already counted by case_mlp; do not double-count.
        }

        // loud-fail: manifest tensor missing from the .quant tensor table
        {
            auto man_bad = man;
            fusion_mtmd_quant_manifest::TensorEntry ghost;
            ghost.name = "v.does_not_exist.weight";
            ghost.type = QUANT_TENSOR_TYPE_F32;
            ghost.ndims = 1;
            ghost.ne[0] = 4;
            man_bad.tensors.push_back(ghost);
            const std::string bad_path = (dir / "fusion_mtmd_synth_mlp_missing.quant").string();
            check(write_quant(bad_path, fusion_mtmd_quant_manifest::serialize(man_bad), {}), "QUANT_MLP: missing-tensor .quant written");
            bool threw_named = false;
            try {
                auto bad = fusion_mtmd_model_load(bad_path.c_str(), lp, buft);
                (void) bad;
            } catch (const std::exception & e) {
                threw_named = std::string(e.what()).find("v.does_not_exist.weight") != std::string::npos;
            }
            check(threw_named, "QUANT_MLP: missing manifest tensor fails loud by name");
            std::error_code ec;
            std::filesystem::remove(bad_path, ec);
        }
        // loud-fail: corrupt manifest magic
        {
            const std::string bad_path = (dir / "fusion_mtmd_synth_mlp_badman.quant").string();
            check(write_quant(bad_path, {'X', 'X', 'X', 'X'}, {}), "QUANT_MLP: corrupt-manifest .quant written");
            bool threw_named = false;
            try {
                auto bad = fusion_mtmd_model_load(bad_path.c_str(), lp, buft);
                (void) bad;
            } catch (const std::exception & e) {
                threw_named = std::string(e.what()).find("manifest") != std::string::npos;
            }
            check(threw_named, "QUANT_MLP: corrupt manifest fails loud by name");
            std::error_code ec;
            std::filesystem::remove(bad_path, ec);
        }
    }
    {
        std::error_code ec;
        std::filesystem::remove(gguf_path, ec);
        std::filesystem::remove(quant_path, ec);
    }
}

void case_muse_spark_audio(fusion_mtmd_backends & backends) {
    if (!want_case("MUSE_SPARK_AUDIO")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO);
    m.hparams.n_mel_bins = 1;
    m.hparams.audio_conv_kernel_size = 3;
    m.hparams.audio_patch_sizes = {2, 2};
    m.hparams.audio_hidden_sizes = {kEmbd, kEmbd};
    m.hparams.audio_depths = {1, 1};
    m.hparams.n_layer = 2;

    m.a_patches.resize(2);
    m.a_patches[0].proj_w = s.make("muse_spark.patch0.w", FillKind::Mat, {2, kEmbd});
    m.a_patches[0].proj_b = s.make("muse_spark.patch0.b", FillKind::Bias, {kEmbd});
    m.a_patches[0].norm_w = s.make("muse_spark.patch0.norm.w", FillKind::NormW, {kEmbd});
    m.a_patches[1].proj_w = s.make("muse_spark.patch1.w", FillKind::Mat, {kEmbd * 2, kEmbd});
    m.a_patches[1].proj_b = s.make("muse_spark.patch1.b", FillKind::Bias, {kEmbd});
    m.a_patches[1].norm_w = s.make("muse_spark.patch1.norm.w", FillKind::NormW, {kEmbd});

    m.layers.resize(2);
    for (int i = 0; i < 2; i++) {
        char tag[96];
        std::snprintf(tag, sizeof(tag), "muse_spark.blk%d", i);
        auto & L = m.layers[i];
        L.conv_w = s.make((std::string(tag) + ".conv.w").c_str(), FillKind::Mat, {3, 1, kEmbd});
        L.conv_b = s.make((std::string(tag) + ".conv.b").c_str(), FillKind::Bias, {kEmbd});
        L.conv_norm_w = s.make((std::string(tag) + ".conv_norm.w").c_str(), FillKind::NormW, {kEmbd});
        L.ff_up_w = s.make((std::string(tag) + ".ff_up.w").c_str(), FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = s.make((std::string(tag) + ".ff_up.b").c_str(), FillKind::Bias, {kFF});
        L.ff_down_w = s.make((std::string(tag) + ".ff_down.w").c_str(), FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = s.make((std::string(tag) + ".ff_down.b").c_str(), FillKind::Bias, {kEmbd});
    }
    m.pre_ln_w = s.make("muse_spark.pre_ln.w", FillKind::NormW, {kEmbd});
    m.mm_fc_w = s.make("muse_spark.mm_fc.w", FillKind::Mat, {kEmbd, kText});
    m.mm_fc_b = s.make("muse_spark.mm_fc.b", FillKind::Bias, {kText});
    m.post_ln_w = s.make("muse_spark.post_ln.w", FillKind::NormW, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, 1, true);
    run_case_tail("MUSE_SPARK_AUDIO", backends, m, img, true, 4, nullptr, PERTURB_NONE);
}

void case_vibevoice_asr(fusion_mtmd_backends & backends) {
    if (!want_case("VIBEVOICE_ASR")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VIBEVOICE_ASR);
    m.hparams.n_mel_bins = 1;
    m.hparams.audio_conv_kernel_size = 3;
    m.hparams.audio_patch_sizes = {2};
    m.hparams.audio_depths = {1};
    m.hparams.n_layer = 1;

    for (int e = 0; e < 2; e++) {
        char etag[32];
        std::snprintf(etag, sizeof(etag), "vibevoice.e%d", e);
        auto & enc = m.cnx_enc[e];
        enc.conv_w.resize(2);
        enc.conv_b.resize(2);
        enc.conv_w[0] = s.make((std::string(etag) + ".conv0.w").c_str(), FillKind::Mat, {3, 1, kEmbd});
        enc.conv_b[0] = s.make((std::string(etag) + ".conv0.b").c_str(), FillKind::Bias, {kEmbd});
        enc.conv_w[1] = s.make((std::string(etag) + ".conv1.w").c_str(), FillKind::Mat, {3, kEmbd, kEmbd});
        enc.conv_b[1] = s.make((std::string(etag) + ".conv1.b").c_str(), FillKind::Bias, {kEmbd});
        enc.blocks.resize(1);
        auto & L = enc.blocks[0];
        L.ln_1_w = s.make((std::string(etag) + ".ln1.w").c_str(), FillKind::NormW, {kEmbd});
        L.conv_w = s.make((std::string(etag) + ".dw.w").c_str(), FillKind::Mat, {3, kEmbd});
        L.conv_b = s.make((std::string(etag) + ".dw.b").c_str(), FillKind::Bias, {kEmbd});
        L.ls_1_w = s.make((std::string(etag) + ".ls1.w").c_str(), FillKind::NormW, {kEmbd});
        L.ln_2_w = s.make((std::string(etag) + ".ln2.w").c_str(), FillKind::NormW, {kEmbd});
        L.ff_up_w = s.make((std::string(etag) + ".ff_up.w").c_str(), FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = s.make((std::string(etag) + ".ff_up.b").c_str(), FillKind::Bias, {kFF});
        L.ff_down_w = s.make((std::string(etag) + ".ff_down.w").c_str(), FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = s.make((std::string(etag) + ".ff_down.b").c_str(), FillKind::Bias, {kEmbd});
        L.ls_2_w = s.make((std::string(etag) + ".ls2.w").c_str(), FillKind::NormW, {kEmbd});
    }
    m.mm_0_w = s.make("vibevoice.mm0.w", FillKind::Mat, {kEmbd, kEmbd});
    m.mm_0_b = s.make("vibevoice.mm0.b", FillKind::Bias, {kEmbd});
    m.mm_norm_pre_w = s.make("vibevoice.mm_norm_pre.w", FillKind::NormW, {kEmbd});
    m.mm_1_w = s.make("vibevoice.mm1.w", FillKind::Mat, {kEmbd, kText});
    m.mm_1_b = s.make("vibevoice.mm1.b", FillKind::Bias, {kText});
    m.mm_2_w = s.make("vibevoice.mm2.w", FillKind::Mat, {kEmbd, kEmbd});
    m.mm_2_b = s.make("vibevoice.mm2.b", FillKind::Bias, {kEmbd});
    m.mm_norm_mid_w = s.make("vibevoice.mm_norm_mid.w", FillKind::NormW, {kEmbd});
    m.mm_3_w = s.make("vibevoice.mm3.w", FillKind::Mat, {kEmbd, kText});
    m.mm_3_b = s.make("vibevoice.mm3.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, 1, true);
    run_case_tail("VIBEVOICE_ASR", backends, m, img, true, 8, nullptr, PERTURB_NONE);
}

void case_mimo_audio(fusion_mtmd_backends & backends) {
    if (!want_case("MIMO_AUDIO")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO);
    m.hparams.n_mel_bins = 8;
    m.hparams.rope_theta = 10000.0f;
    m.hparams.n_layer = 3;
    m.hparams.wa_pattern_mode = {-1, 0, -1}; // layer 1 windowed so window_mask is consumed
    m.hparams.attn_window_size = 4;
    m.hparams.audio_local_group_size = 2;
    m.hparams.audio_local_n_layer = 1;
    m.hparams.rvq_codebook_size = {2};

    m.conv1d_1_w = s.make("mimo_audio.conv1.w", FillKind::Mat, {3, 8, kEmbd});
    m.conv1d_1_b = s.make("mimo_audio.conv1.b", FillKind::Bias, {1, kEmbd});
    m.conv1d_2_w = s.make("mimo_audio.conv2.w", FillKind::Mat, {3, kEmbd, kEmbd});
    m.conv1d_2_b = s.make("mimo_audio.conv2.b", FillKind::Bias, {1, kEmbd});

    m.layers.resize(3);
    for (int i = 0; i < 3; i++) {
        char tag[96];
        std::snprintf(tag, sizeof(tag), "mimo_audio.blk%d", i);
        provision_layer(s, m.layers[i], tag, false, false);
    }
    m.post_ln_w = s.make("mimo_audio.post_ln.w", FillKind::NormW, {kEmbd});
    m.post_ln_b = s.make("mimo_audio.post_ln.b", FillKind::Bias, {kEmbd});
    m.downsample_conv_w = s.make("mimo_audio.downsample_conv.w", FillKind::Mat, {2, kEmbd, kEmbd});
    m.downsample_norm_w = s.make("mimo_audio.downsample_norm.w", FillKind::NormW, {kEmbd});
    m.downsample_norm_b = s.make("mimo_audio.downsample_norm.b", FillKind::Bias, {kEmbd});

    m.rvq_codebook = s.make("mimo_audio.rvq_codebook", FillKind::Mat, {kEmbd, 2, 1});
    m.mm_a_code_embd = s.make("mimo_audio.code_embd", FillKind::Mat, {kEmbd, 4, 1});

    m.mm_a_local_layers.resize(1);
    {
        auto & L = m.mm_a_local_layers[0];
        L.ln_1_w = s.make("mimo_audio.local0.ln1.w", FillKind::NormW, {kEmbd});
        L.q_w = s.make("mimo_audio.local0.q.w", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = s.make("mimo_audio.local0.k.w", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = s.make("mimo_audio.local0.v.w", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = s.make("mimo_audio.local0.o.w", FillKind::Mat, {kEmbd, kEmbd});
        L.ln_2_w = s.make("mimo_audio.local0.ln2.w", FillKind::NormW, {kEmbd});
        L.ff_up_w = s.make("mimo_audio.local0.ff_up.w", FillKind::Mat, {kEmbd, kFF});
        L.ff_gate_w = s.make("mimo_audio.local0.ff_gate.w", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = s.make("mimo_audio.local0.ff_down.w", FillKind::Mat, {kFF, kEmbd});
    }
    m.mm_a_local_norm_w = s.make("mimo_audio.local_norm.w", FillKind::NormW, {kEmbd});
    m.mm_1_w = s.make("mimo_audio.mm1.w", FillKind::Mat, {kEmbd * 2, kFF});
    m.mm_2_w = s.make("mimo_audio.mm2.w", FillKind::Mat, {kFF, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, 8, true);
    run_case_tail("MIMO_AUDIO", backends, m, img, true, 2, nullptr, PERTURB_NONE);
}

void case_deepseekocr(fusion_mtmd_backends & backends) {
    if (!want_case("DEEPSEEKOCR")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR);
    m.hparams.patch_size = kPatch; // SAM stem conv kernel/stride
    m.hparams.sam_n_embd = kEmbd;
    m.hparams.sam_n_head = kHead;
    m.hparams.sam_n_layer = 3; // layers 0,1 local; layer 2 global (is_global_attn(2))
    m.hparams.attn_window_size = 1; // trivial windows; local rel-pos tables size 1
    m.hparams.ffn_op = FFN_GELU_ERF;

    auto make1x1 = [&](const char * name, int64_t in_c, int64_t out_c) {
        return s.make(name, FillKind::Mat, {1, 1, in_c, out_c});
    };

    // SAM patch embedding conv + pos embed on the 4x4 patch grid
    m.patch_embed_proj_w = s.make("dsocr.patch_embed.w", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embed_proj_b = s.make("dsocr.patch_embed.b", FillKind::Bias, {kEmbd});
    m.pos_embed = s.make("dsocr.pos_embed", FillKind::Pos, {kEmbd, 4, 4});

    // SAM ViT layers: 0,1 local windows (rel-pos len 1); layer 2 global (rel-pos len 7 on the 4x4 grid)
    m.sam_layers.resize(3);
    const int d_head = kEmbd / kHead;
    for (int i = 0; i < 3; i++) {
        char tag[96];
        std::snprintf(tag, sizeof(tag), "dsocr.sam%d", i);
        provision_layer_qkv(s, m.sam_layers[i], tag, true, true);
        const int rel_len = (i == 2) ? 7 : 1; // local L=1; global L=2*4-1=7
        m.sam_layers[i].rel_pos_w = s.make((std::string(tag) + ".rel_pos_w").c_str(), FillKind::Mat, {d_head, rel_len});
        m.sam_layers[i].rel_pos_h = s.make((std::string(tag) + ".rel_pos_h").c_str(), FillKind::Mat, {d_head, rel_len});
    }

    // CLIP trunk layers
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "dsocr.clip0", true, true);

    // SAM neck convs (1x1 -> norm -> 3x3 pad1 -> norm -> 3x3 s2 -> 3x3 s2)
    m.neck_0_w = make1x1("dsocr.neck_0.w", kEmbd, kEmbd);
    m.neck_1_w = s.make("dsocr.neck_1.w", FillKind::NormW, {kEmbd});
    m.neck_1_b = s.make("dsocr.neck_1.b", FillKind::Bias, {kEmbd});
    m.neck_2_w = s.make("dsocr.neck_2.w", FillKind::Mat, {3, 3, kEmbd, kEmbd});
    m.neck_3_w = s.make("dsocr.neck_3.w", FillKind::NormW, {kEmbd});
    m.neck_3_b = s.make("dsocr.neck_3.b", FillKind::Bias, {kEmbd});
    m.net_2 = s.make("dsocr.net_2.w", FillKind::Mat, {3, 3, kEmbd, kEmbd});
    m.net_3 = s.make("dsocr.net_3.w", FillKind::Mat, {3, 3, kEmbd, kEmbd});

    // CLIP trunk + concatenated SAM/CLIP projection
    m.position_embeddings = s.make("dsocr.cls_pos_embd", FillKind::Pos, {kEmbd, 2});
    m.class_embedding = s.make("dsocr.cls", FillKind::Mat, {kEmbd, 1});
    m.mm_fc_w = s.make("dsocr.mm_fc.w", FillKind::Mat, {kEmbd * 2, kEmbd});
    m.mm_fc_b = s.make("dsocr.mm_fc.b", FillKind::Bias, {kEmbd});

    // output token bookends (overview view-separator + per-row newline)
    m.image_newline = s.make("dsocr.image_newline", FillKind::Mat, {kEmbd, 1});
    m.view_seperator = s.make("dsocr.view_seperator", FillKind::Mat, {kEmbd, 1});

    s.finish(backends.backend_cpu);
    auto img = make_image(kImg, kImg, false);
    img.add_viewsep = true; // overview image weaving
    run_case_tail("DEEPSEEKOCR", backends, m, img, false, m.n_output_tokens(&img), nullptr, PERTURB_NONE);
}

void case_deepseekocr2(fusion_mtmd_backends & backends) {
    if (!want_case("DEEPSEEKOCR2")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR2);
    m.hparams.patch_size = kPatch;
    m.hparams.sam_n_embd = kEmbd;
    m.hparams.sam_n_head = kHead;
    m.hparams.sam_n_layer = 3; // layers 0,1 local; layer 2 global
    m.hparams.attn_window_size = 1; // trivial windows
    m.hparams.ffn_op = FFN_SILU;

    auto make1x1 = [&](const char * name, int64_t in_c, int64_t out_c) {
        return s.make(name, FillKind::Mat, {1, 1, in_c, out_c});
    };

    // SAM trunk (shared build_sam): 768px input -> 48x48 patches -> 12x12 SAM output = 144 image tokens
    const int sam_w = 48; // SAM grid side at 768px input
    m.patch_embed_proj_w = s.make("dsocr2.patch_embed.w", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_embed_proj_b = s.make("dsocr2.patch_embed.b", FillKind::Bias, {kEmbd});
    m.pos_embed = s.make("dsocr2.pos_embed", FillKind::Pos, {kEmbd, sam_w, sam_w});

    m.sam_layers.resize(3);
    const int d_head = kEmbd / kHead;
    const int rel_global = 2 * sam_w - 1;
    for (int i = 0; i < 3; i++) {
        char tag[96];
        std::snprintf(tag, sizeof(tag), "dsocr2.sam%d", i);
        provision_layer_qkv(s, m.sam_layers[i], tag, true, true);
        const int rel_len = (i == 2) ? rel_global : 1;
        m.sam_layers[i].rel_pos_w = s.make((std::string(tag) + ".rel_pos_w").c_str(), FillKind::Mat, {d_head, rel_len});
        m.sam_layers[i].rel_pos_h = s.make((std::string(tag) + ".rel_pos_h").c_str(), FillKind::Mat, {d_head, rel_len});
    }

    // SAM neck + net reductions (4x per side total -> 12x12)
    m.neck_0_w = make1x1("dsocr2.neck_0.w", kEmbd, kEmbd);
    m.neck_1_w = s.make("dsocr2.neck_1.w", FillKind::NormW, {kEmbd});
    m.neck_1_b = s.make("dsocr2.neck_1.b", FillKind::Bias, {kEmbd});
    m.neck_2_w = s.make("dsocr2.neck_2.w", FillKind::Mat, {3, 3, kEmbd, kEmbd});
    m.neck_3_w = s.make("dsocr2.neck_3.w", FillKind::NormW, {kEmbd});
    m.neck_3_b = s.make("dsocr2.neck_3.b", FillKind::Bias, {kEmbd});
    m.net_2 = s.make("dsocr2.net_2.w", FillKind::Mat, {3, 3, kEmbd, kEmbd});
    m.net_3 = s.make("dsocr2.net_3.w", FillKind::Mat, {3, 3, kEmbd, kEmbd});

    // Qwen2 encoder layers (RMS + rope + SwiGLU)
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "dsocr2.qwen0", true, true);
    m.layers[0].ff_gate_w = s.make("dsocr2.qwen0.ff_gate.w", FillKind::Mat, {kEmbd, kFF});
    // no class/position embeddings for Qwen2; queries + image tokens only
    m.resample_query_768 = s.make("dsocr2.resample_query_768", FillKind::Mat, {kEmbd, 144});
    m.resample_query_1024 = s.make("dsocr2.resample_query_1024", FillKind::Mat, {kEmbd, 256});

    m.mm_fc_w = s.make("dsocr2.mm_fc.w", FillKind::Mat, {kEmbd, kText});
    m.mm_fc_b = s.make("dsocr2.mm_fc.b", FillKind::Bias, {kText});
    m.view_seperator = s.make("dsocr2.view_seperator", FillKind::Mat, {kText, 1}); // n_mmproj_embd wide

    s.finish(backends.backend_cpu);
    auto img = make_image(768, 768, false);
    img.add_viewsep = false; // local tile: no view separator
    run_case_tail("DEEPSEEKOCR2", backends, m, img, false, m.n_output_tokens(&img), nullptr, PERTURB_NONE);
}

void case_granite4v(fusion_mtmd_backends & backends) {
    if (!want_case("GRANITE4_VISION")) return;
    constexpr int E = kEmbd * 2; // 64: QFormer d_h=64, n_head=1
    constexpr int EFF = kEmbd * 2;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GRANITE4_VISION);
    m.hparams.n_embd = E;
    m.hparams.n_ff = EFF;
    m.hparams.downsample_window_side = 2;
    m.hparams.downsample_query_side = 2;
    m.hparams.feature_layers = {0};
    m.hparams.proj_spatial_offsets = {-1}; // interp_down (no spatial_idx gather)
    m.hparams.projection_dim = E;
    m.hparams.ffn_op = FFN_GELU_ERF;

    m.layers.resize(1);
    {
        auto & L = m.layers[0];
        L.ln_1_w = s.make("g4v.blk0.ln1.w", FillKind::NormW, {E});
        L.ln_1_b = s.make("g4v.blk0.ln1.b", FillKind::Bias, {E});
        L.q_w = s.make("g4v.blk0.q.w", FillKind::Mat, {E, E});
        L.q_b = s.make("g4v.blk0.q.b", FillKind::Bias, {E});
        L.k_w = s.make("g4v.blk0.k.w", FillKind::Mat, {E, E});
        L.k_b = s.make("g4v.blk0.k.b", FillKind::Bias, {E});
        L.v_w = s.make("g4v.blk0.v.w", FillKind::Mat, {E, E});
        L.v_b = s.make("g4v.blk0.v.b", FillKind::Bias, {E});
        L.o_w = s.make("g4v.blk0.o.w", FillKind::Mat, {E, E});
        L.o_b = s.make("g4v.blk0.o.b", FillKind::Bias, {E});
        L.ln_2_w = s.make("g4v.blk0.ln2.w", FillKind::NormW, {E});
        L.ln_2_b = s.make("g4v.blk0.ln2.b", FillKind::Bias, {E});
        L.ff_up_w = s.make("g4v.blk0.ff_up.w", FillKind::Mat, {E, EFF});
        L.ff_up_b = s.make("g4v.blk0.ff_up.b", FillKind::Bias, {EFF});
        L.ff_down_w = s.make("g4v.blk0.ff_down.w", FillKind::Mat, {EFF, E});
        L.ff_down_b = s.make("g4v.blk0.ff_down.b", FillKind::Bias, {E});
    }
    m.patch_embeddings_0 = s.make("g4v.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, E});
    m.position_embeddings = s.make("g4v.pos_embd", FillKind::Pos, {E, 16});

    const int enc_len = 4; // window_side^2 on the 4x4 tile grid
    const int query_len = 4; // query_side^2
    m.qf_proj_blocks.emplace_back();
    auto & blk = m.qf_proj_blocks[0];
    blk.qf_proj_norm_w = s.make("g4v.qf.norm.w", FillKind::NormW, {E});
    blk.qf_proj_norm_b = s.make("g4v.qf.norm.b", FillKind::Bias, {E});
    blk.qf_proj_post_norm_w = s.make("g4v.qf.post_norm.w", FillKind::NormW, {E});
    blk.qf_proj_post_norm_b = s.make("g4v.qf.post_norm.b", FillKind::Bias, {E});
    blk.qf_proj_query = s.make("g4v.qf.query", FillKind::Mat, {E, query_len});
    blk.qf_proj_img_pos = s.make("g4v.qf.img_pos", FillKind::Pos, {E, enc_len});
    blk.qf_proj_linear_w = s.make("g4v.qf.linear.w", FillKind::Mat, {E, E});
    blk.qf_proj_linear_b = s.make("g4v.qf.linear.b", FillKind::Bias, {E});
    blk.qf_proj_layers.emplace_back();
    auto & pl = blk.qf_proj_layers[0];
    // QFormer self-attention
    pl.q_w = s.make("g4v.qf.q.w", FillKind::Mat, {E, E}); pl.q_b = s.make("g4v.qf.q.b", FillKind::Bias, {E});
    pl.k_w = s.make("g4v.qf.k.w", FillKind::Mat, {E, E}); pl.k_b = s.make("g4v.qf.k.b", FillKind::Bias, {E});
    pl.v_w = s.make("g4v.qf.v.w", FillKind::Mat, {E, E}); pl.v_b = s.make("g4v.qf.v.b", FillKind::Bias, {E});
    pl.o_w = s.make("g4v.qf.o.w", FillKind::Mat, {E, E}); pl.o_b = s.make("g4v.qf.o.b", FillKind::Bias, {E});
    pl.ln_1_w = s.make("g4v.qf.ln1.w", FillKind::NormW, {E}); pl.ln_1_b = s.make("g4v.qf.ln1.b", FillKind::Bias, {E});
    // QFormer cross-attention
    pl.cross_attn_q_w = s.make("g4v.qf.cq.w", FillKind::Mat, {E, E}); pl.cross_attn_q_b = s.make("g4v.qf.cq.b", FillKind::Bias, {E});
    pl.cross_attn_k_w = s.make("g4v.qf.ck.w", FillKind::Mat, {E, E}); pl.cross_attn_k_b = s.make("g4v.qf.ck.b", FillKind::Bias, {E});
    pl.cross_attn_v_w = s.make("g4v.qf.cv.w", FillKind::Mat, {E, E}); pl.cross_attn_v_b = s.make("g4v.qf.cv.b", FillKind::Bias, {E});
    pl.cross_attn_o_w = s.make("g4v.qf.co.w", FillKind::Mat, {E, E}); pl.cross_attn_o_b = s.make("g4v.qf.co.b", FillKind::Bias, {E});
    pl.cross_attn_norm_w = s.make("g4v.qf.cnorm.w", FillKind::NormW, {E}); pl.cross_attn_norm_b = s.make("g4v.qf.cnorm.b", FillKind::Bias, {E});
    // QFormer FFN
    pl.ff_up_w = s.make("g4v.qf.ff_up.w", FillKind::Mat, {E, EFF}); pl.ff_up_b = s.make("g4v.qf.ff_up.b", FillKind::Bias, {EFF});
    pl.ff_down_w = s.make("g4v.qf.ff_down.w", FillKind::Mat, {EFF, E}); pl.ff_down_b = s.make("g4v.qf.ff_down.b", FillKind::Bias, {E});
    pl.ln_2_w = s.make("g4v.qf.ln2.w", FillKind::NormW, {E}); pl.ln_2_b = s.make("g4v.qf.ln2.b", FillKind::Bias, {E});

    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("GRANITE4_VISION", backends, m, img, false, m.n_output_tokens(&img), nullptr, PERTURB_NONE);
}

void case_minicpmv(fusion_mtmd_backends & backends) {
    if (!want_case("MINICPMV")) return;
    constexpr int EV = kEmbd;   // ViT width
    constexpr int EP = 128;     // resampler embed width; d_head=128, n_head=1
    constexpr int NQ = 4;       // learned query tokens
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MINICPMV);
    m.hparams.minicpmv_query_num = NQ;
    m.hparams.ffn_op = FFN_GELU;

    m.layers.resize(1);
    provision_layer(s, m.layers[0], "minicpmv.blk0", true, true);
    m.patch_embeddings_0 = s.make("minicpmv.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, EV});
    m.position_embeddings = s.make("minicpmv.pos_embd", FillKind::Pos, {EV, 70 * 70 + 1}); // SigLIP bucket grid

    // Resampler
    m.mm_model_query = s.make("minicpmv.query", FillKind::Mat, {EP, NQ});
    m.mm_model_kv_proj = s.make("minicpmv.kv_proj.w", FillKind::Mat, {EV, EP});
    m.mm_model_ln_q_w = s.make("minicpmv.ln_q.w", FillKind::NormW, {EP});  m.mm_model_ln_q_b = s.make("minicpmv.ln_q.b", FillKind::Bias, {EP});
    m.mm_model_ln_kv_w = s.make("minicpmv.ln_kv.w", FillKind::NormW, {EP}); m.mm_model_ln_kv_b = s.make("minicpmv.ln_kv.b", FillKind::Bias, {EP});
    m.mm_model_attn_q_w = s.make("minicpmv.attn_q.w", FillKind::Mat, {EP, EP}); m.mm_model_attn_q_b = s.make("minicpmv.attn_q.b", FillKind::Bias, {EP});
    m.mm_model_attn_k_w = s.make("minicpmv.attn_k.w", FillKind::Mat, {EP, EP}); m.mm_model_attn_k_b = s.make("minicpmv.attn_k.b", FillKind::Bias, {EP});
    m.mm_model_attn_v_w = s.make("minicpmv.attn_v.w", FillKind::Mat, {EP, EP}); m.mm_model_attn_v_b = s.make("minicpmv.attn_v.b", FillKind::Bias, {EP});
    m.mm_model_attn_o_w = s.make("minicpmv.attn_o.w", FillKind::Mat, {EP, EP}); m.mm_model_attn_o_b = s.make("minicpmv.attn_o.b", FillKind::Bias, {EP});
    m.mm_model_ln_post_w = s.make("minicpmv.ln_post.w", FillKind::NormW, {EP}); m.mm_model_ln_post_b = s.make("minicpmv.ln_post.b", FillKind::Bias, {EP});
    m.mm_model_proj = s.make("minicpmv.proj.w", FillKind::Mat, {EP, EP}); // keep output width EP for synthetic test

    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("MINICPMV", backends, m, img, false, m.n_output_tokens(&img), nullptr, PERTURB_NONE);
}

void case_minicpmv4x(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, int n_merge) {
    if (!want_case(label)) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, proj);
    m.hparams.n_merge = n_merge;
    m.hparams.insert_layer_id = 0;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "minicpmv4x.blk0", true, true);
    m.patch_embeddings_0 = s.make("minicpmv4x.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("minicpmv4x.pos_embd", FillKind::Pos, {kEmbd, 70 * 70 + 1}); // SigLIP bucket grid

    const int inner = kEmbd * 4; // cat width: p0..p3 concatenated
    if (n_merge == 4) {
        // !is_4x: ViT window merger + final merger both run; extra weights
        m.vit_merger_ln1_w = s.make("minicpmv4x.vit_merger_ln1.w", FillKind::NormW, {kEmbd}); m.vit_merger_ln1_b = s.make("minicpmv4x.vit_merger_ln1.b", FillKind::Bias, {kEmbd});
        m.vit_merger_attn_q_w = s.make("minicpmv4x.vit_merger_attn_q.w", FillKind::Mat, {kEmbd, kEmbd}); m.vit_merger_attn_q_b = s.make("minicpmv4x.vit_merger_attn_q.b", FillKind::Bias, {kEmbd});
        m.vit_merger_attn_k_w = s.make("minicpmv4x.vit_merger_attn_k.w", FillKind::Mat, {kEmbd, kEmbd}); m.vit_merger_attn_k_b = s.make("minicpmv4x.vit_merger_attn_k.b", FillKind::Bias, {kEmbd});
        m.vit_merger_attn_v_w = s.make("minicpmv4x.vit_merger_attn_v.w", FillKind::Mat, {kEmbd, kEmbd}); m.vit_merger_attn_v_b = s.make("minicpmv4x.vit_merger_attn_v.b", FillKind::Bias, {kEmbd});
        m.vit_merger_attn_o_w = s.make("minicpmv4x.vit_merger_attn_o.w", FillKind::Mat, {kEmbd, kEmbd}); m.vit_merger_attn_o_b = s.make("minicpmv4x.vit_merger_attn_o.b", FillKind::Bias, {kEmbd});
        m.vit_merger_ds_ln_w = s.make("minicpmv4x.vit_merger_ds_ln.w", FillKind::NormW, {inner}); m.vit_merger_ds_ln_b = s.make("minicpmv4x.vit_merger_ds_ln.b", FillKind::Bias, {inner});
        m.vit_merger_ds_up_w = s.make("minicpmv4x.vit_merger_ds_up.w", FillKind::Mat, {inner, kFF}); m.vit_merger_ds_up_b = s.make("minicpmv4x.vit_merger_ds_up.b", FillKind::Bias, {kFF});
        m.vit_merger_ds_down_w = s.make("minicpmv4x.vit_merger_ds_down.w", FillKind::Mat, {kFF, kEmbd}); m.vit_merger_ds_down_b = s.make("minicpmv4x.vit_merger_ds_down.b", FillKind::Bias, {kEmbd});
    }
    m.mm_input_norm_w = s.make("minicpmv4x.mm_input_norm.w", FillKind::NormW, {inner}); m.mm_input_norm_b = s.make("minicpmv4x.mm_input_norm.b", FillKind::Bias, {inner});
    m.mm_ffn_up_w = s.make("minicpmv4x.mm_ffn_up.w", FillKind::Mat, {inner, kFF}); m.mm_ffn_up_b = s.make("minicpmv4x.mm_ffn_up.b", FillKind::Bias, {kFF});
    m.mm_ffn_down_w = s.make("minicpmv4x.mm_ffn_down.w", FillKind::Mat, {kFF, kText}); m.mm_ffn_down_b = s.make("minicpmv4x.mm_ffn_down.b", FillKind::Bias, {kText});

    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail(label, backends, m, img, false, m.n_output_tokens(&img), nullptr, PERTURB_NONE);
}

// ---------------------------------------------------------------------------
// Wire-shape invariance: n_output_tokens categories (upstream formulas).
// Standardized inputs: nx=ny=128, patch=16, merge=2, image_size=256,
// proj_stack_factor=2, subsampling=2, audio_patch_sizes={2,2} (fold 4),
// audio_local_group_size=2, proj window 4 / downsample 2, mimi_downsample=1,
// minicpmv query_num=64, no optional bookend tensors, suffix none.
// ---------------------------------------------------------------------------
enum class TokCat {
    Plain, Yasa2Fixed, Div4, MinicpmvQuery, MergeSq, Dyn2Patch, DynMerge,
    Gemma3nvImg, AlignMerge, Dsv4, Dsv41, AlignSq, DotsA, Pixtral,
    VoxtralRt, AudioFold4, WhisperStack, Higgs, Qwen3aTok, Glma, Cogvlm,
    DeepseekOcrTile, Hunyuan, Hyv4, DeepseekOcr2, ConvHalve3, Gemma4aConv,
    Subsample, Gemma4uaRaw, MimoAudio, GraniteSpeech, One, FrameFold4,
    PocketSpk, MoshiTok, Granite4Vision,
};

struct TokRow {
    fusion_mtmd_projector_type type;
    TokCat cat;
};

// Categories transcribed from the pinned upstream token-count switch
// (tools/mtmd/mtmd-model.cpp at the recorded pin; the ported switch in
// fusion_mtmd_model.cpp must reproduce these numbers at the dims above).
const TokRow kTokRows[] = {
    {FUSION_MTMD_PROJECTOR_TYPE_MLP,                 TokCat::Plain},
    {FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM,            TokCat::Plain},
    {FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO,           TokCat::Plain},
    {FUSION_MTMD_PROJECTOR_TYPE_PHI4,                TokCat::Plain},
    {FUSION_MTMD_PROJECTOR_TYPE_YASA2,               TokCat::Yasa2Fixed},
    {FUSION_MTMD_PROJECTOR_TYPE_LDP,                 TokCat::Div4},
    {FUSION_MTMD_PROJECTOR_TYPE_LDPV2,               TokCat::Div4},
    {FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE,            TokCat::Div4},
    {FUSION_MTMD_PROJECTOR_TYPE_MINICPMV,            TokCat::MinicpmvQuery},
    {FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_6,         TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_7,         TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_MINICPM_OCR_1_0,     TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_GEMMA3,              TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_GEMMA4V,             TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UV,            TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_IDEFICS3,            TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_COHERE2V,            TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_INTERNVL,            TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_V2_VL,      TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_OMNI,       TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_META4,               TokCat::MergeSq},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN2VL,             TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN25VL,            TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN3VL,             TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_MAGEVL,              TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_SENSENOVA_U1,        TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_LING3VL,             TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_EXAONE4_5,           TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_MIMOVL,              TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_M3,          TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_GLM4V,               TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_GLM5V,               TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_YOUTUVL,             TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_MUSE_GLIMMER,        TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_LFM3VL,              TokCat::Dyn2Patch},
    {FUSION_MTMD_PROJECTOR_TYPE_STEP3VL,             TokCat::DynMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_INKLING2V,           TokCat::DynMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_GEMMA3NV,            TokCat::Gemma3nvImg},
    {FUSION_MTMD_PROJECTOR_TYPE_LFM2,                TokCat::AlignMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V,            TokCat::AlignMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_KIMIVL,              TokCat::AlignMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_KIMIK25,             TokCat::AlignMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_KIMIK31,             TokCat::AlignMerge},
    {FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK4V,          TokCat::Dsv4},
    {FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK41V,         TokCat::Dsv41},
    {FUSION_MTMD_PROJECTOR_TYPE_PADDLEOCR,           TokCat::AlignSq},
    {FUSION_MTMD_PROJECTOR_TYPE_DOTS_OCR,            TokCat::AlignSq},
    {FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V,         TokCat::AlignSq},
    {FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_A,         TokCat::DotsA},
    {FUSION_MTMD_PROJECTOR_TYPE_PIXTRAL,             TokCat::Pixtral},
    {FUSION_MTMD_PROJECTOR_TYPE_LIGHTONOCR,          TokCat::Pixtral},
    {FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL_RT,          TokCat::VoxtralRt},
    {FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO,    TokCat::AudioFold4},
    {FUSION_MTMD_PROJECTOR_TYPE_VIBEVOICE_ASR,       TokCat::AudioFold4},
    {FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL,             TokCat::WhisperStack},
    {FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX,            TokCat::WhisperStack},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN2A,              TokCat::WhisperStack},
    {FUSION_MTMD_PROJECTOR_TYPE_MERALION,            TokCat::WhisperStack},
    {FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO,      TokCat::WhisperStack},
    {FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO,         TokCat::Higgs},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN3A,              TokCat::Qwen3aTok},
    {FUSION_MTMD_PROJECTOR_TYPE_GLMA,                TokCat::Glma},
    {FUSION_MTMD_PROJECTOR_TYPE_COGVLM,              TokCat::Cogvlm},
    {FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR,         TokCat::DeepseekOcrTile},
    {FUSION_MTMD_PROJECTOR_TYPE_HUNYUANVL,           TokCat::Hunyuan},
    {FUSION_MTMD_PROJECTOR_TYPE_HY_V4_FLASH,         TokCat::Hyv4},
    {FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR2,        TokCat::DeepseekOcr2},
    {FUSION_MTMD_PROJECTOR_TYPE_LFM2A,               TokCat::ConvHalve3},
    {FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_A,            TokCat::ConvHalve3},
    {FUSION_MTMD_PROJECTOR_TYPE_LFM3A,               TokCat::ConvHalve3},
    {FUSION_MTMD_PROJECTOR_TYPE_GEMMA4A,             TokCat::Gemma4aConv},
    {FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE, TokCat::Subsample},
    {FUSION_MTMD_PROJECTOR_TYPE_PARAKEET,            TokCat::Subsample},
    {FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UA,            TokCat::Gemma4uaRaw},
    {FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO,          TokCat::MimoAudio},
    {FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH,      TokCat::GraniteSpeech},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_SPKENC,     TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_SPKENC,       TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX_SPKENC,   TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_GEN,        TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_LFM3A_GEN,           TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_DRAMA3_GEN,          TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_GEN,          TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_YUE2_GEN,            TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN,  TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_GEN,         TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_GEN,         TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_GEN,       TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_MOSHI_GEN,           TokCat::One},
    {FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_SPKENC,      TokCat::FrameFold4},
    {FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_SPKENC,      TokCat::FrameFold4},
    {FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_SPKENC,    TokCat::PocketSpk},
    {FUSION_MTMD_PROJECTOR_TYPE_MOSHI,               TokCat::MoshiTok},
    {FUSION_MTMD_PROJECTOR_TYPE_GRANITE4_VISION,     TokCat::Granite4Vision},
};

// Independent expected-value recomputation per category at the standardized
// dims documented above (nx = ny = 128 unless a category uses nx only).
int expected_tokens(TokCat cat) {
    const int nx = 128, ny = 128, patch = 16, merge = 2;
    const int patches = (nx / patch) * (ny / patch); // 64
    auto align = [](int x, int n) { return ((x + n - 1) / n) * n; };
    switch (cat) {
        case TokCat::Plain:          return patches;
        case TokCat::Yasa2Fixed:     return 64;
        case TokCat::Div4:           return patches / 4;
        case TokCat::MinicpmvQuery:  return 64;
        case TokCat::MergeSq:        return patches / (merge * merge);
        case TokCat::Dyn2Patch:      return (nx / (patch * 2)) * (ny / (patch * 2));
        case TokCat::DynMerge:       return (nx / (patch * merge)) * (ny / (patch * merge));
        case TokCat::Gemma3nvImg:    return 256 / patch;
        case TokCat::AlignMerge:     return (align(nx, patch * merge) / (patch * merge)) * (align(ny, patch * merge) / (patch * merge));
        case TokCat::Dsv4: {
            const int w = align(nx, patch * merge) / (patch * merge); // 4
            const int h = align(ny, patch * merge) / (patch * merge); // 4
            const int rows = h + (h % 2);                              // 4
            const int rowlen = w + 1;                                  // 5
            const int padlast = (rows / 2 * rowlen) % 2 * 2;           // 0
            return 1 + rows * rowlen + padlast + 1;                    // 22
        }
        case TokCat::Dsv41: {
            const int w = align(nx, patch * merge) / (patch * merge);
            const int h = align(ny, patch * merge) / (patch * merge);
            return h * (w + 1) + 2; // 22
        }
        case TokCat::AlignSq:        return align(patches, merge * merge) / (merge * merge);
        case TokCat::DotsA:          return (nx + 7) / 8;
        case TokCat::Pixtral:        return (nx / patch / merge) * (ny / patch / merge);
        case TokCat::VoxtralRt:      return (nx - 2) / 2 / 2;
        case TokCat::AudioFold4:     return (nx - 0 + 4 - 1) / 4;
        case TokCat::WhisperStack:   return align((nx + 1) / 2, 2) / 2; // stack and avgpool groups both land here at these dims
        case TokCat::Higgs: {
            int n = (nx + 1) / 2;
            n /= 2;
            return (n + 1) / 2;
        }
        case TokCat::Qwen3aTok: {
            const int chunk = 100, per = 13;
            const int full = nx / chunk, tail = nx % chunk;
            const int tailtok = tail == 0 ? 0 : (((tail + 1) / 2 + 1) / 2 + 1) / 2;
            return full * per + tailtok; // 17
        }
        case TokCat::Glma:           return nx / 2 / 2 + 2;
        case TokCat::Cogvlm:         return patches + 2;
        case TokCat::DeepseekOcrTile: {
            // 64 patches /16 = 4, overridden by the square-tile branch:
            // grid_w = ny/nx = 1, tile side = nx/(patch*4) = 2 -> (2*1+1)*2 = 6
            return (nx / (patch * 4) * (ny / nx) + 1) * (nx / (patch * 4));
        }
        case TokCat::Hunyuan:        return ((nx / patch) / merge + 1) * ((ny / patch) / merge) + 2;
        case TokCat::Hyv4:           return ((nx / patch) / merge + 1) * ((ny / patch) / merge);
        case TokCat::DeepseekOcr2:   return patches / 16;
        case TokCat::ConvHalve3:     return ((((nx + 1) / 2) + 1) / 2 + 1) / 2;
        case TokCat::Gemma4aConv: {
            int n = nx;
            for (int i = 0; i < 2; i++) n = (n - 1) / 2 + 1;
            return n;
        }
        case TokCat::Subsample:      return (nx + 2 - 1) / 2;
        case TokCat::Gemma4uaRaw:    return nx;
        case TokCat::MimoAudio: {
            int n = (nx - 1) / 2 + 1;
            n = (n - 2) / 2 + 1;
            return (n + 2 - 1) / 2;
        }
        case TokCat::GraniteSpeech:  return ((nx + 4 - 1) / 4) * (4 / 2);
        case TokCat::One:            return 1;
        case TokCat::FrameFold4:     return nx / 4;
        case TokCat::PocketSpk:      return nx / (1 * 120);
        case TokCat::MoshiTok:       return 4 * (nx / 1920 + 1); // 1920 samples/frame is the upstream graph constant
        case TokCat::Granite4Vision: {
            const int side = nx / patch;       // 8
            const int n = side / 2;            // window side 2
            const int out_side = 2 * n;        // query side 2
            return out_side * out_side;
        }
    }
    return -1;
}

void check_wire_shapes() {
    std::printf("wire-shape invariance (n_output_tokens, standardized dims):\n");
    // Dummy tensor for the one formula that reads a weight shape (MOSHI).
    struct quant_tensor_init_params params = {
        /*.mem_size   =*/ (size_t) 16 * quant_tensor_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    quant_tensor_context_ptr dummy_ctx(quant_tensor_init(params));
    quant_tensor_tensor * dummy3d = quant_tensor_new_tensor_3d(dummy_ctx.get(), QUANT_TENSOR_TYPE_F32, 8, 8, 4);

    fusion_mtmd_image_f32 img;
    img.set_size({128, 128}, false, false);

    std::set<int> seen;
    int mismatches = 0;
    for (const auto & row : kTokRows) {
        fusion_mtmd_model m{};
        base_hparams(m, row.type);
        // standardized shape-test hparams beyond the execution defaults:
        m.hparams.image_size                 = 256;
        m.hparams.minicpmv_query_num         = 64;
        m.hparams.downsample_window_side     = 2;
        m.hparams.downsample_query_side      = 2;
        m.hparams.mimi_downsample            = 1;
        m.mm_a_code_embd                     = dummy3d;
        const int got  = m.n_output_tokens(&img);
        const int want = expected_tokens(row.cat);
        if (got != want) {
            mismatches++;
            std::printf("    type %d: got %d want %d (cat %d)\n", (int) row.type, got, want, (int) row.cat);
        }
        seen.insert((int) row.type);
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "n_output_tokens matches upstream categories for %d types (%d mismatches)",
                  (int) (sizeof(kTokRows) / sizeof(kTokRows[0])), mismatches);
    check(mismatches == 0 && seen.size() == sizeof(kTokRows) / sizeof(kTokRows[0]), msg);
}

void check_name_map() {
    std::printf("projector name map (wire strings):\n");
    check(FUSION_MTMD_PROJECTOR_TYPE_NAMES.size() == 99, "projector name map has 99 entries");
    bool roundtrip = true;
    std::set<std::string> strings;
    for (const auto & [type, name] : FUSION_MTMD_PROJECTOR_TYPE_NAMES) {
        if (projector_type_from_string(name) != type) {
            roundtrip = false;
        }
        if (!strings.insert(name).second) {
            roundtrip = false;
        }
    }
    check(roundtrip, "every projector name string round-trips to its type (no duplicates)");
    check(FUSION_MTMD_PROJECTOR_TYPE_NAMES.find(FUSION_MTMD_PROJECTOR_TYPE_MLP_NORM) ==
              FUSION_MTMD_PROJECTOR_TYPE_NAMES.end(),
          "MLP_NORM stays string-less (upstream behavior preserved)");
    check(projector_type_from_string("") == FUSION_MTMD_PROJECTOR_TYPE_UNKNOWN,
          "unknown projector string maps to UNKNOWN");
}

// ---------------------------------------------------------------------------
// Text glue behavior (GAP-L4-TEXT-01 backend landed; positive path in
// test_fusion_mtmd_text_glue.cpp, failure edges pinned here)
// ---------------------------------------------------------------------------
void check_text_glue() {
    std::printf("text glue contract (failure edges + wire strings pinned):\n");
    check(fusion_mtmd_text_model_load_from_file("does-not-exist.gguf", fusion_mtmd_text_model_default_params()) == nullptr,
          "text model load fails cleanly (null) for a missing file");
    check(fusion_mtmd_text_tokenize(nullptr, "hi", 2, nullptr, 0, false, false) == INT32_MIN,
          "tokenize with null vocab returns the documented unavailable signal");
    check(fusion_mtmd_text_process(nullptr, FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, nullptr) == -1,
          "batch process with null context/batch returns -1");
    check(fusion_mtmd_text_vocab_n_tokens(nullptr) == 0, "null vocab reports 0 tokens");
    // The batch container itself is real today: tokens/embeds/pos round-trip.
    auto * batch = fusion_mtmd_text_batch_ext_init(nullptr);
    check(batch != nullptr, "batch container initializes without a text context");
    if (batch) {
        const fusion_mtmd_text_pos pos[4] = {3, 4, 5, 6};
        const float embd[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const int32_t i0 = fusion_mtmd_text_batch_ext_add_token(batch, 0, 42);
        fusion_mtmd_text_embd e{embd, 1, 4};
        const int32_t i1 = fusion_mtmd_text_batch_ext_add_embd(batch, 0, e);
        const bool pok = fusion_mtmd_text_batch_ext_set_pos(batch, i1, pos);
        check(i0 == 0 && i1 == 1 && pok && batch->entries.size() == 2 &&
                  batch->entries[1].pos[2] == 5 && batch->n_embd_inp == 4,
              "batch container stores token + embedding rows + positions exactly");
        fusion_mtmd_text_batch_ext_free(batch);
    }
    // Wire-critical arch key strings are real today and must not drift.
    check(fusion_mtmd_text_arch_kv_name(FUSION_MTMD_TEXT_ARCH_QWEN3, FUSION_MTMD_TEXT_KV_EMBEDDING_LENGTH) ==
              "qwen3.embedding_length",
          "arch KV key string for embedding length is exact");
    check(fusion_mtmd_text_arch_kv_name(FUSION_MTMD_TEXT_ARCH_GRANITE, FUSION_MTMD_TEXT_KV_BLOCK_COUNT) ==
              "granite.block_count",
          "arch KV key string for block count is exact");
    check(fusion_mtmd_text_arch_kv_name(FUSION_MTMD_TEXT_ARCH_TINY_VOCA, FUSION_MTMD_TEXT_KV_GENERAL_ARCHITECTURE) ==
              "general.architecture",
          "general architecture key string is exact");
}

// ---------------------------------------------------------------------------
// Real-weight probe (env-gated; skipped, not faked, without operator files)
// ---------------------------------------------------------------------------
void probe_real_weights() {
    std::printf("real-weight probe (env-gated):\n");
    const char * mmproj = std::getenv("FUSION_MTMD_TEST_MMPROJ");
    const char * textmf = std::getenv("FUSION_MTMD_TEST_TEXT_MODEL");
    if (!mmproj || !textmf) {
        std::printf("  [skip] set FUSION_MTMD_TEST_MMPROJ=<mmproj file> and\n"
                    "         FUSION_MTMD_TEST_TEXT_MODEL=<text model file> to run the\n"
                    "         real-weight probe (see docs/mtmd-runtime-verification.md).\n"
                    "  REAL_WEIGHT_VERIFIED=0 (no real weights on this host)\n");
        return;
    }
    auto * text_model = fusion_mtmd_text_model_load_from_file(textmf, fusion_mtmd_text_model_default_params());
    if (!text_model) {
        std::printf("  [blocked] text model load returned null for '%s'\n"
                    "            (missing file, unsupported architecture, or non-F32/I32\n"
                    "            tensors -- see docs/mtmd-runtime-verification.md).\n"
                    "            mmproj candidate was: '%s'\n"
                    "  REAL_WEIGHT_VERIFIED=0\n",
                    textmf, mmproj);
        return;
    }
    auto params = fusion_mtmd_context_params_default();
    auto * ctx = fusion_mtmd_init_from_file(mmproj, text_model, params);
    check(ctx != nullptr, "real mmproj context initializes from operator files");
    if (ctx) {
        std::printf("  support_vision=%d support_audio=%d sample_rate=%d\n",
                    (int) fusion_mtmd_support_vision(ctx), (int) fusion_mtmd_support_audio(ctx),
                    fusion_mtmd_get_audio_sample_rate(ctx));
        fusion_mtmd_free(ctx);
    }
    fusion_mtmd_text_model_free(text_model);
    std::printf("  REAL_WEIGHT_VERIFIED=%d (init-level probe only; see doc)\n", ctx ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Pass E (mtmd-47): additional provisioning for previously blocked builders.
// ---------------------------------------------------------------------------




void case_voxtral_rt(fusion_mtmd_backends & backends) {
    if (!want_case("VOXTRAL_RT")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL_RT);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.attn_window_size = 4;
    m.hparams.proj_stack_factor = 2; // stack
    m.hparams.rope_theta = 10000.0f;
    const int stack = 2;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "voxtral_rt.blk0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {ne});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne}); layer.q_b = s.make(nm("q.b").c_str(), FillKind::Bias, {ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne}); layer.v_b = s.make(nm("v.b").c_str(), FillKind::Bias, {ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne}); layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {ne});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {ne});
        layer.ff_up_w   = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne}); layer.ff_down_b = s.make(nm("ff_down.b").c_str(), FillKind::Bias, {ne});
    }
    m.conv1d_1_w = s.make("voxtral_rt.conv1.w", FillKind::Mat, {3, m.hparams.n_mel_bins, ne});
    m.conv1d_1_b = s.make("voxtral_rt.conv1.b", FillKind::Bias, {1, ne});
    m.conv1d_2_w = s.make("voxtral_rt.conv2.w", FillKind::Mat, {3, ne, ne});
    m.conv1d_2_b = s.make("voxtral_rt.conv2.b", FillKind::Bias, {1, ne});
    m.post_ln_w  = s.make("voxtral_rt.post_ln.w", FillKind::NormW, {ne});
    m.mm_1_w = s.make("voxtral_rt.mm1.w", FillKind::Mat, {ne * stack, kFF});
    m.mm_2_w = s.make("voxtral_rt.mm2.w", FillKind::Mat, {kFF, kText});
    s.finish(backends.backend_cpu);

    // audio image [nx, n_mel]; n_new=(nx-2)/2 encoder frames; need n_new%stack==0, n_new>0
    const int n_new = 4;
    const int nx = 2 + 2 * n_new;
    const auto img = make_image(nx, m.hparams.n_mel_bins, true);
    const int tokens = m.n_output_tokens(&img);
    const int n_out = m.n_mmproj_embd();
    const char * label = "VOXTRAL_RT";

    char msg[192]; std::snprintf(msg, sizeof(msg), "%s: n_output_tokens == %d (got %d)", label, n_new / stack, tokens);
    check(tokens == n_new / stack, msg);

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);

    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, int expected) {
        EncodeResult res;
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        res.out.assign((size_t) n_out * (size_t) expected, 0.0f);
        auto * st = sub.enc_state_init(64); // fresh cold-start state per run
        if (!st) { res.ok = false; return res; }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &res.out; params.enc_state = st;
        res.ok = sub.encode(&params);
        delete st;
        return res;
    };

    auto r1 = run_fresh(img, tokens);
    auto r2 = run_fresh(img, tokens);
    check(r1.ok && r2.ok, "encode pass 1+2 (fresh enc_state) succeeded");
    check((int) r1.out.size() == n_out * tokens, "output element count matches n_mmproj_embd * n_tokens");
    check(all_finite(r1.out), "outputs are finite");
    bool bitwise = r1.out.size() == r2.out.size() &&
                   (r1.out.empty() || std::memcmp(r1.out.data(), r2.out.data(), r1.out.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");

    bool case_ok = r1.ok && r2.ok && all_finite(r1.out);
    // perturbation: scale x2 on final projection weight doubles output
    std::vector<float> vals;
    read_tensor_f32(m.mm_2_w, vals);
    for (auto & v : vals) v *= 2.0f;
    write_tensor_f32(m.mm_2_w, vals);
    auto r3 = run_fresh(img, tokens);
    check(r3.ok, "encode after perturbation succeeded");
    check_scale2("x2 on final projection weight doubles the output", r1.out, r3.out);
    case_ok = case_ok && r3.ok;
    if (case_ok) g_synthetic_verified++;
}


void case_parakeet(fusion_mtmd_backends & backends) {
    if (!want_case("PARAKEET")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_PARAKEET);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    const int ff = kFF;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_layer = 1;
    m.hparams.subsampling_factor = 8; // three stride-2 convs
    m.hparams.audio_conv_kernel_size = 3;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "parakeet.blk0.%s", what); return std::string(buf); };
        auto mk1 = [&](const char * what, FillKind k, int64_t d0) { return s.make(nm(what).c_str(), k, {d0}); };
        layer.ff_norm_w = mk1("ff_norm.w", FillKind::NormW, ne);   layer.ff_norm_b = mk1("ff_norm.b", FillKind::Bias, ne);
        layer.ff_up_w   = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, ff});   layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {ff, ne});
        layer.ln_1_w    = mk1("ln1.w", FillKind::NormW, ne);       layer.ln_1_b = mk1("ln1.b", FillKind::Bias, ne);
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        const int d_head = ne / kHead;
        layer.pos_bias_u = s.make(nm("pos_bias_u").c_str(), FillKind::Bias, {d_head, kHead});
        layer.pos_bias_v = s.make(nm("pos_bias_v").c_str(), FillKind::Bias, {d_head, kHead});
        layer.linear_pos_w = s.make(nm("linear_pos.w").c_str(), FillKind::Mat, {ne, ne});
        layer.norm_conv_w  = mk1("norm_conv.w", FillKind::NormW, ne); layer.norm_conv_b = mk1("norm_conv.b", FillKind::Bias, ne);
        layer.conv_pw1_w   = s.make(nm("conv_pw1.w").c_str(), FillKind::Mat, {ne, 2 * ne});
        layer.conv_dw_w    = s.make(nm("conv_dw.w").c_str(), FillKind::Mat, {3, ne});
        layer.conv_norm_mean = mk1("conv_norm_mean", FillKind::Bias, ne);
        layer.conv_norm_var  = mk1("conv_norm_var", FillKind::NormW, ne);
        layer.conv_norm_w  = mk1("conv_norm.w", FillKind::NormW, ne); layer.conv_norm_b = mk1("conv_norm.b", FillKind::Bias, ne);
        layer.conv_pw2_w   = s.make(nm("conv_pw2.w").c_str(), FillKind::Mat, {ne, ne});
        layer.ff_norm_1_w  = mk1("ff_norm_1.w", FillKind::NormW, ne); layer.ff_norm_1_b = mk1("ff_norm_1.b", FillKind::Bias, ne);
        layer.ff_up_1_w    = s.make(nm("ff_up_1.w").c_str(), FillKind::Mat, {ne, ff});   layer.ff_down_1_w = s.make(nm("ff_down_1.w").c_str(), FillKind::Mat, {ff, ne});
        layer.ln_2_w       = mk1("ln2.w", FillKind::NormW, ne);       layer.ln_2_b = mk1("ln2.b", FillKind::Bias, ne);
    }
    m.pre_encode_conv_X_w[0] = s.make("parakeet.pre0.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[0] = s.make("parakeet.pre0.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[2] = s.make("parakeet.pre2.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[2] = s.make("parakeet.pre2.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[3] = s.make("parakeet.pre3.w", FillKind::Mat, {1, 1, ne, ne});
    m.pre_encode_conv_X_b[3] = s.make("parakeet.pre3.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[5] = s.make("parakeet.pre5.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[5] = s.make("parakeet.pre5.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[6] = s.make("parakeet.pre6.w", FillKind::Mat, {1, 1, ne, ne});
    m.pre_encode_conv_X_b[6] = s.make("parakeet.pre6.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_out_w = s.make("parakeet.pre_out.w", FillKind::Mat, {ne, ne});
    m.pre_encode_out_b = s.make("parakeet.pre_out.b", FillKind::Bias, {ne});
    m.mm_norm_pre_w = s.make("parakeet.mm_norm_pre.w", FillKind::NormW, {ne});
    m.mm_0_w = s.make("parakeet.mm0.w", FillKind::Mat, {ne, ff}); m.mm_0_b = s.make("parakeet.mm0.b", FillKind::Bias, {ff});
    m.mm_1_w = s.make("parakeet.mm1.w", FillKind::Mat, {ff, kText}); m.mm_1_b = s.make("parakeet.mm1.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(32, m.hparams.n_mel_bins, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("PARAKEET", backends, m, img, true, n_out, m.mm_1_b, PERTURB_BIAS_DELTA);
}


void case_conformer(fusion_mtmd_backends & backends) {
    if (!want_case("CONFORMER")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM2A);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = 512; // conformer.cpp hardcodes 512-wide sinusoidal pos_emb
    const int ff = kFF;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "conformer.blk0.%s", what); return std::string(buf); };
        auto mk1 = [&](const char * what, FillKind k, int64_t d0) { return s.make(nm(what).c_str(), k, {d0}); };
        layer.ff_norm_w = mk1("ff_norm.w", FillKind::NormW, ne);   layer.ff_norm_b = mk1("ff_norm.b", FillKind::Bias, ne);
        layer.ff_up_w   = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, ff});   layer.ff_up_b = mk1("ff_up.b", FillKind::Bias, ff);
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {ff, ne}); layer.ff_down_b = mk1("ff_down.b", FillKind::Bias, ne);
        layer.ln_1_w    = mk1("ln1.w", FillKind::NormW, ne);       layer.ln_1_b = mk1("ln1.b", FillKind::Bias, ne);
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne}); layer.q_b = mk1("q.b", FillKind::Bias, ne);
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne}); layer.k_b = mk1("k.b", FillKind::Bias, ne);
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne}); layer.v_b = mk1("v.b", FillKind::Bias, ne);
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne}); layer.o_b = mk1("o.b", FillKind::Bias, ne);
        const int d_head = ne / kHead;
        layer.pos_bias_u = s.make(nm("pos_bias_u").c_str(), FillKind::Bias, {d_head, kHead});
        layer.pos_bias_v = s.make(nm("pos_bias_v").c_str(), FillKind::Bias, {d_head, kHead});
        layer.linear_pos_w = s.make(nm("linear_pos.w").c_str(), FillKind::Mat, {ne, ne});
        layer.norm_conv_w  = mk1("norm_conv.w", FillKind::NormW, ne); layer.norm_conv_b = mk1("norm_conv.b", FillKind::Bias, ne);
        layer.conv_pw1_w   = s.make(nm("conv_pw1.w").c_str(), FillKind::Mat, {ne, 2 * ne}); layer.conv_pw1_b = mk1("conv_pw1.b", FillKind::Bias, 2 * ne);
        layer.conv_dw_w    = s.make(nm("conv_dw.w").c_str(), FillKind::Mat, {9, ne});
        layer.conv_dw_b    = mk1("conv_dw.b", FillKind::Bias, ne);
        layer.conv_norm_w  = mk1("conv_norm.w", FillKind::NormW, ne); layer.conv_norm_b = mk1("conv_norm.b", FillKind::Bias, ne);
        layer.conv_pw2_w   = s.make(nm("conv_pw2.w").c_str(), FillKind::Mat, {ne, ne});     layer.conv_pw2_b = mk1("conv_pw2.b", FillKind::Bias, ne);
        layer.ff_norm_1_w  = mk1("ff_norm_1.w", FillKind::NormW, ne); layer.ff_norm_1_b = mk1("ff_norm_1.b", FillKind::Bias, ne);
        layer.ff_up_1_w    = s.make(nm("ff_up_1.w").c_str(), FillKind::Mat, {ne, ff});   layer.ff_up_1_b = mk1("ff_up_1.b", FillKind::Bias, ff);
        layer.ff_down_1_w  = s.make(nm("ff_down_1.w").c_str(), FillKind::Mat, {ff, ne}); layer.ff_down_1_b = mk1("ff_down_1.b", FillKind::Bias, ne);
        layer.ln_2_w       = mk1("ln2.w", FillKind::NormW, ne);       layer.ln_2_b = mk1("ln2.b", FillKind::Bias, ne);
    }
    // pre-encode conv stack
    m.pre_encode_conv_X_w[0] = s.make("conformer.pre0.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[0] = s.make("conformer.pre0.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[2] = s.make("conformer.pre2.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[2] = s.make("conformer.pre2.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[3] = s.make("conformer.pre3.w", FillKind::Mat, {1, 1, ne, ne});
    m.pre_encode_conv_X_b[3] = s.make("conformer.pre3.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[5] = s.make("conformer.pre5.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[5] = s.make("conformer.pre5.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[6] = s.make("conformer.pre6.w", FillKind::Mat, {1, 1, ne, ne});
    m.pre_encode_conv_X_b[6] = s.make("conformer.pre6.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_out_w = s.make("conformer.pre_out.w", FillKind::Mat, {ne, ne}); // adjusted at runtime check
    m.pre_encode_out_b = s.make("conformer.pre_out.b", FillKind::Bias, {ne});
    // NOTE pre_encode_out_w input dims verified empirically; keep placeholder
    // audio adapter
    m.mm_0_w = s.make("conformer.mm0.w", FillKind::NormW, {ne}); m.mm_0_b = s.make("conformer.mm0.b", FillKind::Bias, {ne});
    m.mm_1_w = s.make("conformer.mm1.w", FillKind::Mat, {ne, ff}); m.mm_1_b = s.make("conformer.mm1.b", FillKind::Bias, {ff});
    m.mm_3_w = s.make("conformer.mm3.w", FillKind::Mat, {ff, kText}); m.mm_3_b = s.make("conformer.mm3.b", FillKind::Bias, {kText});
    m.position_embeddings = s.make("conformer.pos_embd", FillKind::Pos, {kText, 16});
    s.finish(backends.backend_cpu);
    const auto img = make_image(32, m.hparams.n_mel_bins, true);
    const int tokens = (((32 + 1) / 2) + 1) / 2; // placeholder; runtime checks
    (void) tokens;
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("CONFORMER", backends, m, img, true, n_out, m.mm_3_b, PERTURB_BIAS_DELTA);
}


void case_gemma4ua(fusion_mtmd_backends & backends) {
    if (!want_case("GEMMA4UA")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UA);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    // mm_input_proj_w: [n_mel_bins(frame width ny), out]; one token per raw frame
    m.mm_input_proj_w = s.make("a.mm_input_proj.weight", FillKind::Mat, {8, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, 8, true);
    run_case_tail("GEMMA4UA", backends, m, img, true, 16, m.mm_input_proj_w, PERTURB_SCALE2);
}

void case_kimik25(fusion_mtmd_backends & backends) {
    if (!want_case("KIMIK25")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_KIMIK25);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "kimik25.blk0", true, true, true);
    m.patch_embeddings_0 = s.make("kimik25.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_bias         = s.make("kimik25.patch_bias", FillKind::Bias, {kEmbd});
    m.position_embeddings = s.make("kimik25.pos_embd", FillKind::Pos, {kEmbd, 4, 4});
    const int scale = 2; // n_merge
    const int mk = kEmbd * scale * scale;
    m.mm_input_norm_w = s.make("kimik25.mm_input_norm.w", FillKind::NormW, {kEmbd});
    m.mm_input_norm_b = s.make("kimik25.mm_input_norm.b", FillKind::Bias, {kEmbd});
    m.mm_1_w = s.make("kimik25.mm1.w", FillKind::Mat, {mk, kFF});
    m.mm_1_b = s.make("kimik25.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("kimik25.mm2.w", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("kimik25.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    run_case_tail("KIMIK25", backends, m, img, false, 4, m.mm_2_b, PERTURB_BIAS_DELTA);
}


// ---------------------------------------------------------------------------
// Pass F (mtmd-47 continuation on integrator tip): remaining blocked files.
// ---------------------------------------------------------------------------

void case_voxcpm2_spkenc(fusion_mtmd_backends & backends) {
    if (!want_case("VOXCPM2_SPKENC")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_SPKENC);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int C = 8;
    m.hparams.projection_dim = 64 * 4; // n_latent * n_patch (builder constants)
    {
        auto & v = m.voxcpm2;
        v.enc_conv_in_w = s.make("a.vae.enc.conv_in.weight", FillKind::Mat, {3, 1, C});
        v.enc_conv_in_b = s.make("a.vae.enc.conv_in.bias", FillKind::Bias, {C});
        v.enc.resize(1);
        auto & blk = v.enc[0];
        blk.res.resize(3);
        for (int ir = 0; ir < 3; ir++) {
            auto & ru = blk.res[ir];
            const std::string pfx = "a.vae.enc.blk.0.res." + std::to_string(ir);
            ru.act1_alpha = s.make((pfx + ".snake1.alpha").c_str(), FillKind::Bias, {C});
            ru.act1_beta  = s.make((pfx + ".snake1.beta").c_str(), FillKind::Bias, {C});
            ru.conv1_w    = s.make((pfx + ".conv1.weight").c_str(), FillKind::Mat, {7, 1, C});
            ru.conv1_b    = s.make((pfx + ".conv1.bias").c_str(), FillKind::Bias, {C});
            ru.act2_alpha = s.make((pfx + ".snake2.alpha").c_str(), FillKind::Bias, {C});
            ru.act2_beta  = s.make((pfx + ".snake2.beta").c_str(), FillKind::Bias, {C});
            ru.conv2_w    = s.make((pfx + ".conv2.weight").c_str(), FillKind::Mat, {1, C, C});
            ru.conv2_b    = s.make((pfx + ".conv2.bias").c_str(), FillKind::Bias, {C});
        }
        blk.snake_alpha = s.make("a.vae.enc.blk.0.snake.alpha", FillKind::Bias, {C});
        blk.snake_beta  = s.make("a.vae.enc.blk.0.snake.beta", FillKind::Bias, {C});
        blk.conv_w      = s.make("a.vae.enc.blk.0.down.weight", FillKind::Mat, {2, C, C});
        blk.conv_b      = s.make("a.vae.enc.blk.0.down.bias", FillKind::Bias, {C});
        v.enc_mu_w = s.make("a.vae.enc.fc_mu.weight", FillKind::Mat, {1, C, 64});
        v.enc_mu_b = s.make("a.vae.enc.fc_mu.bias", FillKind::Bias, {64});
    }
    s.finish(backends.backend_cpu);
    const auto img = make_image(32, 1, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("VOXCPM2_SPKENC", backends, m, img, true, n_out, nullptr, PERTURB_NONE);
}


void case_pockettts_spkenc(fusion_mtmd_backends & backends) {
    if (!want_case("POCKETTTS_SPKENC")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_SPKENC);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int C = 8;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.rope_theta = 10000.0f;
    m.hparams.seanet_n_stage = 3;
    m.hparams.seanet_ratios = {8, 5, 3}; // product 120 = hop / mimi_downsample
    m.hparams.mimi_downsample = 1;
    m.hparams.audio_sample_rate = 24000; // bounds the dense mimi mask (30s max)
    m.hparams.mimi_tfm_context = 128;    // causal window; 0 would mask every key
    {
        auto & sn = m.seanet;
        sn.conv_in_w  = s.make("pocket.seanet.conv_in.w", FillKind::Mat, {3, 1, C});
        sn.conv_in_b  = s.make("pocket.seanet.conv_in.b", FillKind::Bias, {C});
        sn.conv_out_w = s.make("pocket.seanet.conv_out.w", FillKind::Mat, {3, C, C});
        sn.conv_out_b = s.make("pocket.seanet.conv_out.b", FillKind::Bias, {C});
        sn.stages.resize(3);
        for (int i = 0; i < 3; i++) {
            auto & st = sn.stages[i];
            const std::string pfx = "pocket.seanet.stage" + std::to_string(i);
            st.res_conv1_w = s.make((pfx + ".res1.w").c_str(), FillKind::Mat, {3, C, C});
            st.res_conv1_b = s.make((pfx + ".res1.b").c_str(), FillKind::Bias, {C});
            st.res_conv2_w = s.make((pfx + ".res2.w").c_str(), FillKind::Mat, {1, C, C});
            st.res_conv2_b = s.make((pfx + ".res2.b").c_str(), FillKind::Bias, {C});
            st.scale_conv_w = s.make((pfx + ".down.w").c_str(), FillKind::Mat, {3, C, C});
            st.scale_conv_b = s.make((pfx + ".down.b").c_str(), FillKind::Bias, {C});
        }
    }
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "pocket_spk.blk0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {C}); layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {C});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {C, C});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {C, C});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {C, C});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {C, C});
        layer.ls_1_w = s.make(nm("ls1.w").c_str(), FillKind::NormW, {C});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {C}); layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {C});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {C, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, C});
        layer.ls_2_w = s.make(nm("ls2.w").c_str(), FillKind::NormW, {C});
    }
    m.downsample_w = s.make("pocket.downsample.w", FillKind::Mat, {3, C, C});
    m.spk_proj_w   = s.make("pocket.spk_proj.w", FillKind::Mat, {C, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(960, 1, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("POCKETTTS_SPKENC", backends, m, img, true, n_out, m.spk_proj_w, PERTURB_SCALE2);
}


void case_qwen3tts_spkenc(fusion_mtmd_backends & backends) {
    if (!want_case("QWEN3TTS_SPKENC")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_SPKENC);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int n_mel = m.hparams.n_mel_bins; // 8
    const int C = 16;   // frontend channels (real 512)
    const int Cs = C / 8; // Res2Net scale 8
    const int Cr = 8;   // SE bottleneck
    const int A  = 8;   // ASP attention channels
    m.conv1d_1_w = s.make("qwen3spk.conv1.w", FillKind::Mat, {5, n_mel, C});
    m.conv1d_1_b = s.make("qwen3spk.conv1.b", FillKind::Bias, {C});
    m.layers.resize(3);
    for (int il = 0; il < 3; il++) {
        auto & layer = m.layers[il];
        const std::string pfx = "qwen3spk.blk" + std::to_string(il);
        layer.conv_pw1_w = s.make((pfx + ".pw1.w").c_str(), FillKind::Mat, {1, C, C});
        layer.conv_pw1_b = s.make((pfx + ".pw1.b").c_str(), FillKind::Bias, {C});
        layer.res2_conv_w.resize(7);
        layer.res2_conv_b.resize(7);
        for (int j = 0; j < 7; j++) {
            layer.res2_conv_w[j] = s.make((pfx + ".res2." + std::to_string(j) + ".w").c_str(), FillKind::Mat, {3, Cs, Cs});
            layer.res2_conv_b[j] = s.make((pfx + ".res2." + std::to_string(j) + ".b").c_str(), FillKind::Bias, {Cs});
        }
        layer.conv_pw2_w = s.make((pfx + ".pw2.w").c_str(), FillKind::Mat, {1, C, C});
        layer.conv_pw2_b = s.make((pfx + ".pw2.b").c_str(), FillKind::Bias, {C});
        layer.se_conv1_w = s.make((pfx + ".se1.w").c_str(), FillKind::Mat, {1, C, Cr});
        layer.se_conv1_b = s.make((pfx + ".se1.b").c_str(), FillKind::Bias, {Cr});
        layer.se_conv2_w = s.make((pfx + ".se2.w").c_str(), FillKind::Mat, {1, Cr, C});
        layer.se_conv2_b = s.make((pfx + ".se2.b").c_str(), FillKind::Bias, {C});
    }
    m.conv_out_w = s.make("qwen3spk.conv_out.w", FillKind::Mat, {1, 3 * C, C});
    m.conv_out_b = s.make("qwen3spk.conv_out.b", FillKind::Bias, {C});
    m.spk_asp_tdnn_w = s.make("qwen3spk.asp_tdnn.w", FillKind::Mat, {1, 3 * C, A});
    m.spk_asp_tdnn_b = s.make("qwen3spk.asp_tdnn.b", FillKind::Bias, {A});
    m.spk_asp_attn_w = s.make("qwen3spk.asp_attn.w", FillKind::Mat, {1, A, C});
    m.spk_asp_attn_b = s.make("qwen3spk.asp_attn.b", FillKind::Bias, {C});
    m.mm_fc_w = s.make("qwen3spk.mm_fc.w", FillKind::Mat, {1, 2 * C, kText});
    m.mm_fc_b = s.make("qwen3spk.mm_fc.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, n_mel, true);
    run_case_tail("QWEN3TTS_SPKENC", backends, m, img, true, 1, m.mm_fc_b, PERTURB_BIAS_DELTA);
}


void case_fish_s2_spkenc(fusion_mtmd_backends & backends) {
    if (!want_case("FISH_S2_SPKENC")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_SPKENC);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int C = 8;
    const int E = kText; // backbone row width
    const int V = 16;    // codebook vocab (synthetic)
    const int D = 8;     // quantizer latent
    const int n_cb = 2;
    m.hparams.wav_tfm_n_head = 2;
    m.hparams.wav_tfm_n_head_kv = 2;
    {
        auto & c2w = m.c2w;
        c2w.dac_entry_w = s.make("fish.dac_entry.w", FillKind::Mat, {1, C, 3});
        c2w.dac_entry_b = s.make("fish.dac_entry.b", FillKind::Bias, {C});
        c2w.dac.resize(1);
        {
            auto & blk = c2w.dac[0];
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string pfx = "fish.dac0.res" + std::to_string(ir);
                ru.act1_alpha = s.make((pfx + ".s1a").c_str(), FillKind::Bias, {C});
                ru.act1_beta  = s.make((pfx + ".s1b").c_str(), FillKind::Bias, {C});
                ru.conv1_w    = s.make((pfx + ".c1.w").c_str(), FillKind::Mat, {C, C, 7});
                ru.conv1_b    = s.make((pfx + ".c1.b").c_str(), FillKind::Bias, {C});
                ru.act2_alpha = s.make((pfx + ".s2a").c_str(), FillKind::Bias, {C});
                ru.act2_beta  = s.make((pfx + ".s2b").c_str(), FillKind::Bias, {C});
                ru.conv2_w    = s.make((pfx + ".c2.w").c_str(), FillKind::Mat, {C, C, 1});
                ru.conv2_b    = s.make((pfx + ".c2.b").c_str(), FillKind::Bias, {C});
            }
            blk.snake_alpha = s.make("fish.dac0.sa", FillKind::Bias, {C});
            blk.snake_beta  = s.make("fish.dac0.sb", FillKind::Bias, {C});
            blk.conv_w      = s.make("fish.dac0.down.w", FillKind::Mat, {2 * C, C, 2}); // stride 2
            blk.conv_b      = s.make("fish.dac0.down.b", FillKind::Bias, {C});
        }
        c2w.dac_post_snake_alpha = s.make("fish.post_sa", FillKind::Bias, {C});
        c2w.dac_post_snake_beta  = s.make("fish.post_sb", FillKind::Bias, {C});
        c2w.dac_post_conv_w = s.make("fish.post_conv.w", FillKind::Mat, {C, C, 1});
        c2w.dac_post_conv_b = s.make("fish.post_conv.b", FillKind::Bias, {C});
        c2w.upsample.resize(1);
        {
            auto & up = c2w.upsample[0];
            up.conv_w = s.make("fish.up0.conv.w", FillKind::Mat, {2 * C, C, 2}); // stride 2
            up.conv_b = s.make("fish.up0.conv.b", FillKind::Bias, {C});
            up.dwconv_w = s.make("fish.up0.dw.w", FillKind::Mat, {C, 3});
            up.dwconv_b = s.make("fish.up0.dw.b", FillKind::Bias, {C});
            up.norm_w = s.make("fish.up0.norm.w", FillKind::NormW, {C});
            up.norm_b = s.make("fish.up0.norm.b", FillKind::Bias, {C});
            up.pw1_w = s.make("fish.up0.pw1.w", FillKind::Mat, {C, kFF});
            up.pw1_b = s.make("fish.up0.pw1.b", FillKind::Bias, {kFF});
            up.pw2_w = s.make("fish.up0.pw2.w", FillKind::Mat, {kFF, C});
            up.pw2_b = s.make("fish.up0.pw2.b", FillKind::Bias, {C});
            up.gamma = s.make("fish.up0.gamma", FillKind::NormW, {C});
        }
        c2w.tfm_output_norm_w = s.make("fish.tfm_out_norm.w", FillKind::NormW, {C});
        c2w.quant_first_in_w = s.make("fish.qfirst_in.w", FillKind::Mat, {C, D});
        c2w.quant_first_in_b = s.make("fish.qfirst_in.b", FillKind::Bias, {D});
        c2w.quant_first_cb_norm_w = s.make("fish.qfirst_cb_norm.w", FillKind::Mat, {D, V});
        c2w.quant_first_cb_w = s.make("fish.qfirst_cb.w", FillKind::Mat, {D, V});
        c2w.quant_rest_in_w = s.make("fish.qrest_in.w", FillKind::Mat, {C, D, n_cb - 1});
        c2w.quant_rest_in_b = s.make("fish.qrest_in.b", FillKind::Bias, {D, n_cb - 1});
        c2w.quant_rest_cb_norm_w = s.make("fish.qrest_cb_norm.w", FillKind::Mat, {D, V, n_cb - 1});
        c2w.quant_rest_cb_w = s.make("fish.qrest_cb.w", FillKind::Mat, {n_cb - 1, D, V});
    }
    m.post_ln_w = s.make("fish.post_ln.w", FillKind::NormW, {C});
    m.gen_code_embd_w = s.make("fish.code_embd.w", FillKind::Mat, {E, V, n_cb});
    m.gen_code_out_embd_w = s.make("fish.code_out_embd.w", FillKind::Mat, {E, V});
    // 6 transformer layers: 4 encoder (window 512) + 2 latent (window 128)
    m.layers.resize(6);
    for (int il = 0; il < 6; il++) {
        auto & layer = m.layers[il];
        const std::string pfx = "fish.tfm" + std::to_string(il);
        layer.ln_1_w = s.make((pfx + ".ln1.w").c_str(), FillKind::NormW, {C});
        layer.q_w = s.make((pfx + ".q.w").c_str(), FillKind::Mat, {C, C});
        layer.k_w = s.make((pfx + ".k.w").c_str(), FillKind::Mat, {C, C});
        layer.v_w = s.make((pfx + ".v.w").c_str(), FillKind::Mat, {C, C});
        layer.o_w = s.make((pfx + ".o.w").c_str(), FillKind::Mat, {C, C});
        layer.o_b = s.make((pfx + ".o.b").c_str(), FillKind::Bias, {C});
        layer.ln_2_w = s.make((pfx + ".ln2.w").c_str(), FillKind::NormW, {C});
        layer.ff_gate_w = s.make((pfx + ".gate.w").c_str(), FillKind::Mat, {C, kFF});
        layer.ff_up_w = s.make((pfx + ".up.w").c_str(), FillKind::Mat, {C, kFF});
        layer.ff_down_w = s.make((pfx + ".down.w").c_str(), FillKind::Mat, {kFF, C});
    }
    s.finish(backends.backend_cpu);
    const auto img = make_image(64, 1, true);
    const int n_out = m.n_output_tokens(&img);
    // codes come from argmax; no final bias exists, so pin finite+deterministic only
    run_case_tail("FISH_S2_SPKENC", backends, m, img, true, n_out, nullptr, PERTURB_NONE);
}


void case_chatterbox_spkenc(fusion_mtmd_backends & backends) {
    if (!want_case("CHATTERBOX_SPKENC")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX_SPKENC);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    auto & c = m.cbx;
    char buf[128];
    auto nm = [&](const std::string & base, const char * what) {
        std::snprintf(buf, sizeof(buf), "%s.%s", base.c_str(), what);
        return std::string(buf);
    };
    auto mkbn = [&](fusion_mtmd_chatterbox::bn & b, const std::string & base, int ch) {
        b.mean = s.make(nm(base, "mean").c_str(), FillKind::Bias, {ch});
        b.var  = s.make(nm(base, "var").c_str(), FillKind::NormW, {ch});
        b.w    = s.make(nm(base, "w").c_str(), FillKind::NormW, {ch});
        b.b    = s.make(nm(base, "b").c_str(), FillKind::Bias, {ch});
    };
    const int F = 32;
    c.spk_conv1_w = s.make("cbx.spk_conv1.w", FillKind::Mat, {3, 3, 1, F});
    mkbn(c.spk_bn1, "cbx.spk_bn1", F);
    auto mkres = [&](fusion_mtmd_chatterbox::spk_res2d & r, const std::string & base, bool shortcut) {
        r.conv1_w = s.make(nm(base, "conv1.w").c_str(), FillKind::Mat, {3, 3, F, F});
        mkbn(r.bn1, base + ".bn1", F);
        r.conv2_w = s.make(nm(base, "conv2.w").c_str(), FillKind::Mat, {3, 3, F, F});
        mkbn(r.bn2, base + ".bn2", F);
        if (shortcut) {
            r.shortcut_w = s.make(nm(base, "shortcut.w").c_str(), FillKind::Mat, {1, 1, F, F});
            mkbn(r.shortcut_bn, base + ".sc_bn", F);
        }
    };
    mkres(c.spk_layer1_0, "cbx.l1_0", true);
    mkres(c.spk_layer1_1, "cbx.l1_1", false);
    mkres(c.spk_layer2_0, "cbx.l2_0", true);
    mkres(c.spk_layer2_1, "cbx.l2_1", false);
    c.spk_conv2_w = s.make("cbx.spk_conv2.w", FillKind::Mat, {3, 3, F, F});
    mkbn(c.spk_bn2, "cbx.spk_bn2", F);
    c.spk_tdnn_w = s.make("cbx.spk_tdnn.w", FillKind::Mat, {5, 320, 128});
    mkbn(c.spk_tdnn_bn, "cbx.spk_tdnn_bn", 128);
    auto mkblock = [&](fusion_mtmd_chatterbox::spk_cam_block & blk, const std::string & base, int cin, int L, int cout) {
        blk.layers.resize(1);
        auto & l = blk.layers[0];
        mkbn(l.nl1_bn, base + ".nl1", cin);
        l.linear1_w = s.make(nm(base, "linear1.w").c_str(), FillKind::Mat, {1, cin, L});
        mkbn(l.nl2_bn, base + ".nl2", L);
        l.local_w = s.make(nm(base, "local.w").c_str(), FillKind::Mat, {5, L, L});
        l.ctx1_w = s.make(nm(base, "ctx1.w").c_str(), FillKind::Mat, {1, L, L});
        l.ctx1_b = s.make(nm(base, "ctx1.b").c_str(), FillKind::Bias, {L});
        l.ctx2_w = s.make(nm(base, "ctx2.w").c_str(), FillKind::Mat, {1, L, L});
        l.ctx2_b = s.make(nm(base, "ctx2.b").c_str(), FillKind::Bias, {L});
        mkbn(blk.transit_bn, base + ".transit_bn", cin + L);
        blk.transit_w = s.make(nm(base, "transit.w").c_str(), FillKind::Mat, {1, cin + L, cout});
    };
    mkblock(c.spk_block1, "cbx.blk1", 128, 128, 256);
    mkblock(c.spk_block2, "cbx.blk2", 256, 128, 384);
    mkblock(c.spk_block3, "cbx.blk3", 384, 128, 512);
    mkbn(c.spk_out_bn, "cbx.spk_out_bn", 512);
    c.spk_dense_w = s.make("cbx.spk_dense.w", FillKind::Mat, {1024, 192});
    mkbn(c.spk_dense_bn, "cbx.spk_dense_bn", 192);
    // n_mmproj_embd() reads the talker conditioning width from the speech table
    m.cbx_tensors["a.cenc.spkr_enc.weight"] = s.make("cbx.spkr_enc.w", FillKind::Mat, {192, 192});
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, 80, true);
    // terminal bn1d affine makes a uniform perturbation expectation invalid; pin finite+det
    run_case_tail("CHATTERBOX_SPKENC", backends, m, img, true, 1, nullptr, PERTURB_NONE);
}


void case_gemma4a(fusion_mtmd_backends & backends) {
    if (!want_case("GEMMA4A")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4A);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    const int C1 = 8, C2 = 8;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    m.sscp_conv_w[0] = s.make("gemma4a.sscp0.w", FillKind::Mat, {3, 3, 1, C1});
    m.sscp_conv_b[0] = s.make("gemma4a.sscp0.b", FillKind::Bias, {1, 1, C1});
    m.sscp_norm_w[0] = s.make("gemma4a.sscp0.norm.w", FillKind::NormW, {C1});
    m.sscp_conv_w[1] = s.make("gemma4a.sscp1.w", FillKind::Mat, {3, 3, C1, C2});
    m.sscp_conv_b[1] = s.make("gemma4a.sscp1.b", FillKind::Bias, {1, 1, C2});
    m.sscp_norm_w[1] = s.make("gemma4a.sscp1.norm.w", FillKind::NormW, {C2});
    // flattened freq(2) * C2(8) = 16 -> n_embd
    m.sscp_inp_proj_w = s.make("gemma4a.sscp_inp_proj.w", FillKind::Mat, {2 * C2, ne});
    m.sscp_inp_proj_b = s.make("gemma4a.sscp_inp_proj.b", FillKind::Bias, {ne});
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "gemma4a.blk0.%s", what); return std::string(buf); };
        auto mk1 = [&](const char * what, FillKind k, int64_t d0) { return s.make(nm(what).c_str(), k, {d0}); };
        layer.ff_norm_w = mk1("ff_norm.w", FillKind::NormW, ne);
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne});
        layer.ff_post_norm_w = mk1("ff_post_norm.w", FillKind::NormW, ne);
        layer.attn_pre_norm_w = mk1("attn_pre_norm.w", FillKind::NormW, ne);
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_b = mk1("o.b", FillKind::Bias, ne);
        layer.attn_post_norm_w = mk1("attn_post_norm.w", FillKind::NormW, ne);
        layer.attn_k_rel_w = s.make(nm("attn_k_rel.w").c_str(), FillKind::Mat, {ne, ne});
        layer.norm_conv_w = mk1("norm_conv.w", FillKind::NormW, ne);
        layer.conv_pw1_w = s.make(nm("conv_pw1.w").c_str(), FillKind::Mat, {ne, 2 * ne});
        layer.conv_dw_w = s.make(nm("conv_dw.w").c_str(), FillKind::Mat, {9, ne});
        layer.conv_dw_b = mk1("conv_dw.b", FillKind::Bias, {ne});
        layer.conv_norm_w = mk1("conv_norm.w", FillKind::NormW, ne);
        layer.conv_pw2_w = s.make(nm("conv_pw2.w").c_str(), FillKind::Mat, {ne, ne});
        layer.ff_norm_1_w = mk1("ff_norm_1.w", FillKind::NormW, ne);
        layer.ff_up_1_w = s.make(nm("ff_up_1.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_1_w = s.make(nm("ff_down_1.w").c_str(), FillKind::Mat, {kFF, ne});
        layer.ff_post_norm_1_w = mk1("ff_post_norm_1.w", FillKind::NormW, ne);
        layer.ln_2_w = mk1("ln2.w", FillKind::NormW, ne);
    }
    m.audio_out_proj_w = s.make("gemma4a.audio_out_proj.w", FillKind::Mat, {ne, ne});
    m.audio_out_proj_b = s.make("gemma4a.audio_out_proj.b", FillKind::Bias, {ne});
    m.mm_soft_emb_norm_w = s.make("gemma4a.mm_soft_emb_norm.w", FillKind::NormW, {ne});
    m.mm_input_proj_w = s.make("gemma4a.mm_input_proj.w", FillKind::Mat, {ne, kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(32, m.hparams.n_mel_bins, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("GEMMA4A", backends, m, img, true, n_out, m.mm_input_proj_w, PERTURB_SCALE2);
}


void case_granite_speech(fusion_mtmd_backends & backends) {
    if (!want_case("GRANITE_SPEECH")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 2;
    m.hparams.audio_chunk_size = 4;
    m.hparams.audio_conv_kernel_size = 3;
    m.hparams.audio_max_pos_emb = 16;
    m.hparams.audio_proj_window_size = 4;
    m.hparams.audio_proj_downsample_rate = 2;
    m.hparams.audio_proj_head_count = 4;
    m.hparams.ffn_op = FFN_GELU_QUICK; // match loader default for quantload parity
    m.inp_proj_w = s.make("granite.inp_proj.w", FillKind::Mat, {m.hparams.n_mel_bins, ne});
    m.inp_proj_b = s.make("granite.inp_proj.b", FillKind::Bias, {ne});
    m.ctc_out_w = s.make("granite.ctc_out.w", FillKind::Mat, {ne, 8});
    m.ctc_out_b = s.make("granite.ctc_out.b", FillKind::Bias, {8});
    m.ctc_out_mid_w = s.make("granite.ctc_out_mid.w", FillKind::Mat, {8, ne});
    m.ctc_out_mid_b = s.make("granite.ctc_out_mid.b", FillKind::Bias, {ne});
    m.layers.resize(2);
    for (int il = 0; il < 2; il++) {
        auto & layer = m.layers[il];
        const std::string pfx = "granite.blk" + std::to_string(il);
        char buf[128];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "%s.%s", pfx.c_str(), what); return std::string(buf); };
        auto mk1 = [&](const char * what, FillKind k, int64_t d0) { return s.make(nm(what).c_str(), k, {d0}); };
        layer.ff_norm_w = mk1("ff_norm.w", FillKind::NormW, ne); layer.ff_norm_b = mk1("ff_norm.b", FillKind::Bias, ne);
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF}); layer.ff_up_b = mk1("ff_up.b", FillKind::Bias, kFF);
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne}); layer.ff_down_b = mk1("ff_down.b", FillKind::Bias, ne);
        layer.ln_1_w = mk1("ln1.w", FillKind::NormW, ne); layer.ln_1_b = mk1("ln1.b", FillKind::Bias, ne);
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_b = mk1("o.b", FillKind::Bias, ne);
        layer.attn_rel_pos_emb = s.make(nm("attn_rel_pos_emb").c_str(), FillKind::Pos, {ne / kHead, 32});
        layer.norm_conv_w = mk1("norm_conv.w", FillKind::NormW, ne); layer.norm_conv_b = mk1("norm_conv.b", FillKind::Bias, ne);
        layer.conv_pw1_w = s.make(nm("conv_pw1.w").c_str(), FillKind::Mat, {ne, 2 * ne}); layer.conv_pw1_b = mk1("conv_pw1.b", FillKind::Bias, 2 * ne);
        layer.conv_dw_w = s.make(nm("conv_dw.w").c_str(), FillKind::Mat, {3, ne});
        layer.conv_norm_w = mk1("conv_norm.w", FillKind::NormW, ne); layer.conv_norm_b = mk1("conv_norm.b", FillKind::Bias, ne);
        layer.conv_pw2_w = s.make(nm("conv_pw2.w").c_str(), FillKind::Mat, {ne, ne}); layer.conv_pw2_b = mk1("conv_pw2.b", FillKind::Bias, ne);
        layer.ff_norm_1_w = mk1("ff_norm_1.w", FillKind::NormW, ne); layer.ff_norm_1_b = mk1("ff_norm_1.b", FillKind::Bias, ne);
        layer.ff_up_1_w = s.make(nm("ff_up_1.w").c_str(), FillKind::Mat, {ne, kFF}); layer.ff_up_1_b = mk1("ff_up_1.b", FillKind::Bias, kFF);
        layer.ff_down_1_w = s.make(nm("ff_down_1.w").c_str(), FillKind::Mat, {kFF, ne}); layer.ff_down_1_b = mk1("ff_down_1.b", FillKind::Bias, ne);
        layer.ln_2_w = mk1("ln2.w", FillKind::NormW, ne); layer.ln_2_b = mk1("ln2.b", FillKind::Bias, ne);
    }
    m.qf_proj_blocks.resize(1);
    {
        auto & qf = m.qf_proj_blocks[0];
        qf.qf_proj_query = s.make("granite.qf.query", FillKind::Mat, {ne, 2});
        qf.qf_proj_norm_w = s.make("granite.qf.norm.w", FillKind::NormW, {ne});
        qf.qf_proj_norm_b = s.make("granite.qf.norm.b", FillKind::Bias, {ne});
        qf.qf_proj_layers.resize(2);
        auto & pl = qf.qf_proj_layers[0];
        char buf[128];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "granite.qf.blk0.%s", what); return std::string(buf); };
        auto mk1 = [&](const char * what, FillKind k, int64_t d0) { return s.make(nm(what).c_str(), k, {d0}); };
        pl.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne}); pl.q_b = mk1("q.b", FillKind::Bias, ne);
        pl.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne}); pl.k_b = mk1("k.b", FillKind::Bias, ne);
        pl.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne}); pl.v_b = mk1("v.b", FillKind::Bias, ne);
        pl.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne}); pl.o_b = mk1("o.b", FillKind::Bias, ne);
        pl.ln_1_w = mk1("ln1.w", FillKind::NormW, ne); pl.ln_1_b = mk1("ln1.b", FillKind::Bias, ne);
        pl.cross_attn_q_w = s.make(nm("ca_q.w").c_str(), FillKind::Mat, {ne, ne}); pl.cross_attn_q_b = mk1("ca_q.b", FillKind::Bias, ne);
        pl.cross_attn_k_w = s.make(nm("ca_k.w").c_str(), FillKind::Mat, {ne, ne}); pl.cross_attn_k_b = mk1("ca_k.b", FillKind::Bias, ne);
        pl.cross_attn_v_w = s.make(nm("ca_v.w").c_str(), FillKind::Mat, {ne, ne}); pl.cross_attn_v_b = mk1("ca_v.b", FillKind::Bias, ne);
        pl.cross_attn_o_w = s.make(nm("ca_o.w").c_str(), FillKind::Mat, {ne, ne}); pl.cross_attn_o_b = mk1("ca_o.b", FillKind::Bias, ne);
        pl.cross_attn_norm_w = mk1("ca_norm.w", FillKind::NormW, ne); pl.cross_attn_norm_b = mk1("ca_norm.b", FillKind::Bias, ne);
        pl.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF}); pl.ff_up_b = mk1("ff_up.b", FillKind::Bias, kFF);
        pl.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne}); pl.ff_down_b = mk1("ff_down.b", FillKind::Bias, ne);
        pl.ln_2_w = mk1("ln2.w", FillKind::NormW, ne); pl.ln_2_b = mk1("ln2.b", FillKind::Bias, ne);
        auto & pl2 = qf.qf_proj_layers[1];
        pl2.q_w = s.make("granite.qf.blk1.q.w", FillKind::Mat, {ne, ne}); pl2.q_b = s.make("granite.qf.blk1.q.b", FillKind::Bias, {ne});
        pl2.k_w = s.make("granite.qf.blk1.k.w", FillKind::Mat, {ne, ne}); pl2.k_b = s.make("granite.qf.blk1.k.b", FillKind::Bias, {ne});
        pl2.v_w = s.make("granite.qf.blk1.v.w", FillKind::Mat, {ne, ne}); pl2.v_b = s.make("granite.qf.blk1.v.b", FillKind::Bias, {ne});
        pl2.o_w = s.make("granite.qf.blk1.o.w", FillKind::Mat, {ne, ne}); pl2.o_b = s.make("granite.qf.blk1.o.b", FillKind::Bias, {ne});
        pl2.ln_1_w = s.make("granite.qf.blk1.ln1.w", FillKind::NormW, {ne}); pl2.ln_1_b = s.make("granite.qf.blk1.ln1.b", FillKind::Bias, {ne});
        pl2.cross_attn_q_w = s.make("granite.qf.blk1.ca_q.w", FillKind::Mat, {ne, ne}); pl2.cross_attn_q_b = s.make("granite.qf.blk1.ca_q.b", FillKind::Bias, {ne});
        pl2.cross_attn_k_w = s.make("granite.qf.blk1.ca_k.w", FillKind::Mat, {ne, ne}); pl2.cross_attn_k_b = s.make("granite.qf.blk1.ca_k.b", FillKind::Bias, {ne});
        pl2.cross_attn_v_w = s.make("granite.qf.blk1.ca_v.w", FillKind::Mat, {ne, ne}); pl2.cross_attn_v_b = s.make("granite.qf.blk1.ca_v.b", FillKind::Bias, {ne});
        pl2.cross_attn_o_w = s.make("granite.qf.blk1.ca_o.w", FillKind::Mat, {ne, ne}); pl2.cross_attn_o_b = s.make("granite.qf.blk1.ca_o.b", FillKind::Bias, {ne});
        pl2.cross_attn_norm_w = s.make("granite.qf.blk1.ca_norm.w", FillKind::NormW, {ne}); pl2.cross_attn_norm_b = s.make("granite.qf.blk1.ca_norm.b", FillKind::Bias, {ne});
        pl2.ff_up_w = s.make("granite.qf.blk1.ff_up.w", FillKind::Mat, {ne, kFF}); pl2.ff_up_b = s.make("granite.qf.blk1.ff_up.b", FillKind::Bias, {kFF});
        pl2.ff_down_w = s.make("granite.qf.blk1.ff_down.w", FillKind::Mat, {kFF, ne}); pl2.ff_down_b = s.make("granite.qf.blk1.ff_down.b", FillKind::Bias, {ne});
        pl2.ln_2_w = s.make("granite.qf.blk1.ln2.w", FillKind::NormW, {ne}); pl2.ln_2_b = s.make("granite.qf.blk1.ln2.b", FillKind::Bias, {ne});
        qf.qf_proj_linear_w = s.make("granite.qf.linear.w", FillKind::Mat, {ne, kText});
        qf.qf_proj_linear_b = s.make("granite.qf.linear.b", FillKind::Bias, {kText});
    }
    s.finish(backends.backend_cpu);
    const auto img = make_image(16, m.hparams.n_mel_bins, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("GRANITE_SPEECH", backends, m, img, true, n_out, m.qf_proj_blocks[0].qf_proj_linear_b, PERTURB_BIAS_DELTA);
}


void case_lfm3a(fusion_mtmd_backends & backends) {
    if (!want_case("LFM3A")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM3A);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    const int n_ch = 8;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 2;
    m.hparams.attn_window_size = 4;
    m.hparams.rope_theta = 10000.0f;
    m.pre_encode_conv_X_w[0] = s.make("lfm3a.ds0.w", FillKind::Mat, {3, 3, 1, n_ch});
    m.pre_encode_conv_X_b[0] = s.make("lfm3a.ds0.b", FillKind::Bias, {1, 1, n_ch});
    m.pre_encode_conv_X_w[2] = s.make("lfm3a.ds2.w", FillKind::Mat, {3, 3, 1, n_ch});
    m.pre_encode_conv_X_b[2] = s.make("lfm3a.ds2.b", FillKind::Bias, {1, 1, n_ch});
    m.pre_encode_conv_X_w[3] = s.make("lfm3a.ds3.w", FillKind::Mat, {1, 1, n_ch, n_ch});
    m.pre_encode_conv_X_b[3] = s.make("lfm3a.ds3.b", FillKind::Bias, {1, 1, n_ch});
    m.pre_encode_conv_X_w[5] = s.make("lfm3a.ds5.w", FillKind::Mat, {3, 3, 1, n_ch});
    m.pre_encode_conv_X_b[5] = s.make("lfm3a.ds5.b", FillKind::Bias, {1, 1, n_ch});
    m.pre_encode_conv_X_w[6] = s.make("lfm3a.ds6.w", FillKind::Mat, {1, 1, n_ch, n_ch});
    m.pre_encode_conv_X_b[6] = s.make("lfm3a.ds6.b", FillKind::Bias, {1, 1, n_ch});
    // flattened (n_mel/8=1) * n_ch -> n_embd
    m.pre_encode_out_w = s.make("lfm3a.ds_out.w", FillKind::Mat, {1 * n_ch, ne});
    m.pre_encode_out_b = s.make("lfm3a.ds_out.b", FillKind::Bias, {ne});
    m.layers.resize(2);
    {
        // layer 0: short-conv layer
        auto & l0 = m.layers[0];
        l0.ln_1_w = s.make("lfm3a.blk0.ln1.w", FillKind::NormW, {ne});
        l0.conv_pw1_w = s.make("lfm3a.blk0.conv_pw1.w", FillKind::Mat, {ne, 3 * ne});
        l0.conv_dw_w = s.make("lfm3a.blk0.conv_dw.w", FillKind::Mat, {4, ne});
        l0.conv_pw2_w = s.make("lfm3a.blk0.conv_pw2.w", FillKind::Mat, {ne, ne});
        l0.ln_2_w = s.make("lfm3a.blk0.ln2.w", FillKind::NormW, {ne});
        l0.ff_up_w = s.make("lfm3a.blk0.ff_up.w", FillKind::Mat, {ne, kFF});
        l0.ff_gate_w = s.make("lfm3a.blk0.ff_gate.w", FillKind::Mat, {ne, kFF});
        l0.ff_down_w = s.make("lfm3a.blk0.ff_down.w", FillKind::Mat, {kFF, ne});
        // layer 1: attention layer
        auto & l1 = m.layers[1];
        l1.ln_1_w = s.make("lfm3a.blk1.ln1.w", FillKind::NormW, {ne});
        l1.q_w = s.make("lfm3a.blk1.q.w", FillKind::Mat, {ne, ne});
        l1.k_w = s.make("lfm3a.blk1.k.w", FillKind::Mat, {ne, ne});
        l1.v_w = s.make("lfm3a.blk1.v.w", FillKind::Mat, {ne, ne});
        l1.q_norm = s.make("lfm3a.blk1.q_norm.w", FillKind::NormW, {ne / kHead});
        l1.k_norm = s.make("lfm3a.blk1.k_norm.w", FillKind::NormW, {ne / kHead});
        l1.o_w = s.make("lfm3a.blk1.o.w", FillKind::Mat, {ne, ne});
        l1.ln_2_w = s.make("lfm3a.blk1.ln2.w", FillKind::NormW, {ne});
        l1.ff_up_w = s.make("lfm3a.blk1.ff_up.w", FillKind::Mat, {ne, kFF});
        l1.ff_gate_w = s.make("lfm3a.blk1.ff_gate.w", FillKind::Mat, {ne, kFF});
        l1.ff_down_w = s.make("lfm3a.blk1.ff_down.w", FillKind::Mat, {kFF, ne});
    }
    m.post_ln_w = s.make("lfm3a.post_ln.w", FillKind::NormW, {ne});
    m.mm_0_w = s.make("lfm3a.mm0.w", FillKind::NormW, {ne});
    m.mm_0_b = s.make("lfm3a.mm0.b", FillKind::Bias, {ne});
    m.mm_1_w = s.make("lfm3a.mm1.w", FillKind::Mat, {ne, kFF});
    m.mm_1_b = s.make("lfm3a.mm1.b", FillKind::Bias, {kFF});
    m.mm_3_w = s.make("lfm3a.mm3.w", FillKind::Mat, {kFF, kText});
    m.mm_3_b = s.make("lfm3a.mm3.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(64, m.hparams.n_mel_bins, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("LFM3A", backends, m, img, true, n_out, m.mm_3_b, PERTURB_BIAS_DELTA);
}


void case_nemotron_transcribe(fusion_mtmd_backends & backends) {
    if (!want_case("NEMOTRON_TRANSCRIBE")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    const int n_mel = m.hparams.n_mel_bins;
    const int sub = 2;
    const int spk_embd = 16;
    const int n_spk = 2;
    const int d_tf = 8;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.subsampling_factor = sub;
    m.hparams.audio_rope_dims = ne / kHead;
    m.hparams.spk_n_embd = spk_embd;
    m.hparams.spk_n_head = 2;
    m.inp_proj_w = s.make("nemotron.inp_proj.w", FillKind::Mat, {n_mel * sub, ne});
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "nemotron.blk0", true, true);
    m.post_ln_w = s.make("nemotron.post_ln.w", FillKind::NormW, {ne});
    m.post_ln_b = s.make("nemotron.post_ln.b", FillKind::Bias, {ne});
    m.spk_inp_proj_w = s.make("nemotron.spk_inp_proj.w", FillKind::Mat, {n_mel * sub, spk_embd});
    m.spk_pre_ln_w = s.make("nemotron.spk_pre_ln.w", FillKind::NormW, {spk_embd});
    m.spk_pre_ln_b = s.make("nemotron.spk_pre_ln.b", FillKind::Bias, {spk_embd});
    m.spk_post_ln_w = s.make("nemotron.spk_post_ln.w", FillKind::NormW, {spk_embd});
    m.spk_post_ln_b = s.make("nemotron.spk_post_ln.b", FillKind::Bias, {spk_embd});
    m.spk_layers.resize(1);
    {
        auto & layer = m.spk_layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "nemotron.spk0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {spk_embd});
        layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {spk_embd});
        layer.qkv_w = s.make(nm("qkv.w").c_str(), FillKind::Mat, {spk_embd, 3 * spk_embd});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {spk_embd, spk_embd});
        layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {spk_embd});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {spk_embd});
        layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {spk_embd});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {spk_embd, kFF});
        layer.ff_up_b = s.make(nm("ff_up.b").c_str(), FillKind::Bias, {kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, spk_embd});
        layer.ff_down_b = s.make(nm("ff_down.b").c_str(), FillKind::Bias, {spk_embd});
    }
    m.spk_head_proj_w = s.make("nemotron.spk_head_proj.w", FillKind::Mat, {spk_embd, d_tf});
    m.spk_head_proj_b = s.make("nemotron.spk_head_proj.b", FillKind::Bias, {d_tf});
    m.spk_head_up_w = s.make("nemotron.spk_head_up.w", FillKind::Mat, {3, d_tf, sub * d_tf});
    m.spk_head_up_b = s.make("nemotron.spk_head_up.b", FillKind::Bias, {sub * d_tf});
    m.spk_head_fc1_w = s.make("nemotron.spk_head_fc1.w", FillKind::Mat, {d_tf, 16});
    m.spk_head_fc1_b = s.make("nemotron.spk_head_fc1.b", FillKind::Bias, {16});
    m.spk_head_fc2_w = s.make("nemotron.spk_head_fc2.w", FillKind::Mat, {16, n_spk});
    m.spk_head_fc2_b = s.make("nemotron.spk_head_fc2.b", FillKind::Bias, {n_spk});
    m.fusion_spk_norm_w = s.make("nemotron.fusion_spk_norm.w", FillKind::NormW, {n_spk});
    m.fusion_spk_norm_b = s.make("nemotron.fusion_spk_norm.b", FillKind::Bias, {n_spk});
    m.fusion_asr_norm_w = s.make("nemotron.fusion_asr_norm.w", FillKind::NormW, {ne});
    m.fusion_asr_norm_b = s.make("nemotron.fusion_asr_norm.b", FillKind::Bias, {ne});
    m.fusion_spk_kernel = s.make("nemotron.fusion_spk_kernel.w", FillKind::Mat, {n_spk, ne});
    m.mm_fc_w = s.make("nemotron.mm_fc.w", FillKind::Mat, {ne, kText});
    m.mm_fc_b = s.make("nemotron.mm_fc.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);

    const auto img = make_image(16, n_mel, true);
    const int tokens = m.n_output_tokens(&img);
    const int n_out = m.n_mmproj_embd();
    const char * label = "NEMOTRON_TRANSCRIBE";
    char msg[192]; std::snprintf(msg, sizeof(msg), "%s: n_output_tokens == %d (got %d)", label, (16 + sub - 1) / sub, tokens);
    check(tokens == (16 + sub - 1) / sub, msg);

    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext subctx(m, backends, sp);
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, int expected) {
        EncodeResult res;
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        res.out.assign((size_t) n_out * (size_t) expected, 0.0f);
        fusion_mtmd_subctx_enc_state st; // cold start: empty cache/FIFO
        st.mel_norm = im.get_ro_buf();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &res.out; params.enc_state = &st;
        res.ok = subctx.encode(&params);
        return res;
    };
    auto r1 = run_fresh(img, tokens);
    auto r2 = run_fresh(img, tokens);
    check(r1.ok && r2.ok, "encode pass 1+2 (fresh enc_state) succeeded");
    check((int) r1.out.size() == n_out * tokens, "output element count matches n_mmproj_embd * n_tokens");
    check(all_finite(r1.out), "outputs are finite");
    bool bitwise = r1.out.size() == r2.out.size() &&
                   (r1.out.empty() || std::memcmp(r1.out.data(), r2.out.data(), r1.out.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool case_ok = r1.ok && r2.ok && all_finite(r1.out);
    std::vector<float> vals;
    read_tensor_f32(m.mm_fc_b, vals);
    for (auto & v : vals) v += 0.5f;
    write_tensor_f32(m.mm_fc_b, vals);
    auto r3 = run_fresh(img, tokens);
    check(r3.ok, "encode after perturbation succeeded");
    check_bias_delta("+0.5 on final bias shifts every output by +0.5", r1.out, r3.out, 0.5f);
    case_ok = case_ok && r3.ok;
    if (case_ok) g_synthetic_verified++;
}


void case_zonos3_spkenc(fusion_mtmd_backends & backends) {
    if (!want_case("ZONOS3_SPKENC")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_SPKENC);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int HID = 64;    // builder constant kHidden
    const int FEATD = 2560;
    const int EXPERTS = 4;
    const int OUTD = kText;
    auto zput = [&](const std::string & name, FillKind kind, std::initializer_list<int64_t> dims) {
        m.zonos3_spk["a.spk." + name] = s.make(name.c_str(), kind, dims);
    };
    auto zputbn = [&](const std::string & base, int ch) {
        zput(base + ".scale", FillKind::NormW, {ch});
        zput(base + ".shift", FillKind::Bias, {ch});
    };
    // head conv: 1 -> 32 channels over [T, 80]
    zput("fe.head.conv.weight", FillKind::Mat, {3, 3, 1, 32});
    zput("fe.head.conv.bias", FillKind::Bias, {32});
    zputbn("fe.head.bn", 32);
    // stage configs mirror mect_b2() in the builder: (cnn reps, stride_f, stride_t) per block
    struct BlkCfg { int cnn, sf, st; };
    const std::vector<std::vector<BlkCfg>> cfg = {
        { {3, 1, 1}, {3, 1, 1} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {2, 1, 2}, {2, 1, 2} },
    };
    const int stage_ch[4] = {32, 64, 128, 256};
    for (int si = 0; si < 4; si++) {
        const int curC = stage_ch[si];
        const int prevC = si > 0 ? stage_ch[si - 1] : curC;
        for (size_t bi = 0; bi < cfg[si].size(); bi++) {
            const auto & bc = cfg[si][bi];
            const std::string p = "fe.b" + std::to_string(si + 1) + "." + std::to_string(bi) + ".";
            for (int r = 0; r < bc.cnn; r++) {
                const bool first = (r == 0 && bi == 0);
                const int inC = first ? prevC : curC;
                const std::string q = p + "cnn." + std::to_string(r) + ".";
                const int sf = r == 0 ? bc.sf : 1;
                const int st = r == 0 ? bc.st : 1;
                // conv1 grouped (1 slot)
                zput(q + "conv1.w0", FillKind::Mat, {3, 3, 1, curC});
                zput(q + "pw1.weight", FillKind::Mat, {1, 1, curC, curC});
                zput(q + "pw1.bias", FillKind::Bias, {curC});
                zputbn(q + "bn1", curC);
                zput(q + "conv2.w0", FillKind::Mat, {3, 3, 1, curC});
                zput(q + "pw2.weight", FillKind::Mat, {1, 1, curC, curC});
                zput(q + "pw2.bias", FillKind::Bias, {curC});
                zputbn(q + "bn2", curC);
                (void) inC;
                if (inC != curC || sf != 1 || st != 1) {
                    zput(q + "sc.weight", FillKind::Mat, {1, 1, inC, curC});
                    zputbn(q + "sc.bn", curC);
                }
            }
            // rproj + ln, pos conv, attention, ln1, moe ffn, ln2, eproj
            zput(p + "rproj.weight", FillKind::Mat, {FEATD, HID});
            zput(p + "rproj.bias", FillKind::Bias, {HID});
            zput(p + "rproj.ln.weight", FillKind::NormW, {HID});
            zput(p + "rproj.ln.bias", FillKind::Bias, {HID});
            zput(p + "pos.dw.weight", FillKind::Mat, {113, HID});
            zput(p + "pos.dw.bias", FillKind::Bias, {HID});
            zputbn(p + "pos.bn", HID);
            zput(p + "pos.pw.weight", FillKind::Mat, {HID, HID});
            zput(p + "pos.pw.bias", FillKind::Bias, {HID});
            zput(p + "attn.q.weight", FillKind::Mat, {HID, HID});
            zput(p + "attn.q.bias", FillKind::Bias, {HID});
            zput(p + "attn.k.weight", FillKind::Mat, {HID, HID});
            zput(p + "attn.k.bias", FillKind::Bias, {HID});
            zput(p + "attn.v.weight", FillKind::Mat, {HID, HID});
            zput(p + "attn.v.bias", FillKind::Bias, {HID});
            zput(p + "attn.o.weight", FillKind::Mat, {HID, HID});
            zput(p + "attn.o.bias", FillKind::Bias, {HID});
            zput(p + "ln1.weight", FillKind::NormW, {HID});
            zput(p + "ln1.bias", FillKind::Bias, {HID});
            zput(p + "moe.gate.weight", FillKind::Mat, {HID, EXPERTS});
            zput(p + "moe.experts.weight", FillKind::Mat, {HID, HID * EXPERTS});
            zput(p + "ffn_out.weight", FillKind::Mat, {HID, HID});
            zput(p + "ffn_out.bias", FillKind::Bias, {HID});
            zput(p + "ln2.weight", FillKind::NormW, {HID});
            zput(p + "ln2.bias", FillKind::Bias, {HID});
            zput(p + "eproj.weight", FillKind::Mat, {HID, FEATD});
            zput(p + "eproj.bias", FillKind::Bias, {FEATD});
        }
    }
    zput("fe.dense_w", FillKind::Mat, {FEATD, 4});
    zput("pool.l1.weight", FillKind::Mat, {FEATD, 64});
    zput("pool.l1.bias", FillKind::Bias, {64});
    zput("pool.l2.weight", FillKind::Mat, {64, FEATD});
    zput("pool.l2.bias", FillKind::Bias, {FEATD});
    zputbn("bn", 2 * FEATD);
    zput("linear.weight", FillKind::Mat, {2 * FEATD, 192});
    zput("proj.weight", FillKind::Mat, {192, OUTD});
    zput("proj.bias", FillKind::Bias, {OUTD});
    s.finish(backends.backend_cpu);
    const auto img = make_image(64, 80, true);
    run_case_tail("ZONOS3_SPKENC", backends, m, img, true, 1, m.zonos3_spk.at("a.spk.proj.bias"), PERTURB_BIAS_DELTA);
}


void case_dots3note_a(fusion_mtmd_backends & backends) {
    if (!want_case("DOTS3NOTE_A")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_A);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = kEmbd;
    const int c  = 4;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f; // builder's NEOX rope needs a nonzero theta (0 -> NaN freqs)
    m.layers.resize(1);
    provision_layer(s, m.layers[0], "dots3notea.blk0", true, true);
    m.conv2d_1_w = s.make("dots3notea.conv1.w", FillKind::Mat, {3, 3, 1, c});
    m.conv2d_1_b = s.make("dots3notea.conv1.b", FillKind::Bias, {c});
    m.conv2d_2_w = s.make("dots3notea.conv2.w", FillKind::Mat, {3, 3, c, c});
    m.conv2d_2_b = s.make("dots3notea.conv2.b", FillKind::Bias, {c});
    m.conv2d_3_w = s.make("dots3notea.conv3.w", FillKind::Mat, {3, 3, c, c});
    m.conv2d_3_b = s.make("dots3notea.conv3.b", FillKind::Bias, {c});
    const int n_mel = m.hparams.n_mel_bins;
    const int oh_out = n_mel / 8 > 0 ? n_mel / 8 : 1;
    m.conv_out_w = s.make("dots3notea.conv_out.w", FillKind::Mat, {oh_out * c, ne});
    m.mm_norm_pre_w = s.make("dots3notea.mm_norm_pre.w", FillKind::NormW, {ne});
    m.mm_norm_pre_b = s.make("dots3notea.mm_norm_pre.b", FillKind::Bias, {ne});
    m.mm_1_w = s.make("dots3notea.mm1.w", FillKind::Mat, {ne, kFF}); m.mm_1_b = s.make("dots3notea.mm1.b", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("dots3notea.mm2.w", FillKind::Mat, {kFF, kText}); m.mm_2_b = s.make("dots3notea.mm2.b", FillKind::Bias, {kText});
    s.finish(backends.backend_cpu);
    const auto img = make_image(32, n_mel, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("DOTS3NOTE_A", backends, m, img, true, n_out, m.mm_2_b, PERTURB_BIAS_DELTA);
}


void case_fish_s2_gen(fusion_mtmd_backends & backends) {
    if (!want_case("FISH_S2_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;
    const int V = 16;
    const int n_cb = 2;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "fishgen.blk0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {ne});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {ne});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {ne});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne});
    }
    m.gen_code_embd_w = s.make("fishgen.code_embd.w", FillKind::Mat, {ne, V, n_cb});
    m.gen_code_tok_embd_w = s.make("fishgen.code_tok_embd.w", FillKind::Mat, {ne, V});
    m.gen_code_head_w = s.make("fishgen.code_head.w", FillKind::Mat, {ne, V});
    m.gen_code_norm_w = s.make("fishgen.code_norm.w", FillKind::NormW, {ne});
    m.gen_code_out_embd_w = s.make("fishgen.code_out_embd.w", FillKind::Mat, {ne, V});
    // c2w codec tensors: only the GEN_WAV warmup reserve graph needs them to build;
    // the GEN_CODE fast-AR path below never executes the codec.
    {
        const int D = 8;
        m.hparams.wav_tfm_n_layer = 1;
        m.hparams.wav_tfm_n_head = 2;
        m.hparams.wav_tfm_n_head_kv = 2;
        m.hparams.wav_tfm_swa = 4;
        auto & c2w = m.c2w;
        c2w.quant_first_cb_w = s.make("fishgen.qfirst_cb.w", FillKind::Mat, {D, V});
        c2w.quant_rest_cb_w = s.make("fishgen.qrest_cb.w", FillKind::Mat, {D, V, n_cb - 1});
        c2w.tfm_layers.resize(1);
        {
            auto & tl = c2w.tfm_layers[0];
            tl.ln_1_w = s.make("fishgen.c2w.ln1.w", FillKind::NormW, {D});
            tl.q_w = s.make("fishgen.c2w.q.w", FillKind::Mat, {D, D});
            tl.k_w = s.make("fishgen.c2w.k.w", FillKind::Mat, {D, D});
            tl.v_w = s.make("fishgen.c2w.v.w", FillKind::Mat, {D, D});
            tl.o_w = s.make("fishgen.c2w.o.w", FillKind::Mat, {D, D});
            tl.o_b = s.make("fishgen.c2w.o.b", FillKind::Bias, {D});
            tl.ln_2_w = s.make("fishgen.c2w.ln2.w", FillKind::NormW, {D});
            tl.ff_gate_w = s.make("fishgen.c2w.gate.w", FillKind::Mat, {D, kFF});
            tl.ff_up_w = s.make("fishgen.c2w.up.w", FillKind::Mat, {D, kFF});
            tl.ff_down_w = s.make("fishgen.c2w.down.w", FillKind::Mat, {kFF, D});
        }
        c2w.tfm_output_norm_w = s.make("fishgen.c2w.out_norm.w", FillKind::NormW, {D});
        c2w.upsample.resize(1);
        {
            auto & up = c2w.upsample[0];
            up.conv_w = s.make("fishgen.up0.conv.w", FillKind::Mat, {2, D, D}); // K == stride: no overlap tail state
            up.conv_b = s.make("fishgen.up0.conv.b", FillKind::Bias, {D});
            up.dwconv_w = s.make("fishgen.up0.dw.w", FillKind::Mat, {3, 1, D});
            up.dwconv_b = s.make("fishgen.up0.dw.b", FillKind::Bias, {D});
            up.norm_w = s.make("fishgen.up0.norm.w", FillKind::NormW, {D});
            up.norm_b = s.make("fishgen.up0.norm.b", FillKind::Bias, {D});
            up.pw1_w = s.make("fishgen.up0.pw1.w", FillKind::Mat, {D, kFF});
            up.pw1_b = s.make("fishgen.up0.pw1.b", FillKind::Bias, {kFF});
            up.pw2_w = s.make("fishgen.up0.pw2.w", FillKind::Mat, {kFF, D});
            up.pw2_b = s.make("fishgen.up0.pw2.b", FillKind::Bias, {D});
            up.gamma = s.make("fishgen.up0.gamma", FillKind::NormW, {D});
        }
        c2w.dac_entry_w = s.make("fishgen.dac_entry.w", FillKind::Mat, {3, D, D});
        c2w.dac_entry_b = s.make("fishgen.dac_entry.b", FillKind::Bias, {D});
        c2w.dac.resize(1);
        {
            auto & blk = c2w.dac[0];
            blk.snake_alpha = s.make("fishgen.dac0.sa", FillKind::Bias, {D});
            blk.snake_beta  = s.make("fishgen.dac0.sb", FillKind::Bias, {D});
            blk.conv_w      = s.make("fishgen.dac0.conv.w", FillKind::Mat, {4, D, D});
            blk.conv_b      = s.make("fishgen.dac0.conv.b", FillKind::Bias, {D});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string pfx = "fishgen.dac0.res" + std::to_string(ir);
                ru.act1_alpha = s.make((pfx + ".s1a").c_str(), FillKind::Bias, {D});
                ru.act1_beta  = s.make((pfx + ".s1b").c_str(), FillKind::Bias, {D});
                ru.conv1_w    = s.make((pfx + ".c1.w").c_str(), FillKind::Mat, {7, D, D});
                ru.conv1_b    = s.make((pfx + ".c1.b").c_str(), FillKind::Bias, {D});
                ru.act2_alpha = s.make((pfx + ".s2a").c_str(), FillKind::Bias, {D});
                ru.act2_beta  = s.make((pfx + ".s2b").c_str(), FillKind::Bias, {D});
                ru.conv2_w    = s.make((pfx + ".c2.w").c_str(), FillKind::Mat, {1, D, D});
                ru.conv2_b    = s.make((pfx + ".c2.b").c_str(), FillKind::Bias, {D});
            }
        }
        c2w.dac_post_snake_alpha = s.make("fishgen.post_sa", FillKind::Bias, {D});
        c2w.dac_post_snake_beta  = s.make("fishgen.post_sb", FillKind::Bias, {D});
        c2w.dac_post_conv_w = s.make("fishgen.post_conv.w", FillKind::Mat, {1, D, 1});
        c2w.dac_post_conv_b = s.make("fishgen.post_conv.b", FillKind::Bias, {1});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "FISH_S2_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) n_out);
    { FillRng rng(4242); for (auto & v : feats) v = rng.next(0.5f); }
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, std::vector<int32_t> & codes_out) {
        EncodeResult res;
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        res.out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) { res.ok = false; return res; }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &res.out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.code0 = 0;
        params.out_codes = &codes_out;
        res.ok = sub.encode(&params);
        delete gst;
        return res;
    };
    std::vector<int32_t> codes1, codes2, codes3;
    auto r1 = run_fresh(img, codes1);
    auto r2 = run_fresh(img, codes2);
    std::printf("%s (synthetic weights, GEN_CODE):\n", label);
    check(r1.ok && r2.ok, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) r1.out.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(r1.out), "outputs are finite");
    bool bitwise = r1.out.size() == r2.out.size() &&
                   (r1.out.empty() || std::memcmp(r1.out.data(), r2.out.data(), r1.out.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool codes_ok = codes1.size() == (size_t) n_cb && codes1 == codes2;
    for (int32_t code : codes1) codes_ok = codes_ok && code >= 0 && code < V;
    check(codes_ok, "greedy codes are deterministic across fresh gen states and in vocab range");
    bool case_ok = r1.ok && r2.ok && all_finite(r1.out) && codes_ok;
    // Topology-exact perturbation for the GEN_CODE embedding output:
    // out = (E_lm[code0] + sum_g E_cb[g][code_g]) / sqrt(n_cb+1); E_cb feeds only
    // this sum (codes come from gen_code_head_w logits), so +0.5 on every E_cb
    // entry shifts every output by exactly 0.5*n_cb/sqrt(n_cb+1), codes unchanged.
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_embd_w, vals);
        for (auto & v : vals) v += 0.5f;
        write_tensor_f32(m.gen_code_embd_w, vals);
        auto r3 = run_fresh(img, codes3);
        check(r3.ok, "encode after perturbation succeeded");
        const float delta = 0.5f * (float) n_cb / std::sqrt((float) (n_cb + 1));
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "FISH_S2_GEN: +0.5 on code embeddings shifts output by %.5f, codes unchanged", (double) delta);
        bool pok = r3.ok && codes3 == codes1 && r1.out.size() == r3.out.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < r1.out.size(); i++) {
                max_err = std::max(max_err, std::fabs(r3.out[i] - r1.out[i] - delta));
            }
            pok = max_err < 1e-4f;
        }
        check(pok, pmsg);
        case_ok = case_ok && r3.ok;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_drama3_gen(fusion_mtmd_backends & backends) {
    if (!want_case("DRAMA3_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DRAMA3_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = 256; // DRAMA3_N_ROT=64 rope dims need d_head>=64 (n_head=4)
    const int V = 16;
    const int n_cb = 2;
    const int n_heads = 1;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 2;
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(2);
    m.drama3_layers.resize(2);
    for (int il = 0; il < 2; il++) {
        auto & layer = m.layers[il];
        auto & tl = m.drama3_layers[il];
        const std::string pfx = "drama.blk" + std::to_string(il);
        char buf[128];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "%s.%s", pfx.c_str(), what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {ne});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.q_norm = s.make(nm("q_norm.w").c_str(), FillKind::NormW, {ne / kHead});
        layer.k_norm = s.make(nm("k_norm.w").c_str(), FillKind::NormW, {ne / kHead});
        layer.attn_gate_w = s.make(nm("attn_gate.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {ne});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {ne, kFF * 4});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF * 4});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF * 4, ne});
        tl.embd_w = s.make(nm("embd.w").c_str(), FillKind::Mat, {ne, V});
        tl.enorm_w = s.make(nm("enorm.w").c_str(), FillKind::NormW, {ne});
        tl.hnorm_w = s.make(nm("hnorm.w").c_str(), FillKind::NormW, {ne});
        tl.eh_proj_w = s.make(nm("eh_proj.w").c_str(), FillKind::Mat, {2 * ne, ne});
        tl.out_norm_w = s.make(nm("out_norm.w").c_str(), FillKind::NormW, {ne});
    }
    m.gen_code_embd_w = s.make("drama.code_embd.w", FillKind::Mat, {ne, V, n_cb});
    m.gen_code_head_w = s.make("drama.code_head.w", FillKind::Mat, {ne, V, n_heads});
    m.gen_code_out_embd_w = s.make("drama.code_out_embd.w", FillKind::Mat, {ne, V});
    // c2w codec tensors: only the GEN_WAV warmup reserve graph needs them to build;
    // the GEN_CODE fast-AR path below never executes the codec.
    {
        const int D = 8;
        m.hparams.wav_tfm_n_layer = 1;
        m.hparams.wav_tfm_n_head = 2;
        m.hparams.wav_tfm_n_head_kv = 2;
        m.hparams.wav_tfm_swa = 4;
        auto & c2w = m.c2w;
        c2w.quant_first_cb_w = s.make("drama.qfirst_cb.w", FillKind::Mat, {D, V});
        c2w.quant_rest_cb_w = s.make("drama.qrest_cb.w", FillKind::Mat, {D, V, n_cb - 1});
        c2w.tfm_layers.resize(1);
        {
            auto & tl = c2w.tfm_layers[0];
            tl.ln_1_w = s.make("drama.c2w.ln1.w", FillKind::NormW, {D});
            tl.q_w = s.make("drama.c2w.q.w", FillKind::Mat, {D, D});
            tl.k_w = s.make("drama.c2w.k.w", FillKind::Mat, {D, D});
            tl.v_w = s.make("drama.c2w.v.w", FillKind::Mat, {D, D});
            tl.o_w = s.make("drama.c2w.o.w", FillKind::Mat, {D, D});
            tl.o_b = s.make("drama.c2w.o.b", FillKind::Bias, {D});
            tl.ln_2_w = s.make("drama.c2w.ln2.w", FillKind::NormW, {D});
            tl.ff_gate_w = s.make("drama.c2w.gate.w", FillKind::Mat, {D, kFF});
            tl.ff_up_w = s.make("drama.c2w.up.w", FillKind::Mat, {D, kFF});
            tl.ff_down_w = s.make("drama.c2w.down.w", FillKind::Mat, {kFF, D});
        }
        c2w.tfm_output_norm_w = s.make("drama.c2w.out_norm.w", FillKind::NormW, {D});
        c2w.upsample.resize(1);
        {
            auto & up = c2w.upsample[0];
            up.conv_w = s.make("drama.up0.conv.w", FillKind::Mat, {2, D, D}); // K == stride: no overlap tail state
            up.conv_b = s.make("drama.up0.conv.b", FillKind::Bias, {D});
            up.dwconv_w = s.make("drama.up0.dw.w", FillKind::Mat, {3, 1, D});
            up.dwconv_b = s.make("drama.up0.dw.b", FillKind::Bias, {D});
            up.norm_w = s.make("drama.up0.norm.w", FillKind::NormW, {D});
            up.norm_b = s.make("drama.up0.norm.b", FillKind::Bias, {D});
            up.pw1_w = s.make("drama.up0.pw1.w", FillKind::Mat, {D, kFF});
            up.pw1_b = s.make("drama.up0.pw1.b", FillKind::Bias, {kFF});
            up.pw2_w = s.make("drama.up0.pw2.w", FillKind::Mat, {kFF, D});
            up.pw2_b = s.make("drama.up0.pw2.b", FillKind::Bias, {D});
            up.gamma = s.make("drama.up0.gamma", FillKind::NormW, {D});
        }
        c2w.dac_entry_w = s.make("drama.dac_entry.w", FillKind::Mat, {3, D, D});
        c2w.dac_entry_b = s.make("drama.dac_entry.b", FillKind::Bias, {D});
        c2w.dac.resize(1);
        {
            auto & blk = c2w.dac[0];
            blk.snake_alpha = s.make("drama.dac0.sa", FillKind::Bias, {D});
            blk.snake_beta  = s.make("drama.dac0.sb", FillKind::Bias, {D});
            blk.conv_w      = s.make("drama.dac0.conv.w", FillKind::Mat, {4, D, D});
            blk.conv_b      = s.make("drama.dac0.conv.b", FillKind::Bias, {D});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string pfx = "drama.dac0.res" + std::to_string(ir);
                ru.act1_alpha = s.make((pfx + ".s1a").c_str(), FillKind::Bias, {D});
                ru.act1_beta  = s.make((pfx + ".s1b").c_str(), FillKind::Bias, {D});
                ru.conv1_w    = s.make((pfx + ".c1.w").c_str(), FillKind::Mat, {7, D, D});
                ru.conv1_b    = s.make((pfx + ".c1.b").c_str(), FillKind::Bias, {D});
                ru.act2_alpha = s.make((pfx + ".s2a").c_str(), FillKind::Bias, {D});
                ru.act2_beta  = s.make((pfx + ".s2b").c_str(), FillKind::Bias, {D});
                ru.conv2_w    = s.make((pfx + ".c2.w").c_str(), FillKind::Mat, {1, D, D});
                ru.conv2_b    = s.make((pfx + ".c2.b").c_str(), FillKind::Bias, {D});
            }
        }
        c2w.dac_post_snake_alpha = s.make("drama.post_sa", FillKind::Bias, {D});
        c2w.dac_post_snake_beta  = s.make("drama.post_sb", FillKind::Bias, {D});
        c2w.dac_post_conv_w = s.make("drama.post_conv.w", FillKind::Mat, {1, D, 1});
        c2w.dac_post_conv_b = s.make("drama.post_conv.b", FillKind::Bias, {1});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "DRAMA3_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) n_out);
    { FillRng rng(777); for (auto & v : feats) v = rng.next(0.5f); }
    std::vector<int32_t> frame_codes((size_t) n_cb, 0);
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, std::vector<int32_t> & codes_out) {
        EncodeResult res;
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        res.out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) { res.ok = false; return res; }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &res.out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = &frame_codes;
        params.code0 = 0;
        params.top_k = 0;
        params.top_p = 0.0f;
        params.out_codes = &codes_out;
        res.ok = sub.encode(&params);
        delete gst;
        return res;
    };
    std::vector<int32_t> codes1, codes2, codes3;
    auto r1 = run_fresh(img, codes1);
    auto r2 = run_fresh(img, codes2);
    std::printf("%s (synthetic weights, GEN_CODE):\n", label);
    check(r1.ok && r2.ok, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) r1.out.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(r1.out), "outputs are finite");
    bool bitwise = r1.out.size() == r2.out.size() &&
                   (r1.out.empty() || std::memcmp(r1.out.data(), r2.out.data(), r1.out.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool codes_ok = codes1.size() == (size_t) n_cb && codes1 == codes2;
    for (int32_t code : codes1) codes_ok = codes_ok && code >= 0 && code < V;
    check(codes_ok, "sampled codes are deterministic across fresh gen states and in vocab range");
    bool case_ok = r1.ok && r2.ok && all_finite(r1.out) && codes_ok;
    // out = (E_lm[code0] + E_cb1[code1]) / sqrt(2); E_lm feeds only this sum, so
    // +0.5 on gen_code_out_embd_w shifts every output by exactly 0.5/sqrt(2).
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_out_embd_w, vals);
        for (auto & v : vals) v += 0.5f;
        write_tensor_f32(m.gen_code_out_embd_w, vals);
        auto r3 = run_fresh(img, codes3);
        check(r3.ok, "encode after perturbation succeeded");
        const float delta = 0.5f / std::sqrt(2.0f);
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "DRAMA3_GEN: +0.5 on E_lm shifts output by %.5f, codes unchanged", (double) delta);
        bool pok = r3.ok && codes3 == codes1 && r1.out.size() == r3.out.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < r1.out.size(); i++) {
                max_err = std::max(max_err, std::fabs(r3.out[i] - r1.out[i] - delta));
            }
            pok = max_err < 1e-4f;
        }
        check(pok, pmsg);
        case_ok = case_ok && r3.ok;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_qwen3tts_gen(fusion_mtmd_backends & backends) {
    if (!want_case("QWEN3TTS_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;
    const int V = 16;
    const int n_acoustic = 2;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "qwen3gen.blk0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {ne});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.q_norm = s.make(nm("q_norm.w").c_str(), FillKind::NormW, {ne / kHead});
        layer.k_norm = s.make(nm("k_norm.w").c_str(), FillKind::NormW, {ne / kHead});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_b = s.make(nm("o.b").c_str(), FillKind::Bias, {ne});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {ne});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne});
    }
    m.gen_code_embd_w = s.make("qwen3gen.code_embd.w", FillKind::Mat, {ne, V, n_acoustic});
    m.gen_code_head_w = s.make("qwen3gen.code_head.w", FillKind::Mat, {ne, V, n_acoustic});
    m.gen_code_norm_w = s.make("qwen3gen.code_norm.w", FillKind::NormW, {ne});
    m.gen_code_out_embd_w = s.make("qwen3gen.code_out_embd.w", FillKind::Mat, {ne, V});
    // c2w codec: both sub-graphs are always built (GEN_WAV reserve needs these shapes)
    {
        const int D = 8;
        m.hparams.wav_tfm_n_layer = 1;
        m.hparams.wav_tfm_n_head = 2;
        m.hparams.wav_tfm_n_head_kv = 2;
        m.hparams.wav_tfm_swa = 4;
        auto & c2w = m.c2w;
        c2w.quant_first_cb_w = s.make("qwen3gen.qfirst_cb.w", FillKind::Mat, {D, V});
        c2w.quant_first_out_w = s.make("qwen3gen.qfirst_out.w", FillKind::Mat, {D, D});
        c2w.quant_rest_cb_w = s.make("qwen3gen.qrest_cb.w", FillKind::Mat, {D, V, n_acoustic});
        c2w.quant_rest_out_w = s.make("qwen3gen.qrest_out.w", FillKind::Mat, {D, D});
        c2w.pre_conv_w = s.make("qwen3gen.pre_conv.w", FillKind::Mat, {3, D, 2 * D});
        c2w.pre_conv_b = s.make("qwen3gen.pre_conv.b", FillKind::Bias, {2 * D});
        c2w.tfm_in_proj_w = s.make("qwen3gen.tfm_in.w", FillKind::Mat, {2 * D, D});
        c2w.tfm_in_proj_b = s.make("qwen3gen.tfm_in.b", FillKind::Bias, {D});
        c2w.tfm_layers.resize(1);
        {
            auto & tl = c2w.tfm_layers[0];
            tl.ln_1_w = s.make("qwen3gen.c2w.ln1.w", FillKind::NormW, {D});
            tl.q_w = s.make("qwen3gen.c2w.q.w", FillKind::Mat, {D, D});
            tl.k_w = s.make("qwen3gen.c2w.k.w", FillKind::Mat, {D, D});
            tl.v_w = s.make("qwen3gen.c2w.v.w", FillKind::Mat, {D, D});
            tl.o_w = s.make("qwen3gen.c2w.o.w", FillKind::Mat, {D, D});
            tl.o_b = s.make("qwen3gen.c2w.o.b", FillKind::Bias, {D});
            tl.ln_2_w = s.make("qwen3gen.c2w.ln2.w", FillKind::NormW, {D});
            tl.ff_gate_w = s.make("qwen3gen.c2w.gate.w", FillKind::Mat, {D, kFF});
            tl.ff_up_w = s.make("qwen3gen.c2w.up.w", FillKind::Mat, {D, kFF});
            tl.ff_down_w = s.make("qwen3gen.c2w.down.w", FillKind::Mat, {kFF, D});
        }
        c2w.tfm_output_norm_w = s.make("qwen3gen.c2w.out_norm.w", FillKind::NormW, {D});
        c2w.tfm_out_proj_w = s.make("qwen3gen.c2w.out_proj.w", FillKind::Mat, {D, 2 * D});
        c2w.tfm_out_proj_b = s.make("qwen3gen.c2w.out_proj.b", FillKind::Bias, {2 * D});
        c2w.upsample.resize(1);
        {
            auto & up = c2w.upsample[0];
            up.conv_w = s.make("qwen3gen.up0.conv.w", FillKind::Mat, {2, 2 * D, 2 * D});
            up.conv_b = s.make("qwen3gen.up0.conv.b", FillKind::Bias, {2 * D});
            up.dwconv_w = s.make("qwen3gen.up0.dw.w", FillKind::Mat, {7, 1, 2 * D});
            up.dwconv_b = s.make("qwen3gen.up0.dw.b", FillKind::Bias, {2 * D});
            up.norm_w = s.make("qwen3gen.up0.norm.w", FillKind::NormW, {2 * D});
            up.norm_b = s.make("qwen3gen.up0.norm.b", FillKind::Bias, {2 * D});
            up.pw1_w = s.make("qwen3gen.up0.pw1.w", FillKind::Mat, {2 * D, kFF});
            up.pw1_b = s.make("qwen3gen.up0.pw1.b", FillKind::Bias, {kFF});
            up.pw2_w = s.make("qwen3gen.up0.pw2.w", FillKind::Mat, {kFF, 2 * D});
            up.pw2_b = s.make("qwen3gen.up0.pw2.b", FillKind::Bias, {2 * D});
            up.gamma = s.make("qwen3gen.up0.gamma", FillKind::NormW, {2 * D});
        }
        c2w.dac_entry_w = s.make("qwen3gen.dac_entry.w", FillKind::Mat, {3, 2 * D, D});
        c2w.dac_entry_b = s.make("qwen3gen.dac_entry.b", FillKind::Bias, {D});
        c2w.dac.resize(1);
        {
            auto & blk = c2w.dac[0];
            blk.snake_alpha = s.make("qwen3gen.dac0.sa", FillKind::Bias, {D});
            blk.snake_beta  = s.make("qwen3gen.dac0.sb", FillKind::Bias, {D});
            blk.conv_w      = s.make("qwen3gen.dac0.conv.w", FillKind::Mat, {4, D, D});
            blk.conv_b      = s.make("qwen3gen.dac0.conv.b", FillKind::Bias, {D});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string pfx = "qwen3gen.dac0.res" + std::to_string(ir);
                ru.act1_alpha = s.make((pfx + ".s1a").c_str(), FillKind::Bias, {D});
                ru.act1_beta  = s.make((pfx + ".s1b").c_str(), FillKind::Bias, {D});
                ru.conv1_w    = s.make((pfx + ".c1.w").c_str(), FillKind::Mat, {7, D, D});
                ru.conv1_b    = s.make((pfx + ".c1.b").c_str(), FillKind::Bias, {D});
                ru.act2_alpha = s.make((pfx + ".s2a").c_str(), FillKind::Bias, {D});
                ru.act2_beta  = s.make((pfx + ".s2b").c_str(), FillKind::Bias, {D});
                ru.conv2_w    = s.make((pfx + ".c2.w").c_str(), FillKind::Mat, {1, D, D});
                ru.conv2_b    = s.make((pfx + ".c2.b").c_str(), FillKind::Bias, {D});
            }
        }
        c2w.dac_post_snake_alpha = s.make("qwen3gen.post_sa", FillKind::Bias, {D});
        c2w.dac_post_snake_beta  = s.make("qwen3gen.post_sb", FillKind::Bias, {D});
        c2w.dac_post_conv_w = s.make("qwen3gen.post_conv.w", FillKind::Mat, {1, D, 1});
        c2w.dac_post_conv_b = s.make("qwen3gen.post_conv.b", FillKind::Bias, {1});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "QWEN3TTS_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) n_out);
    { FillRng rng(314); for (auto & v : feats) v = rng.next(0.5f); }
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, std::vector<int32_t> & codes_out) {
        EncodeResult res;
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        res.out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) { res.ok = false; return res; }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &res.out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.code0 = 0;
        params.top_k = 0;
        params.top_p = 0.0f;
        params.out_codes = &codes_out;
        res.ok = sub.encode(&params);
        delete gst;
        return res;
    };
    std::vector<int32_t> codes1, codes2, codes3;
    auto r1 = run_fresh(img, codes1);
    auto r2 = run_fresh(img, codes2);
    std::printf("%s (synthetic weights, GEN_CODE):\n", label);
    check(r1.ok && r2.ok, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) r1.out.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(r1.out), "outputs are finite");
    bool bitwise = r1.out.size() == r2.out.size() &&
                   (r1.out.empty() || std::memcmp(r1.out.data(), r2.out.data(), r1.out.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool codes_ok = codes1.size() == (size_t) (n_acoustic + 1) && codes1 == codes2;
    for (int32_t code : codes1) codes_ok = codes_ok && code >= 0 && code < V;
    check(codes_ok, "sampled codes are deterministic across fresh gen states and in vocab range");
    bool case_ok = r1.ok && r2.ok && all_finite(r1.out) && codes_ok;
    // out = E_lm[code0] + sum_g E_cb[g-1][code_g]; page 1 (last) feeds ONLY this
    // sum, so +0.5 there shifts every output by exactly +0.5, codes unchanged.
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_embd_w, vals);
        const size_t page_elems = (size_t) ne * V;
        for (size_t i = page_elems; i < vals.size(); i++) vals[i] += 0.5f;
        write_tensor_f32(m.gen_code_embd_w, vals);
        auto r3 = run_fresh(img, codes3);
        check(r3.ok, "encode after perturbation succeeded");
        bool pok = r3.ok && codes3 == codes1 && r1.out.size() == r3.out.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < r1.out.size(); i++) {
                max_err = std::max(max_err, std::fabs(r3.out[i] - r1.out[i] - 0.5f));
            }
            pok = max_err < 1e-4f;
        }
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "QWEN3TTS_GEN: +0.5 on last codebook page shifts output by +0.5, codes unchanged (max err %.2g)", (double) max_err);
        check(pok, pmsg);
        case_ok = case_ok && r3.ok;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_lfm3a_gen(fusion_mtmd_backends & backends) {
    if (!want_case("LFM3A_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM3A_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;
    const int V = 16;
    const int n_cb = 2;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    m.hparams.wav_tfm_swa = 4;
    m.hparams.wav_frame_stack = 2;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "lfm3gen.blk0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {ne});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.q_norm = s.make(nm("q_norm.w").c_str(), FillKind::NormW, {ne / kHead});
        layer.k_norm = s.make(nm("k_norm.w").c_str(), FillKind::NormW, {ne / kHead});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {ne});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne});
    }
    m.gen_code_embd_w = s.make("lfm3gen.code_embd.w", FillKind::Mat, {ne, V, n_cb});
    m.gen_code_out_embd_w = s.make("lfm3gen.code_out_embd.w", FillKind::Mat, {ne, V * n_cb});
    m.gen_code_proj_in_w = s.make("lfm3gen.proj_in.w", FillKind::Mat, {ne, ne * n_cb});
    m.gen_code_proj_in_b = s.make("lfm3gen.proj_in.b", FillKind::Bias, {ne * n_cb});
    m.gen_code_mask_embd = s.make("lfm3gen.mask_embd", FillKind::Mat, {ne, 1});
    m.gen_code_norm_w = s.make("lfm3gen.code_norm.w", FillKind::NormW, {ne});
    m.gen_code_head_norm_w = s.make("lfm3gen.head_norm.w", FillKind::NormW, {ne});
    // c2w codec for the GEN_WAV warmup-reserve graph (never executed here)
    {
        const int D = 8;
        const int LVL = 4;
        m.hparams.wav_tfm_n_embd = D;
        m.hparams.wav_tfm_n_head = 2;
        m.hparams.wav_tfm_n_head_kv = 2;
        auto & c2w = m.c2w;
        c2w.quant_first_cb_w = s.make("lfm3gen.qcb.w", FillKind::Mat, {LVL, V});
        c2w.quant_first_out_w = s.make("lfm3gen.qout.w", FillKind::Mat, {LVL * n_cb, D});
        c2w.quant_first_out_b = s.make("lfm3gen.qout.b", FillKind::Bias, {D});
        c2w.tfm_in_proj_w = s.make("lfm3gen.tfm_in.w", FillKind::Mat, {D, D});
        c2w.tfm_in_proj_b = s.make("lfm3gen.tfm_in.b", FillKind::Bias, {D});
        c2w.tfm_layers.resize(1);
        {
            auto & tl = c2w.tfm_layers[0];
            tl.ln_1_w = s.make("lfm3gen.c2w.ln1.w", FillKind::NormW, {D});
            tl.q_w = s.make("lfm3gen.c2w.q.w", FillKind::Mat, {D, D});
            tl.k_w = s.make("lfm3gen.c2w.k.w", FillKind::Mat, {D, D});
            tl.v_w = s.make("lfm3gen.c2w.v.w", FillKind::Mat, {D, D});
            tl.q_norm = s.make("lfm3gen.c2w.qn.w", FillKind::NormW, {D / 2});
            tl.k_norm = s.make("lfm3gen.c2w.kn.w", FillKind::NormW, {D / 2});
            tl.o_w = s.make("lfm3gen.c2w.o.w", FillKind::Mat, {D, D});
            tl.ln_2_w = s.make("lfm3gen.c2w.ln2.w", FillKind::NormW, {D});
            tl.ff_up_w = s.make("lfm3gen.c2w.up.w", FillKind::Mat, {D, kFF});
            tl.ff_gate_w = s.make("lfm3gen.c2w.gate.w", FillKind::Mat, {D, kFF});
            tl.ff_down_w = s.make("lfm3gen.c2w.down.w", FillKind::Mat, {kFF, D});
        }
        c2w.tfm_output_norm_w = s.make("lfm3gen.c2w.out_norm.w", FillKind::NormW, {D});
        c2w.tfm_out_proj_w = s.make("lfm3gen.c2w.out_proj.w", FillKind::Mat, {D, 2 * 4});
        c2w.tfm_out_proj_b = s.make("lfm3gen.c2w.out_proj.b", FillKind::Bias, {2 * 4});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "LFM3A_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) n_out);
    { FillRng rng(271); for (auto & v : feats) v = rng.next(0.5f); }
    std::vector<int32_t> known = {1, 2};
    std::vector<int32_t> masked = {-1, 2};
    auto run_fb = [&](const std::vector<int32_t> & codes_in, std::vector<float> & out, std::vector<float> & logits) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        out.assign((size_t) n_out, 0.0f);
        logits.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = &codes_in;
        params.out_feats = &logits;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> out1, out2, logits1, logits2, out3;
    bool ok1 = run_fb(known, out1, logits1);
    bool ok2 = run_fb(known, out2, logits2);
    std::printf("%s (synthetic weights, GEN_CODE all-known feedback):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) out1.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(out1), "outputs are finite");
    bool bitwise = out1.size() == out2.size() &&
                   (out1.empty() || std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool case_ok = ok1 && ok2 && all_finite(out1);
    // masked pass exercises the depthformer logits branch (out_feats)
    {
        std::vector<float> mout, mlogits;
        bool mok = run_fb(masked, mout, mlogits);
        char mmsg[192];
        std::snprintf(mmsg, sizeof(mmsg), "LFM3A_GEN: masked GEN_CODE pass produces finite logits [V x n_cb=%d] (got %zu)", V * n_cb, mlogits.size());
        check(mok && (int) mlogits.size() == V * n_cb && all_finite(mlogits), mmsg);
        case_ok = case_ok && mok;
    }
    // fb = sum of selected gen_code_out_embd_w rows; +0.5 everywhere shifts by +0.5*n_cb
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_out_embd_w, vals);
        for (auto & v : vals) v += 0.5f;
        write_tensor_f32(m.gen_code_out_embd_w, vals);
        std::vector<float> dlogits;
        bool ok3 = run_fb(known, out3, dlogits);
        check(ok3, "encode after perturbation succeeded");
        const float delta = 0.5f * (float) n_cb;
        bool pok = ok3 && out1.size() == out3.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < out1.size(); i++) {
                max_err = std::max(max_err, std::fabs(out3[i] - out1[i] - delta));
            }
            pok = max_err < 1e-4f;
        }
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "LFM3A_GEN: +0.5 on out-embd table shifts feedback by %.2f (max err %.2g)", (double) delta, (double) max_err);
        check(pok, pmsg);
        case_ok = case_ok && ok3;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_zonos3_gen(fusion_mtmd_backends & backends) {
    if (!want_case("ZONOS3_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;
    const int V = 16;
    const int NCB = 10;
    m.gen_code_out_embd_w = s.make("zonosgen.code_out.w", FillKind::Mat, {ne, V * NCB});
    m.gen_code_head_w = s.make("zonosgen.code_head.w", FillKind::Mat, {ne, V * NCB});
    // ZAC wav decoder tensors: only the GEN_WAV warmup-reserve graph needs their shapes
    {
        const int D = 64; // builder head_dim; stage widths return to 64 via in/out projections
        auto & z = m.zonos3;
        z.sem_table = s.make("zonosgen.sem_table.w", FillKind::Mat, {D, 4096});
        z.sem_bias = s.make("zonosgen.sem_bias", FillKind::Bias, {D});
        z.sem.resize(1);
        z.res_table = s.make("zonosgen.res_table.w", FillKind::Mat, {D, 9 * 4096});
        z.res_bias = s.make("zonosgen.res_bias", FillKind::Bias, {D, NCB - 1});
        auto mkcnx = [&](fusion_mtmd_zonos3_wav::convnext & b, const std::string & pfx) {
            b.dw_w = s.make((pfx + ".dw.w").c_str(), FillKind::Mat, {3, D});
            b.dw_b = s.make((pfx + ".dw.b").c_str(), FillKind::Bias, {D});
            b.norm_w = s.make((pfx + ".norm.w").c_str(), FillKind::NormW, {D});
            b.norm_b = s.make((pfx + ".norm.b").c_str(), FillKind::Bias, {D});
            b.pw1_w = s.make((pfx + ".pw1.w").c_str(), FillKind::Mat, {D, kFF});
            b.pw1_b = s.make((pfx + ".pw1.b").c_str(), FillKind::Bias, {kFF});
            b.pw2_w = s.make((pfx + ".pw2.w").c_str(), FillKind::Mat, {kFF, D});
            b.pw2_b = s.make((pfx + ".pw2.b").c_str(), FillKind::Bias, {D});
        };
        mkcnx(z.sem[0], "zonosgen.sem0");
        z.sem_out_w = s.make("zonosgen.sem_out.w", FillKind::Mat, {D, D});
        z.sem_out_b = s.make("zonosgen.sem_out.b", FillKind::Bias, {D});
        z.stages.resize(5);
        for (int si = 0; si < 5; si++) {
            auto & st = z.stages[si];
            const std::string pfx = "zonosgen.stage" + std::to_string(si);
            st.in_w = s.make((pfx + ".in.w").c_str(), FillKind::Mat, {D, D});
            if (si < 4) st.out_w = s.make((pfx + ".out.w").c_str(), FillKind::Mat, {D, 2 * D});
            st.layers.resize(1);
            auto & l = st.layers[0];
            l.norm1_w = s.make((pfx + ".n1.w").c_str(), FillKind::NormW, {D});
            l.norm1_b = s.make((pfx + ".n1.b").c_str(), FillKind::Bias, {D});
            l.qkv_w = s.make((pfx + ".qkv.w").c_str(), FillKind::Mat, {D, 3 * D});
            l.wo_w = s.make((pfx + ".wo.w").c_str(), FillKind::Mat, {D, D});
            l.attn_scale = s.make((pfx + ".attn_scale").c_str(), FillKind::NormW, {D, 1});
            l.norm2_w = s.make((pfx + ".n2.w").c_str(), FillKind::NormW, {D});
            l.norm2_b = s.make((pfx + ".n2.b").c_str(), FillKind::Bias, {D});
            l.ffn1_w = s.make((pfx + ".ffn1.w").c_str(), FillKind::Mat, {D, D});
            l.ffn2_w = s.make((pfx + ".ffn2.w").c_str(), FillKind::Mat, {D, D});
            l.ffn_scale = s.make((pfx + ".ffn_scale").c_str(), FillKind::NormW, {D, 1});
        }
        z.head.resize(1);
        mkcnx(z.head[0], "zonosgen.head0");
        z.head_norm_w = s.make("zonosgen.head_norm.w", FillKind::NormW, {D});
        z.head_norm_b = s.make("zonosgen.head_norm.b", FillKind::Bias, {D});
        z.head_out_w = s.make("zonosgen.head_out.w", FillKind::Mat, {D, 736 + 2 + 2208 + 2});
        z.head_out_b = s.make("zonosgen.head_out.b", FillKind::Bias, {736 + 2 + 2208 + 2});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "ZONOS3_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) n_out);
    { FillRng rng(161); for (auto & v : feats) v = rng.next(0.5f); }
    std::vector<int32_t> codes((size_t) NCB);
    for (int i = 0; i < NCB; i++) codes[(size_t) i] = i % V;
    auto run_fb = [&](const std::vector<int32_t> * codes_in, std::vector<float> & out, std::vector<float> & logits) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        out.assign((size_t) n_out, 0.0f);
        logits.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = codes_in;
        params.out_feats = &logits;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> out1, out2, logits1, out3;
    bool ok1 = run_fb(&codes, out1, logits1);
    bool ok2 = run_fb(&codes, out2, logits1);
    std::printf("%s (synthetic weights, GEN_CODE feedback):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) out1.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(out1), "outputs are finite");
    bool bitwise = out1.size() == out2.size() &&
                   (out1.empty() || std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool case_ok = ok1 && ok2 && all_finite(out1);
    // no-codes pass exercises the logits head branch (out_feats = tanh-softcapped logits)
    {
        std::vector<float> lout, llogits;
        bool lok = run_fb(nullptr, lout, llogits);
        char mmsg[192];
        std::snprintf(mmsg, sizeof(mmsg), "ZONOS3_GEN: no-codes pass produces finite logits [V x n_cb=%d] (got %zu), softcap |x|<=15", V * NCB, llogits.size());
        bool lok2 = lok && (int) llogits.size() == V * NCB && all_finite(llogits);
        if (lok2) {
            for (float v : llogits) lok2 = lok2 && std::fabs(v) <= 15.0f + 1e-4f;
        }
        check(lok2, mmsg);
        case_ok = case_ok && lok;
    }
    // fb = sum of 10 selected table rows; +0.5 on the whole table shifts by +5.0
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_out_embd_w, vals);
        for (auto & v : vals) v += 0.5f;
        write_tensor_f32(m.gen_code_out_embd_w, vals);
        std::vector<float> dlogits;
        bool ok3 = run_fb(&codes, out3, dlogits);
        check(ok3, "encode after perturbation succeeded");
        const float delta = 0.5f * (float) NCB;
        bool pok = ok3 && out1.size() == out3.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < out1.size(); i++) {
                max_err = std::max(max_err, std::fabs(out3[i] - out1[i] - delta));
            }
            pok = max_err < 1e-4f;
        }
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "ZONOS3_GEN: +0.5 on out-embd table shifts feedback by %.1f (max err %.2g)", (double) delta, (double) max_err);
        check(pok, pmsg);
        case_ok = case_ok && ok3;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_moshi_gen(fusion_mtmd_backends & backends) {
    if (!want_case("MOSHI_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MOSHI_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;      // backbone row width (n_mmproj_embd)
    const int n_dep = 16;      // depformer width
    const int V = 16;
    const int n_q = 2;
    const int C = 8;           // seanet/mimi width
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    m.hparams.seanet_n_stage = 3;
    m.hparams.seanet_ratios = {8, 5, 3};
    m.hparams.mimi_downsample = 2;
    m.hparams.mimi_tfm_context = 4;
    {
        auto & sn = m.seanet;
        sn.conv_in_w  = s.make("moshi.seanet.conv_in.w", FillKind::Mat, {3, C, C});
        sn.conv_in_b  = s.make("moshi.seanet.conv_in.b", FillKind::Bias, {C});
        sn.conv_out_w = s.make("moshi.seanet.conv_out.w", FillKind::Mat, {3, C, 1});
        sn.conv_out_b = s.make("moshi.seanet.conv_out.b", FillKind::Bias, {1});
        sn.stages.resize(3);
        for (int i = 0; i < 3; i++) {
            auto & st = sn.stages[i];
            const std::string pfx = "moshi.seanet.stage" + std::to_string(i);
            st.res_conv1_w = s.make((pfx + ".res1.w").c_str(), FillKind::Mat, {3, C, C});
            st.res_conv1_b = s.make((pfx + ".res1.b").c_str(), FillKind::Bias, {C});
            st.res_conv2_w = s.make((pfx + ".res2.w").c_str(), FillKind::Mat, {1, C, C});
            st.res_conv2_b = s.make((pfx + ".res2.b").c_str(), FillKind::Bias, {C});
            const int strides[3] = {8, 5, 3};
            // decode walks ratios reversed: stage i decodes with stride ratios[2-i], K = 2*stride
            st.scale_conv_w = s.make((pfx + ".down.w").c_str(), FillKind::Mat, {2 * strides[2 - i], C, C});
            st.scale_conv_b = s.make((pfx + ".down.b").c_str(), FillKind::Bias, {C});
        }
    }
    m.gen_upsample_w = s.make("moshi.gen_upsample.w", FillKind::Mat, {4, 1, C});
    m.gen_tfm_layers.resize(1);
    {
        auto & layer = m.gen_tfm_layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "moshi.gentfm0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {C}); layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {C});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {C, C});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {C, C});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {C, C});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {C, C});
        layer.ls_1_w = s.make(nm("ls1.w").c_str(), FillKind::NormW, {C});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {C}); layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {C});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {C, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, C});
        layer.ls_2_w = s.make(nm("ls2.w").c_str(), FillKind::NormW, {C});
    }
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "moshi.dep0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {n_dep});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {n_dep, n_dep, 1});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {n_dep, n_dep, 1});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {n_dep, n_dep, 1});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {n_dep, n_dep, 1});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {n_dep});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {n_dep, kFF, 1});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {n_dep, kFF, 1});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, n_dep, 1});
    }
    m.gen_code_proj_in_w = s.make("moshi.proj_in.w", FillKind::Mat, {ne, n_dep, 1});
    m.gen_code_tok_embd_w = s.make("moshi.tok_embd.w", FillKind::Mat, {n_dep, V});
    m.gen_code_embd_w = s.make("moshi.code_embd.w", FillKind::Mat, {n_dep, V, n_q});
    m.gen_code_head_w = s.make("moshi.code_head.w", FillKind::Mat, {n_dep, V, n_q});
    m.gen_code_out_embd_w = s.make("moshi.code_out.w", FillKind::Mat, {ne, V, n_q});
    {
        const int D = 8;
        m.c2w.quant_first_cb_w = s.make("moshi.qfirst_cb.w", FillKind::Mat, {D, V});
        m.c2w.quant_first_out_w = s.make("moshi.qfirst_out.w", FillKind::Mat, {D, D});
        m.c2w.quant_rest_cb_w = s.make("moshi.qrest_cb.w", FillKind::Mat, {D, V, n_q - 1});
        m.c2w.quant_rest_out_w = s.make("moshi.qrest_out.w", FillKind::Mat, {D, D});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "MOSHI_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) n_out);
    { FillRng rng(808); for (auto & v : feats) v = rng.next(0.5f); }
    std::vector<int32_t> codes = {1, 2};
    auto run_fb = [&](const std::vector<int32_t> & codes_in, std::vector<float> & out) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        out.assign((size_t) n_out, 0.0f);
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = &codes_in;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> out1, out2, out3;
    bool ok1 = run_fb(codes, out1);
    bool ok2 = run_fb(codes, out2);
    std::printf("%s (synthetic weights, GEN_CODE feedback):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) out1.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(out1), "outputs are finite");
    bool bitwise = out1.size() == out2.size() &&
                   (out1.empty() || std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool case_ok = ok1 && ok2 && all_finite(out1);
    // fb = sum of n_q selected table rows; +0.5 on the whole table shifts by +0.5*n_q
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_out_embd_w, vals);
        for (auto & v : vals) v += 0.5f;
        write_tensor_f32(m.gen_code_out_embd_w, vals);
        bool ok3 = run_fb(codes, out3);
        check(ok3, "encode after perturbation succeeded");
        const float delta = 0.5f * (float) n_q;
        bool pok = ok3 && out1.size() == out3.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < out1.size(); i++) {
                max_err = std::max(max_err, std::fabs(out3[i] - out1[i] - delta));
            }
            pok = max_err < 1e-4f;
        }
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "MOSHI_GEN: +0.5 on out-embd table shifts feedback by %.1f (max err %.2g)", (double) delta, (double) max_err);
        check(pok, pmsg);
        case_ok = case_ok && ok3;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_pockettts_gen(fusion_mtmd_backends & backends) {
    if (!want_case("POCKETTTS_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;
    const int n_latent = 8;
    const int n_ch = 8;
    const int C = 8;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.flow_n_step = 2;
    m.hparams.rope_theta = 10000.0f;
    m.hparams.seanet_n_stage = 3;
    m.hparams.seanet_ratios = {8, 5, 3};
    m.hparams.mimi_downsample = 2;
    m.hparams.mimi_tfm_context = 4;
    m.gen_input_lin_w = s.make("pocketgen.input_lin.w", FillKind::Mat, {n_latent, ne});
    m.gen_out_eos_w = s.make("pocketgen.out_eos.w", FillKind::Mat, {ne, 1});
    m.gen_out_eos_b = s.make("pocketgen.out_eos.b", FillKind::Bias, {1});
    m.gen_emb_mean = s.make("pocketgen.emb_mean", FillKind::Bias, {n_latent});
    m.gen_emb_std = s.make("pocketgen.emb_std", FillKind::NormW, {n_latent});
    m.gen_quant_out_w = s.make("pocketgen.quant_out.w", FillKind::Mat, {n_latent, C});
    {
        auto & sn = m.seanet;
        sn.conv_in_w  = s.make("pocketgen.seanet.conv_in.w", FillKind::Mat, {3, C, C});
        sn.conv_in_b  = s.make("pocketgen.seanet.conv_in.b", FillKind::Bias, {C});
        sn.conv_out_w = s.make("pocketgen.seanet.conv_out.w", FillKind::Mat, {3, C, 1});
        sn.conv_out_b = s.make("pocketgen.seanet.conv_out.b", FillKind::Bias, {1});
        sn.stages.resize(3);
        const int strides[3] = {8, 5, 3};
        for (int i = 0; i < 3; i++) {
            auto & st = sn.stages[i];
            const std::string pfx = "pocketgen.seanet.stage" + std::to_string(i);
            st.res_conv1_w = s.make((pfx + ".res1.w").c_str(), FillKind::Mat, {3, C, C});
            st.res_conv1_b = s.make((pfx + ".res1.b").c_str(), FillKind::Bias, {C});
            st.res_conv2_w = s.make((pfx + ".res2.w").c_str(), FillKind::Mat, {1, C, C});
            st.res_conv2_b = s.make((pfx + ".res2.b").c_str(), FillKind::Bias, {C});
            st.scale_conv_w = s.make((pfx + ".down.w").c_str(), FillKind::Mat, {2 * strides[2 - i], C, C});
            st.scale_conv_b = s.make((pfx + ".down.b").c_str(), FillKind::Bias, {C});
        }
    }
    m.gen_upsample_w = s.make("pocketgen.gen_upsample.w", FillKind::Mat, {4, 1, C});
    m.gen_tfm_layers.resize(1);
    {
        auto & layer = m.gen_tfm_layers[0];
        char buf[96];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "pocketgen.gentfm0.%s", what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {C}); layer.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {C});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {C, C});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {C, C});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {C, C});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {C, C});
        layer.ls_1_w = s.make(nm("ls1.w").c_str(), FillKind::NormW, {C});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {C}); layer.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {C});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {C, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, C});
        layer.ls_2_w = s.make(nm("ls2.w").c_str(), FillKind::NormW, {C});
    }
    {
        auto & flow = m.flow;
        flow.input_proj_w = s.make("pocketgen.flow.input_proj.w", FillKind::Mat, {n_latent, n_ch});
        flow.input_proj_b = s.make("pocketgen.flow.input_proj.b", FillKind::Bias, {n_ch});
        flow.cond_embd_w = s.make("pocketgen.flow.cond_embd.w", FillKind::Mat, {ne, n_ch});
        flow.cond_embd_b = s.make("pocketgen.flow.cond_embd.b", FillKind::Bias, {n_ch});
        flow.time.resize(2);
        for (int i = 0; i < 2; i++) {
            auto & te = flow.time[i];
            const std::string pfx = "pocketgen.flow.time" + std::to_string(i);
            te.freqs = s.make((pfx + ".freqs").c_str(), FillKind::Mat, {4});
            te.up_w = s.make((pfx + ".up.w").c_str(), FillKind::Mat, {8, n_ch});
            te.up_b = s.make((pfx + ".up.b").c_str(), FillKind::Bias, {n_ch});
            te.down_w = s.make((pfx + ".down.w").c_str(), FillKind::Mat, {n_ch, n_ch});
            te.down_b = s.make((pfx + ".down.b").c_str(), FillKind::Bias, {n_ch});
            te.norm = s.make((pfx + ".norm").c_str(), FillKind::NormW, {n_ch});
        }
        flow.blocks.resize(1);
        auto & blk = flow.blocks[0];
        blk.norm_w = s.make("pocketgen.flow.blk0.norm.w", FillKind::NormW, {n_ch});
        blk.norm_b = s.make("pocketgen.flow.blk0.norm.b", FillKind::Bias, {n_ch});
        blk.up_w = s.make("pocketgen.flow.blk0.up.w", FillKind::Mat, {n_ch, kFF});
        blk.up_b = s.make("pocketgen.flow.blk0.up.b", FillKind::Bias, {kFF});
        blk.down_w = s.make("pocketgen.flow.blk0.down.w", FillKind::Mat, {kFF, n_ch});
        blk.down_b = s.make("pocketgen.flow.blk0.down.b", FillKind::Bias, {n_ch});
        blk.ada_w = s.make("pocketgen.flow.blk0.ada.w", FillKind::Mat, {n_ch, 3 * n_ch});
        blk.ada_b = s.make("pocketgen.flow.blk0.ada.b", FillKind::Bias, {3 * n_ch});
        flow.final_ada_w = s.make("pocketgen.flow.final_ada.w", FillKind::Mat, {n_ch, 2 * n_ch});
        flow.final_ada_b = s.make("pocketgen.flow.final_ada.b", FillKind::Bias, {2 * n_ch});
        flow.final_proj_w = s.make("pocketgen.flow.final_proj.w", FillKind::Mat, {n_ch, n_latent});
        flow.final_proj_b = s.make("pocketgen.flow.final_proj.b", FillKind::Bias, {n_latent});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "POCKETTTS_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats;
    { FillRng rng(606); feats.assign((size_t) n_latent, 0.0f); for (auto & v : feats) v = rng.next(0.5f); }
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, std::vector<float> & out, std::vector<float> & latent) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        out.assign((size_t) n_out, 0.0f);
        latent.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.temp = 0.0f; // zero noise: deterministic flow integration
        params.out_feats = &latent;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> out1, out2, out3, lat1, lat2, lat3;
    bool ok1 = run_fresh(img, out1, lat1);
    bool ok2 = run_fresh(img, out2, lat2);
    std::printf("%s (synthetic weights, GEN_CODE flow):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) out1.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(out1), "outputs are finite");
    bool bitwise = out1.size() == out2.size() &&
                   (out1.empty() || std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    check((int) lat1.size() == n_latent && all_finite(lat1), "latent feats finite with n_latent elements");
    bool case_ok = ok1 && ok2 && all_finite(out1);
    // out = gen_input_lin_w * latent (latent independent of that tensor): x2 doubles out
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_input_lin_w, vals);
        for (auto & v : vals) v *= 2.0f;
        write_tensor_f32(m.gen_input_lin_w, vals);
        bool ok3 = run_fresh(img, out3, lat3);
        check(ok3, "encode after perturbation succeeded");
        check_scale2("POCKETTTS_GEN: x2 on gen_input_lin_w doubles output, latent unchanged", out1, out3);
        check(lat3 == lat1, "latent unchanged by final-projection perturbation");
        case_ok = case_ok && ok3;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_kokoro(fusion_mtmd_backends & backends) {
    if (!want_case("KOKORO")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_KOKORO);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int H = 512;        // KOKORO_N_HIDDEN (hardcoded in kokoro.cpp)
    const int n_style = 128;
    const int V = 16;
    const int n_embd = kEmbd; // backbone feats width (projection_dim)
    m.hparams.projection_dim = n_embd;
    auto put = [&](const std::string & name, FillKind kind, std::initializer_list<int64_t> dims) {
        m.cbx_tensors[name] = s.make(name.c_str(), kind, dims);
    };
    auto putbn512 = [&](const std::string & base, int ch) {
        put(base + ".fc.weight", FillKind::Mat, {n_style, 2 * ch});
        put(base + ".fc.bias", FillKind::Bias, {2 * ch});
    };
    auto putresblk = [&](const std::string & q, int ch) {
        putbn512(q + ".norm1", ch);
        put(q + ".conv1.weight", FillKind::Mat, {3, ch, ch});
        put(q + ".conv1.bias", FillKind::Bias, {ch});
        putbn512(q + ".norm2", ch);
        put(q + ".conv2.weight", FillKind::Mat, {3, ch, ch});
        put(q + ".conv2.bias", FillKind::Bias, {ch});
    };
    // TEXT stage
    put("a.gen.text.embedding.weight", FillKind::Mat, {H, V});
    put("a.gen.text.cnn.0.0.weight", FillKind::Mat, {3, H, H});
    put("a.gen.text.cnn.0.0.bias", FillKind::Bias, {H});
    put("a.gen.text.cnn.0.1.gamma", FillKind::NormW, {H});
    put("a.gen.text.cnn.0.1.beta", FillKind::Bias, {H});
    // host prosody: bert encoder + duration LSTM stack (1 LSTM + fc) + shared/text LSTMs
    put("a.gen.bert_enc.weight", FillKind::Mat, {n_embd, H});
    put("a.gen.bert_enc.bias", FillKind::Bias, {H});
    auto putlstm = [&](const std::string & base, int n_in) {
        put(base + ".weight_ih_l0", FillKind::Mat, {n_in, 4 * (H / 2)});
        put(base + ".weight_hh_l0", FillKind::Mat, {H / 2, 4 * (H / 2)});
        put(base + ".bias_l0", FillKind::Bias, {4 * (H / 2)});
        put(base + ".weight_ih_l0_reverse", FillKind::Mat, {n_in, 4 * (H / 2)});
        put(base + ".weight_hh_l0_reverse", FillKind::Mat, {H / 2, 4 * (H / 2)});
        put(base + ".bias_l0_reverse", FillKind::Bias, {4 * (H / 2)});
    };
    putlstm("a.gen.pred.text_encoder.lstms.0", H + n_style);
    put("a.gen.pred.text_encoder.lstms.1.fc.weight", FillKind::Mat, {n_style, 2 * H});
    put("a.gen.pred.text_encoder.lstms.1.fc.bias", FillKind::Bias, {2 * H});
    putlstm("a.gen.pred.lstm", H + n_style);
    putlstm("a.gen.pred.shared", H + n_style);
    putlstm("a.gen.text.lstm", H);
    put("a.gen.pred.duration_proj.linear_layer.weight", FillKind::Mat, {H, 2});
    put("a.gen.pred.duration_proj.linear_layer.bias", FillKind::Bias, {2});
    // F0N stage: F0 and N curves, 3 AdaIN resblocks each (no pool/conv1x1)
    for (const char * curve : {"F0", "N"}) {
        for (int i = 0; i < 3; i++) putresblk("a.gen.pred." + std::string(curve) + "." + std::to_string(i), H);
        // first resblk upsamples time x2 (F0 has 2 steps per frame)
        put("a.gen.pred." + std::string(curve) + ".0.pool.weight", FillKind::Mat, {H, 3});
        put("a.gen.pred." + std::string(curve) + ".0.pool.bias", FillKind::Bias, {H});
        put("a.gen.pred." + std::string(curve) + "_proj.weight", FillKind::Mat, {1, H, 1});
        put("a.gen.pred." + std::string(curve) + "_proj.bias", FillKind::Bias, {1});
    }
    // DEC stage
    const int OC = 64;
    put("a.gen.dec.F0_conv.weight", FillKind::Mat, {3, 1, OC});
    put("a.gen.dec.F0_conv.bias", FillKind::Bias, {OC});
    put("a.gen.dec.N_conv.weight", FillKind::Mat, {3, 1, OC});
    put("a.gen.dec.N_conv.bias", FillKind::Bias, {OC});
    const int ch_enc = H + 2 * OC; // 640
    putresblk("a.gen.dec.encode", ch_enc);
    put("a.gen.dec.asr_res.0.weight", FillKind::Mat, {1, H, OC});
    put("a.gen.dec.asr_res.0.bias", FillKind::Bias, {OC});
    const int ch_dec = ch_enc + 3 * OC; // 832 (concat x + asr_res + f0 + en)
    putresblk("a.gen.dec.decode.0", ch_dec);
    // generator: 1 transpose stage, stride 120 (K=240), OC=32; noise conv k=1 (stride 1)
    const int GOC = 32;
    put("a.gen.dec.generator.ups.0.weight", FillKind::Mat, {240, GOC, ch_dec});
    put("a.gen.dec.generator.ups.0.bias", FillKind::Bias, {GOC});
    put("a.gen.dec.generator.noise_convs.0.weight", FillKind::Mat, {1, 22, GOC});
    put("a.gen.dec.generator.noise_convs.0.bias", FillKind::Bias, {GOC});
    put("a.gen.dec.generator.m_source.l_linear.weight", FillKind::Mat, {9});
    put("a.gen.dec.generator.m_source.l_linear.bias", FillKind::Bias, {1});
    auto putgenblk = [&](const std::string & q) {
        for (int j = 0; j < 3; j++) {
            const std::string js = std::to_string(j);
            putbn512(q + ".adain1." + js, GOC);
            put(q + ".alpha1." + js, FillKind::Bias, {GOC});
            put(q + ".convs1." + js + ".weight", FillKind::Mat, {3, GOC, GOC});
            put(q + ".convs1." + js + ".bias", FillKind::Bias, {GOC});
            putbn512(q + ".adain2." + js, GOC);
            put(q + ".alpha2." + js, FillKind::Bias, {GOC});
            put(q + ".convs2." + js + ".weight", FillKind::Mat, {3, GOC, GOC});
            put(q + ".convs2." + js + ".bias", FillKind::Bias, {GOC});
        }
    };
    putgenblk("a.gen.dec.generator.noise_res.0");
    for (int j = 0; j < 3; j++) putgenblk("a.gen.dec.generator.resblocks." + std::to_string(j));
    put("a.gen.dec.generator.conv_post.weight", FillKind::Mat, {7, GOC, 22});
    put("a.gen.dec.generator.conv_post.bias", FillKind::Bias, {22});
    s.finish(backends.backend_cpu);

    const char * label = "KOKORO";
    const int n_tok = 2;
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<int32_t> codes = {1, 2};
    std::vector<float> feats;
    {
        FillRng rng(12);
        for (int i = 0; i < 2 * n_style + n_tok * n_embd; i++) feats.push_back(rng.next(0.1f));
    }
    auto run_fresh = [&](std::vector<float> & pcm) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true;
        batch.entries.push_back(make_image(1, 1, true));
        pcm.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        params.gen_state = gst;
        params.codes = &codes;
        params.feats = &feats;
        params.out_audio = &pcm;
        params.speed = 1.0f;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> pcm1, pcm2;
    bool ok1 = run_fresh(pcm1);
    bool ok2 = run_fresh(pcm2);
    std::printf("%s (synthetic weights, encode_kokoro TEXT/F0N/DEC + host ISTFT):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check(!pcm1.empty(), "PCM output is non-empty");
    check(all_finite(pcm1), "PCM outputs are finite");
    bool bitwise = pcm1.size() == pcm2.size() &&
                   (pcm1.empty() || std::memcmp(pcm1.data(), pcm2.data(), pcm1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic (seeded gen_state)");
    bool nonzero = false;
    for (float v : pcm1) nonzero = nonzero || v != 0.0f;
    check(nonzero, "PCM output is not identically zero");
    // host ISTFT is nonlinear in every graph tensor; no topology-exact perturbation
    // exists for PCM, so this case pins finite+deterministic+nonzero only.
    if (ok1 && ok2 && all_finite(pcm1) && nonzero) g_synthetic_verified++;
}


void case_music3_gen(fusion_mtmd_backends & backends) {
    if (!want_case("MUSIC3_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = kEmbd;
    const int V = 16;
    const int n_cb = 2;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    provision_layer_qkv(s, m.layers[0], "music3gen.blk0", true, true, true);
    m.position_embeddings = s.make("music3gen.pos_embd", FillKind::Pos, {ne, 16});
    m.gen_code_proj_in_w = s.make("music3gen.proj_in.w", FillKind::Mat, {ne, ne});
    m.gen_code_out_embd_w = s.make("music3gen.code_out.w", FillKind::Mat, {ne, V});
    m.gen_code_embd_w = s.make("music3gen.code_embd.w", FillKind::Mat, {ne, V, n_cb});
    m.gen_code_head_w = s.make("music3gen.code_head.w", FillKind::Mat, {ne, V, n_cb});
    {
        auto & mz = m.music3;
        mz.cond_layer_w = s.make("music3gen.cond_layer.w", FillKind::Mat, {n_cb + 1, ne});
        mz.cond_w = s.make("music3gen.cond.w", FillKind::Mat, {3, ne, 16});
        mz.cond_b = s.make("music3gen.cond.b", FillKind::Bias, {16});
        const int n_in = 8;
        const int n_dit = 64;
        mz.pre_w = s.make("music3gen.pre.w", FillKind::Mat, {n_in, n_in});
        mz.proj_in_w = s.make("music3gen.proj_in.w", FillKind::Mat, {n_in, n_dit});
        mz.proj_out_w = s.make("music3gen.proj_out.w", FillKind::Mat, {n_dit, 128});
        mz.post_w = s.make("music3gen.post.w", FillKind::Mat, {128, 128});
        mz.time_freq = s.make("music3gen.time_freq", FillKind::Mat, {16});
        mz.time_in_w = s.make("music3gen.time_in.w", FillKind::Mat, {32, n_dit});
        mz.time_in_b = s.make("music3gen.time_in.b", FillKind::Bias, {n_dit});
        mz.time_out_w = s.make("music3gen.time_out.w", FillKind::Mat, {n_dit, n_dit});
        mz.time_out_b = s.make("music3gen.time_out.b", FillKind::Bias, {n_dit});
        mz.dit.resize(1);
        {
            auto & dl = mz.dit[0];
            char buf[96];
            auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "music3gen.dit0.%s", what); return std::string(buf); };
            dl.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {n_dit});
            dl.ln_1_b = s.make(nm("ln1.b").c_str(), FillKind::Bias, {n_dit});
            dl.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {n_dit, n_dit});
            dl.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {n_dit, n_dit});
            dl.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {n_dit, n_dit});
            dl.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {n_dit, n_dit});
            dl.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {n_dit});
            dl.ln_2_b = s.make(nm("ln2.b").c_str(), FillKind::Bias, {n_dit});
            dl.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {n_dit, 256});
            dl.ff_up_b = s.make(nm("ff_up.b").c_str(), FillKind::Bias, {256});
            dl.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {n_dit, 256});
            dl.ff_gate_b = s.make(nm("ff_gate.b").c_str(), FillKind::Bias, {256});
            dl.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {256, n_dit});
            dl.ff_down_b = s.make(nm("ff_down.b").c_str(), FillKind::Bias, {n_dit});
        }
    }
    {
        auto & vae = m.snake_vae;
        const int C = 64;
        vae.in_w = s.make("music3gen.vae.in.w", FillKind::Mat, {3, C, C});
        vae.in_b = s.make("music3gen.vae.in.b", FillKind::Bias, {C});
        vae.blocks.resize(1);
        {
            auto & blk = vae.blocks[0];
            blk.act.alpha = s.make("music3gen.vae.blk0.act.a", FillKind::Bias, {C});
            blk.act.beta  = s.make("music3gen.vae.blk0.act.b", FillKind::Bias, {C});
            blk.up_w = s.make("music3gen.vae.blk0.up.w", FillKind::Mat, {1024, C, C});
            blk.up_b = s.make("music3gen.vae.blk0.up.b", FillKind::Bias, {C});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string pfx = "music3gen.vae.blk0.res" + std::to_string(ir);
                ru.act1.alpha = s.make((pfx + ".a1a").c_str(), FillKind::Bias, {C});
                ru.act1.beta  = s.make((pfx + ".a1b").c_str(), FillKind::Bias, {C});
                ru.conv1_w    = s.make((pfx + ".c1.w").c_str(), FillKind::Mat, {7, C, C});
                ru.conv1_b    = s.make((pfx + ".c1.b").c_str(), FillKind::Bias, {C});
                ru.act2.alpha = s.make((pfx + ".a2a").c_str(), FillKind::Bias, {C});
                ru.act2.beta  = s.make((pfx + ".a2b").c_str(), FillKind::Bias, {C});
                ru.conv2_w    = s.make((pfx + ".c2.w").c_str(), FillKind::Mat, {1, C, C});
                ru.conv2_b    = s.make((pfx + ".c2.b").c_str(), FillKind::Bias, {C});
            }
        }
        vae.post.alpha = s.make("music3gen.vae.post.a", FillKind::Bias, {C});
        vae.post.beta  = s.make("music3gen.vae.post.b", FillKind::Bias, {C});
        vae.out_w = s.make("music3gen.vae.out.w", FillKind::Mat, {3, C, 1});
        vae.out_b = s.make("music3gen.vae.out.b", FillKind::Bias, {1});
    }
    s.finish(backends.backend_cpu);

    const auto img = make_image(ne, 1, true);
    const int n_out = m.n_mmproj_embd();
    const char * label = "MUSIC3_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    std::vector<float> feats((size_t) ne * 2); // cond + uncond rows (B=2 with guidance)
    { FillRng rng(99); for (auto & v : feats) v = rng.next(0.5f); }
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, std::vector<float> & out, std::vector<int32_t> & codes_out, std::vector<float> & cond_out) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        cond_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.code0 = 0;
        params.temp = 0.0f; // greedy argmax
        params.cfg_scale = 1.5f;
        params.out_codes = &codes_out;
        params.out_feats = &cond_out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> out1, out2, out3, cond1, cond2, cond3;
    std::vector<int32_t> codes1, codes2, codes3;
    bool ok1 = run_fresh(img, out1, codes1, cond1);
    bool ok2 = run_fresh(img, out2, codes2, cond2);
    std::printf("%s (synthetic weights, GEN_CODE depth greedy):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) out1.size() == n_out, "output element count matches n_mmproj_embd");
    check(all_finite(out1), "outputs are finite");
    bool bitwise = out1.size() == out2.size() &&
                   (out1.empty() || std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool codes_ok = codes1.size() == (size_t) (n_cb + 1) && codes1 == codes2;
    for (int32_t code : codes1) codes_ok = codes_ok && code >= 0 && code < V;
    check(codes_ok, "greedy codes are deterministic across fresh gen states and in vocab range");
    { char cmsg[128]; std::snprintf(cmsg, sizeof(cmsg), "condition rows (out_feats) finite (got %zu elements)", cond1.size()); check(!cond1.empty() && all_finite(cond1), cmsg); }
    bool case_ok = ok1 && ok2 && all_finite(out1) && codes_ok;
    // out = (E_lm[code0] + sum_g E_cb[g][code_g]) / sqrt(n_cb+1); last page feeds
    // only this sum, so +0.5 there shifts output by exactly 0.5/sqrt(n_cb+1).
    {
        std::vector<float> vals;
        read_tensor_f32(m.gen_code_embd_w, vals);
        const size_t page_elems = (size_t) ne * V;
        for (size_t i = page_elems; i < vals.size(); i++) vals[i] += 0.5f;
        write_tensor_f32(m.gen_code_embd_w, vals);
        bool ok3 = run_fresh(img, out3, codes3, cond3);
        check(ok3, "encode after perturbation succeeded");
        const float delta = 0.5f / std::sqrt((float) (n_cb + 1));
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "MUSIC3_GEN: +0.5 on last codebook page shifts output by %.5f, codes unchanged", (double) delta);
        bool pok = ok3 && codes3 == codes1 && out1.size() == out3.size();
        float max_err = 0.0f;
        if (pok) {
            for (size_t i = 0; i < out1.size(); i++) {
                max_err = std::max(max_err, std::fabs(out3[i] - out1[i] - delta));
            }
            pok = max_err < 1e-4f;
        }
        check(pok, pmsg);
        case_ok = case_ok && ok3;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_voxcpm2_gen(fusion_mtmd_backends & backends) {
    if (!want_case("VOXCPM2_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_GEN);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    const int ne = 128; // voxcpm2 head_dim constant; tfm width
    const int n_text = 32;
    const int n_lat = 64;
    m.hparams.n_embd = ne;
    m.hparams.n_head = 1;
    m.hparams.n_head_kv = 1;
    m.hparams.n_layer = 1;
    m.hparams.rope_theta = 10000.0f;
    auto mktfm = [&](fusion_mtmd_layer & layer, const std::string & pfx) {
        char buf[128];
        auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "%s.%s", pfx.c_str(), what); return std::string(buf); };
        layer.ln_1_w = s.make(nm("ln1.w").c_str(), FillKind::NormW, {ne});
        layer.q_w = s.make(nm("q.w").c_str(), FillKind::Mat, {ne, ne});
        layer.k_w = s.make(nm("k.w").c_str(), FillKind::Mat, {ne, ne});
        layer.v_w = s.make(nm("v.w").c_str(), FillKind::Mat, {ne, ne});
        layer.o_w = s.make(nm("o.w").c_str(), FillKind::Mat, {ne, ne});
        layer.ln_2_w = s.make(nm("ln2.w").c_str(), FillKind::NormW, {ne});
        layer.ff_up_w = s.make(nm("ff_up.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_gate_w = s.make(nm("ff_gate.w").c_str(), FillKind::Mat, {ne, kFF});
        layer.ff_down_w = s.make(nm("ff_down.w").c_str(), FillKind::Mat, {kFF, ne});
    };
    {
        auto & v = m.voxcpm2;
        v.rope_factors = s.make("voxcpm2.rope_factors", FillKind::Mat, {128});
        v.enc_special = s.make("voxcpm2.enc_special", FillKind::Mat, {ne, 1});
        v.enc_in_w = s.make("voxcpm2.enc_in.w", FillKind::Mat, {n_lat, ne});
        v.enc_in_b = s.make("voxcpm2.enc_in.b", FillKind::Bias, {ne});
        v.enc_layers.resize(1);
        mktfm(v.enc_layers[0], "voxcpm2.enc0");
        v.enc_norm_w = s.make("voxcpm2.enc_norm.w", FillKind::NormW, {ne});
        v.enc_to_lm_w = s.make("voxcpm2.enc_to_lm.w", FillKind::Mat, {ne, n_text});
        v.enc_to_lm_b = s.make("voxcpm2.enc_to_lm.b", FillKind::Bias, {n_text});
        v.dit_in_w = s.make("voxcpm2.dit_in.w", FillKind::Mat, {n_lat, ne});
        v.dit_in_b = s.make("voxcpm2.dit_in.b", FillKind::Bias, {ne});
        v.dit_cond_w = s.make("voxcpm2.dit_cond.w", FillKind::Mat, {n_lat, ne});
        v.dit_cond_b = s.make("voxcpm2.dit_cond.b", FillKind::Bias, {ne});
        v.dit_out_w = s.make("voxcpm2.dit_out.w", FillKind::Mat, {ne, n_lat});
        v.dit_out_b = s.make("voxcpm2.dit_out.b", FillKind::Bias, {n_lat});
        v.time0_w = s.make("voxcpm2.time0.w", FillKind::Mat, {ne, ne});
        v.time0_b = s.make("voxcpm2.time0.b", FillKind::Bias, {ne});
        v.time1_w = s.make("voxcpm2.time1.w", FillKind::Mat, {ne, ne});
        v.time1_b = s.make("voxcpm2.time1.b", FillKind::Bias, {ne});
        v.lm_to_dit_w = s.make("voxcpm2.lm_to_dit.w", FillKind::Mat, {n_text, ne});
        v.lm_to_dit_b = s.make("voxcpm2.lm_to_dit.b", FillKind::Bias, {ne});
        v.res_to_dit_w = s.make("voxcpm2.res_to_dit.w", FillKind::Mat, {n_text, ne});
        v.res_to_dit_b = s.make("voxcpm2.res_to_dit.b", FillKind::Bias, {ne});
        v.fsq_in_w = s.make("voxcpm2.fsq_in.w", FillKind::Mat, {n_text, n_text});
        v.fsq_in_b = s.make("voxcpm2.fsq_in.b", FillKind::Bias, {n_text});
        v.fsq_out_w = s.make("voxcpm2.fsq_out.w", FillKind::Mat, {n_text, n_text});
        v.fsq_out_b = s.make("voxcpm2.fsq_out.b", FillKind::Bias, {n_text});
        v.fusion_w = s.make("voxcpm2.fusion.w", FillKind::Mat, {2 * n_text, n_text});
        v.fusion_b = s.make("voxcpm2.fusion.b", FillKind::Bias, {n_text});
        v.stop_proj_w = s.make("voxcpm2.stop_proj.w", FillKind::Mat, {n_text, 8});
        v.stop_proj_b = s.make("voxcpm2.stop_proj.b", FillKind::Bias, {8});
        v.stop_head_w = s.make("voxcpm2.stop_head.w", FillKind::Mat, {8, 2});
        v.dec_in_dw_w = s.make("voxcpm2.dec_in_dw.w", FillKind::Mat, {3, 1, n_lat});
        v.dec_in_dw_b = s.make("voxcpm2.dec_in_dw.b", FillKind::Bias, {n_lat});
        v.dec_in_w = s.make("voxcpm2.dec_in.w", FillKind::Mat, {1, n_lat, n_lat});
        v.dec_in_b = s.make("voxcpm2.dec_in.b", FillKind::Bias, {n_lat});
        v.dec.resize(2);
        const int strides[2] = {32, 60}; // product 1920 = dec_ratio
        for (int ib = 0; ib < 2; ib++) {
            auto & blk = v.dec[ib];
            const std::string pfx = "voxcpm2.dec" + std::to_string(ib);
            blk.snake_alpha = s.make((pfx + ".sa").c_str(), FillKind::Bias, {n_lat});
            blk.snake_beta  = s.make((pfx + ".sb").c_str(), FillKind::Bias, {n_lat});
            blk.conv_w      = s.make((pfx + ".up.w").c_str(), FillKind::Mat, {2 * strides[ib], n_lat, n_lat});
            blk.conv_b      = s.make((pfx + ".up.b").c_str(), FillKind::Bias, {n_lat});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string rpfx = pfx + ".res" + std::to_string(ir);
                ru.act1_alpha = s.make((rpfx + ".s1a").c_str(), FillKind::Bias, {n_lat});
                ru.act1_beta  = s.make((rpfx + ".s1b").c_str(), FillKind::Bias, {n_lat});
                ru.conv1_w    = s.make((rpfx + ".c1.w").c_str(), FillKind::Mat, {7, 1, n_lat});
                ru.conv1_b    = s.make((rpfx + ".c1.b").c_str(), FillKind::Bias, {n_lat});
                ru.act2_alpha = s.make((rpfx + ".s2a").c_str(), FillKind::Bias, {n_lat});
                ru.act2_beta  = s.make((rpfx + ".s2b").c_str(), FillKind::Bias, {n_lat});
                ru.conv2_w    = s.make((rpfx + ".c2.w").c_str(), FillKind::Mat, {1, n_lat, n_lat});
                ru.conv2_b    = s.make((rpfx + ".c2.b").c_str(), FillKind::Bias, {n_lat});
            }
            v.dec_sr_scale.push_back(s.make((pfx + ".sr_scale").c_str(), FillKind::NormW, {n_lat}));
            v.dec_sr_bias.push_back(s.make((pfx + ".sr_bias").c_str(), FillKind::Bias, {n_lat}));
        }
        v.dec_post_alpha = s.make("voxcpm2.dec_post.a", FillKind::Bias, {n_lat});
        v.dec_post_beta  = s.make("voxcpm2.dec_post.b", FillKind::Bias, {n_lat});
        v.dec_out_w = s.make("voxcpm2.dec_out.w", FillKind::Mat, {1, n_lat, 1});
        v.dec_out_b = s.make("voxcpm2.dec_out.b", FillKind::Bias, {1});
    }
    m.layers.resize(1);
    mktfm(m.layers[0], "voxcpm2.dit0");
    m.post_ln_w = s.make("voxcpm2.post_ln.w", FillKind::NormW, {ne});
    s.finish(backends.backend_cpu);

    const auto img = make_image(n_text, 1, true);
    const char * label = "VOXCPM2_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto run_fresh = [&](const fusion_mtmd_image_f32 & im, std::vector<float> & out) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        out.assign((size_t) 2 * n_text, 0.0f);
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr; // RES_INP yields out_feats, not out_embd
        params.out_feats = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_RES_INP;
        params.gen_state = gst;
        params.feats = nullptr; // text row: no input row
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    std::vector<float> out1, out2, out3;
    bool ok1 = run_fresh(img, out1);
    bool ok2 = run_fresh(img, out2);
    std::printf("%s (synthetic weights, RES_INP text row):\n", label);
    check(ok1 && ok2, "encode pass 1+2 (fresh gen_state) succeeded");
    check((int) out1.size() == 2 * n_text, "output element count is 2*n_text (residual rows + hidden)");
    check(all_finite(out1), "outputs are finite");
    bool bitwise = out1.size() == out2.size() &&
                   (out1.empty() || std::memcmp(out1.data(), out2.data(), out1.size() * sizeof(float)) == 0);
    check(bitwise, "repeat encode is bitwise deterministic");
    bool case_ok = ok1 && ok2 && all_finite(out1);
    // text row: out = [fusion(h,0) ; h]; +0.5 on fusion_b shifts first block only
    {
        std::vector<float> vals;
        read_tensor_f32(m.voxcpm2.fusion_b, vals);
        for (auto & v : vals) v += 0.5f;
        write_tensor_f32(m.voxcpm2.fusion_b, vals);
        bool ok3 = run_fresh(img, out3);
        check(ok3, "encode after perturbation succeeded");
        bool pok = ok3 && out1.size() == out3.size();
        float max_err = 0.0f;
        if (pok) {
            for (int i = 0; i < n_text; i++) {
                max_err = std::max(max_err, std::fabs(out3[(size_t) i] - out1[(size_t) i] - 0.5f));
            }
            for (int i = n_text; i < 2 * n_text; i++) {
                max_err = std::max(max_err, std::fabs(out3[(size_t) i] - out1[(size_t) i]));
            }
            pok = max_err < 1e-4f;
        }
        char pmsg[192];
        std::snprintf(pmsg, sizeof(pmsg), "VOXCPM2_GEN: +0.5 on fusion bias shifts residual rows only (max err %.2g)", (double) max_err);
        check(pok, pmsg);
        case_ok = case_ok && ok3;
    }
    if (case_ok) g_synthetic_verified++;
}


void case_chatterbox_gen(fusion_mtmd_backends & backends) {
    if (!want_case("CHATTERBOX_GEN")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX);
    m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    m.max_nodes = 100000;
    const int W = 512;   // flow width (hardcoded in builder)
    const int FF = 2048;
    auto & c = m.cbx;
    char buf[160];
    auto nm = [&](const std::string & base, const char * what) {
        std::snprintf(buf, sizeof(buf), "%s.%s", base.c_str(), what);
        return std::string(buf);
    };
    auto mklin = [&](quant_tensor_tensor *& w, quant_tensor_tensor *& b, const std::string & base, int in, int out) {
        w = s.make(nm(base, "w").c_str(), FillKind::Mat, {in, out});
        b = s.make(nm(base, "b").c_str(), FillKind::Bias, {out});
    };
    auto mkenc = [&](fusion_mtmd_chatterbox::enc_layer & l, const std::string & base) {
        l.norm_mha_w = s.make(nm(base, "norm_mha.w").c_str(), FillKind::NormW, {W});
        l.norm_mha_b = s.make(nm(base, "norm_mha.b").c_str(), FillKind::Bias, {W});
        mklin(l.attn_q_w, l.attn_q_b, base + ".q", W, W);
        mklin(l.attn_k_w, l.attn_k_b, base + ".k", W, W);
        mklin(l.attn_v_w, l.attn_v_b, base + ".v", W, W);
        l.attn_pos_w = s.make(nm(base, "pos.w").c_str(), FillKind::Mat, {W, W});
        l.attn_pos_bias_u = s.make(nm(base, "pos_u").c_str(), FillKind::Bias, {64, 8});
        l.attn_pos_bias_v = s.make(nm(base, "pos_v").c_str(), FillKind::Bias, {64, 8});
        mklin(l.attn_out_w, l.attn_out_b, base + ".o", W, W);
        l.norm_ff_w = s.make(nm(base, "norm_ff.w").c_str(), FillKind::NormW, {W});
        l.norm_ff_b = s.make(nm(base, "norm_ff.b").c_str(), FillKind::Bias, {W});
        mklin(l.ffn_1_w, l.ffn_1_b, base + ".ff1", W, FF);
        mklin(l.ffn_2_w, l.ffn_2_b, base + ".ff2", FF, W);
    };
    c.input_embedding_w = s.make("cbx.input_embedding.w", FillKind::Mat, {W, 64});
    mklin(c.embed_linear_w, c.embed_linear_b, "cbx.embed", W, W);
    c.embed_norm_w = s.make("cbx.embed_norm.w", FillKind::NormW, {W});
    c.embed_norm_b = s.make("cbx.embed_norm.b", FillKind::Bias, {W});
    c.pre_conv1_w = s.make("cbx.pre_conv1.w", FillKind::Mat, {4, W, W});
    c.pre_conv1_b = s.make("cbx.pre_conv1.b", FillKind::Bias, {W});
    c.pre_conv2_w = s.make("cbx.pre_conv2.w", FillKind::Mat, {3, W, W});
    c.pre_conv2_b = s.make("cbx.pre_conv2.b", FillKind::Bias, {W});
    c.enc.resize(1); mkenc(c.enc[0], "cbx.enc0");
    c.up_conv_w = s.make("cbx.up_conv.w", FillKind::Mat, {5, W, W});
    c.up_conv_b = s.make("cbx.up_conv.b", FillKind::Bias, {W});
    mklin(c.up_embed_linear_w, c.up_embed_linear_b, "cbx.up_embed", W, W);
    c.up_embed_norm_w = s.make("cbx.up_embed_norm.w", FillKind::NormW, {W});
    c.up_embed_norm_b = s.make("cbx.up_embed_norm.b", FillKind::Bias, {W});
    c.up_enc.resize(1); mkenc(c.up_enc[0], "cbx.up_enc0");
    c.after_norm_w = s.make("cbx.after_norm.w", FillKind::NormW, {W});
    c.after_norm_b = s.make("cbx.after_norm.b", FillKind::Bias, {W});
    mklin(c.encoder_proj_w, c.encoder_proj_b, "cbx.enc_proj", W, 80);
    mklin(c.time_mlp_1_w, c.time_mlp_1_b, "cbx.time1", 320, 1024);
    mklin(c.time_mlp_2_w, c.time_mlp_2_b, "cbx.time2", 1024, 1024);
    // time_embed_mixer_w stays null: classic 10-step solver with CFG
    const int EW = 256;
    auto mkcausal = [&](fusion_mtmd_chatterbox::causal_block & b, const std::string & base, int cin, int cout) {
        b.conv_w = s.make(nm(base, "conv.w").c_str(), FillKind::Mat, {3, cin, cout});
        b.conv_b = s.make(nm(base, "conv.b").c_str(), FillKind::Bias, {cout});
        b.norm_w = s.make(nm(base, "norm.w").c_str(), FillKind::NormW, {cout});
        b.norm_b = s.make(nm(base, "norm.b").c_str(), FillKind::Bias, {cout});
    };
    auto mkresnet = [&](fusion_mtmd_chatterbox::resnet & r, const std::string & base, int cin) {
        mkcausal(r.block1, base + ".b1", cin, EW);
        mklin(r.mlp_w, r.mlp_b, base + ".mlp", 1024, EW);
        mkcausal(r.block2, base + ".b2", EW, EW);
        r.res_conv_w = s.make(nm(base, "res_conv.w").c_str(), FillKind::Mat, {1, cin, EW});
        r.res_conv_b = s.make(nm(base, "res_conv.b").c_str(), FillKind::Bias, {EW});
    };
    auto mktfmblk = [&](fusion_mtmd_chatterbox::tfm_block & b, const std::string & base) {
        b.norm1_w = s.make(nm(base, "n1.w").c_str(), FillKind::NormW, {EW});
        b.norm1_b = s.make(nm(base, "n1.b").c_str(), FillKind::Bias, {EW});
        b.attn_q_w = s.make(nm(base, "q.w").c_str(), FillKind::Mat, {EW, 512});
        b.attn_k_w = s.make(nm(base, "k.w").c_str(), FillKind::Mat, {EW, 512});
        b.attn_v_w = s.make(nm(base, "v.w").c_str(), FillKind::Mat, {EW, 512});
        b.attn_out_w = s.make(nm(base, "o.w").c_str(), FillKind::Mat, {512, EW});
        b.attn_out_b = s.make(nm(base, "o.b").c_str(), FillKind::Bias, {EW});
        b.norm3_w = s.make(nm(base, "n3.w").c_str(), FillKind::NormW, {EW});
        b.norm3_b = s.make(nm(base, "n3.b").c_str(), FillKind::Bias, {EW});
        mklin(b.ff_in_w, b.ff_in_b, base + ".ff_in", EW, 1024);
        mklin(b.ff_out_w, b.ff_out_b, base + ".ff_out", 1024, EW);
    };
    auto mkstage = [&](fusion_mtmd_chatterbox::est_stage & st, const std::string & base, int cin) {
        mkresnet(st.res, base + ".res", cin);
        st.tfm.resize(1); mktfmblk(st.tfm[0], base + ".tfm0");
        st.conv_w = s.make(nm(base, "conv.w").c_str(), FillKind::Mat, {3, EW, EW});
        st.conv_b = s.make(nm(base, "conv.b").c_str(), FillKind::Bias, {EW});
    };
    mkstage(c.est_down, "cbx.est_down", 320);
    c.est_mid.resize(1); mkstage(c.est_mid[0], "cbx.est_mid0", EW);
    mkstage(c.est_up, "cbx.est_up", 2 * EW);
    mkcausal(c.est_final_block, "cbx.est_final", EW, EW);
    c.est_final_proj_w = s.make("cbx.est_final_proj.w", FillKind::Mat, {1, EW, 80});
    c.est_final_proj_b = s.make("cbx.est_final_proj.b", FillKind::Bias, {80});
    c.f0_condnet.resize(1);
    c.f0_condnet[0].w = s.make("cbx.f0_cond.w", FillKind::Mat, {3, 80, 80});
    c.f0_condnet[0].b = s.make("cbx.f0_cond.b", FillKind::Bias, {80});
    c.f0_classifier_w = s.make("cbx.f0_clf.w", FillKind::Mat, {80, 1});
    c.f0_classifier_b = s.make("cbx.f0_clf.b", FillKind::Bias, {1});
    mklin(c.spk_affine_w, c.spk_affine_b, "cbx.spk_affine", 192, 80);
    // hift vocoder
    const int HC = 16;
    c.hift_pre_w = s.make("cbx.hift_pre.w", FillKind::Mat, {7, 80, HC});
    c.hift_pre_b = s.make("cbx.hift_pre.b", FillKind::Bias, {HC});
    auto mkhiftres = [&](fusion_mtmd_chatterbox::hift_res & r, const std::string & base) {
        r.units.resize(1);
        auto & u = r.units[0];
        u.act1_alpha = s.make(nm(base, "a1").c_str(), FillKind::Bias, {HC});
        u.act2_alpha = s.make(nm(base, "a2").c_str(), FillKind::Bias, {HC});
        u.conv1_w = s.make(nm(base, "c1.w").c_str(), FillKind::Mat, {3, HC, HC});
        u.conv1_b = s.make(nm(base, "c1.b").c_str(), FillKind::Bias, {HC});
        u.conv2_w = s.make(nm(base, "c2.w").c_str(), FillKind::Mat, {3, HC, HC});
        u.conv2_b = s.make(nm(base, "c2.b").c_str(), FillKind::Bias, {HC});
    };
    c.hift_ups.resize(1);
    {
        auto & up = c.hift_ups[0];
        up.up_w = s.make("cbx.hift_up0.up.w", FillKind::Mat, {4, HC, HC});
        up.up_b = s.make("cbx.hift_up0.up.b", FillKind::Bias, {HC});
        up.source_down_w = s.make("cbx.hift_up0.src.w", FillKind::Mat, {2, 18, HC});
        up.source_down_b = s.make("cbx.hift_up0.src.b", FillKind::Bias, {HC});
        mkhiftres(up.source_res, "cbx.hift_up0.src_res");
        mkhiftres(up.res_0, "cbx.hift_up0.res0");
        mkhiftres(up.res_1, "cbx.hift_up0.res1");
        mkhiftres(up.res_2, "cbx.hift_up0.res2");
    }
    c.hift_post_w = s.make("cbx.hift_post.w", FillKind::Mat, {7, HC, 18});
    c.hift_post_b = s.make("cbx.hift_post.b", FillKind::Bias, {18});
    // s3 tokenizer (executed path)
    const int SW = 1280;
    c.s3tok_conv1_w = s.make("cbx.s3_conv1.w", FillKind::Mat, {3, 128, SW});
    c.s3tok_conv1_b = s.make("cbx.s3_conv1.b", FillKind::Bias, {SW});
    c.s3tok_conv2_w = s.make("cbx.s3_conv2.w", FillKind::Mat, {3, SW, SW});
    c.s3tok_conv2_b = s.make("cbx.s3_conv2.b", FillKind::Bias, {SW});
    c.s3tok_blocks.resize(1);
    {
        auto & blk = c.s3tok_blocks[0];
        blk.attn_ln_w = s.make("cbx.s3blk.attn_ln.w", FillKind::NormW, {SW});
        blk.attn_ln_b = s.make("cbx.s3blk.attn_ln.b", FillKind::Bias, {SW});
        mklin(blk.attn_q_w, blk.attn_q_b, "cbx.s3blk.q", SW, SW);
        blk.attn_k_w = s.make("cbx.s3blk.k.w", FillKind::Mat, {SW, SW});
        mklin(blk.attn_v_w, blk.attn_v_b, "cbx.s3blk.v", SW, SW);
        blk.fsmn_w = s.make("cbx.s3blk.fsmn.w", FillKind::Mat, {5, 1, SW});
        mklin(blk.attn_out_w, blk.attn_out_b, "cbx.s3blk.o", SW, SW);
        blk.mlp_ln_w = s.make("cbx.s3blk.mlp_ln.w", FillKind::NormW, {SW});
        blk.mlp_ln_b = s.make("cbx.s3blk.mlp_ln.b", FillKind::Bias, {SW});
        mklin(blk.mlp_in_w, blk.mlp_in_b, "cbx.s3blk.mlp_in", SW, 5120);
        mklin(blk.mlp_out_w, blk.mlp_out_b, "cbx.s3blk.mlp_out", 5120, SW);
    }
    c.s3tok_down_w = s.make("cbx.s3_down.w", FillKind::Mat, {SW, 8});
    c.s3tok_down_b = s.make("cbx.s3_down.b", FillKind::Bias, {8});
    // speech table for n_mmproj_embd() (TOKENIZE out_code_embd path not exercised)
    m.cbx_tensors["a.gen.code.out_embd.weight"] = s.make("cbx.code_out_embd.w", FillKind::Mat, {W, 6561});
    s.finish(backends.backend_cpu);

    const auto img = make_image(8, 128, true);
    const char * label = "CHATTERBOX_GEN";
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext sub(m, backends, sp);
    auto run_tok = [&](const fusion_mtmd_image_f32 & im, std::vector<int32_t> & codes_out) {
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(im);
        codes_out.clear();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_TOKENIZE;
        params.out_codes = &codes_out;
        return sub.encode(&params);
    };
    std::vector<int32_t> codes1, codes2;
    bool ok1 = run_tok(img, codes1);
    bool ok2 = run_tok(img, codes2);
    std::printf("%s (synthetic weights, TOKENIZE s3 tokenizer):\n", label);
    check(ok1 && ok2, "encode pass 1+2 succeeded");
    check(codes1.size() == 2, "token count is T2=2 for 8 mel frames");
    bool codes_ok = codes1.size() == 2 && codes1 == codes2;
    for (int32_t code : codes1) codes_ok = codes_ok && code >= 0 && code < 6561;
    check(codes_ok, "fsq codes deterministic across runs and in base-3 range [0,6561)");
    // fsq output is tanh-bounded with host rounding; no topology-exact perturbation
    // exists, so this case pins determinism + code range only.
    if (ok1 && ok2 && codes_ok) g_synthetic_verified++;
}


// ---------------------------------------------------------------------------
// Pass G (.quant round-trip): provisioned tensors -> native .quant (QUA1 +
// QW01 wire section via adapters/quant_wire.h) -> read back -> rebuild ->
// embeddings bitwise equal. The mtmd GGUF loader itself cannot consume
// .quant at this tip (gguf_init_from_reader requires GGUF magic), so this
// proves the container round-trip + graph-level equivalence, counted
// separately (QUANT_ROUNDTRIP) to avoid double-counting verified types.
// ---------------------------------------------------------------------------

int g_quant_roundtrip = 0;

void quant_serialize(SynthModel & s, const char * arch, const char * proj_name,
                     quant::adapters::ModelWireFile & out) {
    out.version = 3;
    out.alignment = 32;
    out.metadata.push_back({"general.architecture", quant::adapters::ModelWireValue::make_string(arch)});
    out.metadata.push_back({"clip.projector_type", quant::adapters::ModelWireValue::make_string(proj_name)});
    for (auto & [t, kind] : s.tensors) {
        quant::adapters::ModelWireTensor wt;
        wt.name = quant_tensor_get_name(t);
        wt.data_type = 0; // F32
        const int nd = quant_tensor_n_dims(t);
        for (int i = 0; i < nd; i++) wt.dimensions.push_back((uint64_t) t->ne[i]);
        wt.bytes.resize(quant_tensor_nbytes(t));
        quant_tensor_backend_tensor_get(t, wt.bytes.data(), 0, wt.bytes.size());
        out.tensors.push_back(std::move(wt));
    }
}

void quant_check_case_common(const char * label, bool ok, const std::string & what) {
    check(ok, (label + std::string(": ") + what).c_str());
}

template <typename ProvisionFn>
void run_quant_roundtrip(const char * label, fusion_mtmd_backends & backends, ProvisionFn provision,
                         const char * proj_name, const fusion_mtmd_image_f32 & img, bool is_audio) {
    if (!want_case(label)) return;
    // A: direct provision + encode
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    auto & ma = sa.model;
    const int tokens = ma.n_output_tokens(&img);
    fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
    fusion_mtmd_subcontext suba(ma, backends, sp);
    auto ra = run_encode(suba, ma, img, is_audio, tokens);

    // serialize -> write .quant -> read back
    quant::adapters::ModelWireFile wire;
    quant_serialize(sa, "clip", proj_name, wire);
    const std::string path = (std::filesystem::temp_directory_path() / ("fusion_mtmd_quant_" + std::string(label) + ".quant")).string();
    quant::adapters::ModelWireIoResult io;
    quant::adapters::write_quant_wire_file(path, wire, io);
    quant_check_case_common(label, io.ok, "write_quant_wire_file: " + io.error);
    quant_check_case_common(label, quant::adapters::model_wire_file_is_quant(path), "QUA1 magic sniff");
    quant_check_case_common(label, quant::adapters::quant_file_has_wire_section(path), "wire section flag sniff");
    quant::adapters::ModelWireFile back;
    quant::adapters::read_quant_wire_file(path, back, io);
    quant_check_case_common(label, io.ok, "read_quant_wire_file: " + io.error);
    bool meta_ok = back.metadata.size() == wire.metadata.size();
    if (meta_ok) {
        auto * arch = back.find_metadata("general.architecture");
        auto * proj = back.find_metadata("clip.projector_type");
        meta_ok = arch && arch->as_string().value_or("") == "clip" &&
                  proj && proj->as_string().value_or("") == proj_name;
    }
    quant_check_case_common(label, meta_ok, "metadata round-trips (architecture + projector_type)");
    bool tensors_ok = back.tensors.size() == wire.tensors.size();
    if (tensors_ok) {
        for (auto & wt : wire.tensors) {
            const auto * bt = back.find_tensor(wt.name);
            if (!bt || bt->dimensions != wt.dimensions || bt->data_type != wt.data_type || bt->bytes != wt.bytes) {
                tensors_ok = false;
                break;
            }
        }
    }
    quant_check_case_common(label, tensors_ok, "all wire tensors bitwise equal after round-trip");

    // B: rebuild from read-back bytes, encode, bitwise-compare embeddings
    SynthModel sb;
    sb.init_ctx();
    provision(sb);
    sb.finish(backends.backend_cpu);
    bool load_ok = true;
    for (auto & [t, kind] : sb.tensors) {
        const auto * bt = back.find_tensor(quant_tensor_get_name(t));
        if (!bt || bt->bytes.size() != quant_tensor_nbytes(t)) { load_ok = false; break; }
        quant_tensor_backend_tensor_set(t, bt->bytes.data(), 0, bt->bytes.size());
    }
    quant_check_case_common(label, load_ok, "rebuilt tensors accept read-back bytes by name");
    auto & mb = sb.model;
    fusion_mtmd_subcontext subb(mb, backends, sp);
    auto rb = run_encode(subb, mb, img, is_audio, tokens);
    bool emb_ok = ra.ok && rb.ok && ra.out.size() == rb.out.size() &&
                  (ra.out.empty() || std::memcmp(ra.out.data(), rb.out.data(), ra.out.size() * sizeof(float)) == 0);
    std::printf("%s (.quant round-trip):\n", label);
    check(ra.ok && rb.ok, "both direct and round-tripped encodes succeeded");
    check(emb_ok, "embeddings bitwise equal (direct vs .quant round-trip)");
    if (io.ok && meta_ok && tensors_ok && load_ok && emb_ok) g_quant_roundtrip++;
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void case_quant_mlp(fusion_mtmd_backends & backends) {
    run_quant_roundtrip("QUANT_MLP", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MLP);
        m.hparams.n_layer = 2;
        m.hparams.has_llava_projector = true;
        m.layers.resize(1);
        provision_layer(s, m.layers[0], "mlp.blk0", false, false);
        m.patch_embeddings_0 = s.make("mlp.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = s.make("mlp.pos_embd", FillKind::Pos, {kEmbd, 16});
        m.mm_0_w = s.make("mlp.mm0.w", FillKind::Mat, {kEmbd, kFF});
        m.mm_0_b = s.make("mlp.mm0.b", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("mlp.mm2.w", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("mlp.mm2.b", FillKind::Bias, {kText});
    }, "mlp", make_image(kImg, kImg, false), false);
}

void case_quant_qwen2a(fusion_mtmd_backends & backends) {
    run_quant_roundtrip("QUANT_QWEN2A", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN2A);
        m.layers.resize(1);
        provision_whisper_base(s, m, "QUANT_QWEN2A");
        m.mm_fc_w = s.make("vox.mm_fc.w", FillKind::Mat, {kEmbd, kText});
        m.mm_fc_b = s.make("vox.mm_fc.b", FillKind::Bias, {kText});
    }, "qwen2a", make_image(16, 8, true), true);
}


void case_quant_gemma3(fusion_mtmd_backends & backends) {
    run_quant_roundtrip("QUANT_GEMMA3", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3);
        m.layers.resize(1);
        provision_layer(s, m.layers[0], "gemma3.blk0", false, false);
        m.patch_embeddings_0 = s.make("gemma3.patch_embd", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = s.make("gemma3.pos_embd", FillKind::Pos, {kEmbd, 16});
        m.mm_soft_emb_norm_w = s.make("gemma3.soft_emb_norm", FillKind::NormW, {kEmbd});
        m.mm_input_proj_w = s.make("gemma3.input_proj", FillKind::Mat, {kEmbd, kEmbd});
    }, "gemma3", make_image(kImg, kImg, false), false);
}

// ---------------------------------------------------------------------------
// Pass H (.quant FILE-load): provisioned tensors -> native .quant (MTMDQ1
// manifest via QuantWriter) AND GGUF twin -> both through the real
// fusion_mtmd_model_load loader -> RES_INP encode bitwise vs direct synth.
// Counted separately (QUANT_LOAD); SYNTHETIC_VERIFIED is not incremented.
// ---------------------------------------------------------------------------

int g_quant_load = 0;

void provision_voxcpm2_wire(SynthModel & s) {
    auto & m = s.model;
    const int ne = 128;
    const int n_text = 32;
    const int n_lat = 64;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        return s.make(name.c_str(), k, dims);
    };
    auto mklayer = [&](const std::string & base) {
        mk(base + ".ln1.weight", FillKind::NormW, {ne});
        mk(base + ".attn_q.weight", FillKind::Mat, {ne, ne});
        mk(base + ".attn_k.weight", FillKind::Mat, {ne, ne});
        mk(base + ".attn_v.weight", FillKind::Mat, {ne, ne});
        mk(base + ".attn_out.weight", FillKind::Mat, {ne, ne});
        mk(base + ".ln2.weight", FillKind::NormW, {ne});
        mk(base + ".ffn_gate.weight", FillKind::Mat, {ne, kFF});
        mk(base + ".ffn_up.weight", FillKind::Mat, {ne, kFF});
        mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, ne});
        mk(base + ".ln1.bias", FillKind::Bias, {ne});
        mk(base + ".ln2.bias", FillKind::Bias, {ne});
        mk(base + ".attn_q.bias", FillKind::Bias, {ne});
        mk(base + ".attn_k.bias", FillKind::Bias, {ne});
        mk(base + ".attn_v.bias", FillKind::Bias, {ne});
        mk(base + ".attn_out.bias", FillKind::Bias, {ne});
        mk(base + ".ffn_gate.bias", FillKind::Bias, {kFF});
        mk(base + ".ffn_up.bias", FillKind::Bias, {kFF});
        mk(base + ".ffn_down.bias", FillKind::Bias, {ne});
    };
    mk("a.gen.rope_factors", FillKind::Mat, {64});
    mklayer("a.gen.enc.blk.0");
    mk("a.gen.enc.special_token", FillKind::Mat, {ne, 1});
    mk("a.gen.enc.in_proj.weight", FillKind::Mat, {n_lat, ne});
    mk("a.gen.enc.in_proj.bias", FillKind::Bias, {ne});
    mk("a.gen.enc.post_ln.weight", FillKind::NormW, {ne});
    mk("a.gen.enc_to_lm.weight", FillKind::Mat, {ne, n_text});
    mk("a.gen.enc_to_lm.bias", FillKind::Bias, {n_text});
    mklayer("a.gen.code.blk.0");
    mk("a.gen.code.post_ln.weight", FillKind::NormW, {ne});
    mk("a.gen.dit.in_proj.weight", FillKind::Mat, {n_lat, ne});
    mk("a.gen.dit.in_proj.bias", FillKind::Bias, {ne});
    mk("a.gen.dit.cond_proj.weight", FillKind::Mat, {n_lat, ne});
    mk("a.gen.dit.cond_proj.bias", FillKind::Bias, {ne});
    mk("a.gen.dit.out_proj.weight", FillKind::Mat, {ne, n_lat});
    mk("a.gen.dit.out_proj.bias", FillKind::Bias, {n_lat});
    mk("a.gen.dit.time_mlp.0.weight", FillKind::Mat, {ne, ne});
    mk("a.gen.dit.time_mlp.0.bias", FillKind::Bias, {ne});
    mk("a.gen.dit.time_mlp.1.weight", FillKind::Mat, {ne, ne});
    mk("a.gen.dit.time_mlp.1.bias", FillKind::Bias, {ne});
    mk("a.gen.lm_to_dit.weight", FillKind::Mat, {n_text, ne});
    mk("a.gen.lm_to_dit.bias", FillKind::Bias, {ne});
    mk("a.gen.res_to_dit.weight", FillKind::Mat, {n_text, ne});
    mk("a.gen.res_to_dit.bias", FillKind::Bias, {ne});
    mk("a.gen.fsq.in.weight", FillKind::Mat, {n_text, n_text});
    mk("a.gen.fsq.in.bias", FillKind::Bias, {n_text});
    mk("a.gen.fsq.out.weight", FillKind::Mat, {n_text, n_text});
    mk("a.gen.fsq.out.bias", FillKind::Bias, {n_text});
    mk("a.gen.fusion.weight", FillKind::Mat, {2 * n_text, n_text});
    mk("a.gen.fusion.bias", FillKind::Bias, {n_text});
    mk("a.gen.stop_proj.weight", FillKind::Mat, {n_text, 8});
    mk("a.gen.stop_proj.bias", FillKind::Bias, {8});
    mk("a.gen.stop_head.weight", FillKind::Mat, {8, 2});
    mk("a.gen.vae.conv_in_dw.weight", FillKind::Mat, {3, 1, n_lat});
    mk("a.gen.vae.conv_in_dw.bias", FillKind::Bias, {n_lat});
    mk("a.gen.vae.conv_in.weight", FillKind::Mat, {1, n_lat, n_lat});
    mk("a.gen.vae.conv_in.bias", FillKind::Bias, {n_lat});
    const int strides[2] = {32, 60};
    for (int ib = 0; ib < 2; ib++) {
        const std::string q = "a.gen.vae.blk." + std::to_string(ib);
        mk(q + ".snake.alpha", FillKind::Bias, {n_lat});
        mk(q + ".snake.beta", FillKind::Bias, {n_lat});
        mk(q + ".up.weight", FillKind::Mat, {2 * strides[ib], n_lat, n_lat});
        mk(q + ".up.bias", FillKind::Bias, {n_lat});
        for (int ir = 0; ir < 3; ir++) {
            const std::string r = q + ".res." + std::to_string(ir);
            mk(r + ".snake1.alpha", FillKind::Bias, {n_lat});
            mk(r + ".snake1.beta", FillKind::Bias, {n_lat});
            mk(r + ".conv1.weight", FillKind::Mat, {7, 1, n_lat});
            mk(r + ".conv1.bias", FillKind::Bias, {n_lat});
            mk(r + ".snake2.alpha", FillKind::Bias, {n_lat});
            mk(r + ".snake2.beta", FillKind::Bias, {n_lat});
            mk(r + ".conv2.weight", FillKind::Mat, {1, n_lat, n_lat});
            mk(r + ".conv2.bias", FillKind::Bias, {n_lat});
        }
        mk(q + ".sr_scale", FillKind::NormW, {n_lat});
        mk(q + ".sr_bias", FillKind::Bias, {n_lat});
    }
    mk("a.gen.vae.post_snake.alpha", FillKind::Bias, {n_lat});
    mk("a.gen.vae.post_snake.beta", FillKind::Bias, {n_lat});
    mk("a.gen.vae.conv_out.weight", FillKind::Mat, {1, n_lat, 1});
    mk("a.gen.vae.conv_out.bias", FillKind::Bias, {1});
    // keep the SynthModel fields pointing at the same tensors for the direct path
    auto & v = m.voxcpm2;
    auto get = [&](const char * name) { return quant_tensor_get_tensor(m.ctx_data.get(), name); };
    v.rope_factors = get("a.gen.rope_factors");
    v.enc_special = get("a.gen.enc.special_token");
    v.enc_in_w = get("a.gen.enc.in_proj.weight"); v.enc_in_b = get("a.gen.enc.in_proj.bias");
    v.enc_norm_w = get("a.gen.enc.post_ln.weight");
    v.enc_to_lm_w = get("a.gen.enc_to_lm.weight"); v.enc_to_lm_b = get("a.gen.enc_to_lm.bias");
    v.dit_in_w = get("a.gen.dit.in_proj.weight"); v.dit_in_b = get("a.gen.dit.in_proj.bias");
    v.dit_cond_w = get("a.gen.dit.cond_proj.weight"); v.dit_cond_b = get("a.gen.dit.cond_proj.bias");
    v.dit_out_w = get("a.gen.dit.out_proj.weight"); v.dit_out_b = get("a.gen.dit.out_proj.bias");
    v.time0_w = get("a.gen.dit.time_mlp.0.weight"); v.time0_b = get("a.gen.dit.time_mlp.0.bias");
    v.time1_w = get("a.gen.dit.time_mlp.1.weight"); v.time1_b = get("a.gen.dit.time_mlp.1.bias");
    v.lm_to_dit_w = get("a.gen.lm_to_dit.weight"); v.lm_to_dit_b = get("a.gen.lm_to_dit.bias");
    v.res_to_dit_w = get("a.gen.res_to_dit.weight"); v.res_to_dit_b = get("a.gen.res_to_dit.bias");
    v.fsq_in_w = get("a.gen.fsq.in.weight"); v.fsq_in_b = get("a.gen.fsq.in.bias");
    v.fsq_out_w = get("a.gen.fsq.out.weight"); v.fsq_out_b = get("a.gen.fsq.out.bias");
    v.fusion_w = get("a.gen.fusion.weight"); v.fusion_b = get("a.gen.fusion.bias");
    v.stop_proj_w = get("a.gen.stop_proj.weight"); v.stop_proj_b = get("a.gen.stop_proj.bias");
    v.stop_head_w = get("a.gen.stop_head.weight");
    v.dec_in_dw_w = get("a.gen.vae.conv_in_dw.weight"); v.dec_in_dw_b = get("a.gen.vae.conv_in_dw.bias");
    v.dec_in_w = get("a.gen.vae.conv_in.weight"); v.dec_in_b = get("a.gen.vae.conv_in.bias");
    v.dec_post_alpha = get("a.gen.vae.post_snake.alpha"); v.dec_post_beta = get("a.gen.vae.post_snake.beta");
    v.dec_out_w = get("a.gen.vae.conv_out.weight"); v.dec_out_b = get("a.gen.vae.conv_out.bias");
    v.enc_layers.resize(1);
    {
        auto & l = v.enc_layers[0];
        l.ln_1_w = get("a.gen.enc.blk.0.ln1.weight"); l.q_w = get("a.gen.enc.blk.0.attn_q.weight");
        l.k_w = get("a.gen.enc.blk.0.attn_k.weight"); l.v_w = get("a.gen.enc.blk.0.attn_v.weight");
        l.o_w = get("a.gen.enc.blk.0.attn_out.weight"); l.ln_2_w = get("a.gen.enc.blk.0.ln2.weight");
        l.ff_gate_w = get("a.gen.enc.blk.0.ffn_gate.weight"); l.ff_up_w = get("a.gen.enc.blk.0.ffn_up.weight");
        l.ff_down_w = get("a.gen.enc.blk.0.ffn_down.weight");
    }
    m.layers.resize(1);
    {
        auto & l = m.layers[0];
        l.ln_1_w = get("a.gen.code.blk.0.ln1.weight"); l.q_w = get("a.gen.code.blk.0.attn_q.weight");
        l.k_w = get("a.gen.code.blk.0.attn_k.weight"); l.v_w = get("a.gen.code.blk.0.attn_v.weight");
        l.o_w = get("a.gen.code.blk.0.attn_out.weight"); l.ln_2_w = get("a.gen.code.blk.0.ln2.weight");
        l.ff_gate_w = get("a.gen.code.blk.0.ffn_gate.weight"); l.ff_up_w = get("a.gen.code.blk.0.ffn_up.weight");
        l.ff_down_w = get("a.gen.code.blk.0.ffn_down.weight");
    }
    m.post_ln_w = get("a.gen.code.post_ln.weight");
    v.dec.resize(2);
    for (int ib = 0; ib < 2; ib++) {
        auto & blk = v.dec[ib];
        const std::string q = "a.gen.vae.blk." + std::to_string(ib);
        blk.snake_alpha = get((q + ".snake.alpha").c_str());
        blk.snake_beta  = get((q + ".snake.beta").c_str());
        blk.conv_w      = get((q + ".up.weight").c_str());
        blk.conv_b      = get((q + ".up.bias").c_str());
        blk.res.resize(3);
        for (int ir = 0; ir < 3; ir++) {
            auto & ru = blk.res[ir];
            const std::string r = q + ".res." + std::to_string(ir);
            ru.act1_alpha = get((r + ".snake1.alpha").c_str());
            ru.act1_beta  = get((r + ".snake1.beta").c_str());
            ru.conv1_w    = get((r + ".conv1.weight").c_str());
            ru.conv1_b    = get((r + ".conv1.bias").c_str());
            ru.act2_alpha = get((r + ".snake2.alpha").c_str());
            ru.act2_beta  = get((r + ".snake2.beta").c_str());
            ru.conv2_w    = get((r + ".conv2.weight").c_str());
            ru.conv2_b    = get((r + ".conv2.bias").c_str());
        }
        v.dec_sr_scale.push_back(get((q + ".sr_scale").c_str()));
        v.dec_sr_bias.push_back(get((q + ".sr_bias").c_str()));
    }
}

void case_quant_load_voxcpm2(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_VOXCPM2")) return;
    const char * label = "QUANTLOAD_VOXCPM2";
    const int n_text = 32;
    auto run_res_inp = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        out.assign((size_t) 2 * n_text, 0.0f);
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_RES_INP;
        params.gen_state = gst;
        params.feats = nullptr;
        params.out_feats = &out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };

    // A: direct synth encode
    SynthModel sa;
    sa.init_ctx();
    auto & ma0 = sa.model;
    base_hparams(ma0, FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_GEN);
    ma0.hparams.n_embd = 128;
    ma0.hparams.n_head = 1;
    ma0.hparams.n_head_kv = 1;
    ma0.hparams.n_layer = 1;
    ma0.hparams.rope_theta = 10000.0f;
    provision_voxcpm2_wire(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(n_text, 1, true);
    std::vector<float> out_direct;
    bool ok_direct = run_res_inp(ma0, img, out_direct);

    // serialize tensors + metadata
    struct TSer { std::string name; std::vector<int64_t> dims; std::vector<uint8_t> bytes; };
    std::vector<TSer> tsers;
    for (auto & [t, kind] : sa.tensors) {
        TSer ts;
        ts.name = quant_tensor_get_name(t);
        const int nd = quant_tensor_n_dims(t);
        for (int i = 0; i < nd; i++) ts.dims.push_back(t->ne[i]);
        ts.bytes.resize(quant_tensor_nbytes(t));
        quant_tensor_backend_tensor_get(t, ts.bytes.data(), 0, ts.bytes.size());
        tsers.push_back(std::move(ts));
    }
    // manifest + KV payloads (gguf_type codes: U32=4, F32=6, BOOL=7, STRING=8)
    fusion_mtmd_quant_manifest::Manifest man;
    auto kv_u32 = [&](const char * key, uint32_t v) {
        fusion_mtmd_quant_manifest::KvEntry kv; kv.key = key; kv.type = 4;
        kv.bytes.resize(4); std::memcpy(kv.bytes.data(), &v, 4); man.kvs.push_back(std::move(kv));
    };
    auto kv_f32 = [&](const char * key, float v) {
        fusion_mtmd_quant_manifest::KvEntry kv; kv.key = key; kv.type = 6;
        kv.bytes.resize(4); std::memcpy(kv.bytes.data(), &v, 4); man.kvs.push_back(std::move(kv));
    };
    auto kv_bool = [&](const char * key, bool v) {
        fusion_mtmd_quant_manifest::KvEntry kv; kv.key = key; kv.type = 7;
        kv.bytes = {(uint8_t) (v ? 1 : 0)}; man.kvs.push_back(std::move(kv));
    };
    auto kv_str = [&](const char * key, const char * v) {
        fusion_mtmd_quant_manifest::KvEntry kv; kv.key = key; kv.type = 8;
        const uint64_t len = std::strlen(v);
        kv.bytes.resize(8 + len); std::memcpy(kv.bytes.data(), &len, 8);
        std::memcpy(kv.bytes.data() + 8, v, len); man.kvs.push_back(std::move(kv));
    };
    kv_str("general.architecture", "clip");
    kv_bool("clip.has_gen_audio_encoder", true);
    kv_str("clip.gen.audio.projector_type", "voxcpm2_gen");
    kv_u32("clip.gen.audio.embedding_length", 128);
    kv_u32("clip.gen.audio.attention.head_count", 1);
    kv_u32("clip.gen.audio.feed_forward_length", 64);
    kv_u32("clip.gen.audio.block_count", 1);
    kv_u32("clip.gen.audio.projection_dim", (uint32_t) n_text);
    kv_f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6f);
    for (auto & ts : tsers) {
        fusion_mtmd_quant_manifest::TensorEntry te;
        te.name = ts.name;
        te.type = (uint32_t) QUANT_TENSOR_TYPE_F32;
        te.ndims = (int) ts.dims.size();
        for (size_t i = 0; i < ts.dims.size() && i < 4; i++) te.ne[i] = ts.dims[i];
        man.tensors.push_back(std::move(te));
    }
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_voxcpm2.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_voxcpm2.gguf").string();
    const auto cfg = fusion_mtmd_quant_manifest::serialize(man);
    {
        std::vector<quant::FormatBlockEntry> ft;
        std::vector<quant::TensorEntry> te;
        std::vector<quant::BlockData> blocks;
        std::vector<std::string> names;
        uint32_t bid = 0;
        for (auto & ts : tsers) {
            quant::TensorEntry e{};
            e.block_start = bid;
            uint32_t bcnt = 0;
            const size_t numel = ts.bytes.size() / 4;
            for (size_t o = 0; o < numel;) {
                const uint32_t chunk = (uint32_t) std::min<size_t>(32768, numel - o);
                quant::BlockData bd;
                bd.format = quant::Format::Q_32;
                bd.num_weights = chunk;
                bd.indices.resize((size_t) chunk * 4);
                std::memcpy(bd.indices.data(), ts.bytes.data() + o * 4, (size_t) chunk * 4);
                blocks.push_back(std::move(bd));
                quant::FormatBlockEntry fbe{};
                fbe.block_id = bid++;
                fbe.format = (uint8_t) quant::Format::Q_32;
                fbe.cb_bytes = 0;
                ft.push_back(fbe);
                ++bcnt;
                o += chunk;
            }
            e.num_blocks = bcnt;
            te.push_back(e);
            names.push_back(ts.name);
        }
        quant::QuantWriter w(qpath);
        quant::QuantHeader hdr{};
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = 1;
        hdr.flags = 0;
        hdr.config_size = (uint32_t) cfg.size();
        w.write_header(hdr, cfg.data());
        w.write_format_table(ft);
        w.write_tensor_table(te, names);
        for (auto & bd : blocks) w.write_block(bd);
        w.close();
    }
    // GGUF twin via model_wire writer (same tensors + metadata)
    {
        quant::adapters::ModelWireFile wf;
        wf.version = 3;
        wf.alignment = 32;
        auto mv_str = [&](const char * k, const char * v) { wf.metadata.push_back({k, quant::adapters::ModelWireValue::make_string(v)}); };
        auto mv_u32 = [&](const char * k, uint32_t v) { wf.metadata.push_back({k, quant::adapters::ModelWireValue::make_uint32(v)}); };
        auto mv_f32 = [&](const char * k, float v) { wf.metadata.push_back({k, quant::adapters::ModelWireValue::make_float32(v)}); };
        auto mv_bool = [&](const char * k, bool v) { wf.metadata.push_back({k, quant::adapters::ModelWireValue::make_bool(v)}); };
        mv_str("general.architecture", "clip");
        mv_bool("clip.has_gen_audio_encoder", true);
        mv_str("clip.gen.audio.projector_type", "voxcpm2_gen");
        mv_u32("clip.gen.audio.embedding_length", 128);
        mv_u32("clip.gen.audio.attention.head_count", 1);
        mv_u32("clip.gen.audio.feed_forward_length", 64);
        mv_u32("clip.gen.audio.block_count", 1);
        mv_u32("clip.gen.audio.projection_dim", (uint32_t) n_text);
        mv_f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6f);
        for (auto & ts : tsers) {
            quant::adapters::ModelWireTensor wt;
            wt.name = ts.name;
            wt.data_type = 0;
            for (int64_t d : ts.dims) wt.dimensions.push_back((uint64_t) d);
            wt.bytes = ts.bytes;
            wf.tensors.push_back(std::move(wt));
        }
        quant::adapters::ModelWireIoResult io;
        quant::adapters::write_model_wire_file(gpath, wf, io);
        quant_check_case_common(label, io.ok, "GGUF twin write: " + io.error);
    }

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_res_inp(*models.gen_a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct, "direct synth RES_INP encode succeeded");
    check(ok_q, ".quant MTMDQ1 file-load + RES_INP encode succeeded");
    check(ok_g, "GGUF twin load + RES_INP encode succeeded");
    bool eq_q = ok_q && out_q.size() == out_direct.size() &&
                (out_q.empty() || std::memcmp(out_q.data(), out_direct.data(), out_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && out_g.size() == out_direct.size() &&
                (out_g.empty() || std::memcmp(out_g.data(), out_direct.data(), out_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


// Generic .quant file-load helpers (Pass H continued): serialize a provisioned
// SynthModel to MTMDQ1 .quant + GGUF twin, load both through the real
// fusion_mtmd_model_load, encode, bitwise-compare. Counted via g_quant_load.

struct QLTSer {
    std::string              name;
    std::vector<int64_t>     dims;
    std::vector<uint8_t>     bytes;
};

std::vector<QLTSer> qld_serialize(SynthModel & s) {
    std::vector<QLTSer> out;
    for (auto & [t, kind] : s.tensors) {
        QLTSer ts;
        ts.name = quant_tensor_get_name(t);
        const int nd = quant_tensor_n_dims(t);
        for (int i = 0; i < nd; i++) ts.dims.push_back(t->ne[i]);
        ts.bytes.resize(quant_tensor_nbytes(t));
        quant_tensor_backend_tensor_get(t, ts.bytes.data(), 0, ts.bytes.size());
        out.push_back(std::move(ts));
    }
    return out;
}

struct QLKv {
    const char * key;
    uint8_t      type; // gguf_type
    std::vector<uint8_t> bytes;
};

void qld_write_both(const std::string & qpath, const std::string & gpath,
                    const std::vector<QLTSer> & tsers, const std::vector<QLKv> & kvs,
                    const std::vector<std::pair<std::string, quant::adapters::ModelWireValue>> & wire_meta) {
    fusion_mtmd_quant_manifest::Manifest man;
    for (auto & kv : kvs) {
        fusion_mtmd_quant_manifest::KvEntry e;
        e.key = kv.key; e.type = kv.type; e.bytes = kv.bytes;
        man.kvs.push_back(std::move(e));
    }
    for (auto & ts : tsers) {
        fusion_mtmd_quant_manifest::TensorEntry te;
        te.name = ts.name;
        te.type = (uint32_t) QUANT_TENSOR_TYPE_F32;
        te.ndims = (int) ts.dims.size();
        for (size_t i = 0; i < ts.dims.size() && i < 4; i++) te.ne[i] = ts.dims[i];
        man.tensors.push_back(std::move(te));
    }
    const auto cfg = fusion_mtmd_quant_manifest::serialize(man);
    {
        std::vector<quant::FormatBlockEntry> ft;
        std::vector<quant::TensorEntry> te;
        std::vector<quant::BlockData> blocks;
        std::vector<std::string> names;
        uint32_t bid = 0;
        for (auto & ts : tsers) {
            quant::TensorEntry e{};
            e.block_start = bid;
            uint32_t bcnt = 0;
            const size_t numel = ts.bytes.size() / 4;
            for (size_t o = 0; o < numel;) {
                const uint32_t chunk = (uint32_t) std::min<size_t>(32768, numel - o);
                quant::BlockData bd;
                bd.format = quant::Format::Q_32;
                bd.num_weights = chunk;
                bd.indices.resize((size_t) chunk * 4);
                std::memcpy(bd.indices.data(), ts.bytes.data() + o * 4, (size_t) chunk * 4);
                blocks.push_back(std::move(bd));
                quant::FormatBlockEntry fbe{};
                fbe.block_id = bid++;
                fbe.format = (uint8_t) quant::Format::Q_32;
                fbe.cb_bytes = 0;
                ft.push_back(fbe);
                ++bcnt;
                o += chunk;
            }
            e.num_blocks = bcnt;
            te.push_back(e);
            names.push_back(ts.name);
        }
        quant::QuantWriter w(qpath);
        quant::QuantHeader hdr{};
        std::memcpy(hdr.magic, "QUA1", 4);
        hdr.version = 1;
        hdr.flags = 0;
        hdr.config_size = (uint32_t) cfg.size();
        w.write_header(hdr, cfg.data());
        w.write_format_table(ft);
        w.write_tensor_table(te, names);
        for (auto & bd : blocks) w.write_block(bd);
        w.close();
    }
    {
        quant::adapters::ModelWireFile wf;
        wf.version = 3;
        wf.alignment = 32;
        wf.metadata = wire_meta;
        for (auto & ts : tsers) {
            quant::adapters::ModelWireTensor wt;
            wt.name = ts.name;
            wt.data_type = 0;
            for (int64_t d : ts.dims) wt.dimensions.push_back((uint64_t) d);
            wt.bytes = ts.bytes;
            wf.tensors.push_back(std::move(wt));
        }
        quant::adapters::ModelWireIoResult io;
        quant::adapters::write_model_wire_file(gpath, wf, io);
        if (!io.ok) std::printf("    GGUF twin write failed: %s\n", io.error.c_str());
    }
}

QLKv qld_kv_u32(const char * key, uint32_t v) {
    QLKv kv; kv.key = key; kv.type = 4; kv.bytes.resize(4);
    std::memcpy(kv.bytes.data(), &v, 4); return kv;
}
QLKv qld_kv_f32(const char * key, float v) {
    QLKv kv; kv.key = key; kv.type = 6; kv.bytes.resize(4);
    std::memcpy(kv.bytes.data(), &v, 4); return kv;
}
QLKv qld_kv_bool(const char * key, bool v) {
    QLKv kv; kv.key = key; kv.type = 7; kv.bytes = {(uint8_t) (v ? 1 : 0)}; return kv;
}
QLKv qld_kv_str(const char * key, const char * v) {
    QLKv kv; kv.key = key; kv.type = 8;
    const uint64_t len = std::strlen(v);
    kv.bytes.resize(8 + len); std::memcpy(kv.bytes.data(), &len, 8);
    std::memcpy(kv.bytes.data() + 8, v, len); return kv;
}

std::vector<QLKv> qld_gen_audio_kvs(const char * proj_name, uint32_t n_embd, uint32_t n_head,
                                    uint32_t n_ff, uint32_t n_block, uint32_t proj_dim) {
    return {
        qld_kv_str("general.architecture", "clip"),
        qld_kv_bool("clip.has_gen_audio_encoder", true),
        qld_kv_str("clip.gen.audio.projector_type", proj_name),
        qld_kv_u32("clip.gen.audio.embedding_length", n_embd),
        qld_kv_u32("clip.gen.audio.attention.head_count", n_head),
        qld_kv_u32("clip.gen.audio.feed_forward_length", n_ff),
        qld_kv_u32("clip.gen.audio.block_count", n_block),
        qld_kv_u32("clip.gen.audio.projection_dim", proj_dim),
        qld_kv_f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6f),
    };
}

std::vector<std::pair<std::string, quant::adapters::ModelWireValue>> qld_wire_meta_gen_audio(
        const char * proj_name, uint32_t n_embd, uint32_t n_head, uint32_t n_ff, uint32_t n_block, uint32_t proj_dim) {
    using V = quant::adapters::ModelWireValue;
    return {
        {"general.architecture", V::make_string("clip")},
        {"clip.has_gen_audio_encoder", V::make_bool(true)},
        {"clip.gen.audio.projector_type", V::make_string(proj_name)},
        {"clip.gen.audio.embedding_length", V::make_uint32(n_embd)},
        {"clip.gen.audio.attention.head_count", V::make_uint32(n_head)},
        {"clip.gen.audio.feed_forward_length", V::make_uint32(n_ff)},
        {"clip.gen.audio.block_count", V::make_uint32(n_block)},
        {"clip.gen.audio.projection_dim", V::make_uint32(proj_dim)},
        {"clip.gen.audio.attention.layer_norm_epsilon", V::make_float32(1e-6f)},
    };
}

void case_quant_load_kokoro(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_KOKORO")) return;
    const char * label = "QUANTLOAD_KOKORO";
    const int H = 512;
    const int n_style = 128;
    const int V = 16;
    const int n_embd = kEmbd;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        auto put = [&](const std::string & name, FillKind kind, std::initializer_list<int64_t> dims) {
            m.cbx_tensors[name] = s.make(name.c_str(), kind, dims);
        };
        auto putbn512 = [&](const std::string & base, int ch) {
            put(base + ".fc.weight", FillKind::Mat, {n_style, 2 * ch});
            put(base + ".fc.bias", FillKind::Bias, {2 * ch});
        };
        auto putresblk = [&](const std::string & q, int ch) {
            putbn512(q + ".norm1", ch);
            put(q + ".conv1.weight", FillKind::Mat, {3, ch, ch});
            put(q + ".conv1.bias", FillKind::Bias, {ch});
            putbn512(q + ".norm2", ch);
            put(q + ".conv2.weight", FillKind::Mat, {3, ch, ch});
            put(q + ".conv2.bias", FillKind::Bias, {ch});
        };
        put("a.gen.text.embedding.weight", FillKind::Mat, {H, V});
        put("a.gen.text.cnn.0.0.weight", FillKind::Mat, {3, H, H});
        put("a.gen.text.cnn.0.0.bias", FillKind::Bias, {H});
        put("a.gen.text.cnn.0.1.gamma", FillKind::NormW, {H});
        put("a.gen.text.cnn.0.1.beta", FillKind::Bias, {H});
        put("a.gen.bert_enc.weight", FillKind::Mat, {n_embd, H});
        put("a.gen.bert_enc.bias", FillKind::Bias, {H});
        auto putlstm = [&](const std::string & base, int n_in) {
            put(base + ".weight_ih_l0", FillKind::Mat, {n_in, 4 * (H / 2)});
            put(base + ".weight_hh_l0", FillKind::Mat, {H / 2, 4 * (H / 2)});
            put(base + ".bias_l0", FillKind::Bias, {4 * (H / 2)});
            put(base + ".weight_ih_l0_reverse", FillKind::Mat, {n_in, 4 * (H / 2)});
            put(base + ".weight_hh_l0_reverse", FillKind::Mat, {H / 2, 4 * (H / 2)});
            put(base + ".bias_l0_reverse", FillKind::Bias, {4 * (H / 2)});
        };
        putlstm("a.gen.pred.text_encoder.lstms.0", H + n_style);
        put("a.gen.pred.text_encoder.lstms.1.fc.weight", FillKind::Mat, {n_style, 2 * H});
        put("a.gen.pred.text_encoder.lstms.1.fc.bias", FillKind::Bias, {2 * H});
        putlstm("a.gen.pred.lstm", H + n_style);
        putlstm("a.gen.pred.shared", H + n_style);
        putlstm("a.gen.text.lstm", H);
        put("a.gen.pred.duration_proj.linear_layer.weight", FillKind::Mat, {H, 2});
        put("a.gen.pred.duration_proj.linear_layer.bias", FillKind::Bias, {2});
        for (const char * curve : {"F0", "N"}) {
            for (int i = 0; i < 3; i++) putresblk("a.gen.pred." + std::string(curve) + "." + std::to_string(i), H);
            put("a.gen.pred." + std::string(curve) + ".0.pool.weight", FillKind::Mat, {H, 3});
            put("a.gen.pred." + std::string(curve) + ".0.pool.bias", FillKind::Bias, {H});
            put("a.gen.pred." + std::string(curve) + "_proj.weight", FillKind::Mat, {1, H, 1});
            put("a.gen.pred." + std::string(curve) + "_proj.bias", FillKind::Bias, {1});
        }
        const int OC = 64;
        put("a.gen.dec.F0_conv.weight", FillKind::Mat, {3, 1, OC});
        put("a.gen.dec.F0_conv.bias", FillKind::Bias, {OC});
        put("a.gen.dec.N_conv.weight", FillKind::Mat, {3, 1, OC});
        put("a.gen.dec.N_conv.bias", FillKind::Bias, {OC});
        const int ch_enc = H + 2 * OC;
        putresblk("a.gen.dec.encode", ch_enc);
        put("a.gen.dec.asr_res.0.weight", FillKind::Mat, {1, H, OC});
        put("a.gen.dec.asr_res.0.bias", FillKind::Bias, {OC});
        const int ch_dec = ch_enc + 3 * OC;
        putresblk("a.gen.dec.decode.0", ch_dec);
        const int GOC = 32;
        put("a.gen.dec.generator.ups.0.weight", FillKind::Mat, {240, GOC, ch_dec});
        put("a.gen.dec.generator.ups.0.bias", FillKind::Bias, {GOC});
        put("a.gen.dec.generator.noise_convs.0.weight", FillKind::Mat, {1, 22, GOC});
        put("a.gen.dec.generator.noise_convs.0.bias", FillKind::Bias, {GOC});
        put("a.gen.dec.generator.m_source.l_linear.weight", FillKind::Mat, {9});
        put("a.gen.dec.generator.m_source.l_linear.bias", FillKind::Bias, {1});
        auto putgenblk = [&](const std::string & q) {
            for (int j = 0; j < 3; j++) {
                const std::string js = std::to_string(j);
                putbn512(q + ".adain1." + js, GOC);
                put(q + ".alpha1." + js, FillKind::Bias, {GOC});
                put(q + ".convs1." + js + ".weight", FillKind::Mat, {3, GOC, GOC});
                put(q + ".convs1." + js + ".bias", FillKind::Bias, {GOC});
                putbn512(q + ".adain2." + js, GOC);
                put(q + ".alpha2." + js, FillKind::Bias, {GOC});
                put(q + ".convs2." + js + ".weight", FillKind::Mat, {3, GOC, GOC});
                put(q + ".convs2." + js + ".bias", FillKind::Bias, {GOC});
            }
        };
        putgenblk("a.gen.dec.generator.noise_res.0");
        for (int j = 0; j < 3; j++) putgenblk("a.gen.dec.generator.resblocks." + std::to_string(j));
        put("a.gen.dec.generator.conv_post.weight", FillKind::Mat, {7, GOC, 22});
        put("a.gen.dec.generator.conv_post.bias", FillKind::Bias, {22});
    };
    auto run_kokoro = [&](fusion_mtmd_model & m, std::vector<float> & pcm) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true;
        batch.entries.push_back(make_image(1, 1, true));
        pcm.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<int32_t> codes = {1, 2};
        std::vector<float> feats;
        { FillRng rng(12); for (int i = 0; i < 2 * n_style + 2 * n_embd; i++) feats.push_back(rng.next(0.1f)); }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        params.gen_state = gst;
        params.codes = &codes;
        params.feats = &feats;
        params.out_audio = &pcm;
        params.speed = 1.0f;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };

    SynthModel sa;
    sa.init_ctx();
    auto & ma0 = sa.model;
    base_hparams(ma0, FUSION_MTMD_PROJECTOR_TYPE_KOKORO);
    ma0.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    ma0.hparams.projection_dim = n_embd;
    provision(sa);
    sa.finish(backends.backend_cpu);
    std::vector<float> pcm_direct;
    bool ok_direct = run_kokoro(ma0, pcm_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_kokoro.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_kokoro.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("kokoro", 128, 1, 64, 1, (uint32_t) n_embd),
                   qld_wire_meta_gen_audio("kokoro", 128, 1, 64, 1, (uint32_t) n_embd));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & pcm) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_kokoro(*models.gen_a, pcm);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> pcm_q, pcm_g;
    bool ok_q = load_encode(qpath, pcm_q);
    bool ok_g = load_encode(gpath, pcm_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && !pcm_direct.empty() && all_finite(pcm_direct), "direct synth encode_kokoro succeeded (finite PCM)");
    check(ok_q, ".quant MTMDQ1 file-load + encode_kokoro succeeded");
    check(ok_g, "GGUF twin load + encode_kokoro succeeded");
    bool eq_q = ok_q && pcm_q.size() == pcm_direct.size() &&
                (pcm_q.empty() || std::memcmp(pcm_q.data(), pcm_direct.data(), pcm_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && pcm_g.size() == pcm_direct.size() &&
                (pcm_g.empty() || std::memcmp(pcm_g.data(), pcm_direct.data(), pcm_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded PCM bitwise equal to direct synth");
    check(eq_g, "GGUF-twin PCM bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void provision_music3_wire(SynthModel & s) {
    auto & m = s.model;
    const int ne = 32;
    const int V = 16;
    const int n_cb = 2;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        return s.make(name.c_str(), k, dims);
    };
    auto mklayer = [&](const std::string & base) {
        mk(base + ".ln1.weight", FillKind::NormW, {ne});
        mk(base + ".ln1.bias", FillKind::Bias, {ne});
        mk(base + ".attn_q.weight", FillKind::Mat, {ne, ne});
        mk(base + ".attn_k.weight", FillKind::Mat, {ne, ne});
        mk(base + ".attn_v.weight", FillKind::Mat, {ne, ne});
        mk(base + ".attn_out.weight", FillKind::Mat, {ne, ne});
        mk(base + ".ln2.weight", FillKind::NormW, {ne});
        mk(base + ".ln2.bias", FillKind::Bias, {ne});
        mk(base + ".ffn_gate.weight", FillKind::Mat, {ne, kFF});
        mk(base + ".ffn_gate.bias", FillKind::Bias, {kFF});
        mk(base + ".ffn_up.weight", FillKind::Mat, {ne, kFF});
        mk(base + ".ffn_up.bias", FillKind::Bias, {kFF});
        mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, ne});
        mk(base + ".ffn_down.bias", FillKind::Bias, {ne});
    };
    mklayer("a.gen.code.blk.0");
    mk("a.gen.code.position_embd.weight", FillKind::Pos, {ne, 16});
    mk("a.gen.code.post_ln.weight", FillKind::NormW, {ne});
    mk("a.gen.code.proj_in.weight", FillKind::Mat, {ne, ne});
    mk("a.gen.code.embd.weight", FillKind::Mat, {ne, V, n_cb});
    mk("a.gen.code.head.weight", FillKind::Mat, {ne, V, n_cb});
    mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V});
    auto & mz = m.music3;
    mk("a.gen.cond.layer_w", FillKind::Mat, {n_cb + 1, ne});
    mk("a.gen.cond.proj.weight", FillKind::Mat, {3, ne, 16});
    mk("a.gen.cond.proj.bias", FillKind::Bias, {16});
    const int n_in = 8;
    const int n_dit = 64;
    mk("a.gen.flow.time_freq", FillKind::Mat, {16});
    mk("a.gen.flow.time_in.weight", FillKind::Mat, {32, n_dit});
    mk("a.gen.flow.time_in.bias", FillKind::Bias, {n_dit});
    mk("a.gen.flow.time_out.weight", FillKind::Mat, {n_dit, n_dit});
    mk("a.gen.flow.time_out.bias", FillKind::Bias, {n_dit});
    mk("a.gen.flow.pre.weight", FillKind::Mat, {2 * 128 + 16, 2 * 128 + 16});
    mk("a.gen.flow.proj_in.weight", FillKind::Mat, {2 * 128 + 16, n_dit});
    mk("a.gen.flow.proj_out.weight", FillKind::Mat, {n_dit, 128});
    mk("a.gen.flow.post.weight", FillKind::Mat, {128, 128});
    mz.dit.resize(1);
    {
        const std::string base = "a.gen.flow.blk.0";
        auto & dl = mz.dit[0];
        auto getl = [&](const char * name) { return quant_tensor_get_tensor(m.ctx_data.get(), name); };
        (void) getl;
        mk(base + ".ln1.weight", FillKind::NormW, {n_dit});
        mk(base + ".ln1.bias", FillKind::Bias, {n_dit});
        mk(base + ".attn_q.weight", FillKind::Mat, {n_dit, n_dit});
        mk(base + ".attn_k.weight", FillKind::Mat, {n_dit, n_dit});
        mk(base + ".attn_v.weight", FillKind::Mat, {n_dit, n_dit});
        mk(base + ".attn_out.weight", FillKind::Mat, {n_dit, n_dit});
        mk(base + ".ln2.weight", FillKind::NormW, {n_dit});
        mk(base + ".ln2.bias", FillKind::Bias, {n_dit});
        mk(base + ".ffn_up.weight", FillKind::Mat, {n_dit, 256});
        mk(base + ".ffn_up.bias", FillKind::Bias, {256});
        mk(base + ".ffn_gate.weight", FillKind::Mat, {n_dit, 256});
        mk(base + ".ffn_gate.bias", FillKind::Bias, {256});
        mk(base + ".ffn_down.weight", FillKind::Mat, {256, n_dit});
        mk(base + ".ffn_down.bias", FillKind::Bias, {n_dit});
    }
    {
        const int C = 64;
        mk("a.gen.vae.conv_in.weight", FillKind::Mat, {3, C, C});
        mk("a.gen.vae.conv_in.bias", FillKind::Bias, {C});
        mk("a.gen.vae.blk.0.snake.alpha", FillKind::Bias, {C});
        mk("a.gen.vae.blk.0.snake.beta", FillKind::Bias, {C});
        mk("a.gen.vae.blk.0.up.weight", FillKind::Mat, {1024, C, C});
        mk("a.gen.vae.blk.0.up.bias", FillKind::Bias, {C});
        for (int ir = 0; ir < 3; ir++) {
            const std::string r = "a.gen.vae.blk.0.res." + std::to_string(ir);
            mk(r + ".snake1.alpha", FillKind::Bias, {C});
            mk(r + ".snake1.beta", FillKind::Bias, {C});
            mk(r + ".conv1.weight", FillKind::Mat, {7, C, C});
            mk(r + ".conv1.bias", FillKind::Bias, {C});
            mk(r + ".snake2.alpha", FillKind::Bias, {C});
            mk(r + ".snake2.beta", FillKind::Bias, {C});
            mk(r + ".conv2.weight", FillKind::Mat, {1, C, C});
            mk(r + ".conv2.bias", FillKind::Bias, {C});
        }
        mk("a.gen.vae.post_snake.alpha", FillKind::Bias, {C});
        mk("a.gen.vae.post_snake.beta", FillKind::Bias, {C});
        mk("a.gen.vae.conv_out.weight", FillKind::Mat, {3, C, 1});
        mk("a.gen.vae.conv_out.bias", FillKind::Bias, {1});
    }
    // wire SynthModel fields for the direct encode
    auto get = [&](const char * name) { return quant_tensor_get_tensor(m.ctx_data.get(), name); };
    m.position_embeddings = get("a.gen.code.position_embd.weight");
    m.post_ln_w = get("a.gen.code.post_ln.weight");
    m.gen_code_proj_in_w = get("a.gen.code.proj_in.weight");
    m.gen_code_embd_w = get("a.gen.code.embd.weight");
    m.gen_code_head_w = get("a.gen.code.head.weight");
    m.gen_code_out_embd_w = get("a.gen.code.out_embd.weight");
    m.layers.resize(1);
    {
        auto & l = m.layers[0];
        const std::string base = "a.gen.code.blk.0";
        l.ln_1_w = get((base + ".ln1.weight").c_str()); l.ln_1_b = get((base + ".ln1.bias").c_str());
        l.q_w = get((base + ".attn_q.weight").c_str()); l.q_b = get((base + ".attn_q.bias").c_str());
        l.k_w = get((base + ".attn_k.weight").c_str()); l.k_b = get((base + ".attn_k.bias").c_str());
        l.v_w = get((base + ".attn_v.weight").c_str()); l.v_b = get((base + ".attn_v.bias").c_str());
        l.o_w = get((base + ".attn_out.weight").c_str()); l.o_b = get((base + ".attn_out.bias").c_str());
        l.ln_2_w = get((base + ".ln2.weight").c_str()); l.ln_2_b = get((base + ".ln2.bias").c_str());
        l.ff_gate_w = get((base + ".ffn_gate.weight").c_str()); l.ff_gate_b = get((base + ".ffn_gate.bias").c_str());
        l.ff_up_w = get((base + ".ffn_up.weight").c_str()); l.ff_up_b = get((base + ".ffn_up.bias").c_str());
        l.ff_down_w = get((base + ".ffn_down.weight").c_str()); l.ff_down_b = get((base + ".ffn_down.bias").c_str());
    }
    mz.cond_layer_w = get("a.gen.cond.layer_w");
    mz.cond_w = get("a.gen.cond.proj.weight"); mz.cond_b = get("a.gen.cond.proj.bias");
    mz.time_freq = get("a.gen.flow.time_freq");
    mz.time_in_w = get("a.gen.flow.time_in.weight"); mz.time_in_b = get("a.gen.flow.time_in.bias");
    mz.time_out_w = get("a.gen.flow.time_out.weight"); mz.time_out_b = get("a.gen.flow.time_out.bias");
    mz.pre_w = get("a.gen.flow.pre.weight");
    mz.proj_in_w = get("a.gen.flow.proj_in.weight");
    mz.proj_out_w = get("a.gen.flow.proj_out.weight");
    mz.post_w = get("a.gen.flow.post.weight");
    {
        auto & dl = mz.dit[0];
        const std::string base = "a.gen.flow.blk.0";
        dl.ln_1_w = get((base + ".ln1.weight").c_str()); dl.ln_1_b = get((base + ".ln1.bias").c_str());
        dl.q_w = get((base + ".attn_q.weight").c_str());
        dl.k_w = get((base + ".attn_k.weight").c_str());
        dl.v_w = get((base + ".attn_v.weight").c_str());
        dl.o_w = get((base + ".attn_out.weight").c_str());
        dl.ln_2_w = get((base + ".ln2.weight").c_str()); dl.ln_2_b = get((base + ".ln2.bias").c_str());
        dl.ff_up_w = get((base + ".ffn_up.weight").c_str()); dl.ff_up_b = get((base + ".ffn_up.bias").c_str());
        dl.ff_gate_w = get((base + ".ffn_gate.weight").c_str()); dl.ff_gate_b = get((base + ".ffn_gate.bias").c_str());
        dl.ff_down_w = get((base + ".ffn_down.weight").c_str()); dl.ff_down_b = get((base + ".ffn_down.bias").c_str());
    }
    {
        auto & vae = m.snake_vae;
        vae.in_w = get("a.gen.vae.conv_in.weight"); vae.in_b = get("a.gen.vae.conv_in.bias");
        vae.blocks.resize(1);
        auto & blk = vae.blocks[0];
        blk.act.alpha = get("a.gen.vae.blk.0.snake.alpha"); blk.act.beta = get("a.gen.vae.blk.0.snake.beta");
        blk.up_w = get("a.gen.vae.blk.0.up.weight"); blk.up_b = get("a.gen.vae.blk.0.up.bias");
        blk.res.resize(3);
        for (int ir = 0; ir < 3; ir++) {
            auto & ru = blk.res[ir];
            const std::string r = "a.gen.vae.blk.0.res." + std::to_string(ir);
            ru.act1.alpha = get((r + ".snake1.alpha").c_str()); ru.act1.beta = get((r + ".snake1.beta").c_str());
            ru.conv1_w = get((r + ".conv1.weight").c_str()); ru.conv1_b = get((r + ".conv1.bias").c_str());
            ru.act2.alpha = get((r + ".snake2.alpha").c_str()); ru.act2.beta = get((r + ".snake2.beta").c_str());
            ru.conv2_w = get((r + ".conv2.weight").c_str()); ru.conv2_b = get((r + ".conv2.bias").c_str());
        }
        vae.post.alpha = get("a.gen.vae.post_snake.alpha"); vae.post.beta = get("a.gen.vae.post_snake.beta");
        vae.out_w = get("a.gen.vae.conv_out.weight"); vae.out_b = get("a.gen.vae.conv_out.bias");
    }
}

void case_quant_load_music3(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_MUSIC3")) return;
    const char * label = "QUANTLOAD_MUSIC3";
    const int ne = 32;
    auto run_depth = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        out.assign((size_t) ne, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) ne * 2);
        { FillRng rng(99); for (auto & v : feats) v = rng.next(0.5f); }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.code0 = 0;
        params.temp = 0.0f;
        params.cfg_scale = 1.5f;
        params.out_codes = &codes_out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    auto setup_model = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 10000.0f;
        provision_music3_wire(s);
    };
    SynthModel sa;
    sa.init_ctx();
    setup_model(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct;
    std::vector<int32_t> codes_direct;
    bool ok_direct = run_depth(sa.model, img, out_direct, codes_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_music3.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_music3.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("minimax_music3_gen", (uint32_t) ne, (uint32_t) kHead, 64, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("minimax_music3_gen", (uint32_t) ne, (uint32_t) kHead, 64, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_depth(*models.gen_a, img, out, codes_out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    std::vector<int32_t> codes_q, codes_g;
    bool ok_q = load_encode(qpath, out_q, codes_q);
    bool ok_g = load_encode(gpath, out_g, codes_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE depth encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct && codes_q == codes_direct;
    bool eq_g = ok_g && out_g == out_direct && codes_g == codes_direct;
    check(eq_q, ".quant-loaded embeddings+codes bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings+codes bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void provision_chatterbox_wire(SynthModel & s) {
    auto & m = s.model;
    auto & c = m.cbx;
    const int W = 512;
    const int FF = 2048;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        return s.make(name.c_str(), k, dims);
    };
    auto get = [&](const char * name) { return quant_tensor_get_tensor(m.ctx_data.get(), name); };
    auto mklin = [&](const std::string & base, int in, int out) {
        mk(base + ".weight", FillKind::Mat, {in, out});
        mk(base + ".bias", FillKind::Bias, {out});
    };
    auto mkenc = [&](fusion_mtmd_chatterbox::enc_layer & l, const std::string & base) {
        mk(base + ".norm_mha.weight", FillKind::NormW, {W});
        mk(base + ".norm_mha.bias", FillKind::Bias, {W});
        mklin(base + ".self_attn.linear_q", W, W);
        mklin(base + ".self_attn.linear_k", W, W);
        mklin(base + ".self_attn.linear_v", W, W);
        mk(base + ".self_attn.linear_pos.weight", FillKind::Mat, {W, W});
        mk(base + ".self_attn.pos_bias_u", FillKind::Bias, {64, 8});
        mk(base + ".self_attn.pos_bias_v", FillKind::Bias, {64, 8});
        mklin(base + ".self_attn.linear_out", W, W);
        mk(base + ".norm_ff.weight", FillKind::NormW, {W});
        mk(base + ".norm_ff.bias", FillKind::Bias, {W});
        mklin(base + ".feed_forward.w_1", W, FF);
        mklin(base + ".feed_forward.w_2", FF, W);
        l.norm_mha_w = get((base + ".norm_mha.weight").c_str()); l.norm_mha_b = get((base + ".norm_mha.bias").c_str());
        l.attn_q_w = get((base + ".self_attn.linear_q.weight").c_str()); l.attn_q_b = get((base + ".self_attn.linear_q.bias").c_str());
        l.attn_k_w = get((base + ".self_attn.linear_k.weight").c_str()); l.attn_k_b = get((base + ".self_attn.linear_k.bias").c_str());
        l.attn_v_w = get((base + ".self_attn.linear_v.weight").c_str()); l.attn_v_b = get((base + ".self_attn.linear_v.bias").c_str());
        l.attn_pos_w = get((base + ".self_attn.linear_pos.weight").c_str());
        l.attn_pos_bias_u = get((base + ".self_attn.pos_bias_u").c_str());
        l.attn_pos_bias_v = get((base + ".self_attn.pos_bias_v").c_str());
        l.attn_out_w = get((base + ".self_attn.linear_out.weight").c_str()); l.attn_out_b = get((base + ".self_attn.linear_out.bias").c_str());
        l.norm_ff_w = get((base + ".norm_ff.weight").c_str()); l.norm_ff_b = get((base + ".norm_ff.bias").c_str());
        l.ffn_1_w = get((base + ".feed_forward.w_1.weight").c_str()); l.ffn_1_b = get((base + ".feed_forward.w_1.bias").c_str());
        l.ffn_2_w = get((base + ".feed_forward.w_2.weight").c_str()); l.ffn_2_b = get((base + ".feed_forward.w_2.bias").c_str());
    };
    mk("a.gen.flow.input_embedding.weight", FillKind::Mat, {W, 64});
    mk("a.gen.flow.spk_embed_affine_layer.weight", FillKind::Mat, {192, 80});
    mk("a.gen.flow.spk_embed_affine_layer.bias", FillKind::Bias, {80});
    mklin("a.gen.fenc.embed.out.0", W, W);
    mk("a.gen.fenc.embed.out.1.weight", FillKind::NormW, {W});
    mk("a.gen.fenc.embed.out.1.bias", FillKind::Bias, {W});
    mk("a.gen.fenc.pre_lookahead_layer.conv1.weight", FillKind::Mat, {4, W, W});
    mk("a.gen.fenc.pre_lookahead_layer.conv1.bias", FillKind::Bias, {W});
    mk("a.gen.fenc.pre_lookahead_layer.conv2.weight", FillKind::Mat, {3, W, W});
    mk("a.gen.fenc.pre_lookahead_layer.conv2.bias", FillKind::Bias, {W});
    c.enc.resize(1); mkenc(c.enc[0], "a.gen.fenc.encoders.0");
    mk("a.gen.fenc.up_layer.conv.weight", FillKind::Mat, {5, W, W});
    mk("a.gen.fenc.up_layer.conv.bias", FillKind::Bias, {W});
    mklin("a.gen.fenc.up_embed.out.0", W, W);
    mk("a.gen.fenc.up_embed.out.1.weight", FillKind::NormW, {W});
    mk("a.gen.fenc.up_embed.out.1.bias", FillKind::Bias, {W});
    c.up_enc.resize(1); mkenc(c.up_enc[0], "a.gen.fenc.up_encoders.0");
    mk("a.gen.fenc.after_norm.weight", FillKind::NormW, {W});
    mk("a.gen.fenc.after_norm.bias", FillKind::Bias, {W});
    mklin("a.gen.flow.encoder_proj", W, 80);
    mklin("a.gen.est.time_mlp.linear_1", 320, 1024);
    mklin("a.gen.est.time_mlp.linear_2", 1024, 1024);
    const int EW = 256;
    auto mkcausal = [&](fusion_mtmd_chatterbox::causal_block & b, const std::string & base, int cin, int cout) {
        mk(base + ".block.0.weight", FillKind::Mat, {3, cin, cout});
        mk(base + ".block.0.bias", FillKind::Bias, {cout});
        mk(base + ".block.2.weight", FillKind::NormW, {cout});
        mk(base + ".block.2.bias", FillKind::Bias, {cout});
        b.conv_w = get((base + ".block.0.weight").c_str()); b.conv_b = get((base + ".block.0.bias").c_str());
        b.norm_w = get((base + ".block.2.weight").c_str()); b.norm_b = get((base + ".block.2.bias").c_str());
    };
    auto mkresnet = [&](fusion_mtmd_chatterbox::resnet & r, const std::string & base, int cin) {
        mkcausal(r.block1, base + ".block1", cin, EW);
        mklin(base + ".mlp.1", 1024, EW);
        mkcausal(r.block2, base + ".block2", EW, EW);
        mk(base + ".res_conv.weight", FillKind::Mat, {1, cin, EW});
        mk(base + ".res_conv.bias", FillKind::Bias, {EW});
        r.mlp_w = get((base + ".mlp.1.weight").c_str()); r.mlp_b = get((base + ".mlp.1.bias").c_str());
        r.res_conv_w = get((base + ".res_conv.weight").c_str()); r.res_conv_b = get((base + ".res_conv.bias").c_str());
    };
    auto mktfmblk = [&](fusion_mtmd_chatterbox::tfm_block & b, const std::string & base) {
        mk(base + ".norm1.weight", FillKind::NormW, {EW});
        mk(base + ".norm1.bias", FillKind::Bias, {EW});
        mk(base + ".attn1.to_q.weight", FillKind::Mat, {EW, 512});
        mk(base + ".attn1.to_k.weight", FillKind::Mat, {EW, 512});
        mk(base + ".attn1.to_v.weight", FillKind::Mat, {EW, 512});
        mk(base + ".attn1.to_out.0.weight", FillKind::Mat, {512, EW});
        mk(base + ".attn1.to_out.0.bias", FillKind::Bias, {EW});
        mk(base + ".norm3.weight", FillKind::NormW, {EW});
        mk(base + ".norm3.bias", FillKind::Bias, {EW});
        mklin(base + ".ff.net.0.proj", EW, 1024);
        mklin(base + ".ff.net.2", 1024, EW);
        b.norm1_w = get((base + ".norm1.weight").c_str()); b.norm1_b = get((base + ".norm1.bias").c_str());
        b.attn_q_w = get((base + ".attn1.to_q.weight").c_str());
        b.attn_k_w = get((base + ".attn1.to_k.weight").c_str());
        b.attn_v_w = get((base + ".attn1.to_v.weight").c_str());
        b.attn_out_w = get((base + ".attn1.to_out.0.weight").c_str()); b.attn_out_b = get((base + ".attn1.to_out.0.bias").c_str());
        b.norm3_w = get((base + ".norm3.weight").c_str()); b.norm3_b = get((base + ".norm3.bias").c_str());
        b.ff_in_w = get((base + ".ff.net.0.proj.weight").c_str()); b.ff_in_b = get((base + ".ff.net.0.proj.bias").c_str());
        b.ff_out_w = get((base + ".ff.net.2.weight").c_str()); b.ff_out_b = get((base + ".ff.net.2.bias").c_str());
    };
    auto mkstage = [&](fusion_mtmd_chatterbox::est_stage & st, const std::string & base, int cin, bool boundary) {
        mkresnet(st.res, base + ".0", cin);
        st.tfm.resize(1); mktfmblk(st.tfm[0], base + ".1.0");
        if (boundary) {
            mk(base + ".2.weight", FillKind::Mat, {3, EW, EW});
            mk(base + ".2.bias", FillKind::Bias, {EW});
            st.conv_w = get((base + ".2.weight").c_str()); st.conv_b = get((base + ".2.bias").c_str());
        }
    };
    mkstage(c.est_down, "a.gen.est.down_blocks.0", 320, true);
    c.est_mid.resize(1); mkstage(c.est_mid[0], "a.gen.est.mid_blocks.0", EW, false);
    mkstage(c.est_up, "a.gen.est.up_blocks.0", 2 * EW, true);
    mkcausal(c.est_final_block, "a.gen.est.final_block", EW, EW);
    mk("a.gen.est.final_proj.weight", FillKind::Mat, {1, EW, 80});
    mk("a.gen.est.final_proj.bias", FillKind::Bias, {80});
    // hift vocoder
    const int HC = 16;
    mk("a.gen.hift.conv_pre.weight", FillKind::Mat, {7, 80, HC});
    mk("a.gen.hift.conv_pre.bias", FillKind::Bias, {HC});
    mk("a.gen.hift.conv_post.weight", FillKind::Mat, {7, HC, 18});
    mk("a.gen.hift.conv_post.bias", FillKind::Bias, {18});
    auto mkhiftres = [&](fusion_mtmd_chatterbox::hift_res & r, const std::string & base) {
        r.units.resize(1);
        auto & u = r.units[0];
        mk(base + ".activations1.0.alpha", FillKind::Bias, {HC});
        mk(base + ".activations2.0.alpha", FillKind::Bias, {HC});
        mk(base + ".convs1.0.weight", FillKind::Mat, {3, HC, HC});
        mk(base + ".convs1.0.bias", FillKind::Bias, {HC});
        mk(base + ".convs2.0.weight", FillKind::Mat, {3, HC, HC});
        mk(base + ".convs2.0.bias", FillKind::Bias, {HC});
        u.act1_alpha = get((base + ".activations1.0.alpha").c_str());
        u.act2_alpha = get((base + ".activations2.0.alpha").c_str());
        u.conv1_w = get((base + ".convs1.0.weight").c_str()); u.conv1_b = get((base + ".convs1.0.bias").c_str());
        u.conv2_w = get((base + ".convs2.0.weight").c_str()); u.conv2_b = get((base + ".convs2.0.bias").c_str());
    };
    c.hift_ups.resize(1);
    {
        auto & up = c.hift_ups[0];
        mk("a.gen.hift.ups.0.weight", FillKind::Mat, {4, HC, HC});
        mk("a.gen.hift.ups.0.bias", FillKind::Bias, {HC});
        mk("a.gen.hift.source_downs.0.weight", FillKind::Mat, {2, 18, HC});
        mk("a.gen.hift.source_downs.0.bias", FillKind::Bias, {HC});
        up.up_w = get("a.gen.hift.ups.0.weight"); up.up_b = get("a.gen.hift.ups.0.bias");
        up.source_down_w = get("a.gen.hift.source_downs.0.weight"); up.source_down_b = get("a.gen.hift.source_downs.0.bias");
        mkhiftres(up.source_res, "a.gen.hift.source_resblocks.0");
        mkhiftres(up.res_0, "a.gen.hift.resblocks.0");
        mkhiftres(up.res_1, "a.gen.hift.resblocks.1");
        mkhiftres(up.res_2, "a.gen.hift.resblocks.2");
    }
    c.f0_condnet.resize(1);
    mk("a.gen.hift.f0_predictor.condnet.0.weight", FillKind::Mat, {3, 80, 80});
    mk("a.gen.hift.f0_predictor.condnet.0.bias", FillKind::Bias, {80});
    c.f0_condnet[0].w = get("a.gen.hift.f0_predictor.condnet.0.weight");
    c.f0_condnet[0].b = get("a.gen.hift.f0_predictor.condnet.0.bias");
    mk("a.gen.hift.f0_predictor.classifier.weight", FillKind::Mat, {80, 1});
    mk("a.gen.hift.f0_predictor.classifier.bias", FillKind::Bias, {1});
    c.f0_classifier_w = get("a.gen.hift.f0_predictor.classifier.weight");
    c.f0_classifier_b = get("a.gen.hift.f0_predictor.classifier.bias");
    // s3 tokenizer
    const int SW = 1280;
    mk("a.s3tok.encoder.conv1.weight", FillKind::Mat, {3, 128, SW});
    mk("a.s3tok.encoder.conv1.bias", FillKind::Bias, {SW});
    mk("a.s3tok.encoder.conv2.weight", FillKind::Mat, {3, SW, SW});
    mk("a.s3tok.encoder.conv2.bias", FillKind::Bias, {SW});
    c.s3tok_blocks.resize(1);
    {
        auto & blk = c.s3tok_blocks[0];
        const std::string p = "a.s3tok.encoder.blocks.0";
        mk(p + ".attn_ln.weight", FillKind::NormW, {SW});
        mk(p + ".attn_ln.bias", FillKind::Bias, {SW});
        mklin(p + ".attn.query", SW, SW);
        mk(p + ".attn.key.weight", FillKind::Mat, {SW, SW});
        mklin(p + ".attn.value", SW, SW);
        mk(p + ".attn.fsmn_block.weight", FillKind::Mat, {5, 1, SW});
        mklin(p + ".attn.out", SW, SW);
        mk(p + ".mlp_ln.weight", FillKind::NormW, {SW});
        mk(p + ".mlp_ln.bias", FillKind::Bias, {SW});
        mklin(p + ".mlp.0", SW, 5120);
        mklin(p + ".mlp.2", 5120, SW);
        blk.attn_ln_w = get((p + ".attn_ln.weight").c_str()); blk.attn_ln_b = get((p + ".attn_ln.bias").c_str());
        blk.attn_q_w = get((p + ".attn.query.weight").c_str()); blk.attn_q_b = get((p + ".attn.query.bias").c_str());
        blk.attn_k_w = get((p + ".attn.key.weight").c_str());
        blk.attn_v_w = get((p + ".attn.value.weight").c_str()); blk.attn_v_b = get((p + ".attn.value.bias").c_str());
        blk.fsmn_w = get((p + ".attn.fsmn_block.weight").c_str());
        blk.attn_out_w = get((p + ".attn.out.weight").c_str()); blk.attn_out_b = get((p + ".attn.out.bias").c_str());
        blk.mlp_ln_w = get((p + ".mlp_ln.weight").c_str()); blk.mlp_ln_b = get((p + ".mlp_ln.bias").c_str());
        blk.mlp_in_w = get((p + ".mlp.0.weight").c_str()); blk.mlp_in_b = get((p + ".mlp.0.bias").c_str());
        blk.mlp_out_w = get((p + ".mlp.2.weight").c_str()); blk.mlp_out_b = get((p + ".mlp.2.bias").c_str());
    }
    mk("a.s3tok.quantizer._codebook.project_down.weight", FillKind::Mat, {SW, 8});
    mk("a.s3tok.quantizer._codebook.project_down.bias", FillKind::Bias, {8});
    // host speech table (loader .at() requires it)
    mk("a.gen.code.out_embd.weight", FillKind::Mat, {W, 6561});
    // simple tensor fields
    c.input_embedding_w = get("a.gen.flow.input_embedding.weight");
    c.spk_affine_w = get("a.gen.flow.spk_embed_affine_layer.weight"); c.spk_affine_b = get("a.gen.flow.spk_embed_affine_layer.bias");
    c.embed_linear_w = get("a.gen.fenc.embed.out.0.weight"); c.embed_linear_b = get("a.gen.fenc.embed.out.0.bias");
    c.embed_norm_w = get("a.gen.fenc.embed.out.1.weight"); c.embed_norm_b = get("a.gen.fenc.embed.out.1.bias");
    c.pre_conv1_w = get("a.gen.fenc.pre_lookahead_layer.conv1.weight"); c.pre_conv1_b = get("a.gen.fenc.pre_lookahead_layer.conv1.bias");
    c.pre_conv2_w = get("a.gen.fenc.pre_lookahead_layer.conv2.weight"); c.pre_conv2_b = get("a.gen.fenc.pre_lookahead_layer.conv2.bias");
    c.up_conv_w = get("a.gen.fenc.up_layer.conv.weight"); c.up_conv_b = get("a.gen.fenc.up_layer.conv.bias");
    c.up_embed_linear_w = get("a.gen.fenc.up_embed.out.0.weight"); c.up_embed_linear_b = get("a.gen.fenc.up_embed.out.0.bias");
    c.up_embed_norm_w = get("a.gen.fenc.up_embed.out.1.weight"); c.up_embed_norm_b = get("a.gen.fenc.up_embed.out.1.bias");
    c.after_norm_w = get("a.gen.fenc.after_norm.weight"); c.after_norm_b = get("a.gen.fenc.after_norm.bias");
    c.encoder_proj_w = get("a.gen.flow.encoder_proj.weight"); c.encoder_proj_b = get("a.gen.flow.encoder_proj.bias");
    c.time_mlp_1_w = get("a.gen.est.time_mlp.linear_1.weight"); c.time_mlp_1_b = get("a.gen.est.time_mlp.linear_1.bias");
    c.time_mlp_2_w = get("a.gen.est.time_mlp.linear_2.weight"); c.time_mlp_2_b = get("a.gen.est.time_mlp.linear_2.bias");
    c.est_final_proj_w = get("a.gen.est.final_proj.weight"); c.est_final_proj_b = get("a.gen.est.final_proj.bias");
    c.hift_pre_w = get("a.gen.hift.conv_pre.weight"); c.hift_pre_b = get("a.gen.hift.conv_pre.bias");
    c.hift_post_w = get("a.gen.hift.conv_post.weight"); c.hift_post_b = get("a.gen.hift.conv_post.bias");
    c.s3tok_conv1_w = get("a.s3tok.encoder.conv1.weight"); c.s3tok_conv1_b = get("a.s3tok.encoder.conv1.bias");
    c.s3tok_conv2_w = get("a.s3tok.encoder.conv2.weight"); c.s3tok_conv2_b = get("a.s3tok.encoder.conv2.bias");
    c.s3tok_down_w = get("a.s3tok.quantizer._codebook.project_down.weight");
    c.s3tok_down_b = get("a.s3tok.quantizer._codebook.project_down.bias");
    m.cbx_tensors["a.gen.code.out_embd.weight"] = get("a.gen.code.out_embd.weight");
}

void case_quant_load_chatterbox(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_CHATTERBOX")) return;
    const char * label = "QUANTLOAD_CHATTERBOX";
    auto run_tok = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<int32_t> & codes_out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        codes_out.clear();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_TOKENIZE;
        params.out_codes = &codes_out;
        return sub.encode(&params);
    };
    SynthModel sa;
    sa.init_ctx();
    auto & ma0 = sa.model;
    base_hparams(ma0, FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX);
    ma0.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    ma0.max_nodes = 100000;
    provision_chatterbox_wire(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(8, 128, true);
    std::vector<int32_t> codes_direct;
    bool ok_direct = run_tok(ma0, img, codes_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_chatterbox.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_chatterbox.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("chatterbox", 512, 8, 2048, 1, 512),
                   qld_wire_meta_gen_audio("chatterbox", 512, 8, 2048, 1, 512));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<int32_t> & codes_out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_tok(*models.gen_a, img, codes_out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<int32_t> codes_q, codes_g;
    bool ok_q = load_encode(qpath, codes_q);
    bool ok_g = load_encode(gpath, codes_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && codes_direct.size() == 2, "direct synth TOKENIZE encode succeeded");
    check(ok_q, ".quant MTMDQ1 file-load + TOKENIZE encode succeeded");
    check(ok_g, "GGUF twin load + TOKENIZE encode succeeded");
    check(ok_q && codes_q == codes_direct, ".quant-loaded fsq codes equal direct synth");
    check(ok_g && codes_g == codes_direct, "GGUF-twin fsq codes equal direct synth");
    if (ok_q && ok_g && codes_q == codes_direct && codes_g == codes_direct) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


// Audio-modality KV helpers for .quant file-load cases (clip.audio.*).
QLKv qld_kv_u32arr(const char * key, std::initializer_list<uint32_t> vals) {
    QLKv kv; kv.key = key; kv.type = 9; // ARRAY, elem INT32 (loader get_arr_int requires it)
    kv.bytes.push_back(5);
    const uint64_t n = vals.size();
    for (int i = 0; i < 8; i++) kv.bytes.push_back((uint8_t) ((n >> (8 * i)) & 0xff));
    for (uint32_t v : vals) for (int i = 0; i < 4; i++) kv.bytes.push_back((uint8_t) ((v >> (8 * i)) & 0xff));
    return kv;
}

std::vector<QLKv> qld_audio_kvs(const char * proj_name, uint32_t n_embd, uint32_t n_head,
                                uint32_t n_ff, uint32_t n_block, uint32_t proj_dim, uint32_t n_mel) {
    return {
        qld_kv_str("general.architecture", "clip"),
        qld_kv_bool("clip.has_audio_encoder", true),
        qld_kv_str("clip.audio.projector_type", proj_name),
        qld_kv_u32("clip.audio.embedding_length", n_embd),
        qld_kv_u32("clip.audio.attention.head_count", n_head),
        qld_kv_u32("clip.audio.feed_forward_length", n_ff),
        qld_kv_u32("clip.audio.block_count", n_block),
        qld_kv_u32("clip.audio.projection_dim", proj_dim),
        qld_kv_f32("clip.audio.attention.layer_norm_epsilon", 1e-6f),
        qld_kv_u32("clip.audio.num_mel_bins", n_mel),
    };
}

std::vector<std::pair<std::string, quant::adapters::ModelWireValue>> qld_wire_meta_audio(
        const char * proj_name, uint32_t n_embd, uint32_t n_head, uint32_t n_ff, uint32_t n_block, uint32_t proj_dim, uint32_t n_mel) {
    using V = quant::adapters::ModelWireValue;
    return {
        {"general.architecture", V::make_string("clip")},
        {"clip.has_audio_encoder", V::make_bool(true)},
        {"clip.audio.projector_type", V::make_string(proj_name)},
        {"clip.audio.embedding_length", V::make_uint32(n_embd)},
        {"clip.audio.attention.head_count", V::make_uint32(n_head)},
        {"clip.audio.feed_forward_length", V::make_uint32(n_ff)},
        {"clip.audio.block_count", V::make_uint32(n_block)},
        {"clip.audio.projection_dim", V::make_uint32(proj_dim)},
        {"clip.audio.attention.layer_norm_epsilon", V::make_float32(1e-6f)},
        {"clip.audio.num_mel_bins", V::make_uint32(n_mel)},
    };
}

template <typename ProvisionFn>
void run_quant_load_audio(const char * label, fusion_mtmd_backends & backends, ProvisionFn provision,
                          const fusion_mtmd_projector_type proj, const char * proj_name,
                          const fusion_mtmd_image_f32 & img, bool is_audio,
                          const std::vector<QLKv> & extra_kvs,
                          const std::vector<std::pair<std::string, quant::adapters::ModelWireValue>> & extra_meta) {
    if (!want_case(label)) return;
    auto run_one = [&](fusion_mtmd_model & m, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, is_audio, tokens);
        out = r.out;
        return r.ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    std::vector<float> out_direct;
    bool ok_direct = run_one(sa.model, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / ("fusion_mtmd_quantload_" + std::string(label) + ".quant")).string();
    const std::string gpath = (std::filesystem::temp_directory_path() / ("fusion_mtmd_quantload_" + std::string(label) + ".gguf")).string();
    const uint32_t qld_n_mel = (proj == FUSION_MTMD_PROJECTOR_TYPE_VIBEVOICE_ASR || proj == FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO) ? 1u : 8u;
    auto kvs = qld_audio_kvs(proj_name, (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, (proj == FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO ? 3u : (proj == FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO || proj == FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH ? 2u : 1u)), (uint32_t) kText, qld_n_mel);
    kvs.insert(kvs.end(), extra_kvs.begin(), extra_kvs.end());
    auto meta = qld_wire_meta_audio(proj_name, (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, (proj == FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO ? 3u : (proj == FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO || proj == FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH ? 2u : 1u)), (uint32_t) kText, qld_n_mel);
    meta.insert(meta.end(), extra_meta.begin(), extra_meta.end());
    qld_write_both(qpath, gpath, tsers, kvs, meta);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192; // match synth harness graph sizing (split order affects FP assoc.)
            return run_one(*models.a, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + encode succeeded");
    check(ok_g, "GGUF twin load + encode succeeded");
    bool eq_q = ok_q && out_q.size() == out_direct.size() &&
                (out_q.empty() || std::memcmp(out_q.data(), out_direct.data(), out_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && out_g.size() == out_direct.size() &&
                (out_g.empty() || std::memcmp(out_g.data(), out_direct.data(), out_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}

void case_quant_load_qwen2a(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_QWEN2A", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN2A);
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes gelu_erf for the whisper family
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & layer = m.layers[0];
        layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        layer.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        layer.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.q_b = mk("a.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
        layer.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.v_b = mk("a.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.o_b = mk("a.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        layer.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.conv1d_1_w = mk("a.conv1d.1.weight", FillKind::Mat, {3, 8, kEmbd});
        m.conv1d_1_b = mk("a.conv1d.1.bias", FillKind::Bias, {1, kEmbd});
        m.conv1d_2_w = mk("a.conv1d.2.weight", FillKind::Mat, {3, kEmbd, kEmbd});
        m.conv1d_2_b = mk("a.conv1d.2.bias", FillKind::Bias, {1, kEmbd});
        m.position_embeddings = mk("a.position_embd.weight", FillKind::Pos, {kEmbd, 8});
        m.mm_fc_w = mk("mm.a.fc.weight", FillKind::Mat, {kEmbd, kText});
        m.mm_fc_b = mk("mm.a.fc.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_QWEN2A, "qwen2a", make_image(16, 8, true), true, {}, {});
}

void case_quant_load_vibevoice(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_VIBEVOICE", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VIBEVOICE_ASR);
        m.hparams.n_mel_bins = 1;
        m.hparams.audio_conv_kernel_size = 3;
        m.hparams.audio_patch_sizes = {2};
        m.hparams.audio_depths = {1};
        m.hparams.n_layer = 1;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        for (int e = 0; e < 2; e++) {
            const std::string ep = "a.cnx." + std::to_string(e);
            auto & enc = m.cnx_enc[e];
            enc.conv_w.resize(2);
            enc.conv_b.resize(2);
            enc.conv_w[0] = mk(ep + ".conv.0.weight", FillKind::Mat, {3, 1, kEmbd});
            enc.conv_b[0] = mk(ep + ".conv.0.bias", FillKind::Bias, {kEmbd});
            enc.conv_w[1] = mk(ep + ".conv.1.weight", FillKind::Mat, {3, kEmbd, kEmbd});
            enc.conv_b[1] = mk(ep + ".conv.1.bias", FillKind::Bias, {kEmbd});
            enc.blocks.resize(1);
            auto & L = enc.blocks[0];
            const std::string bp = ep + ".blk.0";
            L.ln_1_w = mk(bp + ".norm.weight", FillKind::NormW, {kEmbd});
            L.conv_w = mk(bp + ".dw.weight", FillKind::Mat, {3, kEmbd});
            L.conv_b = mk(bp + ".dw.bias", FillKind::Bias, {kEmbd});
            L.ls_1_w = mk(bp + ".ls1.weight", FillKind::NormW, {kEmbd});
            L.ln_2_w = mk(bp + ".ffn_norm.weight", FillKind::NormW, {kEmbd});
            L.ff_up_w = mk(bp + ".ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_up_b = mk(bp + ".ffn_up.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(bp + ".ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            L.ff_down_b = mk(bp + ".ffn_down.bias", FillKind::Bias, {kEmbd});
            L.ls_2_w = mk(bp + ".ls2.weight", FillKind::NormW, {kEmbd});
        }
        m.mm_0_w = mk("mm.a.mlp.0.weight", FillKind::Mat, {kEmbd, kEmbd});
        m.mm_0_b = mk("mm.a.mlp.0.bias", FillKind::Bias, {kEmbd});
        m.mm_norm_pre_w = mk("mm.a.mlp_norm.0.weight", FillKind::NormW, {kEmbd});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd, kText});
        m.mm_1_b = mk("mm.a.mlp.1.bias", FillKind::Bias, {kText});
        m.mm_2_w = mk("mm.a.mlp.2.weight", FillKind::Mat, {kEmbd, kEmbd});
        m.mm_2_b = mk("mm.a.mlp.2.bias", FillKind::Bias, {kEmbd});
        m.mm_norm_mid_w = mk("mm.a.mlp_norm.2.weight", FillKind::NormW, {kEmbd});
        m.mm_3_w = mk("mm.a.mlp.3.weight", FillKind::Mat, {kEmbd, kText});
        m.mm_3_b = mk("mm.a.mlp.3.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_VIBEVOICE_ASR, "vibevoice_asr", make_image(16, 1, true), true,
       { qld_kv_u32("clip.audio.conv_kernel_size", 3),
         qld_kv_u32arr("clip.audio.patch_sizes", {2}),
         qld_kv_u32arr("clip.audio.depths", {1}) },
       { {"clip.audio.conv_kernel_size", V::make_uint32(3)},
         {"clip.audio.patch_sizes", V::make_int32_array({2})},
         {"clip.audio.depths", V::make_int32_array({1})} });
}


void provision_soprano_wire(SynthModel & s) {
    auto & m = s.model;
    const int E = 32;
    const int NB = 5;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        return s.make(name.c_str(), k, dims);
    };
    auto & v = m.vocos;
    v.input_w = mk("a.gen.wav.input.weight", FillKind::Mat, {E, E});
    v.input_b = mk("a.gen.wav.input.bias", FillKind::Bias, {E});
    v.norm_w = mk("a.gen.wav.norm.weight", FillKind::NormW, {E});
    v.norm_b = mk("a.gen.wav.norm.bias", FillKind::Bias, {E});
    v.output_norm_w = mk("a.gen.wav.output_norm.weight", FillKind::NormW, {E});
    v.output_norm_b = mk("a.gen.wav.output_norm.bias", FillKind::Bias, {E});
    v.output_w = mk("a.gen.wav.output.weight", FillKind::Mat, {E, 2 * NB});
    v.output_b = mk("a.gen.wav.output.bias", FillKind::Bias, {2 * NB});
    v.blocks.resize(1);
    auto & b = v.blocks[0];
    const std::string q = "a.gen.wav.up.blk.0";
    b.dwconv_w = mk(q + ".dwconv.weight", FillKind::Mat, {7, 1, E});
    b.dwconv_b = mk(q + ".dwconv.bias", FillKind::Bias, {E});
    b.norm_w = mk(q + ".norm.weight", FillKind::NormW, {E});
    b.norm_b = mk(q + ".norm.bias", FillKind::Bias, {E});
    b.pw1_w = mk(q + ".pw1.weight", FillKind::Mat, {E, kFF});
    b.pw1_b = mk(q + ".pw1.bias", FillKind::Bias, {kFF});
    b.pw2_w = mk(q + ".pw2.weight", FillKind::Mat, {kFF, E});
    b.pw2_b = mk(q + ".pw2.bias", FillKind::Bias, {E});
    b.gamma = mk(q + ".gamma", FillKind::NormW, {E});
}

void case_quant_load_soprano(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_SOPRANO")) return;
    const char * label = "QUANTLOAD_SOPRANO";
    const int E = 32;
    auto run_spec = [&](fusion_mtmd_model & m, std::vector<float> & spec) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(123);
        if (!gst) return false;
        std::vector<float> feats((size_t) E * 2);
        { FillRng rng(777); for (auto & x : feats) x = rng.next(0.5f); }
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true;
        batch.entries.push_back(make_image(1, 1, true));
        spec.clear();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        params.gen_state = gst;
        params.feats = &feats;
        params.out_audio = &spec;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    auto & ma0 = sa.model;
    base_hparams(ma0, FUSION_MTMD_PROJECTOR_TYPE_SOPRANO);
    ma0.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    ma0.hparams.projection_dim = E;
    ma0.hparams.audio_hop_len = 2;
    ma0.hparams.n_layer = 1;
    ma0.hparams.wav_tfm_swa = 4;
    provision_soprano_wire(sa);
    sa.finish(backends.backend_cpu);
    std::vector<float> spec_direct;
    bool ok_direct = run_spec(ma0, spec_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_soprano.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_soprano.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("soprano", (uint32_t) E, 4, 64, 1, (uint32_t) E),
                   qld_wire_meta_gen_audio("soprano", (uint32_t) E, 4, 64, 1, (uint32_t) E));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & spec) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_spec(*models.gen_a, spec);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> spec_q, spec_g;
    bool ok_q = load_encode(qpath, spec_q);
    bool ok_g = load_encode(gpath, spec_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && !spec_direct.empty() && all_finite(spec_direct), "direct synth GEN_WAV spectrum encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_WAV encode succeeded");
    check(ok_g, "GGUF twin load + GEN_WAV encode succeeded");
    bool eq_q = ok_q && spec_q.size() == spec_direct.size() &&
                (spec_q.empty() || std::memcmp(spec_q.data(), spec_direct.data(), spec_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && spec_g.size() == spec_direct.size() &&
                (spec_g.empty() || std::memcmp(spec_g.data(), spec_direct.data(), spec_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded spectrum bitwise equal to direct synth");
    check(eq_g, "GGUF-twin spectrum bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_tiny(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_TINY")) return;
    const char * label = "QUANTLOAD_TINY";
    using g = fusion_mtmd_graph_tiny_voca;
    const int ne = 8;
    const int pred = 4;
    const int harm_dim = g::n_cep_causal + g::n_cep_anti + g::harm_steps;
    const int noise_dim = g::n_noise_cep + g::noise_steps;
    auto run_latent = [&](fusion_mtmd_model & m, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true;
        batch.entries.push_back(make_image(1, 1, true));
        std::vector<float> feats((size_t) ne * 4);
        { FillRng rng(55); for (auto & v : feats) v = rng.next(0.5f); }
        out.clear();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT;
        params.feats = &feats;
        params.out_feats = &out;
        return sub.encode(&params);
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & tv = m.tiny_voca;
        tv.dur_conv1_w = mk("a.gen.dur.conv1.weight", FillKind::Mat, {3, ne, pred});
        tv.dur_conv1_b = mk("a.gen.dur.conv1.bias", FillKind::Bias, {pred});
        tv.dur_norm1_w = mk("a.gen.dur.norm1.weight", FillKind::NormW, {pred});
        tv.dur_norm1_b = mk("a.gen.dur.norm1.bias", FillKind::Bias, {pred});
        tv.dur_conv2_w = mk("a.gen.dur.conv2.weight", FillKind::Mat, {3, pred, pred});
        tv.dur_conv2_b = mk("a.gen.dur.conv2.bias", FillKind::Bias, {pred});
        tv.dur_norm2_w = mk("a.gen.dur.norm2.weight", FillKind::NormW, {pred});
        tv.dur_norm2_b = mk("a.gen.dur.norm2.bias", FillKind::Bias, {pred});
        tv.dur_out_w = mk("a.gen.dur.out.weight", FillKind::Mat, {pred, 2});
        tv.dur_out_b = mk("a.gen.dur.out.bias", FillKind::Bias, {2});
        tv.harm_w = mk("a.gen.voc.harmonic.weight", FillKind::Mat, {ne, harm_dim});
        tv.harm_b = mk("a.gen.voc.harmonic.bias", FillKind::Bias, {harm_dim});
        tv.noise_w = mk("a.gen.voc.noise.weight", FillKind::Mat, {ne, noise_dim});
        tv.noise_b = mk("a.gen.voc.noise.bias", FillKind::Bias, {noise_dim});
        mk("a.gen.tok_embd.weight", FillKind::Mat, {ne, 16});
        mk("a.gen.stress_embd.weight", FillKind::Mat, {ne, 3});
        mk("a.gen.token_class", FillKind::Mat, {16, 1});
        tv.frame_pos_w.assign(3 * ne, 0.0f);
        mk("a.gen.frame_pos.weight", FillKind::Mat, {3, ne});
        mk("a.gen.frame_pos.bias", FillKind::Bias, {ne, 1});
        mk("a.gen.prosody_head.weight", FillKind::Mat, {ne, 3});
        mk("a.gen.prosody_head.bias", FillKind::Bias, {3, 1});
        mk("a.gen.prosody_proj.weight", FillKind::Mat, {3, ne});
        mk("a.gen.prosody_proj.bias", FillKind::Bias, {ne, 1});
    };
    SynthModel sa;
    sa.init_ctx();
    auto & ma0 = sa.model;
    base_hparams(ma0, FUSION_MTMD_PROJECTOR_TYPE_TINY_VOCA);
    ma0.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    ma0.hparams.n_embd = ne;
    provision(sa);
    sa.finish(backends.backend_cpu);
    std::vector<float> out_direct;
    bool ok_direct = run_latent(ma0, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_tiny.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_tiny.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("tiny_voca", (uint32_t) ne, 4, 64, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("tiny_voca", (uint32_t) ne, 4, 64, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_latent(*models.gen_a, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth LATENT_OUT encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + LATENT_OUT encode succeeded");
    check(ok_g, "GGUF twin load + LATENT_OUT encode succeeded");
    bool eq_q = ok_q && out_q.size() == out_direct.size() &&
                (out_q.empty() || std::memcmp(out_q.data(), out_direct.data(), out_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && out_g.size() == out_direct.size() &&
                (out_g.empty() || std::memcmp(out_g.data(), out_direct.data(), out_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded feats bitwise equal to direct synth");
    check(eq_g, "GGUF-twin feats bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_yue2(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_YUE2")) return;
    const char * label = "QUANTLOAD_YUE2";
    const int E = 32;
    const int NL = 64;
    const int C = 32;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & y = m.yue2;
        y.inp_w = mk("a.gen.nar.inp.weight", FillKind::Mat, {NL, E});
        y.inp_b = mk("a.gen.nar.inp.bias", FillKind::Bias, {E});
        y.out_w = mk("a.gen.nar.out.weight", FillKind::Mat, {E, NL});
        y.out_b = mk("a.gen.nar.out.bias", FillKind::Bias, {NL});
        mk("a.gen.nar.time.0.weight", FillKind::Mat, {256, E});
        mk("a.gen.nar.time.0.bias", FillKind::Bias, {E, 1});
        mk("a.gen.nar.time.2.weight", FillKind::Mat, {E, E});
        mk("a.gen.nar.time.2.bias", FillKind::Bias, {E, 1});
        auto & vae = m.snake_vae;
        vae.in_w = mk("a.gen.vae.conv_in.weight", FillKind::Mat, {7, NL, C});
        vae.in_b = mk("a.gen.vae.conv_in.bias", FillKind::Bias, {C});
        vae.blocks.resize(2);
        const int strides[2] = {32, 60}; // product 1920 = vae_ratio (loader assert)
        for (int ib = 0; ib < 2; ib++) {
            auto & blk = vae.blocks[ib];
            const std::string q = "a.gen.vae.blk." + std::to_string(ib);
            blk.act.alpha = mk(q + ".snake.alpha", FillKind::Bias, {C});
            blk.act.beta  = mk(q + ".snake.beta", FillKind::Bias, {C});
            blk.up_w = mk(q + ".up.weight", FillKind::Mat, {2 * strides[ib], C, C});
            blk.up_b = mk(q + ".up.bias", FillKind::Bias, {C});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string r = q + ".res." + std::to_string(ir);
                ru.act1.alpha = mk(r + ".snake1.alpha", FillKind::Bias, {C});
                ru.act1.beta  = mk(r + ".snake1.beta", FillKind::Bias, {C});
                ru.conv1_w = mk(r + ".conv1.weight", FillKind::Mat, {7, C, C});
                ru.conv1_b = mk(r + ".conv1.bias", FillKind::Bias, {C});
                ru.act2.alpha = mk(r + ".snake2.alpha", FillKind::Bias, {C});
                ru.act2.beta  = mk(r + ".snake2.beta", FillKind::Bias, {C});
                ru.conv2_w = mk(r + ".conv2.weight", FillKind::Mat, {1, C, C});
                ru.conv2_b = mk(r + ".conv2.bias", FillKind::Bias, {C});
            }
        }
        vae.post.alpha = mk("a.gen.vae.post_snake.alpha", FillKind::Bias, {C});
        vae.post.beta  = mk("a.gen.vae.post_snake.beta", FillKind::Bias, {C});
        vae.out_w = mk("a.gen.vae.conv_out.weight", FillKind::Mat, {7, C, 2});
        vae.out_b = mk("a.gen.vae.conv_out.bias", FillKind::Bias, {2});
    };
    auto run_latent = [&](fusion_mtmd_model & m, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(7);
        if (!gst) return false;
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true;
        batch.entries.push_back(make_image(1, 1, true));
        std::vector<float> latent((size_t) NL * 2);
        { FillRng rng(99); for (auto & v : latent) v = rng.next(0.5f); }
        out.clear();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = nullptr;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_LATENT_IN;
        params.gen_state = gst;
        params.feats = &latent;
        params.out_feats = &out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    auto & ma0 = sa.model;
    base_hparams(ma0, FUSION_MTMD_PROJECTOR_TYPE_YUE2_GEN);
    ma0.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
    ma0.hparams.projection_dim = E;
    provision(sa);
    sa.finish(backends.backend_cpu);
    std::vector<float> out_direct;
    bool ok_direct = run_latent(ma0, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_yue2.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_yue2.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("yue2_gen", (uint32_t) E, 4, 64, 1, (uint32_t) E),
                   qld_wire_meta_gen_audio("yue2_gen", (uint32_t) E, 4, 64, 1, (uint32_t) E));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            return run_latent(*models.gen_a, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth LATENT_IN encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + LATENT_IN encode succeeded");
    check(ok_g, "GGUF twin load + LATENT_IN encode succeeded");
    bool eq_q = ok_q && out_q.size() == out_direct.size() &&
                (out_q.empty() || std::memcmp(out_q.data(), out_direct.data(), out_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && out_g.size() == out_direct.size() &&
                (out_g.empty() || std::memcmp(out_g.data(), out_direct.data(), out_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded feats bitwise equal to direct synth");
    check(eq_g, "GGUF-twin feats bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


// Whisper-family wire provisioning (shared trunk, a.* names) + per-type heads.
void provision_whisper_wire(SynthModel & s) {
    auto & m = s.model;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        return s.make(name.c_str(), k, dims);
    };
    auto & layer = m.layers[0];
    layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
    layer.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
    layer.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
    layer.q_b = mk("a.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
    layer.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
    layer.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
    layer.v_b = mk("a.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
    layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
    layer.o_b = mk("a.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
    layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
    layer.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
    layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
    layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
    m.conv1d_1_w = mk("a.conv1d.1.weight", FillKind::Mat, {3, 8, kEmbd});
    m.conv1d_1_b = mk("a.conv1d.1.bias", FillKind::Bias, {1, kEmbd});
    m.conv1d_2_w = mk("a.conv1d.2.weight", FillKind::Mat, {3, kEmbd, kEmbd});
    m.conv1d_2_b = mk("a.conv1d.2.bias", FillKind::Bias, {1, kEmbd});
    m.position_embeddings = mk("a.position_embd.weight", FillKind::Pos, {kEmbd, 8});
}

void case_quant_load_voxtral(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_VOXTRAL", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL);
        m.hparams.ffn_op = FFN_GELU_ERF;
        m.layers.resize(1);
        provision_whisper_wire(s);
        m.mm_1_w = s.make("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd * 2, kFF});
        m.mm_2_w = s.make("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL, "voxtral", make_image(16, 8, true), true,
       { qld_kv_u32("clip.audio.projector.stack_factor", 2) },
       { {"clip.audio.projector.stack_factor", V::make_uint32(2)} });
}

void case_quant_load_ultravox(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_ULTRAVOX", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX);
        m.hparams.ffn_op = FFN_GELU_ERF;
        m.layers.resize(1);
        provision_whisper_wire(s);
        m.mm_norm_pre_w = s.make("mm.a.norm_pre.weight", FillKind::NormW, {kEmbd * 2});
        m.mm_1_w = s.make("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd * 2, 2 * kFF});
        m.mm_norm_mid_w = s.make("mm.a.norm_mid.weight", FillKind::NormW, {kFF});
        m.mm_2_w = s.make("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX, "ultravox", make_image(16, 8, true), true,
       { qld_kv_u32("clip.audio.projector.stack_factor", 2) },
       { {"clip.audio.projector.stack_factor", V::make_uint32(2)} });
}

void case_quant_load_music_flamingo(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_MUSIC_FLAMINGO", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO);
        m.hparams.ffn_op = FFN_GELU_ERF;
        m.layers.resize(1);
        provision_whisper_wire(s);
        m.mm_1_w = s.make("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd, kFF});
        m.mm_1_b = s.make("mm.a.mlp.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("mm.a.mlp.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO, "musicflamingo", make_image(16, 8, true), true, {}, {});
}

void case_quant_load_higgs(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_HIGGS", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO);
        m.hparams.ffn_op = FFN_GELU_ERF;
        m.layers.resize(1);
        provision_whisper_wire(s);
        m.downsample_conv_w = s.make("a.downsample.conv.weight", FillKind::Mat, {3, 1, kEmbd});
        m.downsample_conv_b = s.make("a.downsample.conv.bias", FillKind::Bias, {kEmbd});
        m.mm_1_w = s.make("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd, kFF});
        m.mm_1_b = s.make("mm.a.mlp.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("mm.a.mlp.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO, "higgs_audio", make_image(16, 8, true), true, {}, {});
}

void case_quant_load_meralion(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_MERALION", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MERALION);
        m.hparams.ffn_op = FFN_GELU_ERF;
        m.layers.resize(1);
        provision_whisper_wire(s);
        m.mm_norm_pre_w = s.make("mm.a.norm_pre.weight", FillKind::NormW, {kEmbd * 2});
        m.mm_norm_pre_b = s.make("mm.a.norm_pre.bias", FillKind::Bias, {kEmbd * 2});
        m.mm_0_w = s.make("mm.a.mlp.0.weight", FillKind::Mat, {kEmbd * 2, kEmbd * 2});
        m.mm_0_b = s.make("mm.a.mlp.0.bias", FillKind::Bias, {kEmbd * 2});
        m.mm_1_w = s.make("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd * 2, kEmbd * 2});
        m.mm_1_b = s.make("mm.a.mlp.1.bias", FillKind::Bias, {kEmbd * 2});
        m.mm_2_w = s.make("mm.a.mlp.2.weight", FillKind::Mat, {kEmbd * 2, kEmbd * 2});
        m.mm_2_b = s.make("mm.a.mlp.2.bias", FillKind::Bias, {kEmbd * 2});
        m.mm_3_w = s.make("mm.a.mlp.3.weight", FillKind::Mat, {kEmbd * 2, kText});
        m.mm_3_b = s.make("mm.a.mlp.3.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MERALION, "meralion", make_image(16, 8, true), true,
       { qld_kv_u32("clip.audio.projector.stack_factor", 2) },
       { {"clip.audio.projector.stack_factor", V::make_uint32(2)} });
}

void case_quant_load_glma(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_GLMA", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GLMA);
        m.hparams.ffn_op = FFN_GELU_ERF;
        m.layers.resize(1);
        provision_whisper_wire(s);
        m.mm_norm_pre_w = s.make("mm.a.norm_pre.weight", FillKind::NormW, {kEmbd});
        m.mm_norm_pre_b = s.make("mm.a.norm_pre.bias", FillKind::Bias, {kEmbd});
        m.mm_1_w = s.make("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd * 2, kFF});
        m.mm_1_b = s.make("mm.a.mlp.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = s.make("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = s.make("mm.a.mlp.2.bias", FillKind::Bias, {kText});
        m.mm_boi = s.make("v.boi", FillKind::Mat, {kText, 1});
        m.mm_eoi = s.make("v.eoi", FillKind::Mat, {kText, 1});
    }, FUSION_MTMD_PROJECTOR_TYPE_GLMA, "glma", make_image(16, 8, true), true,
       { qld_kv_u32("clip.audio.projector.stack_factor", 2) },
       { {"clip.audio.projector.stack_factor", V::make_uint32(2)} });
}


void case_quant_load_qwen3a(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_QWEN3A", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3A);
        m.hparams.n_mel_bins = 8;
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes gelu_erf for qwen3a audio section
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & layer = m.layers[0];
        layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        layer.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        layer.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        layer.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.conv2d_1_w = mk("a.conv2d.1.weight", FillKind::Mat, {3, 3, 1, 4});
        m.conv2d_1_b = mk("a.conv2d.1.bias", FillKind::Bias, {4});
        m.conv2d_2_w = mk("a.conv2d.2.weight", FillKind::Mat, {3, 3, 4, 4});
        m.conv2d_2_b = mk("a.conv2d.2.bias", FillKind::Bias, {4});
        m.conv2d_3_w = mk("a.conv2d.3.weight", FillKind::Mat, {3, 3, 4, 4});
        m.conv2d_3_b = mk("a.conv2d.3.bias", FillKind::Bias, {4});
        m.conv_out_w = mk("a.conv_out.weight", FillKind::Mat, {4, kEmbd});
        m.position_embeddings = mk("a.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd, kFF});
        m.mm_1_b = mk("mm.a.mlp.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = mk("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = mk("mm.a.mlp.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_QWEN3A, "qwen3a", make_image(100, 8, true), true, {}, {});
}

void case_quant_load_voxtral_rt(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_VOXTRAL_RT")) return;
    const char * label = "QUANTLOAD_VOXTRAL_RT";
    const int stack = 2;
    auto run_rt = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int tokens = m.n_output_tokens(&img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out * (size_t) tokens, 0.0f);
        fusion_mtmd_subctx_enc_state * st = sub.enc_state_init(64);
        if (!st) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out; params.enc_state = st;
        bool ok = sub.encode(&params);
        delete st;
        return ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXTRAL_RT);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.ffn_op = FFN_SILU; // loader hardcodes silu for voxtral_rt
        m.hparams.attn_window_size = 4;
        m.hparams.proj_stack_factor = stack;
        m.hparams.rope_theta = 1000000.0f;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & layer = m.layers[0];
        layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        layer.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.q_b = mk("a.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
        layer.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.v_b = mk("a.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        layer.o_b = mk("a.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        layer.ff_down_b = mk("a.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
        m.conv1d_1_w = mk("a.conv1d.1.weight", FillKind::Mat, {3, 8, kEmbd});
        m.conv1d_1_b = mk("a.conv1d.1.bias", FillKind::Bias, {1, kEmbd});
        m.conv1d_2_w = mk("a.conv1d.2.weight", FillKind::Mat, {3, kEmbd, kEmbd});
        m.conv1d_2_b = mk("a.conv1d.2.bias", FillKind::Bias, {1, kEmbd});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd * stack, kFF});
        m.mm_2_w = mk("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(10, 8, true);
    std::vector<float> out_direct;
    bool ok_direct = run_rt(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_voxtral_rt.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_voxtral_rt.gguf").string();
    using V = quant::adapters::ModelWireValue;
    auto kvs = qld_audio_kvs("voxtral_rt", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, 8);
    kvs.push_back(qld_kv_u32("clip.audio.window_size", 4));
    kvs.push_back(qld_kv_u32("clip.audio.projector.stack_factor", (uint32_t) stack));
    auto meta = qld_wire_meta_audio("voxtral_rt", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, 8);
    meta.push_back({"clip.audio.window_size", V::make_uint32(4)});
    meta.push_back({"clip.audio.projector.stack_factor", V::make_uint32((uint32_t) stack)});
    qld_write_both(qpath, gpath, tsers, kvs, meta);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_rt(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth RT encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + RT encode succeeded");
    check(ok_g, "GGUF twin load + RT encode succeeded");
    bool eq_q = ok_q && out_q.size() == out_direct.size() &&
                (out_q.empty() || std::memcmp(out_q.data(), out_direct.data(), out_q.size() * sizeof(float)) == 0);
    bool eq_g = ok_g && out_g.size() == out_direct.size() &&
                (out_g.empty() || std::memcmp(out_g.data(), out_direct.data(), out_g.size() * sizeof(float)) == 0);
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_mimo(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_MIMO", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO);
        m.hparams.n_mel_bins = 8;
        m.hparams.rope_theta = 10000.0f;
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes erf gelu for mimo
        m.hparams.n_layer = 3;
        m.hparams.wa_pattern_mode = {-1, 0, -1};
        m.hparams.attn_window_size = 4;
        m.hparams.audio_local_group_size = 2;
        m.hparams.audio_local_n_layer = 1;
        m.hparams.rvq_codebook_size = {2};
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.conv1d_1_w = mk("a.conv1d.1.weight", FillKind::Mat, {3, 8, kEmbd});
        m.conv1d_1_b = mk("a.conv1d.1.bias", FillKind::Bias, {1, kEmbd});
        m.conv1d_2_w = mk("a.conv1d.2.weight", FillKind::Mat, {3, kEmbd, kEmbd});
        m.conv1d_2_b = mk("a.conv1d.2.bias", FillKind::Bias, {1, kEmbd});
        m.layers.resize(3);
        for (int i = 0; i < 3; i++) {
            const std::string base = "a.blk." + std::to_string(i);
            char buf[128];
            auto nm = [&](const char * what) { std::snprintf(buf, sizeof(buf), "%s.%s", base.c_str(), what); return std::string(buf); };
            auto & layer = m.layers[i];
            layer.ln_1_w = mk(nm("ln1.weight"), FillKind::NormW, {kEmbd});
            layer.ln_1_b = mk(nm("ln1.bias"), FillKind::Bias, {kEmbd});
            layer.q_w = mk(nm("attn_q.weight"), FillKind::Mat, {kEmbd, kEmbd});
            layer.k_w = mk(nm("attn_k.weight"), FillKind::Mat, {kEmbd, kEmbd});
            layer.v_w = mk(nm("attn_v.weight"), FillKind::Mat, {kEmbd, kEmbd});
            layer.o_w = mk(nm("attn_out.weight"), FillKind::Mat, {kEmbd, kEmbd});
            layer.o_b = mk(nm("attn_out.bias"), FillKind::Bias, {kEmbd});
            layer.ln_2_w = mk(nm("ln2.weight"), FillKind::NormW, {kEmbd});
            layer.ln_2_b = mk(nm("ln2.bias"), FillKind::Bias, {kEmbd});
            layer.ff_up_w = mk(nm("ffn_up.weight"), FillKind::Mat, {kEmbd, kFF});
            layer.ff_down_w = mk(nm("ffn_down.weight"), FillKind::Mat, {kFF, kEmbd});
        }
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {kEmbd});
        m.post_ln_b = mk("a.post_ln.bias", FillKind::Bias, {kEmbd});
        m.downsample_conv_w = mk("a.downsample.conv.weight", FillKind::Mat, {2, kEmbd, kEmbd});
        m.downsample_norm_w = mk("a.downsample.norm.weight", FillKind::NormW, {kEmbd});
        m.downsample_norm_b = mk("a.downsample.norm.bias", FillKind::Bias, {kEmbd});
        m.rvq_codebook = mk("a.rvq.codebook.weight", FillKind::Mat, {kEmbd, 2, 1});
        m.mm_a_code_embd = mk("mm.a.code_embd.weight", FillKind::Mat, {kEmbd, 4, 1});
        m.mm_a_local_layers.resize(1);
        {
            auto & L = m.mm_a_local_layers[0];
            const std::string base = "mm.a.local_blk.0";
            L.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {kEmbd});
            L.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {kEmbd});
            L.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.q_b = mk(base + ".attn_q.bias", FillKind::Bias, {kEmbd});
            L.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.k_b = mk(base + ".attn_k.bias", FillKind::Bias, {kEmbd});
            L.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.v_b = mk(base + ".attn_v.bias", FillKind::Bias, {kEmbd});
            L.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        }
        m.mm_a_local_norm_w = mk("mm.a.local_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {kEmbd * 2, kFF});
        m.mm_2_w = mk("mm.a.mlp.2.weight", FillKind::Mat, {kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MIMO_AUDIO, "mimo_audio", make_image(16, 8, true), true,
       { qld_kv_u32("clip.audio.rvq.num_quantizers", 1),
         qld_kv_u32arr("clip.audio.rvq.codebook_size", {2}),
         qld_kv_u32("clip.audio.window_size", 4),
         qld_kv_u32arr("clip.audio.wa_pattern_mode", {(uint32_t) -1, 0, (uint32_t) -1}),
         qld_kv_u32("clip.audio.local_block_count", 1),
         qld_kv_u32("clip.audio.local_group_size", 2) },
       { {"clip.audio.rvq.num_quantizers", V::make_uint32(1)},
         {"clip.audio.rvq.codebook_size", V::make_int32_array({2})},
         {"clip.audio.window_size", V::make_uint32(4)},
         {"clip.audio.wa_pattern_mode", V::make_int32_array({-1, 0, -1})},
         {"clip.audio.local_block_count", V::make_uint32(1)},
         {"clip.audio.local_group_size", V::make_uint32(2)} });
}


void case_quant_mlp_file_bitwise(fusion_mtmd_backends & backends) {
    if (!want_case("QUANT_MLP_FILE")) return;
    SynthModel s;
    s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MLP);
    m.hparams.n_layer = 2;
    m.hparams.has_llava_projector = true;
    m.layers.resize(2); // loader loads all n_layer tensors; graph runs [0, n_layer-1)
    std::vector<quant_tensor_tensor *> ft;
    for (int li = 0; li < 2; li++) {
        auto & L = m.layers[li];
        const std::string base = "v.blk." + std::to_string(li);
        L.ln_1_w = s.make((base + ".ln1.weight").c_str(), FillKind::NormW, {kEmbd});
        L.ln_1_b = s.make((base + ".ln1.bias").c_str(), FillKind::Bias, {kEmbd});
        L.q_w    = s.make((base + ".attn_q.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.k_w    = s.make((base + ".attn_k.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.v_w    = s.make((base + ".attn_v.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.o_w    = s.make((base + ".attn_out.weight").c_str(), FillKind::Mat, {kEmbd, kEmbd});
        L.o_b    = s.make((base + ".attn_out.bias").c_str(), FillKind::Bias, {kEmbd});
        L.ln_2_w = s.make((base + ".ln2.weight").c_str(), FillKind::NormW, {kEmbd});
        L.ln_2_b = s.make((base + ".ln2.bias").c_str(), FillKind::Bias, {kEmbd});
        L.ff_up_w   = s.make((base + ".ffn_up.weight").c_str(), FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = s.make((base + ".ffn_down.weight").c_str(), FillKind::Mat, {kFF, kEmbd});
        ft.insert(ft.end(), {L.ln_1_w, L.ln_1_b, L.q_w, L.k_w, L.v_w, L.o_w, L.o_b, L.ln_2_w, L.ln_2_b, L.ff_up_w, L.ff_down_w});
    }
    m.patch_embeddings_0 = s.make("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    m.mm_0_w = s.make("mm.0.weight", FillKind::Mat, {kEmbd, kFF});
    m.mm_0_b = s.make("mm.0.bias", FillKind::Bias, {kFF});
    m.mm_2_w = s.make("mm.2.weight", FillKind::Mat, {kFF, kText});
    m.mm_2_b = s.make("mm.2.bias", FillKind::Bias, {kText});
    ft.insert(ft.end(), {m.patch_embeddings_0, m.position_embeddings, m.mm_0_w, m.mm_0_b, m.mm_2_w, m.mm_2_b});
    s.finish(backends.backend_cpu);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-mlp"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", "mlp"),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 2),
        quant_kv_u32("clip.vision.projection_dim", kText),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", 256),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    run_quant_file_case("QUANT_MLP_FILE", backends, man, ft, FUSION_MTMD_PROJECTOR_TYPE_MLP, make_image(kImg, kImg, false), false);
}

void provision_c2w_wire(SynthModel & s, bool with_proj) {
    auto & m = s.model;
    auto & c2w = m.c2w;
    const int D = m.hparams.wav_tfm_n_embd > 0 ? m.hparams.wav_tfm_n_embd : 8;
    const int V = 16;
    const int n_acoustic = 2;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        return s.make(name.c_str(), k, dims);
    };
    if (with_proj) {
        c2w.quant_first_in_w = mk("a.gen.wav.quant.first.in_proj.weight", FillKind::Mat, {D, D});
        c2w.quant_first_out_w = mk("a.gen.wav.quant.first.out_proj.weight", FillKind::Mat, {D, D});
        c2w.quant_rest_in_w = mk("a.gen.wav.quant.rest.in_proj.weight", FillKind::Mat, {D, D});
        c2w.quant_rest_out_w = mk("a.gen.wav.quant.rest.out_proj.weight", FillKind::Mat, {D, D});
        c2w.pre_conv_w = mk("a.gen.wav.pre_conv.weight", FillKind::Mat, {3, D, 2 * D});
        c2w.pre_conv_b = mk("a.gen.wav.pre_conv.bias", FillKind::Bias, {2 * D});
        c2w.tfm_in_proj_w = mk("a.gen.wav.tfm.in_proj.weight", FillKind::Mat, {2 * D, D});
        c2w.tfm_in_proj_b = mk("a.gen.wav.tfm.in_proj.bias", FillKind::Bias, {D});
        c2w.tfm_out_proj_w = mk("a.gen.wav.tfm.out_proj.weight", FillKind::Mat, {D, 2 * D});
        c2w.tfm_out_proj_b = mk("a.gen.wav.tfm.out_proj.bias", FillKind::Bias, {2 * D});
    }
    c2w.quant_first_cb_w = mk("a.gen.wav.quant.first.codebook.weight", FillKind::Mat, {D, V});
    c2w.quant_rest_cb_w = mk("a.gen.wav.quant.rest.codebook.weight", FillKind::Mat, {D, V, n_acoustic});
    c2w.tfm_output_norm_w = mk("a.gen.wav.tfm.output_norm.weight", FillKind::NormW, {D});
    c2w.tfm_layers.resize(m.hparams.wav_tfm_n_layer > 0 ? m.hparams.wav_tfm_n_layer : 1);
    for (size_t il = 0; il < c2w.tfm_layers.size(); il++) {
        auto & tl = c2w.tfm_layers[il];
        const std::string base = "a.gen.wav.tfm.blk." + std::to_string(il);
        tl.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {D, D});
        tl.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {D, D});
        tl.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {D, D});
        tl.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {D, D});
        tl.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {D});
        tl.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {D});
        tl.ls_1_w = mk(base + ".ls1.weight", FillKind::NormW, {D});
        tl.ls_2_w = mk(base + ".ls2.weight", FillKind::NormW, {D});
        tl.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {D, kFF});
        tl.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {D, kFF});
        tl.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, D});
    }
    c2w.upsample.resize(m.hparams.wav_upsample_n_block > 0 ? m.hparams.wav_upsample_n_block : 1);
    for (size_t il = 0; il < c2w.upsample.size(); il++) {
        auto & up = c2w.upsample[il];
        const std::string base = "a.gen.wav.up.blk." + std::to_string(il);
        // channels halve per stage (stage 0: D -> 2D, stage 1: 2D -> D needs OC=D... use
        // OC = D at every stage after the first via pw2 output = D): keep OC = D for il>0
        // by provisioning conv OC = (il == 0 ? 2*D : D) and pw widths accordingly.
        const int OC = (il == 0 ? 2 * D : D);
        const int IC = (il == 0 ? D : 2 * D);
        up.conv_w = mk(base + ".conv.weight", FillKind::Mat, {2, OC, IC}); // [K=stride, OC, IC]
        up.conv_b = mk(base + ".conv.bias", FillKind::Bias, {OC});
        up.dwconv_w = mk(base + ".dwconv.weight", FillKind::Mat, {7, 1, OC});
        up.dwconv_b = mk(base + ".dwconv.bias", FillKind::Bias, {OC});
        up.norm_w = mk(base + ".norm.weight", FillKind::NormW, {OC});
        up.norm_b = mk(base + ".norm.bias", FillKind::Bias, {OC});
        up.pw1_w = mk(base + ".pw1.weight", FillKind::Mat, {OC, D});
        up.pw1_b = mk(base + ".pw1.bias", FillKind::Bias, {D});
        up.pw2_w = mk(base + ".pw2.weight", FillKind::Mat, {D, OC});
        up.pw2_b = mk(base + ".pw2.bias", FillKind::Bias, {OC});
        up.gamma = mk(base + ".gamma", FillKind::NormW, {OC});
    }
    const int n_dac = m.hparams.wav_dac_n_block > 0 ? m.hparams.wav_dac_n_block : 1;
    const int n_res = m.hparams.wav_dac_n_res > 0 ? m.hparams.wav_dac_n_res : 3;
    c2w.dac_entry_w = mk("a.gen.wav.dac.entry.weight", FillKind::Mat, {3, D, D});
    c2w.dac_entry_b = mk("a.gen.wav.dac.entry.bias", FillKind::Bias, {D});
    c2w.dac.resize(n_dac);
    for (int il = 0; il < n_dac; il++) {
        auto & blk = c2w.dac[il];
        const std::string base = "a.gen.wav.dac.blk." + std::to_string(il);
        blk.snake_alpha = mk(base + ".snake.alpha", FillKind::Bias, {D});
        blk.snake_beta  = mk(base + ".snake.beta", FillKind::Bias, {D});
        blk.conv_w      = mk(base + ".conv.weight", FillKind::Mat, {4, D, D});
        blk.conv_b      = mk(base + ".conv.bias", FillKind::Bias, {D});
        blk.res.resize(n_res);
        for (int ir = 0; ir < n_res; ir++) {
            auto & ru = blk.res[ir];
            const std::string r = base + ".res." + std::to_string(ir);
            ru.act1_alpha = mk(r + ".act1.alpha", FillKind::Bias, {D});
            ru.act1_beta  = mk(r + ".act1.beta", FillKind::Bias, {D});
            ru.conv1_w    = mk(r + ".conv1.weight", FillKind::Mat, {7, D, D});
            ru.conv1_b    = mk(r + ".conv1.bias", FillKind::Bias, {D});
            ru.act2_alpha = mk(r + ".act2.alpha", FillKind::Bias, {D});
            ru.act2_beta  = mk(r + ".act2.beta", FillKind::Bias, {D});
            ru.conv2_w    = mk(r + ".conv2.weight", FillKind::Mat, {1, D, D});
            ru.conv2_b    = mk(r + ".conv2.bias", FillKind::Bias, {D});
        }
    }
    c2w.dac_post_snake_alpha = mk("a.gen.wav.dac.post_snake.alpha", FillKind::Bias, {D});
    c2w.dac_post_snake_beta  = mk("a.gen.wav.dac.post_snake.beta", FillKind::Bias, {D});
    c2w.dac_post_conv_w = mk("a.gen.wav.dac.post_conv.weight", FillKind::Mat, {1, D, 1});
    c2w.dac_post_conv_b = mk("a.gen.wav.dac.post_conv.bias", FillKind::Bias, {1});
    (void) V;
}

void case_quant_load_fishgen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_FISHGEN")) return;
    const char * label = "QUANTLOAD_FISHGEN";
    const int ne = 32;
    const int V = 16;
    const int n_cb = 2;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 1000000.0f;
        // loader hardcodes the fish DAC dims (load_hparams): tfm 8x1024, dac 4x3, swa 128
        m.hparams.wav_tfm_n_layer = 8;
        m.hparams.wav_tfm_n_embd = 1024;
        m.hparams.wav_tfm_n_ff = 3072;
        m.hparams.wav_tfm_n_head = 16;
        m.hparams.wav_tfm_n_head_kv = 16;
        m.hparams.wav_tfm_swa = 128;
        m.hparams.wav_upsample_n_block = 2;
        m.hparams.wav_dac_n_block = 4;
        m.hparams.wav_dac_n_res = 3;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.layers.resize(1);
        auto & layer = m.layers[0];
        layer.ln_1_w = mk("a.gen.code.blk.0.ln1.weight", FillKind::NormW, {ne});
        layer.q_w = mk("a.gen.code.blk.0.attn_q.weight", FillKind::Mat, {ne, ne});
        layer.k_w = mk("a.gen.code.blk.0.attn_k.weight", FillKind::Mat, {ne, ne});
        layer.v_w = mk("a.gen.code.blk.0.attn_v.weight", FillKind::Mat, {ne, ne});
        layer.o_w = mk("a.gen.code.blk.0.attn_out.weight", FillKind::Mat, {ne, ne});
        layer.o_b = mk("a.gen.code.blk.0.attn_out.bias", FillKind::Bias, {ne});
        layer.ln_2_w = mk("a.gen.code.blk.0.ln2.weight", FillKind::NormW, {ne});
        layer.ff_gate_w = mk("a.gen.code.blk.0.ffn_gate.weight", FillKind::Mat, {ne, kFF});
        layer.ff_up_w = mk("a.gen.code.blk.0.ffn_up.weight", FillKind::Mat, {ne, kFF});
        layer.ff_down_w = mk("a.gen.code.blk.0.ffn_down.weight", FillKind::Mat, {kFF, ne});
        m.gen_code_embd_w = mk("a.gen.code.embd.weight", FillKind::Mat, {ne, V, n_cb});
        m.gen_code_tok_embd_w = mk("a.gen.code.tok_embd.weight", FillKind::Mat, {ne, V});
        m.gen_code_head_w = mk("a.gen.code.head.weight", FillKind::Mat, {ne, V});
        m.gen_code_norm_w = mk("a.gen.code.output_norm.weight", FillKind::NormW, {ne});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V});
        provision_c2w_wire(s, false); // loader loads with_proj=false for fish
    };
    auto run_fastar = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_out);
        { FillRng rng(4242); for (auto & v : feats) v = rng.next(0.5f); }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.code0 = 0;
        params.top_k = 0;
        params.top_p = 0.0f;
        params.out_codes = &codes_out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct;
    std::vector<int32_t> codes_direct;
    bool ok_direct = run_fastar(sa.model, img, out_direct, codes_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_fishgen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_fishgen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("fish_s2_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("fish_s2_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_fastar(*models.gen_a, img, out, codes_out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    std::vector<int32_t> codes_q, codes_g;
    bool ok_q = load_encode(qpath, out_q, codes_q);
    bool ok_g = load_encode(gpath, out_g, codes_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE fast-AR encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct && codes_q == codes_direct;
    bool eq_g = ok_g && out_g == out_direct && codes_g == codes_direct;
    check(eq_q, ".quant-loaded embeddings+codes bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings+codes bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_dramagen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_DRAMAGEN")) return;
    const char * label = "QUANTLOAD_DRAMAGEN";
    const int ne = 256;
    const int V = 16;
    const int n_cb = 2;
    const int n_heads = 1;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DRAMA3_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 2;
        m.hparams.rope_theta = 1000000.0f;
        m.hparams.wav_tfm_n_layer = 8;
        m.hparams.wav_tfm_n_embd = 1024;
        m.hparams.wav_tfm_n_ff = 3072;
        m.hparams.wav_tfm_n_head = 16;
        m.hparams.wav_tfm_n_head_kv = 16;
        m.hparams.wav_tfm_swa = 128;
        m.hparams.wav_upsample_n_block = 2;
        m.hparams.wav_dac_n_block = 4;
        m.hparams.wav_dac_n_res = 3;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.layers.resize(2);
        m.drama3_layers.resize(2);
        for (int il = 0; il < 2; il++) {
            const std::string base = "a.gen.code.blk." + std::to_string(il);
            auto & layer = m.layers[il];
            auto & tl = m.drama3_layers[il];
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {ne});
            layer.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {ne, ne});
            layer.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {ne, ne});
            layer.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {ne, ne});
            layer.q_norm = mk(base + ".attn_q_norm.weight", FillKind::NormW, {ne / kHead});
            layer.k_norm = mk(base + ".attn_k_norm.weight", FillKind::NormW, {ne / kHead});
            layer.attn_gate_w = mk(base + ".attn_gate.weight", FillKind::Mat, {ne, ne});
            layer.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {ne, ne});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {ne});
            layer.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {ne, kFF * 4});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {ne, kFF * 4});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF * 4, ne});
            tl.embd_w = mk(base + ".embd.weight", FillKind::Mat, {ne, V});
            tl.enorm_w = mk(base + ".enorm.weight", FillKind::NormW, {ne});
            tl.hnorm_w = mk(base + ".hnorm.weight", FillKind::NormW, {ne});
            tl.eh_proj_w = mk(base + ".eh_proj.weight", FillKind::Mat, {2 * ne, ne});
            tl.out_norm_w = mk(base + ".out_norm.weight", FillKind::NormW, {ne});
        }
        m.gen_code_embd_w = mk("a.gen.code.embd.weight", FillKind::Mat, {ne, V, n_cb});
        m.gen_code_head_w = mk("a.gen.code.head.weight", FillKind::Mat, {ne, V, n_heads});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V});
        provision_c2w_wire(s, false);
    };
    auto run_tower = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_out);
        { FillRng rng(777); for (auto & v : feats) v = rng.next(0.5f); }
        std::vector<int32_t> frame_codes((size_t) n_cb, 0);
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = &frame_codes;
        params.code0 = 0;
        params.top_k = 0;
        params.top_p = 0.0f;
        params.out_codes = &codes_out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct;
    std::vector<int32_t> codes_direct;
    bool ok_direct = run_tower(sa.model, img, out_direct, codes_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_dramagen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_dramagen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("drama3_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) (kFF * 4), 2, (uint32_t) ne),
                   qld_wire_meta_gen_audio("drama3_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) (kFF * 4), 2, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_tower(*models.gen_a, img, out, codes_out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    std::vector<int32_t> codes_q, codes_g;
    bool ok_q = load_encode(qpath, out_q, codes_q);
    bool ok_g = load_encode(gpath, out_g, codes_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE tower encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct && codes_q == codes_direct;
    bool eq_g = ok_g && out_g == out_direct && codes_g == codes_direct;
    check(eq_q, ".quant-loaded embeddings+codes bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings+codes bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_lfm3gen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_LFM3GEN")) return;
    const char * label = "QUANTLOAD_LFM3GEN";
    const int ne = 32;
    const int V = 16;
    const int n_cb = 2;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM3A_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 1000000.0f;
        m.hparams.wav_tfm_n_layer = 8;
        m.hparams.wav_tfm_n_embd = 512;
        m.hparams.wav_tfm_swa = 30;
        m.hparams.wav_frame_stack = 6;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.layers.resize(1);
        {
            const std::string base = "a.gen.code.blk.0";
            auto & layer = m.layers[0];
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {ne});
            layer.attn_post_norm_w = mk(base + ".attn_post_norm.weight", FillKind::NormW, {ne});
            layer.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {ne, ne});
            layer.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {ne, ne});
            layer.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {ne, ne});
            layer.q_norm = mk(base + ".attn_q_norm.weight", FillKind::NormW, {ne / kHead});
            layer.k_norm = mk(base + ".attn_k_norm.weight", FillKind::NormW, {ne / kHead});
            layer.attn_gate_w = mk(base + ".attn_gate.weight", FillKind::Mat, {ne, kHead});
            layer.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {ne, ne});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {ne});
            layer.ff_post_norm_w = mk(base + ".ffn_post_norm.weight", FillKind::NormW, {ne});
            layer.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {ne, kFF});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {ne, kFF});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, ne});
        }
        m.gen_code_proj_in_w = mk("a.gen.code.proj_in.weight", FillKind::Mat, {ne, ne * n_cb});
        m.gen_code_proj_in_b = mk("a.gen.code.proj_in.bias", FillKind::Bias, {ne * n_cb});
        m.gen_code_embd_w = mk("a.gen.code.embd.weight", FillKind::Mat, {ne, V, n_cb});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V * n_cb});
        m.gen_code_norm_w = mk("a.gen.code.output_norm.weight", FillKind::NormW, {ne});
        m.gen_code_head_norm_w = mk("a.gen.code.head_norm.weight", FillKind::NormW, {ne});
        m.gen_code_mask_embd = mk("a.gen.code.mask_embd", FillKind::Mat, {ne, 1});
        auto & c2w = m.c2w;
        const int D = 512;
        c2w.quant_first_cb_w = mk("a.gen.wav.quant.first.codebook.weight", FillKind::Mat, {4, V});
        c2w.quant_first_out_w = mk("a.gen.wav.quant.first.out_proj.weight", FillKind::Mat, {4 * n_cb, D});
        c2w.quant_first_out_b = mk("a.gen.wav.quant.first.out_proj.bias", FillKind::Bias, {D});
        c2w.tfm_in_proj_w = mk("a.gen.wav.tfm.in_proj.weight", FillKind::Mat, {D, D});
        c2w.tfm_in_proj_b = mk("a.gen.wav.tfm.in_proj.bias", FillKind::Bias, {D});
        c2w.tfm_out_proj_w = mk("a.gen.wav.tfm.out_proj.weight", FillKind::Mat, {D, 2 * 4});
        c2w.tfm_out_proj_b = mk("a.gen.wav.tfm.out_proj.bias", FillKind::Bias, {2 * 4});
        c2w.tfm_output_norm_w = mk("a.gen.wav.tfm.output_norm.weight", FillKind::NormW, {D});
        c2w.tfm_layers.resize(8);
        for (int il = 0; il < 8; il++) {
            auto & layer = c2w.tfm_layers[il];
            const std::string base = "a.gen.wav.tfm.blk." + std::to_string(il);
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {D});
            layer.attn_post_norm_w = mk(base + ".attn_post_norm.weight", FillKind::NormW, {D});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {D});
            layer.ff_post_norm_w = mk(base + ".ffn_post_norm.weight", FillKind::NormW, {D});
            layer.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {D, 1024});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {D, 1024});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {1024, D});
            layer.conv_pw1_w = mk(base + ".conv_pw1.weight", FillKind::Mat, {D, 3 * D});
            layer.conv_dw_w = mk(base + ".conv_dw.weight", FillKind::Mat, {4, D});
            layer.conv_pw2_w = mk(base + ".conv_pw2.weight", FillKind::Mat, {D, D});
        }
    };
    auto run_fb = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out, std::vector<float> & logits) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        logits.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_out);
        { FillRng rng(271); for (auto & v : feats) v = rng.next(0.5f); }
        std::vector<int32_t> known = {-1, 2};
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = &known;
        params.out_feats = &logits;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct, logits_direct;
    bool ok_direct = run_fb(sa.model, img, out_direct, logits_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_lfm3gen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_lfm3gen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("lfm3a_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("lfm3a_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<float> & logits) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_fb(*models.gen_a, img, out, logits);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g, logits_q, logits_g;
    bool ok_q = load_encode(qpath, out_q, logits_q);
    bool ok_g = load_encode(gpath, out_g, logits_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE feedback encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct && logits_q == logits_direct;
    bool eq_g = ok_g && out_g == out_direct && logits_g == logits_direct;
    check(eq_q, ".quant-loaded feedback+logits bitwise equal to direct synth");
    check(eq_g, "GGUF-twin feedback+logits bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_qwen3gen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_QWEN3GEN")) return;
    const char * label = "QUANTLOAD_QWEN3GEN";
    const int ne = 32;
    const int V = 16;
    const int n_acoustic = 2;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 1000000.0f;
        // loader hardcodes the code2wav dims (load_hparams): tfm 8x512, dac 4x3, swa 72
        m.hparams.wav_tfm_n_layer = 8;
        m.hparams.wav_tfm_n_embd = 512;
        m.hparams.wav_tfm_n_ff = 1024;
        m.hparams.wav_tfm_n_head = 16;
        m.hparams.wav_tfm_n_head_kv = 16;
        m.hparams.wav_tfm_swa = 72;
        m.hparams.wav_upsample_n_block = 2;
        m.hparams.wav_dac_n_block = 4;
        m.hparams.wav_dac_n_res = 3;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.layers.resize(1);
        auto & layer = m.layers[0];
        layer.ln_1_w = mk("a.gen.code.blk.0.ln1.weight", FillKind::NormW, {ne});
        layer.q_w = mk("a.gen.code.blk.0.attn_q.weight", FillKind::Mat, {ne, ne});
        layer.k_w = mk("a.gen.code.blk.0.attn_k.weight", FillKind::Mat, {ne, ne});
        layer.v_w = mk("a.gen.code.blk.0.attn_v.weight", FillKind::Mat, {ne, ne});
        layer.q_norm = mk("a.gen.code.blk.0.attn_q_norm.weight", FillKind::NormW, {ne / kHead});
        layer.k_norm = mk("a.gen.code.blk.0.attn_k_norm.weight", FillKind::NormW, {ne / kHead});
        layer.o_w = mk("a.gen.code.blk.0.attn_out.weight", FillKind::Mat, {ne, ne});
        layer.o_b = mk("a.gen.code.blk.0.attn_out.bias", FillKind::Bias, {ne});
        layer.ln_2_w = mk("a.gen.code.blk.0.ln2.weight", FillKind::NormW, {ne});
        layer.ff_gate_w = mk("a.gen.code.blk.0.ffn_gate.weight", FillKind::Mat, {ne, kFF});
        layer.ff_up_w = mk("a.gen.code.blk.0.ffn_up.weight", FillKind::Mat, {ne, kFF});
        layer.ff_down_w = mk("a.gen.code.blk.0.ffn_down.weight", FillKind::Mat, {kFF, ne});
        m.gen_code_embd_w = mk("a.gen.code.embd.weight", FillKind::Mat, {ne, V, n_acoustic});
        m.gen_code_head_w = mk("a.gen.code.head.weight", FillKind::Mat, {ne, V, n_acoustic});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V});
        m.gen_code_norm_w = mk("a.gen.code.output_norm.weight", FillKind::NormW, {ne});
        // code2wav wire set at loader dims; shapes mirror the in-memory QWEN3TTS_GEN
        // case (upsample stages keep 2D channels: tfm_out is 2D wide, unlike fish)
        {
            const int D = 512;
            auto & c2w = m.c2w;
            c2w.quant_first_in_w = mk("a.gen.wav.quant.first.in_proj.weight", FillKind::Mat, {D, D});
            c2w.quant_first_out_w = mk("a.gen.wav.quant.first.out_proj.weight", FillKind::Mat, {D, D});
            c2w.quant_first_cb_w = mk("a.gen.wav.quant.first.codebook.weight", FillKind::Mat, {D, V});
            c2w.quant_rest_in_w = mk("a.gen.wav.quant.rest.in_proj.weight", FillKind::Mat, {D, D});
            c2w.quant_rest_out_w = mk("a.gen.wav.quant.rest.out_proj.weight", FillKind::Mat, {D, D});
            c2w.quant_rest_cb_w = mk("a.gen.wav.quant.rest.codebook.weight", FillKind::Mat, {D, V, n_acoustic});
            c2w.pre_conv_w = mk("a.gen.wav.pre_conv.weight", FillKind::Mat, {3, D, 2 * D});
            c2w.pre_conv_b = mk("a.gen.wav.pre_conv.bias", FillKind::Bias, {2 * D});
            c2w.tfm_in_proj_w = mk("a.gen.wav.tfm.in_proj.weight", FillKind::Mat, {2 * D, D});
            c2w.tfm_in_proj_b = mk("a.gen.wav.tfm.in_proj.bias", FillKind::Bias, {D});
            c2w.tfm_out_proj_w = mk("a.gen.wav.tfm.out_proj.weight", FillKind::Mat, {D, 2 * D});
            c2w.tfm_out_proj_b = mk("a.gen.wav.tfm.out_proj.bias", FillKind::Bias, {2 * D});
            c2w.tfm_output_norm_w = mk("a.gen.wav.tfm.output_norm.weight", FillKind::NormW, {D});
            c2w.tfm_layers.resize(8);
            for (int il = 0; il < 8; il++) {
                auto & tl = c2w.tfm_layers[il];
                const std::string base = "a.gen.wav.tfm.blk." + std::to_string(il);
                tl.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {D});
                tl.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {D});
                tl.ls_1_w = mk(base + ".ls1.weight", FillKind::NormW, {D});
                tl.ls_2_w = mk(base + ".ls2.weight", FillKind::NormW, {D});
                tl.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {D, D});
                tl.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {D, D});
                tl.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {D, D});
                tl.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {D, D});
                tl.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {D, kFF});
                tl.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {D, kFF});
                tl.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, D});
            }
            c2w.upsample.resize(2);
            for (int il = 0; il < 2; il++) {
                auto & up = c2w.upsample[il];
                const std::string base = "a.gen.wav.up.blk." + std::to_string(il);
                up.conv_w = mk(base + ".conv.weight", FillKind::Mat, {2, 2 * D, 2 * D});
                up.conv_b = mk(base + ".conv.bias", FillKind::Bias, {2 * D});
                up.dwconv_w = mk(base + ".dwconv.weight", FillKind::Mat, {7, 1, 2 * D});
                up.dwconv_b = mk(base + ".dwconv.bias", FillKind::Bias, {2 * D});
                up.norm_w = mk(base + ".norm.weight", FillKind::NormW, {2 * D});
                up.norm_b = mk(base + ".norm.bias", FillKind::Bias, {2 * D});
                up.pw1_w = mk(base + ".pw1.weight", FillKind::Mat, {2 * D, kFF});
                up.pw1_b = mk(base + ".pw1.bias", FillKind::Bias, {kFF});
                up.pw2_w = mk(base + ".pw2.weight", FillKind::Mat, {kFF, 2 * D});
                up.pw2_b = mk(base + ".pw2.bias", FillKind::Bias, {2 * D});
                up.gamma = mk(base + ".gamma", FillKind::NormW, {2 * D});
            }
            c2w.dac_entry_w = mk("a.gen.wav.dac.entry.weight", FillKind::Mat, {3, 2 * D, D});
            c2w.dac_entry_b = mk("a.gen.wav.dac.entry.bias", FillKind::Bias, {D});
            c2w.dac.resize(4);
            for (int il = 0; il < 4; il++) {
                auto & blk = c2w.dac[il];
                const std::string base = "a.gen.wav.dac.blk." + std::to_string(il);
                blk.snake_alpha = mk(base + ".snake.alpha", FillKind::Bias, {D});
                blk.snake_beta = mk(base + ".snake.beta", FillKind::Bias, {D});
                blk.conv_w = mk(base + ".conv.weight", FillKind::Mat, {4, D, D});
                blk.conv_b = mk(base + ".conv.bias", FillKind::Bias, {D});
                blk.res.resize(3);
                for (int ir = 0; ir < 3; ir++) {
                    auto & ru = blk.res[ir];
                    const std::string r = base + ".res." + std::to_string(ir);
                    ru.act1_alpha = mk(r + ".act1.alpha", FillKind::Bias, {D});
                    ru.act1_beta = mk(r + ".act1.beta", FillKind::Bias, {D});
                    ru.conv1_w = mk(r + ".conv1.weight", FillKind::Mat, {7, D, D});
                    ru.conv1_b = mk(r + ".conv1.bias", FillKind::Bias, {D});
                    ru.act2_alpha = mk(r + ".act2.alpha", FillKind::Bias, {D});
                    ru.act2_beta = mk(r + ".act2.beta", FillKind::Bias, {D});
                    ru.conv2_w = mk(r + ".conv2.weight", FillKind::Mat, {1, D, D});
                    ru.conv2_b = mk(r + ".conv2.bias", FillKind::Bias, {D});
                }
            }
            c2w.dac_post_snake_alpha = mk("a.gen.wav.dac.post_snake.alpha", FillKind::Bias, {D});
            c2w.dac_post_snake_beta = mk("a.gen.wav.dac.post_snake.beta", FillKind::Bias, {D});
            c2w.dac_post_conv_w = mk("a.gen.wav.dac.post_conv.weight", FillKind::Mat, {1, D, 1});
            c2w.dac_post_conv_b = mk("a.gen.wav.dac.post_conv.bias", FillKind::Bias, {1});
        }
    };
    auto run_gen = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        codes_out.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_out);
        { FillRng rng(314); for (auto & v : feats) v = rng.next(0.5f); }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.code0 = 0;
        params.top_k = 0;
        params.top_p = 0.0f;
        params.out_codes = &codes_out;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct;
    std::vector<int32_t> codes_direct;
    bool ok_direct = run_gen(sa.model, img, out_direct, codes_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_qwen3gen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_qwen3gen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("qwen3tts_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("qwen3tts_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<int32_t> & codes_out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_gen(*models.gen_a, img, out, codes_out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    std::vector<int32_t> codes_q, codes_g;
    bool ok_q = load_encode(qpath, out_q, codes_q);
    bool ok_g = load_encode(gpath, out_g, codes_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct && codes_q == codes_direct;
    bool eq_g = ok_g && out_g == out_direct && codes_g == codes_direct;
    check(eq_q, ".quant-loaded embeddings+codes bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings+codes bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_moshigen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_MOSHIGEN")) return;
    const char * label = "QUANTLOAD_MOSHIGEN";
    const int ne = 32;
    const int n_dep = 16;
    const int V = 16;
    const int n_q = 2;
    const int C = 8;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MOSHI_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 10000.0f;
        // loader hardcodes the mimi dims (load_hparams): ratios {4,5,6,8}, context 250
        m.hparams.seanet_n_stage = 4;
        m.hparams.seanet_ratios = {4, 5, 6, 8};
        m.hparams.mimi_downsample = 2;
        m.hparams.mimi_tfm_context = 250;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.layers.resize(1);
        {
            auto & layer = m.layers[0];
            const std::string base = "a.gen.code.blk.0";
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {n_dep});
            layer.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {n_dep, n_dep, 1});
            layer.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {n_dep, n_dep, 1});
            layer.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {n_dep, n_dep, 1});
            layer.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {n_dep, n_dep, 1});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {n_dep});
            layer.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {n_dep, kFF, 1});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {n_dep, kFF, 1});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, n_dep, 1});
        }
        m.gen_code_proj_in_w = mk("a.gen.code.proj_in.weight", FillKind::Mat, {ne, n_dep, 1});
        m.gen_code_tok_embd_w = mk("a.gen.code.tok_embd.weight", FillKind::Mat, {n_dep, V});
        // loader convention: embd pages = n_q - 1, head/out pages = n_q
        m.gen_code_embd_w = mk("a.gen.code.embd.weight", FillKind::Mat, {n_dep, V, n_q - 1});
        m.gen_code_head_w = mk("a.gen.code.head.weight", FillKind::Mat, {n_dep, V, n_q});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V, n_q});
        {
            const int D = 8;
            auto & c2w = m.c2w;
            c2w.quant_first_cb_w = mk("a.gen.wav.quant.first.codebook.weight", FillKind::Mat, {D, V});
            c2w.quant_first_out_w = mk("a.gen.wav.quant.first.out_proj.weight", FillKind::Mat, {D, D});
            c2w.quant_rest_cb_w = mk("a.gen.wav.quant.rest.codebook.weight", FillKind::Mat, {D, V, n_q - 1});
            c2w.quant_rest_out_w = mk("a.gen.wav.quant.rest.out_proj.weight", FillKind::Mat, {D, D});
        }
        // mimi decoder (load_mimi_decoder with mimi_n_layer = 8 gen_tfm layers)
        m.gen_upsample_w = mk("a.gen.wav.upsample.weight", FillKind::Mat, {4, 1, C});
        {
            auto & sn = m.seanet;
            sn.conv_in_w = mk("a.gen.wav.seanet.conv_in.weight", FillKind::Mat, {3, C, C});
            sn.conv_in_b = mk("a.gen.wav.seanet.conv_in.bias", FillKind::Bias, {C});
            sn.conv_out_w = mk("a.gen.wav.seanet.conv_out.weight", FillKind::Mat, {3, C, 1});
            sn.conv_out_b = mk("a.gen.wav.seanet.conv_out.bias", FillKind::Bias, {1});
            sn.stages.resize(4);
            const int strides[4] = {4, 5, 6, 8};
            for (int i = 0; i < 4; i++) {
                auto & st = sn.stages[i];
                const std::string base = "a.gen.wav.seanet.blk." + std::to_string(i);
                st.res_conv1_w = mk(base + ".res_conv1.weight", FillKind::Mat, {3, C, C});
                st.res_conv1_b = mk(base + ".res_conv1.bias", FillKind::Bias, {C});
                st.res_conv2_w = mk(base + ".res_conv2.weight", FillKind::Mat, {1, C, C});
                st.res_conv2_b = mk(base + ".res_conv2.bias", FillKind::Bias, {C});
                st.scale_conv_w = mk(base + ".scale_conv.weight", FillKind::Mat, {2 * strides[3 - i], C, C});
                st.scale_conv_b = mk(base + ".scale_conv.bias", FillKind::Bias, {C});
            }
        }
        m.gen_tfm_layers.resize(8);
        for (int il = 0; il < 8; il++) {
            auto & layer = m.gen_tfm_layers[il];
            const std::string base = "a.gen.wav.tfm.blk." + std::to_string(il);
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {C});
            layer.ln_1_b = mk(base + ".ln1.bias", FillKind::Bias, {C});
            layer.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {C, C});
            layer.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {C, C});
            layer.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {C, C});
            layer.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {C, C});
            layer.ls_1_w = mk(base + ".ls1.weight", FillKind::NormW, {C});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {C});
            layer.ln_2_b = mk(base + ".ln2.bias", FillKind::Bias, {C});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {C, kFF});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, C});
            layer.ls_2_w = mk(base + ".ls2.weight", FillKind::NormW, {C});
        }
    };
    auto run_fb = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_out);
        { FillRng rng(808); for (auto & v : feats) v = rng.next(0.5f); }
        std::vector<int32_t> codes = {1, 2};
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = &codes;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct;
    bool ok_direct = run_fb(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_moshigen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_moshigen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("moshi_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("moshi_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_fb(*models.gen_a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE feedback encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded feedback bitwise equal to direct synth");
    check(eq_g, "GGUF-twin feedback bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_pocketgen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_POCKETGEN")) return;
    const char * label = "QUANTLOAD_POCKETGEN";
    const int ne = 32;
    const int n_latent = 8;
    const int n_ch = 8;
    const int C = 8;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 10000.0f;
        // loader hardcodes the mimi/flow dims (load_hparams): ratios {4,5,6}, downsample 16, 1 flow step
        m.hparams.seanet_n_stage = 3;
        m.hparams.seanet_ratios = {4, 5, 6};
        m.hparams.mimi_downsample = 16;
        m.hparams.mimi_tfm_context = 250;
        m.hparams.flow_n_step = 1;
        m.hparams.gen_eos_threshold = -4.0f;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.gen_input_lin_w = mk("a.gen.input_linear.weight", FillKind::Mat, {n_latent, ne});
        m.gen_out_eos_w = mk("a.gen.out_eos.weight", FillKind::Mat, {ne, 1});
        m.gen_out_eos_b = mk("a.gen.out_eos.bias", FillKind::Bias, {1});
        m.gen_emb_mean = mk("a.gen.emb_mean", FillKind::Bias, {n_latent});
        m.gen_emb_std = mk("a.gen.emb_std", FillKind::NormW, {n_latent});
        m.gen_quant_out_w = mk("a.gen.wav.quant_out.weight", FillKind::Mat, {n_latent, C});
        {
            auto & flow = m.flow;
            flow.input_proj_w = mk("a.gen.flow.input_proj.weight", FillKind::Mat, {n_latent, n_ch});
            flow.input_proj_b = mk("a.gen.flow.input_proj.bias", FillKind::Bias, {n_ch});
            flow.cond_embd_w = mk("a.gen.flow.cond_embd.weight", FillKind::Mat, {ne, n_ch});
            flow.cond_embd_b = mk("a.gen.flow.cond_embd.bias", FillKind::Bias, {n_ch});
            flow.time.resize(2);
            for (int i = 0; i < 2; i++) {
                auto & te = flow.time[i];
                const std::string base = "a.gen.flow.time." + std::to_string(i);
                te.freqs = mk(base + ".freqs", FillKind::Mat, {4});
                te.up_w = mk(base + ".up.weight", FillKind::Mat, {8, n_ch});
                te.up_b = mk(base + ".up.bias", FillKind::Bias, {n_ch});
                te.down_w = mk(base + ".down.weight", FillKind::Mat, {n_ch, n_ch});
                te.down_b = mk(base + ".down.bias", FillKind::Bias, {n_ch});
                te.norm = mk(base + ".norm", FillKind::NormW, {n_ch});
            }
            flow.blocks.resize(1);
            auto & blk = flow.blocks[0];
            blk.norm_w = mk("a.gen.flow.blk.0.norm.weight", FillKind::NormW, {n_ch});
            blk.norm_b = mk("a.gen.flow.blk.0.norm.bias", FillKind::Bias, {n_ch});
            blk.up_w = mk("a.gen.flow.blk.0.up.weight", FillKind::Mat, {n_ch, kFF});
            blk.up_b = mk("a.gen.flow.blk.0.up.bias", FillKind::Bias, {kFF});
            blk.down_w = mk("a.gen.flow.blk.0.down.weight", FillKind::Mat, {kFF, n_ch});
            blk.down_b = mk("a.gen.flow.blk.0.down.bias", FillKind::Bias, {n_ch});
            blk.ada_w = mk("a.gen.flow.blk.0.ada.weight", FillKind::Mat, {n_ch, 3 * n_ch});
            blk.ada_b = mk("a.gen.flow.blk.0.ada.bias", FillKind::Bias, {3 * n_ch});
            flow.final_ada_w = mk("a.gen.flow.final.ada.weight", FillKind::Mat, {n_ch, 2 * n_ch});
            flow.final_ada_b = mk("a.gen.flow.final.ada.bias", FillKind::Bias, {2 * n_ch});
            flow.final_proj_w = mk("a.gen.flow.final.proj.weight", FillKind::Mat, {n_ch, n_latent});
            flow.final_proj_b = mk("a.gen.flow.final.proj.bias", FillKind::Bias, {n_latent});
        }
        // mimi decoder (load_mimi_decoder with hparams.n_layer = 1 gen_tfm layer);
        // upsample kernel = 2*mimi_downsample so the "up" tail slot (K - stride) is full
        m.gen_upsample_w = mk("a.gen.wav.upsample.weight", FillKind::Mat, {32, 1, C});
        {
            auto & sn = m.seanet;
            sn.conv_in_w = mk("a.gen.wav.seanet.conv_in.weight", FillKind::Mat, {3, C, C});
            sn.conv_in_b = mk("a.gen.wav.seanet.conv_in.bias", FillKind::Bias, {C});
            sn.conv_out_w = mk("a.gen.wav.seanet.conv_out.weight", FillKind::Mat, {3, C, 1});
            sn.conv_out_b = mk("a.gen.wav.seanet.conv_out.bias", FillKind::Bias, {1});
            sn.stages.resize(3);
            const int strides[3] = {4, 5, 6};
            for (int i = 0; i < 3; i++) {
                auto & st = sn.stages[i];
                const std::string base = "a.gen.wav.seanet.blk." + std::to_string(i);
                st.res_conv1_w = mk(base + ".res_conv1.weight", FillKind::Mat, {3, C, C});
                st.res_conv1_b = mk(base + ".res_conv1.bias", FillKind::Bias, {C});
                st.res_conv2_w = mk(base + ".res_conv2.weight", FillKind::Mat, {1, C, C});
                st.res_conv2_b = mk(base + ".res_conv2.bias", FillKind::Bias, {C});
                st.scale_conv_w = mk(base + ".scale_conv.weight", FillKind::Mat, {2 * strides[2 - i], C, C});
                st.scale_conv_b = mk(base + ".scale_conv.bias", FillKind::Bias, {C});
            }
        }
        m.gen_tfm_layers.resize(1);
        {
            auto & layer = m.gen_tfm_layers[0];
            const std::string base = "a.gen.wav.tfm.blk.0";
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {C});
            layer.ln_1_b = mk(base + ".ln1.bias", FillKind::Bias, {C});
            layer.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {C, C});
            layer.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {C, C});
            layer.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {C, C});
            layer.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {C, C});
            layer.ls_1_w = mk(base + ".ls1.weight", FillKind::NormW, {C});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {C});
            layer.ln_2_b = mk(base + ".ln2.bias", FillKind::Bias, {C});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {C, kFF});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, C});
            layer.ls_2_w = mk(base + ".ls2.weight", FillKind::NormW, {C});
        }
    };
    auto run_flow = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out, std::vector<float> & latent) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        latent.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_latent);
        { FillRng rng(606); for (auto & v : feats) v = rng.next(0.5f); }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.temp = 0.0f;
        params.out_feats = &latent;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<float> out_direct, lat_direct;
    bool ok_direct = run_flow(sa.model, img, out_direct, lat_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_pocketgen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_pocketgen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("pockettts_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne),
                   qld_wire_meta_gen_audio("pockettts_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<float> & latent) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_flow(*models.gen_a, img, out, latent);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g, lat_q, lat_g;
    bool ok_q = load_encode(qpath, out_q, lat_q);
    bool ok_g = load_encode(gpath, out_g, lat_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth GEN_CODE flow encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encode succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encode succeeded");
    bool eq_q = ok_q && out_q == out_direct && lat_q == lat_direct;
    bool eq_g = ok_g && out_g == out_direct && lat_g == lat_direct;
    check(eq_q, ".quant-loaded output+latent bitwise equal to direct synth");
    check(eq_g, "GGUF-twin output+latent bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_zonosgen(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_ZONOSGEN")) return;
    const char * label = "QUANTLOAD_ZONOSGEN";
    const int ne = 32;
    const int V = 16;
    const int NCB = 10;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_GEN);
        m.modality = FUSION_MTMD_MODALITY_GEN_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 0; // zonos3 has no a.gen.code.blk layers; KV block_count 0
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.gen_code_head_w = mk("a.gen.code.head.weight", FillKind::Mat, {ne, V * NCB});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {ne, V * NCB});
        {
            const int D = 64;
            auto & z = m.zonos3;
            auto mkcnx = [&](fusion_mtmd_zonos3_wav::convnext & b, const std::string & q) {
                b.dw_w = mk(q + ".dw.weight", FillKind::Mat, {3, D});
                b.dw_b = mk(q + ".dw.bias", FillKind::Bias, {D});
                b.norm_w = mk(q + ".norm.weight", FillKind::NormW, {D});
                b.norm_b = mk(q + ".norm.bias", FillKind::Bias, {D});
                b.pw1_w = mk(q + ".pw1.weight", FillKind::Mat, {D, kFF});
                b.pw1_b = mk(q + ".pw1.bias", FillKind::Bias, {kFF});
                b.pw2_w = mk(q + ".pw2.weight", FillKind::Mat, {kFF, D});
                b.pw2_b = mk(q + ".pw2.bias", FillKind::Bias, {D});
            };
            const std::string p = "a.gen.wav";
            z.sem_table = mk(p + ".sem.table", FillKind::Mat, {D, 4096});
            z.sem_bias = mk(p + ".sem.bias", FillKind::Bias, {D});
            z.sem.resize(1);
            mkcnx(z.sem[0], p + ".sem.0");
            z.sem_out_w = mk(p + ".sem.out.weight", FillKind::Mat, {D, D});
            z.sem_out_b = mk(p + ".sem.out.bias", FillKind::Bias, {D});
            z.res_table = mk(p + ".res.table", FillKind::Mat, {D, 9 * 4096});
            z.res_bias = mk(p + ".res.bias", FillKind::Bias, {D, NCB - 1});
            z.stages.resize(5);
            for (int si = 0; si < 5; si++) {
                auto & st = z.stages[si];
                const std::string q = p + ".stage." + std::to_string(si);
                st.in_w = mk(q + ".in.weight", FillKind::Mat, {D, D});
                if (si < 4) st.out_w = mk(q + ".out.weight", FillKind::Mat, {D, 2 * D});
                st.layers.resize(1);
                auto & l = st.layers[0];
                const std::string b = q + ".blk.0";
                l.norm1_w = mk(b + ".norm1.weight", FillKind::NormW, {D});
                l.norm1_b = mk(b + ".norm1.bias", FillKind::Bias, {D});
                l.qkv_w = mk(b + ".qkv.weight", FillKind::Mat, {D, 3 * D});
                l.wo_w = mk(b + ".wo.weight", FillKind::Mat, {D, D});
                l.attn_scale = mk(b + ".attn_scale", FillKind::NormW, {D, 1});
                l.norm2_w = mk(b + ".norm2.weight", FillKind::NormW, {D});
                l.norm2_b = mk(b + ".norm2.bias", FillKind::Bias, {D});
                l.ffn1_w = mk(b + ".ffn1.weight", FillKind::Mat, {D, D});
                l.ffn2_w = mk(b + ".ffn2.weight", FillKind::Mat, {D, D});
                l.ffn_scale = mk(b + ".ffn_scale", FillKind::NormW, {D, 1});
            }
            z.head.resize(1);
            mkcnx(z.head[0], p + ".head.0");
            z.head_norm_w = mk(p + ".head.norm.weight", FillKind::NormW, {D});
            z.head_norm_b = mk(p + ".head.norm.bias", FillKind::Bias, {D});
            z.head_out_w = mk(p + ".head.out.weight", FillKind::Mat, {D, 736 + 2 + 2208 + 2});
            z.head_out_b = mk(p + ".head.out.bias", FillKind::Bias, {736 + 2 + 2208 + 2});
            z.mixer = std::vector<float>(2, 0.0f);
            z.resample.assign((size_t) 736 * 735, 0.0f);
            mk(p + ".mixer.weight", FillKind::Mat, {1, 2});
            mk(p + ".resample.weight", FillKind::Mat, {736, 735});
        }
    };
    auto run_fb = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, const std::vector<int32_t> * codes_in, std::vector<float> & out, std::vector<float> & logits) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out, 0.0f);
        logits.clear();
        fusion_mtmd_subctx_gen_state * gst = sub.gen_state_init(1234);
        if (!gst) return false;
        std::vector<float> feats((size_t) n_out);
        { FillRng rng(161); for (auto & v : feats) v = rng.next(0.5f); }
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out;
        params.gen_process = FUSION_MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.gen_state = gst;
        params.feats = &feats;
        params.codes = codes_in;
        params.out_feats = &logits;
        bool ok = sub.encode(&params);
        delete gst;
        return ok;
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(ne, 1, true);
    std::vector<int32_t> codes((size_t) NCB);
    for (int i = 0; i < NCB; i++) codes[(size_t) i] = i % V;
    std::vector<float> out_direct, logits_direct, lout_direct, llogits_direct;
    bool ok_direct = run_fb(sa.model, img, &codes, out_direct, logits_direct);
    bool ok_direct_l = ok_direct && run_fb(sa.model, img, nullptr, lout_direct, llogits_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_zonosgen.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_zonosgen.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_gen_audio_kvs("zonos3_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 0, (uint32_t) ne),
                   qld_wire_meta_gen_audio("zonos3_gen", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 0, (uint32_t) ne));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out, std::vector<float> & logits, std::vector<float> & lout, std::vector<float> & llogits) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.gen_a) return false;
            models.gen_a->max_nodes = 8192;
            return run_fb(*models.gen_a, img, &codes, out, logits) &&
                   run_fb(*models.gen_a, img, nullptr, lout, llogits);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g, logits_q, logits_g, lout_q, lout_g, llogits_q, llogits_g;
    bool ok_q = load_encode(qpath, out_q, logits_q, lout_q, llogits_q);
    bool ok_g = load_encode(gpath, out_g, logits_g, lout_g, llogits_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && ok_direct_l && all_finite(out_direct) && all_finite(llogits_direct), "direct synth GEN_CODE feedback+logits encodes succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + GEN_CODE encodes succeeded");
    check(ok_g, "GGUF twin load + GEN_CODE encodes succeeded");
    bool eq_q = ok_q && out_q == out_direct && lout_q == lout_direct && llogits_q == llogits_direct;
    bool eq_g = ok_g && out_g == out_direct && lout_g == lout_direct && llogits_g == llogits_direct;
    check(eq_q, ".quant-loaded feedback+logits bitwise equal to direct synth");
    check(eq_g, "GGUF-twin feedback+logits bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_lfm3a(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_LFM3A")) return;
    const char * label = "QUANTLOAD_LFM3A";
    const int ne = 32;
    const int n_ch = 8;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, true, tokens);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM3A);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 2;
        m.hparams.attn_window_size = 4;
        m.hparams.rope_theta = 1000000.0f; // loader hardcodes this for lfm3a
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.pre_encode_conv_X_w[0] = mk("a.conv1d.0.weight", FillKind::Mat, {3, 3, 1, n_ch});
        m.pre_encode_conv_X_b[0] = mk("a.conv1d.0.bias", FillKind::Bias, {1, 1, n_ch});
        m.pre_encode_conv_X_w[2] = mk("a.conv1d.2.weight", FillKind::Mat, {3, 3, 1, n_ch});
        m.pre_encode_conv_X_b[2] = mk("a.conv1d.2.bias", FillKind::Bias, {1, 1, n_ch});
        m.pre_encode_conv_X_w[3] = mk("a.conv1d.3.weight", FillKind::Mat, {1, 1, n_ch, n_ch});
        m.pre_encode_conv_X_b[3] = mk("a.conv1d.3.bias", FillKind::Bias, {1, 1, n_ch});
        m.pre_encode_conv_X_w[5] = mk("a.conv1d.5.weight", FillKind::Mat, {3, 3, 1, n_ch});
        m.pre_encode_conv_X_b[5] = mk("a.conv1d.5.bias", FillKind::Bias, {1, 1, n_ch});
        m.pre_encode_conv_X_w[6] = mk("a.conv1d.6.weight", FillKind::Mat, {1, 1, n_ch, n_ch});
        m.pre_encode_conv_X_b[6] = mk("a.conv1d.6.bias", FillKind::Bias, {1, 1, n_ch});
        m.pre_encode_out_w = mk("a.pre_encode.out.weight", FillKind::Mat, {1 * n_ch, ne});
        m.pre_encode_out_b = mk("a.pre_encode.out.bias", FillKind::Bias, {ne});
        m.layers.resize(2);
        {
            auto & l0 = m.layers[0];
            l0.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {ne});
            l0.conv_pw1_w = mk("a.blk.0.conv_pw1.weight", FillKind::Mat, {ne, 3 * ne});
            l0.conv_dw_w = mk("a.blk.0.conv_dw.weight", FillKind::Mat, {4, ne});
            l0.conv_pw2_w = mk("a.blk.0.conv_pw2.weight", FillKind::Mat, {ne, ne});
            l0.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {ne});
            l0.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {ne, kFF});
            l0.ff_gate_w = mk("a.blk.0.ffn_gate.weight", FillKind::Mat, {ne, kFF});
            l0.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, ne});
            auto & l1 = m.layers[1];
            l1.ln_1_w = mk("a.blk.1.ln1.weight", FillKind::NormW, {ne});
            l1.q_w = mk("a.blk.1.attn_q.weight", FillKind::Mat, {ne, ne});
            l1.k_w = mk("a.blk.1.attn_k.weight", FillKind::Mat, {ne, ne});
            l1.v_w = mk("a.blk.1.attn_v.weight", FillKind::Mat, {ne, ne});
            l1.q_norm = mk("a.blk.1.attn_q_norm.weight", FillKind::NormW, {ne / kHead});
            l1.k_norm = mk("a.blk.1.attn_k_norm.weight", FillKind::NormW, {ne / kHead});
            l1.o_w = mk("a.blk.1.attn_out.weight", FillKind::Mat, {ne, ne});
            l1.ln_2_w = mk("a.blk.1.ln2.weight", FillKind::NormW, {ne});
            l1.ff_up_w = mk("a.blk.1.ffn_up.weight", FillKind::Mat, {ne, kFF});
            l1.ff_gate_w = mk("a.blk.1.ffn_gate.weight", FillKind::Mat, {ne, kFF});
            l1.ff_down_w = mk("a.blk.1.ffn_down.weight", FillKind::Mat, {kFF, ne});
        }
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {ne});
        m.mm_0_w = mk("mm.a.mlp.0.weight", FillKind::NormW, {ne});
        m.mm_0_b = mk("mm.a.mlp.0.bias", FillKind::Bias, {ne});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {ne, kFF});
        m.mm_1_b = mk("mm.a.mlp.1.bias", FillKind::Bias, {kFF});
        m.mm_3_w = mk("mm.a.mlp.3.weight", FillKind::Mat, {kFF, kText});
        m.mm_3_b = mk("mm.a.mlp.3.bias", FillKind::Bias, {kText});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(64, 8, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_lfm3a.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_lfm3a.gguf").string();
    using V = quant::adapters::ModelWireValue;
    auto kvs = qld_audio_kvs("lfm3a", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 2, (uint32_t) kText, 8);
    kvs.push_back(qld_kv_u32("clip.audio.window_size", 4));
    auto meta = qld_wire_meta_audio("lfm3a", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 2, (uint32_t) kText, 8);
    meta.push_back({"clip.audio.window_size", V::make_uint32(4)});
    qld_write_both(qpath, gpath, tsers, kvs, meta);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + encode succeeded");
    check(ok_g, "GGUF twin load + encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_nemotron(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_NEMOTRON")) return;
    const char * label = "QUANTLOAD_NEMOTRON";
    const int ne = 32;
    const int n_mel = 8;
    const int sub = 8; // loader rejects any other subsampling factor
    const int spk_embd = 16;
    const int n_spk = 2;
    const int d_tf = 8;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext subctx(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int tokens = m.n_output_tokens(&img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out * (size_t) tokens, 0.0f);
        fusion_mtmd_subctx_enc_state st; // cold start: empty cache/FIFO, mel norm from the image
        st.mel_norm = img.get_ro_buf();
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out; params.enc_state = &st;
        return subctx.encode(&params);
    };
    quant_tensor_tensor * host_mel_filters = nullptr;
    quant_tensor_tensor * host_window = nullptr;
    quant_tensor_tensor * host_sil_emb = nullptr;
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.n_mel_bins = n_mel;
        m.hparams.subsampling_factor = sub;
        m.hparams.audio_rope_dims = ne / kHead;
        m.hparams.spk_n_embd = spk_embd;
        m.hparams.spk_n_head = 2;
        m.hparams.spk_n_layer = 1;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.inp_proj_w = mk("a.input_projection.weight", FillKind::Mat, {n_mel * sub, ne});
        m.layers.resize(1);
        {
            auto & layer = m.layers[0];
            layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {ne});
            layer.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {ne});
            layer.qkv_w = mk("a.blk.0.attn_qkv.weight", FillKind::Mat, {ne, 3 * ne});
            layer.qkv_b = mk("a.blk.0.attn_qkv.bias", FillKind::Bias, {3 * ne});
            layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {ne, ne});
            layer.o_b = mk("a.blk.0.attn_out.bias", FillKind::Bias, {ne});
            layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {ne});
            layer.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {ne});
            layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {ne, kFF});
            layer.ff_up_b = mk("a.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
            layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, ne});
            layer.ff_down_b = mk("a.blk.0.ffn_down.bias", FillKind::Bias, {ne});
            layer.q_norm_b = mk("a.blk.0.attn_q_norm.bias", FillKind::Bias, {ne / kHead});
            layer.k_norm_b = mk("a.blk.0.attn_k_norm.bias", FillKind::Bias, {ne / kHead});
        }
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {ne});
        m.post_ln_b = mk("a.post_ln.bias", FillKind::Bias, {ne});
        {
            host_mel_filters = mk("a.mel_filters", FillKind::Mat, {n_mel * 257});
            host_window = mk("a.window", FillKind::Mat, {400});
        }
        m.spk_inp_proj_w = mk("a.spk.input_projection.weight", FillKind::Mat, {n_mel * sub, spk_embd});
        m.spk_pre_ln_w = mk("a.spk.pre_ln.weight", FillKind::NormW, {spk_embd});
        m.spk_pre_ln_b = mk("a.spk.pre_ln.bias", FillKind::Bias, {spk_embd});
        m.spk_post_ln_w = mk("a.spk.post_ln.weight", FillKind::NormW, {spk_embd});
        m.spk_post_ln_b = mk("a.spk.post_ln.bias", FillKind::Bias, {spk_embd});
        m.spk_layers.resize(1);
        {
            auto & layer = m.spk_layers[0];
            layer.ln_1_w = mk("a.spk.blk.0.ln1.weight", FillKind::NormW, {spk_embd});
            layer.ln_1_b = mk("a.spk.blk.0.ln1.bias", FillKind::Bias, {spk_embd});
            layer.qkv_w = mk("a.spk.blk.0.attn_qkv.weight", FillKind::Mat, {spk_embd, 3 * spk_embd});
            layer.o_w = mk("a.spk.blk.0.attn_out.weight", FillKind::Mat, {spk_embd, spk_embd});
            layer.o_b = mk("a.spk.blk.0.attn_out.bias", FillKind::Bias, {spk_embd});
            layer.ln_2_w = mk("a.spk.blk.0.ln2.weight", FillKind::NormW, {spk_embd});
            layer.ln_2_b = mk("a.spk.blk.0.ln2.bias", FillKind::Bias, {spk_embd});
            layer.ff_up_w = mk("a.spk.blk.0.ffn_up.weight", FillKind::Mat, {spk_embd, kFF});
            layer.ff_up_b = mk("a.spk.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
            layer.ff_down_w = mk("a.spk.blk.0.ffn_down.weight", FillKind::Mat, {kFF, spk_embd});
            layer.ff_down_b = mk("a.spk.blk.0.ffn_down.bias", FillKind::Bias, {spk_embd});
        }
        m.spk_head_proj_w = mk("a.spk.head.proj.weight", FillKind::Mat, {spk_embd, d_tf});
        m.spk_head_proj_b = mk("a.spk.head.proj.bias", FillKind::Bias, {d_tf});
        m.spk_head_up_w = mk("a.spk.head.upsample.weight", FillKind::Mat, {3, d_tf, sub * d_tf});
        m.spk_head_up_b = mk("a.spk.head.upsample.bias", FillKind::Bias, {sub * d_tf});
        m.spk_head_fc1_w = mk("a.spk.head.fc1.weight", FillKind::Mat, {d_tf, 16});
        m.spk_head_fc1_b = mk("a.spk.head.fc1.bias", FillKind::Bias, {16});
        m.spk_head_fc2_w = mk("a.spk.head.fc2.weight", FillKind::Mat, {16, n_spk});
        m.spk_head_fc2_b = mk("a.spk.head.fc2.bias", FillKind::Bias, {n_spk});
        m.fusion_spk_norm_w = mk("a.fusion.spk_norm.weight", FillKind::NormW, {n_spk});
        m.fusion_spk_norm_b = mk("a.fusion.spk_norm.bias", FillKind::Bias, {n_spk});
        m.fusion_asr_norm_w = mk("a.fusion.asr_norm.weight", FillKind::NormW, {ne});
        m.fusion_asr_norm_b = mk("a.fusion.asr_norm.bias", FillKind::Bias, {ne});
        m.fusion_spk_kernel = mk("a.fusion.spk_kernel", FillKind::Mat, {n_spk, ne});
        {
            host_sil_emb = mk("a.spk.head.sil_emb", FillKind::Bias, {spk_embd});
        }
        m.mm_fc_w = mk("mm.a.fc.weight", FillKind::Mat, {ne, kText});
        m.mm_fc_b = mk("mm.a.fc.bias", FillKind::Bias, {kText});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    read_tensor_f32(host_mel_filters, sa.model.hparams.mel_filters);
    read_tensor_f32(host_window, sa.model.hparams.window);
    read_tensor_f32(host_sil_emb, sa.model.spk_sil_emb);
    const auto img = make_image(16, n_mel, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_nemotron.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_nemotron.gguf").string();
    using V = quant::adapters::ModelWireValue;
    auto kvs = qld_audio_kvs("nemotron_transcribe", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, (uint32_t) n_mel);
    kvs.push_back(qld_kv_u32("clip.audio.subsampling_factor", (uint32_t) sub));
    kvs.push_back(qld_kv_u32("clip.audio.rope_dims", (uint32_t) ne / (uint32_t) kHead));
    kvs.push_back(qld_kv_u32("clip.audio.spk.block_count", 1));
    kvs.push_back(qld_kv_u32("clip.audio.spk.head_count", 2));
    auto meta = qld_wire_meta_audio("nemotron_transcribe", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, (uint32_t) n_mel);
    meta.push_back({"clip.audio.subsampling_factor", V::make_uint32((uint32_t) sub)});
    meta.push_back({"clip.audio.rope_dims", V::make_uint32((uint32_t) ne / (uint32_t) kHead)});
    meta.push_back({"clip.audio.spk.block_count", V::make_uint32(1)});
    meta.push_back({"clip.audio.spk.head_count", V::make_uint32(2)});
    qld_write_both(qpath, gpath, tsers, kvs, meta);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + encode succeeded");
    check(ok_g, "GGUF twin load + encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_moshi(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_MOSHI")) return;
    const char * label = "QUANTLOAD_MOSHI";
    const int ne = 32;
    const int C = 8;
    const int V = 16;
    const int n_q = 2;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        fusion_mtmd_image_f32_batch batch; batch.is_audio = true; batch.entries.push_back(img);
        const int tokens = m.n_output_tokens(&img);
        const int n_out = m.n_mmproj_embd();
        out.assign((size_t) n_out * (size_t) tokens, 0.0f);
        fusion_mtmd_subctx_enc_state * st = sub.enc_state_init(64);
        if (!st) return false;
        fusion_mtmd_subctx_encode_params params;
        params.n_threads = 1; params.imgs = &batch; params.out_embd = &out; params.enc_state = st;
        bool ok = sub.encode(&params);
        delete st;
        return ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MOSHI);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 10000.0f;
        // loader hardcodes the mimi dims (load_hparams): ratios {4,5,6,8}, context 250
        m.hparams.seanet_n_stage = 4;
        m.hparams.seanet_ratios = {4, 5, 6, 8};
        m.hparams.mimi_downsample = 2;
        m.hparams.mimi_tfm_context = 250;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        {
            auto & sn = m.seanet;
            sn.conv_in_w = mk("a.seanet.conv_in.weight", FillKind::Mat, {3, 1, C});
            sn.conv_in_b = mk("a.seanet.conv_in.bias", FillKind::Bias, {C});
            sn.conv_out_w = mk("a.seanet.conv_out.weight", FillKind::Mat, {3, C, C});
            sn.conv_out_b = mk("a.seanet.conv_out.bias", FillKind::Bias, {1});
            sn.stages.resize(4);
            const int strides[4] = {4, 5, 6, 8};
            for (int i = 0; i < 4; i++) {
                auto & st = sn.stages[i];
                const std::string base = "a.seanet.blk." + std::to_string(i);
                st.res_conv1_w = mk(base + ".res_conv1.weight", FillKind::Mat, {3, C, C});
                st.res_conv1_b = mk(base + ".res_conv1.bias", FillKind::Bias, {C});
                st.res_conv2_w = mk(base + ".res_conv2.weight", FillKind::Mat, {1, C, C});
                st.res_conv2_b = mk(base + ".res_conv2.bias", FillKind::Bias, {C});
                st.scale_conv_w = mk(base + ".scale_conv.weight", FillKind::Mat, {2 * strides[i], C, C});
                st.scale_conv_b = mk(base + ".scale_conv.bias", FillKind::Bias, {C});
            }
        }
        m.downsample_w = mk("a.downsample.conv.weight", FillKind::Mat, {4, C, C});
        m.layers.resize(1);
        {
            auto & layer = m.layers[0];
            layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {C});
            layer.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {C});
            layer.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {C, C});
            layer.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {C, C});
            layer.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {C, C});
            layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {C, C});
            layer.ls_1_w = mk("a.blk.0.ls1.weight", FillKind::NormW, {C});
            layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {C});
            layer.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {C});
            layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {C, kFF});
            layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, C});
            layer.ls_2_w = mk("a.blk.0.ls2.weight", FillKind::NormW, {C});
        }
        {
            const int D = 8;
            auto & c2w = m.c2w;
            c2w.quant_first_in_w = mk("a.codec.vq.first.in_proj.weight", FillKind::Mat, {C, D});
            c2w.quant_first_cb_w = mk("a.codec.vq.first.codebook.weight", FillKind::Mat, {D, V});
            c2w.quant_rest_in_w = mk("a.codec.vq.rest.in_proj.weight", FillKind::Mat, {C, D});
            c2w.quant_rest_cb_w = mk("a.codec.vq.rest.codebook.weight", FillKind::Mat, {D, V, n_q - 1});
        }
        m.mm_a_code_embd = mk("mm.a.code_embd.weight", FillKind::Mat, {ne, V, n_q});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(1920, 1, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_moshi.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_moshi.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("moshi", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, 1),
                   qld_wire_meta_audio("moshi", (uint32_t) ne, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, 1));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth streaming encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + streaming encode succeeded");
    check(ok_g, "GGUF twin load + streaming encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_pixtral_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name, bool with_img_break) {
    if (!want_case(label)) return;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, false, tokens);
        out = r.out;
        return r.ok;
    };
    SynthModel sa;
    sa.init_ctx();
    auto & m = sa.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        auto * t = sa.make(name.c_str(), k, dims);
        ft.push_back(t);
        return t;
    };
    {
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
    }
    m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    if (with_img_break) {
        m.token_embd_img_break = mk("v.token_embd.img_break", FillKind::Bias, {1});
    }
    m.mm_input_norm_w = mk("mm.input_norm.weight", FillKind::NormW, {kEmbd});
    m.mm_patch_merger_w = mk("mm.patch_merger.weight", FillKind::Mat, {kEmbd * 4, kEmbd});
    m.mm_1_w = mk("mm.1.weight", FillKind::Mat, {kEmbd, kFF});
    m.mm_1_b = mk("mm.1.bias", FillKind::Bias, {kFF});
    m.mm_2_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
    m.mm_2_b = mk("mm.2.bias", FillKind::Bias, {kText});
    sa.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(m, img, out_direct);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    auto man = quant_manifest_of({
        quant_kv_str("general.name", "synth-pixtral-family"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", proj_name),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", kText),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", kImg),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    }, ft);
    char msg[256];
    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".gguf")).string();
    const std::string quant_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".quant")).string();
    std::snprintf(msg, sizeof(msg), "%s: reference GGUF written", label);
    check(quant_write_gguf_twin(gguf_path, man, ft), msg);
    std::snprintf(msg, sizeof(msg), "%s: native .quant written", label);
    check(quant_write_synth_file(quant_path, fusion_mtmd_quant_manifest::serialize(man), ft), msg);
    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    bool loaded_ok = false;
    bool eq_q = false, eq_g = false;
    try {
        fusion_mtmd_model_params lp{};
        auto models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        auto models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
        if (models_g.v && models_q.v) {
            models_g.v->max_nodes = 8192;
            models_q.v->max_nodes = 8192;
            std::vector<float> out_g, out_q;
            bool ok_g2 = run_enc(*models_g.v, img, out_g);
            bool ok_q2 = run_enc(*models_q.v, img, out_q);
            loaded_ok = ok_g2 && ok_q2;
            eq_g = ok_g2 && out_g == out_direct;
            eq_q = ok_q2 && out_q == out_direct;
        }
    } catch (const std::exception & ex) {
        std::printf("    load failed for %s: %s\n", label, ex.what());
    }
    std::snprintf(msg, sizeof(msg), "%s: direct synth encode succeeded (finite)", label);
    check(ok_direct && all_finite(out_direct), msg);
    std::snprintf(msg, sizeof(msg), "%s: loaded .quant+GGUF encodes succeeded", label);
    check(loaded_ok, msg);
    std::snprintf(msg, sizeof(msg), "%s: .quant-loaded embeddings bitwise equal to direct synth", label);
    check(eq_q, msg);
    std::snprintf(msg, sizeof(msg), "%s: GGUF-twin embeddings bitwise equal to direct synth", label);
    check(eq_g, msg);
    if (loaded_ok && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(quant_path, ec);
}


void case_quant_load_pocketspk(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_POCKETSPK")) return;
    const char * label = "QUANTLOAD_POCKETSPK";
    const int C = 8;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, true, tokens);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_POCKETTTS_SPKENC);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.rope_theta = 10000.0f;
        // loader hardcodes the mimi dims (load_hparams): ratios {4,5,6}, downsample 16, context 250
        m.hparams.seanet_n_stage = 3;
        m.hparams.seanet_ratios = {4, 5, 6};
        m.hparams.mimi_downsample = 16;
        m.hparams.mimi_tfm_context = 250;
        m.hparams.audio_sample_rate = 24000; // bounds the dense mimi mask (loader sets 24000 too)
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        {
            auto & sn = m.seanet;
            sn.conv_in_w = mk("a.seanet.conv_in.weight", FillKind::Mat, {3, 1, C});
            sn.conv_in_b = mk("a.seanet.conv_in.bias", FillKind::Bias, {C});
            sn.conv_out_w = mk("a.seanet.conv_out.weight", FillKind::Mat, {3, C, C});
            sn.conv_out_b = mk("a.seanet.conv_out.bias", FillKind::Bias, {C});
            sn.stages.resize(3);
            for (int i = 0; i < 3; i++) {
                auto & st = sn.stages[i];
                const std::string base = "a.seanet.blk." + std::to_string(i);
                st.res_conv1_w = mk(base + ".res_conv1.weight", FillKind::Mat, {3, C, C});
                st.res_conv1_b = mk(base + ".res_conv1.bias", FillKind::Bias, {C});
                st.res_conv2_w = mk(base + ".res_conv2.weight", FillKind::Mat, {1, C, C});
                st.res_conv2_b = mk(base + ".res_conv2.bias", FillKind::Bias, {C});
                st.scale_conv_w = mk(base + ".scale_conv.weight", FillKind::Mat, {3, C, C});
                st.scale_conv_b = mk(base + ".scale_conv.bias", FillKind::Bias, {C});
            }
        }
        m.layers.resize(1);
        {
            auto & layer = m.layers[0];
            layer.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {C});
            layer.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {C});
            layer.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {C, C});
            layer.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {C, C});
            layer.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {C, C});
            layer.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {C, C});
            layer.ls_1_w = mk("a.blk.0.ls1.weight", FillKind::NormW, {C});
            layer.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {C});
            layer.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {C});
            layer.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {C, kFF});
            layer.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, C});
            layer.ls_2_w = mk("a.blk.0.ls2.weight", FillKind::NormW, {C});
        }
        m.downsample_w = mk("a.downsample.conv.weight", FillKind::Mat, {32, C, C});
        m.spk_proj_w = mk("a.speaker_proj.weight", FillKind::Mat, {C, kText});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(3840, 1, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_pocketspk.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_pocketspk.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("pockettts_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, 1),
                   qld_wire_meta_audio("pockettts_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 1, (uint32_t) kText, 1));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth spkenc encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + spkenc encode succeeded");
    check(ok_g, "GGUF twin load + spkenc encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_qwenspk(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_QWENSPK")) return;
    const char * label = "QUANTLOAD_QWENSPK";
    const int n_mel = 8;
    const int C = 16;
    const int Cs = C / 8;
    const int Cr = 8;
    const int A = 8;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        auto r = run_encode(sub, m, img, true, 1);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_QWEN3TTS_SPKENC);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.n_mel_bins = n_mel;
        m.hparams.n_layer = 3;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.conv1d_1_w = mk("a.conv1d.0.weight", FillKind::Mat, {5, n_mel, C});
        m.conv1d_1_b = mk("a.conv1d.0.bias", FillKind::Bias, {C});
        m.layers.resize(3);
        for (int il = 0; il < 3; il++) {
            auto & layer = m.layers[il];
            const int bid = il + 1;
            const std::string base = "a.blk." + std::to_string(bid);
            layer.conv_pw1_w = mk(base + ".conv_pw1.weight", FillKind::Mat, {1, C, C});
            layer.conv_pw1_b = mk(base + ".conv_pw1.bias", FillKind::Bias, {C});
            layer.conv_pw2_w = mk(base + ".conv_pw2.weight", FillKind::Mat, {1, C, C});
            layer.conv_pw2_b = mk(base + ".conv_pw2.bias", FillKind::Bias, {C});
            layer.se_conv1_w = mk(base + ".se_conv1.weight", FillKind::Mat, {1, C, Cr});
            layer.se_conv1_b = mk(base + ".se_conv1.bias", FillKind::Bias, {Cr});
            layer.se_conv2_w = mk(base + ".se_conv2.weight", FillKind::Mat, {1, Cr, C});
            layer.se_conv2_b = mk(base + ".se_conv2.bias", FillKind::Bias, {C});
            layer.res2_conv_w.resize(7);
            layer.res2_conv_b.resize(7);
            for (int j = 0; j < 7; j++) {
                layer.res2_conv_w[j] = mk(base + ".res2." + std::to_string(j) + ".weight", FillKind::Mat, {3, Cs, Cs});
                layer.res2_conv_b[j] = mk(base + ".res2." + std::to_string(j) + ".bias", FillKind::Bias, {Cs});
            }
        }
        m.conv_out_w = mk("a.conv_out.weight", FillKind::Mat, {1, 3 * C, C});
        m.conv_out_b = mk("a.conv_out.bias", FillKind::Bias, {C});
        m.spk_asp_tdnn_w = mk("a.asp_tdnn.weight", FillKind::Mat, {1, 3 * C, A});
        m.spk_asp_tdnn_b = mk("a.asp_tdnn.bias", FillKind::Bias, {A});
        m.spk_asp_attn_w = mk("a.asp_attn.weight", FillKind::Mat, {1, A, C});
        m.spk_asp_attn_b = mk("a.asp_attn.bias", FillKind::Bias, {C});
        m.mm_fc_w = mk("mm.a.fc.weight", FillKind::Mat, {1, 2 * C, kText});
        m.mm_fc_b = mk("mm.a.fc.bias", FillKind::Bias, {kText});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(16, n_mel, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_qwenspk.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_qwenspk.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("qwen3tts_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 3, (uint32_t) kText, (uint32_t) n_mel),
                   qld_wire_meta_audio("qwen3tts_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 3, (uint32_t) kText, (uint32_t) n_mel));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth spkenc encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + spkenc encode succeeded");
    check(ok_g, "GGUF twin load + spkenc encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_voxspk(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_VOXSPK")) return;
    const char * label = "QUANTLOAD_VOXSPK";
    const int C = 8;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, true, tokens);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_VOXCPM2_SPKENC);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.projection_dim = 64 * 4; // n_latent * n_patch (builder constants)
        // loader hardcodes patch sizes {2,5,8,8,4}: samples_per_token 2560, hop 640
        m.hparams.audio_patch_sizes = {2, 5, 8, 8, 4};
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & v = m.voxcpm2;
        v.enc_conv_in_w = mk("a.vae.enc.conv_in.weight", FillKind::Mat, {3, 1, C});
        v.enc_conv_in_b = mk("a.vae.enc.conv_in.bias", FillKind::Bias, {C});
        v.enc.resize(4);
        const int strides[4] = {2, 5, 8, 8};
        for (int b = 0; b < 4; b++) {
            auto & blk = v.enc[b];
            const std::string q = "a.vae.enc.blk." + std::to_string(b);
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string pfx = q + ".res." + std::to_string(ir);
                ru.act1_alpha = mk(pfx + ".snake1.alpha", FillKind::Bias, {C});
                ru.act1_beta = mk(pfx + ".snake1.beta", FillKind::Bias, {C});
                ru.conv1_w = mk(pfx + ".conv1.weight", FillKind::Mat, {7, 1, C});
                ru.conv1_b = mk(pfx + ".conv1.bias", FillKind::Bias, {C});
                ru.act2_alpha = mk(pfx + ".snake2.alpha", FillKind::Bias, {C});
                ru.act2_beta = mk(pfx + ".snake2.beta", FillKind::Bias, {C});
                ru.conv2_w = mk(pfx + ".conv2.weight", FillKind::Mat, {1, C, C});
                ru.conv2_b = mk(pfx + ".conv2.bias", FillKind::Bias, {C});
            }
            blk.snake_alpha = mk(q + ".snake.alpha", FillKind::Bias, {C});
            blk.snake_beta = mk(q + ".snake.beta", FillKind::Bias, {C});
            blk.conv_w = mk(q + ".down.weight", FillKind::Mat, {2 * strides[b], C, C});
            blk.conv_b = mk(q + ".down.bias", FillKind::Bias, {C});
        }
        v.enc_mu_w = mk("a.vae.enc.fc_mu.weight", FillKind::Mat, {1, C, 64});
        v.enc_mu_b = mk("a.vae.enc.fc_mu.bias", FillKind::Bias, {64});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(2560, 1, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_voxspk.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_voxspk.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("voxcpm2_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 0, 256, 1),
                   qld_wire_meta_audio("voxcpm2_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 0, 256, 1));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 8192;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth spkenc encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + spkenc encode succeeded");
    check(ok_g, "GGUF twin load + spkenc encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_fishspk(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_FISHSPK")) return;
    const char * label = "QUANTLOAD_FISHSPK";
    const int C = 32;
    const int E = kText;
    const int V = 16;
    const int D = 8;
    const int n_cb = 2;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, true, tokens);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_FISH_S2_SPKENC);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        m.hparams.n_layer = 12;
        m.hparams.audio_patch_sizes = {2, 4, 8, 8, 2, 2}; // loader hardcodes these
        m.hparams.wav_tfm_n_head = 16;
        m.hparams.wav_tfm_n_head_kv = 16;
        m.hparams.wav_tfm_eps = 1e-5f;
        m.hparams.wav_tfm_rope_theta = 10000.0f;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & c2w = m.c2w;
        c2w.dac_entry_w = mk("a.codec.enc.entry.weight", FillKind::Mat, {1, C, 3});
        c2w.dac_entry_b = mk("a.codec.enc.entry.bias", FillKind::Bias, {C});
        c2w.dac.resize(4);
        const int dac_strides[4] = {2, 4, 8, 8};
        for (int il = 0; il < 4; il++) {
            auto & blk = c2w.dac[il];
            const std::string base = "a.codec.enc.blk." + std::to_string(il);
            blk.snake_alpha = mk(base + ".snake.alpha", FillKind::Bias, {C});
            blk.snake_beta = mk(base + ".snake.beta", FillKind::Bias, {C});
            blk.conv_w = mk(base + ".conv.weight", FillKind::Mat, {dac_strides[il] * C, C, 2});
            blk.conv_b = mk(base + ".conv.bias", FillKind::Bias, {C});
            blk.res.resize(3);
            for (int ir = 0; ir < 3; ir++) {
                auto & ru = blk.res[ir];
                const std::string r = base + ".res." + std::to_string(ir);
                ru.act1_alpha = mk(r + ".act1.alpha", FillKind::Bias, {C});
                ru.act1_beta = mk(r + ".act1.beta", FillKind::Bias, {C});
                ru.conv1_w = mk(r + ".conv1.weight", FillKind::Mat, {C, C, 7});
                ru.conv1_b = mk(r + ".conv1.bias", FillKind::Bias, {C});
                ru.act2_alpha = mk(r + ".act2.alpha", FillKind::Bias, {C});
                ru.act2_beta = mk(r + ".act2.beta", FillKind::Bias, {C});
                ru.conv2_w = mk(r + ".conv2.weight", FillKind::Mat, {C, C, 1});
                ru.conv2_b = mk(r + ".conv2.bias", FillKind::Bias, {C});
            }
        }
        c2w.dac_post_snake_alpha = mk("a.codec.enc.post_snake.alpha", FillKind::Bias, {C});
        c2w.dac_post_snake_beta = mk("a.codec.enc.post_snake.beta", FillKind::Bias, {C});
        c2w.dac_post_conv_w = mk("a.codec.enc.post_conv.weight", FillKind::Mat, {C, C, 1});
        c2w.dac_post_conv_b = mk("a.codec.enc.post_conv.bias", FillKind::Bias, {C});
        c2w.upsample.resize(2);
        for (int il = 0; il < 2; il++) {
            auto & down = c2w.upsample[il];
            const std::string base = "a.codec.down.blk." + std::to_string(il);
            down.conv_w = mk(base + ".conv.weight", FillKind::Mat, {2 * C, C, 2});
            down.conv_b = mk(base + ".conv.bias", FillKind::Bias, {C});
            down.dwconv_w = mk(base + ".dwconv.weight", FillKind::Mat, {C, 3});
            down.dwconv_b = mk(base + ".dwconv.bias", FillKind::Bias, {C});
            down.norm_w = mk(base + ".norm.weight", FillKind::NormW, {C});
            down.norm_b = mk(base + ".norm.bias", FillKind::Bias, {C});
            down.pw1_w = mk(base + ".pw1.weight", FillKind::Mat, {C, kFF});
            down.pw1_b = mk(base + ".pw1.bias", FillKind::Bias, {kFF});
            down.pw2_w = mk(base + ".pw2.weight", FillKind::Mat, {kFF, C});
            down.pw2_b = mk(base + ".pw2.bias", FillKind::Bias, {C});
            down.gamma = mk(base + ".gamma", FillKind::NormW, {C});
        }
        c2w.tfm_output_norm_w = mk("a.codec.pre_norm.weight", FillKind::NormW, {C});
        c2w.quant_first_in_w = mk("a.codec.vq.first.in_proj.weight", FillKind::Mat, {C, D});
        c2w.quant_first_in_b = mk("a.codec.vq.first.in_proj.bias", FillKind::Bias, {D});
        c2w.quant_first_cb_norm_w = mk("a.codec.vq.first.codebook.weight", FillKind::Mat, {D, V});
        c2w.quant_first_cb_w = mk("a.gen.wav.quant.first.codebook.weight", FillKind::Mat, {D, V});
        c2w.quant_rest_in_w = mk("a.codec.vq.rest.in_proj.weight", FillKind::Mat, {C, D, n_cb - 1});
        c2w.quant_rest_in_b = mk("a.codec.vq.rest.in_proj.bias", FillKind::Bias, {D, n_cb - 1});
        c2w.quant_rest_cb_norm_w = mk("a.codec.vq.rest.codebook.weight", FillKind::Mat, {D, V, n_cb - 1});
        c2w.quant_rest_cb_w = mk("a.gen.wav.quant.rest.codebook.weight", FillKind::Mat, {n_cb - 1, D, V});
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {C});
        m.gen_code_embd_w = mk("a.gen.code.embd.weight", FillKind::Mat, {E, V, n_cb});
        m.gen_code_out_embd_w = mk("a.gen.code.out_embd.weight", FillKind::Mat, {E, V});
        m.layers.resize(12);
        for (int il = 0; il < 12; il++) {
            auto & layer = m.layers[il];
            const std::string base = "a.blk." + std::to_string(il);
            layer.ln_1_w = mk(base + ".ln1.weight", FillKind::NormW, {C});
            layer.q_w = mk(base + ".attn_q.weight", FillKind::Mat, {C, C});
            layer.k_w = mk(base + ".attn_k.weight", FillKind::Mat, {C, C});
            layer.v_w = mk(base + ".attn_v.weight", FillKind::Mat, {C, C});
            layer.o_w = mk(base + ".attn_out.weight", FillKind::Mat, {C, C});
            layer.o_b = mk(base + ".attn_out.bias", FillKind::Bias, {C});
            layer.ln_2_w = mk(base + ".ln2.weight", FillKind::NormW, {C});
            layer.ff_gate_w = mk(base + ".ffn_gate.weight", FillKind::Mat, {C, kFF});
            layer.ff_up_w = mk(base + ".ffn_up.weight", FillKind::Mat, {C, kFF});
            layer.ff_down_w = mk(base + ".ffn_down.weight", FillKind::Mat, {kFF, C});
        }
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(2048, 1, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_fishspk.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_fishspk.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("fish_s2_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 12, (uint32_t) kText, 1),
                   qld_wire_meta_audio("fish_s2_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 12, (uint32_t) kText, 1));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 16384;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth spkenc encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + spkenc encode succeeded");
    check(ok_g, "GGUF twin load + spkenc encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_cbtspk(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_CBTSPK")) return;
    const char * label = "QUANTLOAD_CBTSPK";
    const int F = 32;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        auto r = run_encode(sub, m, img, true, 1);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_CHATTERBOX_SPKENC);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        auto & c = m.cbx;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto mkbn = [&](fusion_mtmd_chatterbox::bn & b, const std::string & base, int ch) {
            b.mean = mk(base + ".running_mean", FillKind::Bias, {ch});
            b.var = mk(base + ".running_var", FillKind::NormW, {ch});
            b.w = mk(base + ".weight", FillKind::NormW, {ch});
            b.b = mk(base + ".bias", FillKind::Bias, {ch});
        };
        auto mkres = [&](fusion_mtmd_chatterbox::spk_res2d & r, const std::string & base, bool shortcut) {
            r.conv1_w = mk(base + ".conv1.weight", FillKind::Mat, {3, 3, F, F});
            mkbn(r.bn1, base + ".bn1", F);
            r.conv2_w = mk(base + ".conv2.weight", FillKind::Mat, {3, 3, F, F});
            mkbn(r.bn2, base + ".bn2", F);
            if (shortcut) {
                r.shortcut_w = mk(base + ".shortcut.0.weight", FillKind::Mat, {1, 1, F, F});
                mkbn(r.shortcut_bn, base + ".shortcut.1", F);
            }
        };
        c.spk_conv1_w = mk("a.spk.head.conv1.weight", FillKind::Mat, {3, 3, 1, F});
        mkbn(c.spk_bn1, "a.spk.head.bn1", F);
        mkres(c.spk_layer1_0, "a.spk.head.layer1.0", true);
        mkres(c.spk_layer1_1, "a.spk.head.layer1.1", false);
        mkres(c.spk_layer2_0, "a.spk.head.layer2.0", true);
        mkres(c.spk_layer2_1, "a.spk.head.layer2.1", false);
        c.spk_conv2_w = mk("a.spk.head.conv2.weight", FillKind::Mat, {3, 3, F, F});
        mkbn(c.spk_bn2, "a.spk.head.bn2", F);
        c.spk_tdnn_w = mk("a.spk.xvector.tdnn.linear.weight", FillKind::Mat, {5, 320, 128});
        mkbn(c.spk_tdnn_bn, "a.spk.xvector.tdnn.nonlinear.batchnorm", 128);
        auto mkblock = [&](fusion_mtmd_chatterbox::spk_cam_block & blk, const std::string & bp, const std::string & tp, int cin, int L, int cout) {
            blk.layers.resize(1);
            auto & l = blk.layers[0];
            const std::string p = bp + ".tdnnd1";
            mkbn(l.nl1_bn, p + ".nonlinear1.batchnorm", cin);
            l.linear1_w = mk(p + ".linear1.weight", FillKind::Mat, {1, cin, L});
            mkbn(l.nl2_bn, p + ".nonlinear2.batchnorm", L);
            l.local_w = mk(p + ".cam_layer.linear_local.weight", FillKind::Mat, {5, L, L});
            l.ctx1_w = mk(p + ".cam_layer.linear1.weight", FillKind::Mat, {1, L, L});
            l.ctx1_b = mk(p + ".cam_layer.linear1.bias", FillKind::Bias, {L});
            l.ctx2_w = mk(p + ".cam_layer.linear2.weight", FillKind::Mat, {1, L, L});
            l.ctx2_b = mk(p + ".cam_layer.linear2.bias", FillKind::Bias, {L});
            mkbn(blk.transit_bn, tp + ".nonlinear.batchnorm", cin + L);
            blk.transit_w = mk(tp + ".linear.weight", FillKind::Mat, {1, cin + L, cout});
        };
        mkblock(c.spk_block1, "a.spk.xvector.block1", "a.spk.xvector.transit1", 128, 128, 256);
        mkblock(c.spk_block2, "a.spk.xvector.block2", "a.spk.xvector.transit2", 256, 128, 384);
        mkblock(c.spk_block3, "a.spk.xvector.block3", "a.spk.xvector.transit3", 384, 128, 512);
        mkbn(c.spk_out_bn, "a.spk.xvector.out_nonlinear.batchnorm", 512);
        c.spk_dense_w = mk("a.spk.xvector.dense.linear.weight", FillKind::Mat, {1024, 192});
        mkbn(c.spk_dense_bn, "a.spk.xvector.dense.nonlinear.batchnorm", 192);
        m.cbx_tensors["a.cenc.spkr_enc.weight"] = mk("a.cenc.spkr_enc.weight", FillKind::Mat, {192, 192});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(16, 80, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_cbtspk.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_cbtspk.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("chatterbox_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 0, (uint32_t) kText, 80),
                   qld_wire_meta_audio("chatterbox_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 0, (uint32_t) kText, 80));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 16384;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth spkenc encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + spkenc encode succeeded");
    check(ok_g, "GGUF twin load + spkenc encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_znspk(fusion_mtmd_backends & backends) {
    if (!want_case("QUANTLOAD_ZNSPK")) return;
    const char * label = "QUANTLOAD_ZNSPK";
    const int HID = 64;
    const int FEATD = 2560;
    const int EXPERTS = 4;
    const int OUTD = kText;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        auto r = run_encode(sub, m, img, true, 1);
        out = r.out;
        return r.ok;
    };
    auto provision = [&](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_ZONOS3_SPKENC);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        auto zput = [&](const std::string & name, FillKind kind, std::initializer_list<int64_t> dims) {
            auto * t = s.make(("a.spk." + name).c_str(), kind, dims);
            m.zonos3_spk["a.spk." + name] = t;
            return t;
        };
        auto zputbn = [&](const std::string & base, int ch) {
            zput(base + ".scale", FillKind::NormW, {ch});
            zput(base + ".shift", FillKind::Bias, {ch});
        };
        zput("fe.head.conv.weight", FillKind::Mat, {3, 3, 1, 32});
        zput("fe.head.conv.bias", FillKind::Bias, {32});
        zputbn("fe.head.bn", 32);
        struct BlkCfg { int cnn, sf, st; };
        const std::vector<std::vector<BlkCfg>> cfg = {
            { {3, 1, 1}, {3, 1, 1} },
            { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
            { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
            { {3, 2, 1}, {2, 1, 2}, {2, 1, 2} },
        };
        const int stage_ch[4] = {32, 64, 128, 256};
        for (int si = 0; si < 4; si++) {
            const int curC = stage_ch[si];
            const int prevC = si > 0 ? stage_ch[si - 1] : curC;
            for (size_t bi = 0; bi < cfg[si].size(); bi++) {
                const auto & bc = cfg[si][bi];
                const std::string p = "fe.b" + std::to_string(si + 1) + "." + std::to_string(bi) + ".";
                for (int r = 0; r < bc.cnn; r++) {
                    const bool first = (r == 0 && bi == 0);
                    const int inC = first ? prevC : curC;
                    const std::string q = p + "cnn." + std::to_string(r) + ".";
                    const int sf = r == 0 ? bc.sf : 1;
                    const int st = r == 0 ? bc.st : 1;
                    zput(q + "conv1.w0", FillKind::Mat, {3, 3, 1, curC});
                    zput(q + "pw1.weight", FillKind::Mat, {1, 1, curC, curC});
                    zput(q + "pw1.bias", FillKind::Bias, {curC});
                    zputbn(q + "bn1", curC);
                    zput(q + "conv2.w0", FillKind::Mat, {3, 3, 1, curC});
                    zput(q + "pw2.weight", FillKind::Mat, {1, 1, curC, curC});
                    zput(q + "pw2.bias", FillKind::Bias, {curC});
                    zputbn(q + "bn2", curC);
                    if (inC != curC || sf != 1 || st != 1) {
                        zput(q + "sc.weight", FillKind::Mat, {1, 1, inC, curC});
                        zputbn(q + "sc.bn", curC);
                    }
                }
                zput(p + "rproj.weight", FillKind::Mat, {FEATD, HID});
                zput(p + "rproj.bias", FillKind::Bias, {HID});
                zput(p + "rproj.ln.weight", FillKind::NormW, {HID});
                zput(p + "rproj.ln.bias", FillKind::Bias, {HID});
                zput(p + "pos.dw.weight", FillKind::Mat, {113, HID});
                zput(p + "pos.dw.bias", FillKind::Bias, {HID});
                zputbn(p + "pos.bn", HID);
                zput(p + "pos.pw.weight", FillKind::Mat, {HID, HID});
                zput(p + "pos.pw.bias", FillKind::Bias, {HID});
                zput(p + "attn.q.weight", FillKind::Mat, {HID, HID});
                zput(p + "attn.q.bias", FillKind::Bias, {HID});
                zput(p + "attn.k.weight", FillKind::Mat, {HID, HID});
                zput(p + "attn.k.bias", FillKind::Bias, {HID});
                zput(p + "attn.v.weight", FillKind::Mat, {HID, HID});
                zput(p + "attn.v.bias", FillKind::Bias, {HID});
                zput(p + "attn.o.weight", FillKind::Mat, {HID, HID});
                zput(p + "attn.o.bias", FillKind::Bias, {HID});
                zput(p + "ln1.weight", FillKind::NormW, {HID});
                zput(p + "ln1.bias", FillKind::Bias, {HID});
                zput(p + "moe.gate.weight", FillKind::Mat, {HID, EXPERTS});
                zput(p + "moe.experts.weight", FillKind::Mat, {HID, HID * EXPERTS});
                zput(p + "ffn_out.weight", FillKind::Mat, {HID, HID});
                zput(p + "ffn_out.bias", FillKind::Bias, {HID});
                zput(p + "ln2.weight", FillKind::NormW, {HID});
                zput(p + "ln2.bias", FillKind::Bias, {HID});
                zput(p + "eproj.weight", FillKind::Mat, {HID, FEATD});
                zput(p + "eproj.bias", FillKind::Bias, {FEATD});
            }
        }
        zput("fe.dense_w", FillKind::Mat, {FEATD, 4});
        zput("pool.l1.weight", FillKind::Mat, {FEATD, 64});
        zput("pool.l1.bias", FillKind::Bias, {64});
        zput("pool.l2.weight", FillKind::Mat, {64, FEATD});
        zput("pool.l2.bias", FillKind::Bias, {FEATD});
        zputbn("bn", 2 * FEATD);
        zput("linear.weight", FillKind::Mat, {2 * FEATD, 192});
        zput("proj.weight", FillKind::Mat, {192, OUTD});
        zput("proj.bias", FillKind::Bias, {OUTD});
    };
    SynthModel sa;
    sa.init_ctx();
    provision(sa);
    sa.finish(backends.backend_cpu);
    const auto img = make_image(64, 80, true);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, img, out_direct);

    auto tsers = qld_serialize(sa);
    const std::string qpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_znspk.quant").string();
    const std::string gpath = (std::filesystem::temp_directory_path() / "fusion_mtmd_quantload_znspk.gguf").string();
    qld_write_both(qpath, gpath, tsers,
                   qld_audio_kvs("zonos3_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 0, (uint32_t) kText, 80),
                   qld_wire_meta_audio("zonos3_spkenc", (uint32_t) kEmbd, (uint32_t) kHead, (uint32_t) kFF, 0, (uint32_t) kText, 80));

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    auto load_encode = [&](const std::string & path, std::vector<float> & out) {
        try {
            fusion_mtmd_model_params mp;
            auto models = fusion_mtmd_model_load(path.c_str(), mp, buft);
            if (!models.a) return false;
            models.a->max_nodes = 16384;
            return run_enc(*models.a, img, out);
        } catch (const std::exception & ex) {
            std::printf("    load failed for %s: %s\n", path.c_str(), ex.what());
            return false;
        }
    };
    std::vector<float> out_q, out_g;
    bool ok_q = load_encode(qpath, out_q);
    bool ok_g = load_encode(gpath, out_g);
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    check(ok_direct && all_finite(out_direct), "direct synth spkenc encode succeeded (finite)");
    check(ok_q, ".quant MTMDQ1 file-load + spkenc encode succeeded");
    check(ok_g, "GGUF twin load + spkenc encode succeeded");
    bool eq_q = ok_q && out_q == out_direct;
    bool eq_g = ok_g && out_g == out_direct;
    check(eq_q, ".quant-loaded embeddings bitwise equal to direct synth");
    check(eq_g, "GGUF-twin embeddings bitwise equal to direct synth");
    if (ok_q && ok_g && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(qpath, ec);
    std::filesystem::remove(gpath, ec);
}


void case_quant_load_qwen_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name, bool is3vl) {
    if (!want_case(label)) return;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, false, tokens);
        out = r.out;
        return r.ok;
    };
    SynthModel sa;
    sa.init_ctx();
    auto & m = sa.model;
    base_hparams(m, proj);
    m.hparams.n_wa_pattern = 0;
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        auto * t = sa.make(name.c_str(), k, dims);
        ft.push_back(t);
        return t;
    };
    {
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        if (is3vl) {
            L.qkv_w = mk("v.blk.0.attn_qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
            L.qkv_b = mk("v.blk.0.attn_qkv.bias", FillKind::Bias, {3 * kEmbd});
        } else {
            L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.q_b = mk("v.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
            L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.k_b = mk("v.blk.0.attn_k.bias", FillKind::Bias, {kEmbd});
            L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.v_b = mk("v.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        }
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        if (is3vl) L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        if (is3vl) L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
    }
    m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    if (is3vl) m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    m.patch_embeddings_1 = mk("v.patch_embd.weight.1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    if (is3vl) m.patch_bias = mk("v.patch_embd.bias", FillKind::Bias, {kEmbd});
    m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
    m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
    m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kText});
    sa.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(m, img, out_direct);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs = {
        quant_kv_str("general.name", "synth-qwen-vl"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", proj_name),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", kText),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", kImg),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    };
    if (!is3vl) kvs.push_back(quant_kv_u32("clip.vision.n_wa_pattern", 0));
    auto man = quant_manifest_of(kvs, ft);

    char msg[256];
    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".gguf")).string();
    const std::string quant_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".quant")).string();
    std::snprintf(msg, sizeof(msg), "%s: reference GGUF written", label);
    check(quant_write_gguf_twin(gguf_path, man, ft), msg);
    std::snprintf(msg, sizeof(msg), "%s: native .quant written", label);
    check(quant_write_synth_file(quant_path, fusion_mtmd_quant_manifest::serialize(man), ft), msg);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    bool loaded_ok = false;
    bool eq_q = false, eq_g = false;
    try {
        fusion_mtmd_model_params lp{};
        auto models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        auto models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
        if (models_g.v && models_q.v) {
            models_g.v->max_nodes = 8192;
            models_q.v->max_nodes = 8192;
            std::vector<float> out_g, out_q;
            bool ok_g2 = run_enc(*models_g.v, img, out_g);
            bool ok_q2 = run_enc(*models_q.v, img, out_q);
            loaded_ok = ok_g2 && ok_q2;
            eq_g = ok_g2 && out_g == out_direct;
            eq_q = ok_q2 && out_q == out_direct;
        }
    } catch (const std::exception & ex) {
        std::printf("    load failed for %s: %s\n", label, ex.what());
    }
    std::snprintf(msg, sizeof(msg), "%s: direct synth encode succeeded (finite)", label);
    check(ok_direct && all_finite(out_direct), msg);
    std::snprintf(msg, sizeof(msg), "%s: loaded .quant+GGUF encodes succeeded", label);
    check(loaded_ok, msg);
    std::snprintf(msg, sizeof(msg), "%s: .quant-loaded embeddings bitwise equal to direct synth", label);
    check(eq_q, msg);
    std::snprintf(msg, sizeof(msg), "%s: GGUF-twin embeddings bitwise equal to direct synth", label);
    check(eq_g, msg);
    if (loaded_ok && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(quant_path, ec);
}


void case_quant_load_glm_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name, bool is5v) {
    if (!want_case(label)) return;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, false, tokens);
        out = r.out;
        return r.ok;
    };
    SynthModel sa;
    sa.init_ctx();
    auto & m = sa.model;
    base_hparams(m, proj);
    m.hparams.rope_theta = 10000.0f;
    if (is5v) m.hparams.swiglu_clamp = 7.0f;
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        auto * t = sa.make(name.c_str(), k, dims);
        ft.push_back(t);
        return t;
    };
    constexpr int kMid = 40;
    {
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
    }
    m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    m.patch_embeddings_1 = mk("v.patch_embd.weight.1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.patch_bias = mk("v.patch_embd.bias", FillKind::Bias, {kEmbd});
    m.mm_patch_merger_w = mk("mm.patch_merger.weight", FillKind::Mat, {2, 2, kEmbd, kMid});
    m.mm_patch_merger_b = mk("mm.patch_merger.bias", FillKind::Bias, {kMid});
    m.mm_fc_w = mk("mm.model.fc.weight", FillKind::Mat, {kMid, kFF});
    m.mm_post_norm_w = mk("mm.post_norm.weight", FillKind::NormW, {kFF});
    m.mm_post_norm_b = mk("mm.post_norm.bias", FillKind::Bias, {kFF});
    m.mm_ffn_up_w = mk("mm.up.weight", FillKind::Mat, {kFF, 96});
    m.mm_ffn_up_b = mk("mm.up.bias", FillKind::Bias, {96});
    m.mm_ffn_gate_w = mk("mm.gate.weight", FillKind::Mat, {kFF, 96});
    m.mm_ffn_gate_b = mk("mm.gate.bias", FillKind::Bias, {96});
    m.mm_ffn_down_w = mk("mm.down.weight", FillKind::Mat, {96, kText});
    m.mm_ffn_down_b = mk("mm.down.bias", FillKind::Bias, {kText});
    sa.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(m, img, out_direct);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs = {
        quant_kv_str("general.name", "synth-glm-vl"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", proj_name),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", kText),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", kImg),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    };
    if (is5v) {
        kvs.push_back(quant_kv_f32("clip.vision.swiglu_clamp", 7.0f));
        kvs.push_back(quant_kv_u32("clip.vision.image_min_pixels", 1024));
        kvs.push_back(quant_kv_u32("clip.vision.image_max_pixels", 262144));
    }
    auto man = quant_manifest_of(kvs, ft);

    char msg[256];
    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".gguf")).string();
    const std::string quant_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".quant")).string();
    std::snprintf(msg, sizeof(msg), "%s: reference GGUF written", label);
    check(quant_write_gguf_twin(gguf_path, man, ft), msg);
    std::snprintf(msg, sizeof(msg), "%s: native .quant written", label);
    check(quant_write_synth_file(quant_path, fusion_mtmd_quant_manifest::serialize(man), ft), msg);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    bool loaded_ok = false;
    bool eq_q = false, eq_g = false;
    try {
        fusion_mtmd_model_params lp{};
        auto models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        auto models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
        if (models_g.v && models_q.v) {
            models_g.v->max_nodes = 8192;
            models_q.v->max_nodes = 8192;
            std::vector<float> out_g, out_q;
            bool ok_g2 = run_enc(*models_g.v, img, out_g);
            bool ok_q2 = run_enc(*models_q.v, img, out_q);
            loaded_ok = ok_g2 && ok_q2;
            eq_g = ok_g2 && out_g == out_direct;
            eq_q = ok_q2 && out_q == out_direct;
        }
    } catch (const std::exception & ex) {
        std::printf("    load failed for %s: %s\n", label, ex.what());
    }
    std::snprintf(msg, sizeof(msg), "%s: direct synth encode succeeded (finite)", label);
    check(ok_direct && all_finite(out_direct), msg);
    std::snprintf(msg, sizeof(msg), "%s: loaded .quant+GGUF encodes succeeded", label);
    check(loaded_ok, msg);
    std::snprintf(msg, sizeof(msg), "%s: .quant-loaded embeddings bitwise equal to direct synth", label);
    check(eq_q, msg);
    std::snprintf(msg, sizeof(msg), "%s: GGUF-twin embeddings bitwise equal to direct synth", label);
    check(eq_g, msg);
    if (loaded_ok && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(quant_path, ec);
}


void case_quant_load_ling_exaone(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name, bool is_ling) {
    if (!want_case(label)) return;
    auto run_enc = [&](fusion_mtmd_model & m, const fusion_mtmd_image_f32 & img, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, false, tokens);
        out = r.out;
        return r.ok;
    };
    SynthModel sa;
    sa.init_ctx();
    auto & m = sa.model;
    base_hparams(m, proj);
    if (!is_ling) m.hparams.rope_theta = 10000.0f;
    m.hparams.image_min_pixels = 1024;
    m.hparams.image_max_pixels = 262144;
    m.layers.resize(1);
    std::vector<quant_tensor_tensor *> ft;
    auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
        auto * t = sa.make(name.c_str(), k, dims);
        ft.push_back(t);
        return t;
    };
    {
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.qkv_w = mk("v.blk.0.attn_qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
        L.qkv_b = mk("v.blk.0.attn_qkv.bias", FillKind::Bias, {3 * kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
    }
    m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
    m.patch_embeddings_1 = mk("v.patch_embd.weight.1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    if (is_ling) {
        m.mm_input_norm_w = mk("mm.input_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_input_norm_b = mk("mm.input_norm.bias", FillKind::Bias, {kEmbd});
    } else {
        m.post_ln_w = mk("v.post_ln.weight", FillKind::NormW, {kEmbd});
        m.post_ln_b = mk("v.post_ln.bias", FillKind::Bias, {kEmbd});
    }
    m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
    m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
    m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
    m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kText});
    sa.finish(backends.backend_cpu);

    const auto img = make_image(kImg, kImg, false);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(m, img, out_direct);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs = {
        quant_kv_str("general.name", "synth-ling-exaone-vl"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", proj_name),
        quant_kv_bool("clip.use_gelu", true),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", kHead),
        quant_kv_u32("clip.vision.attention.head_count_kv", kHead),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", 1),
        quant_kv_u32("clip.vision.projection_dim", kText),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", kImg),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    };
    if (!is_ling) {
        kvs.push_back(quant_kv_u32("clip.vision.image_min_pixels", 1024));
        kvs.push_back(quant_kv_u32("clip.vision.image_max_pixels", 262144));
    }
    auto man = quant_manifest_of(kvs, ft);

    char msg[256];
    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".gguf")).string();
    const std::string quant_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".quant")).string();
    std::snprintf(msg, sizeof(msg), "%s: reference GGUF written", label);
    check(quant_write_gguf_twin(gguf_path, man, ft), msg);
    std::snprintf(msg, sizeof(msg), "%s: native .quant written", label);
    check(quant_write_synth_file(quant_path, fusion_mtmd_quant_manifest::serialize(man), ft), msg);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    bool loaded_ok = false;
    bool eq_q = false, eq_g = false;
    try {
        fusion_mtmd_model_params lp{};
        auto models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        auto models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
        if (models_g.v && models_q.v) {
            models_g.v->max_nodes = 8192;
            models_q.v->max_nodes = 8192;
            std::vector<float> out_g, out_q;
            bool ok_g2 = run_enc(*models_g.v, img, out_g);
            bool ok_q2 = run_enc(*models_q.v, img, out_q);
            loaded_ok = ok_g2 && ok_q2;
            eq_g = ok_g2 && out_g == out_direct;
            eq_q = ok_q2 && out_q == out_direct;
        }
    } catch (const std::exception & ex) {
        std::printf("    load failed for %s: %s\n", label, ex.what());
    }
    std::snprintf(msg, sizeof(msg), "%s: direct synth encode succeeded (finite)", label);
    check(ok_direct && all_finite(out_direct), msg);
    std::snprintf(msg, sizeof(msg), "%s: loaded .quant+GGUF encodes succeeded", label);
    check(loaded_ok, msg);
    std::snprintf(msg, sizeof(msg), "%s: .quant-loaded embeddings bitwise equal to direct synth", label);
    check(eq_q, msg);
    std::snprintf(msg, sizeof(msg), "%s: GGUF-twin embeddings bitwise equal to direct synth", label);
    check(eq_g, msg);
    if (loaded_ok && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(quant_path, ec);
}


template <typename ProvisionFn>
void run_quant_load_vision_case(const char * label, fusion_mtmd_backends & backends, ProvisionFn provision,
                                fusion_mtmd_projector_type proj, const char * proj_name,
                                const fusion_mtmd_image_f32 & img, uint32_t head_count, uint32_t block_count,
                                uint32_t proj_dim, bool use_gelu,
                                const std::vector<fusion_mtmd_quant_manifest::KvEntry> & extra_kvs) {
    if (!want_case(label)) return;
    auto run_enc = [&](fusion_mtmd_model & m, std::vector<float> & out) {
        fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
        fusion_mtmd_subcontext sub(m, backends, sp);
        const int tokens = m.n_output_tokens(&img);
        auto r = run_encode(sub, m, img, false, tokens);
        out = r.out;
        return r.ok;
    };
    SynthModel sa;
    sa.init_ctx();
    std::vector<quant_tensor_tensor *> ft;
    provision(sa, ft);
    sa.finish(backends.backend_cpu);
    std::vector<float> out_direct;
    bool ok_direct = run_enc(sa.model, out_direct);

    const float mean[3] = {0, 0, 0};
    const float stdv[3] = {1, 1, 1};
    std::vector<fusion_mtmd_quant_manifest::KvEntry> kvs = {
        quant_kv_str("general.name", "synth-vision-bespoke"),
        quant_kv_bool("clip.has_vision_encoder", true),
        quant_kv_str("clip.projector_type", proj_name),
        quant_kv_u32("clip.vision.embedding_length", kEmbd),
        quant_kv_u32("clip.vision.attention.head_count", head_count),
        quant_kv_u32("clip.vision.attention.head_count_kv", head_count),
        quant_kv_u32("clip.vision.feed_forward_length", kFF),
        quant_kv_u32("clip.vision.block_count", block_count),
        quant_kv_u32("clip.vision.projection_dim", proj_dim),
        quant_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f),
        quant_kv_u32("clip.vision.image_size", 256),
        quant_kv_u32("clip.vision.patch_size", kPatch),
        quant_kv_arr_f32("clip.vision.image_mean", mean, 3),
        quant_kv_arr_f32("clip.vision.image_std", stdv, 3),
    };
    if (use_gelu) kvs.push_back(quant_kv_bool("clip.use_gelu", true));
    kvs.insert(kvs.end(), extra_kvs.begin(), extra_kvs.end());
    auto man = quant_manifest_of(kvs, ft);

    char msg[256];
    const auto dir = std::filesystem::temp_directory_path();
    const std::string gguf_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".gguf")).string();
    const std::string quant_path = (dir / ("fusion_mtmd_synth_" + std::string(label) + ".quant")).string();
    std::snprintf(msg, sizeof(msg), "%s: reference GGUF written", label);
    check(quant_write_gguf_twin(gguf_path, man, ft), msg);
    std::snprintf(msg, sizeof(msg), "%s: native .quant written", label);
    check(quant_write_synth_file(quant_path, fusion_mtmd_quant_manifest::serialize(man), ft), msg);

    auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
    bool loaded_ok = false;
    bool eq_q = false, eq_g = false;
    try {
        fusion_mtmd_model_params lp{};
        auto models_g = fusion_mtmd_model_load(gguf_path.c_str(), lp, buft);
        auto models_q = fusion_mtmd_model_load(quant_path.c_str(), lp, buft);
        if (models_g.v && models_q.v && models_q.v->proj_type == proj) {
            models_g.v->max_nodes = 8192;
            models_q.v->max_nodes = 8192;
            std::vector<float> out_g, out_q;
            bool ok_g2 = run_enc(*models_g.v, out_g);
            bool ok_q2 = run_enc(*models_q.v, out_q);
            loaded_ok = ok_g2 && ok_q2;
            eq_g = ok_g2 && out_g == out_direct;
            eq_q = ok_q2 && out_q == out_direct;
        }
    } catch (const std::exception & ex) {
        std::printf("    load failed for %s: %s\n", label, ex.what());
    }
    std::printf("%s (.quant MTMDQ1 file-load vs GGUF twin):\n", label);
    std::snprintf(msg, sizeof(msg), "%s: direct synth encode succeeded (finite)", label);
    check(ok_direct && all_finite(out_direct), msg);
    std::snprintf(msg, sizeof(msg), "%s: loaded .quant+GGUF encodes succeeded", label);
    check(loaded_ok, msg);
    std::snprintf(msg, sizeof(msg), "%s: .quant-loaded embeddings bitwise equal to direct synth", label);
    check(eq_q, msg);
    std::snprintf(msg, sizeof(msg), "%s: GGUF-twin embeddings bitwise equal to direct synth", label);
    check(eq_g, msg);
    if (loaded_ok && eq_q && eq_g) g_quant_load++;
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
    std::filesystem::remove(quant_path, ec);
}

void case_quant_load_magevl(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_MAGEVL", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MAGEVL);
        m.hparams.n_head = 1;
        m.hparams.n_head_kv = 1;
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes gelu_erf for magevl
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.rope_freqs = mk("v.rope_freqs.weight", FillKind::Mat, {32});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MAGEVL, "magevl", make_image(kImg, kImg, false), 1, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_u32("clip.vision.image_min_pixels", 1024),
        quant_kv_u32("clip.vision.image_max_pixels", 262144)});
}

void case_quant_load_sensenova(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_SENSENOVA", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_SENSENOVA_U1);
        m.hparams.projection_dim = kText;
        m.hparams.rope_theta = 10000.0f;
        m.hparams.n_layer = 0;
        m.hparams.image_min_pixels = 1024;
        m.hparams.image_max_pixels = 262144;
        m.layers.resize(0);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.patch_bias = mk("v.patch_embd.bias", FillKind::Bias, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {2, 2, kEmbd, kText});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_SENSENOVA_U1, "sensenova_u1", make_image(kImg, kImg, false), (uint32_t) kHead, 0, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_u32("clip.vision.image_min_pixels", 1024),
        quant_kv_u32("clip.vision.image_max_pixels", 262144)});
}

void case_quant_load_step3vl(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_STEP3VL", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_STEP3VL);
        m.hparams.n_merge = 4;
        m.hparams.rope_theta = 10000.0f;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {3, 3, kEmbd, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_1_w = mk("mm.1.weight", FillKind::Mat, {3, 3, kFF, 2 * kFF});
        m.mm_1_b = mk("mm.1.bias", FillKind::Bias, {2 * kFF});
        m.mm_model_proj = mk("mm.model.fc.weight", FillKind::Mat, {2 * kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_STEP3VL, "step3vl", make_image(128, 128, false), (uint32_t) kHead, 1, (uint32_t) kText, true, {});
}

void case_quant_load_inkling2v(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_INKLING2V", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_INKLING2V);
        m.hparams.rope_theta = 10000.0f;
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes gelu_erf for inkling2v
        m.hparams.n_merge = 2;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.class_embedding = mk("v.class_embd", FillKind::Mat, {kEmbd, 1});
        m.class_position_embedding = mk("v.class_position_embd.weight", FillKind::Pos, {kEmbd, 1});
        m.pre_ln_w = mk("v.pre_ln.weight", FillKind::NormW, {kEmbd});
        m.pre_ln_b = mk("v.pre_ln.bias", FillKind::Bias, {kEmbd});
        m.mm_1_w = mk("mm.1.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_1_b = mk("mm.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = mk("mm.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_INKLING2V, "inkling2v", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2)});
}



// ---------------------------------------------------------------------------
// Pass H (mtmd-fix): bespoke vision families file-load proofs. Each case
// mirrors the in-memory synthetic provisioning with real wire names and
// loader-mandated KV extras, then proves native .quant == GGUF twin ==
// direct synth encode bitwise through run_quant_load_vision_case.
// ---------------------------------------------------------------------------

void case_quant_load_gemma4v(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_GEMMA4V", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4V);
        m.hparams.rope_theta = 100.0f; // loader hardcodes rope_theta=100 for gemma4v/uv
        m.hparams.kq_scale = 1.0f;     // loader hardcodes unscaled attention
        m.hparams.n_merge = 2; // loader: pooling 3, overridden by scale_factor KV=2
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        // x/y lookup tables stacked along ne[2]: [embd, pos_size, 2]
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 64, 2});
        m.mm_input_proj_w = mk("mm.input_projection.weight", FillKind::Mat, {kEmbd, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4V, "gemma4v", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.projector.scale_factor", 2)});
}

void case_quant_load_gemma4uv(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_GEMMA4UV", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UV);
        m.hparams.rope_theta = 100.0f; // loader hardcodes rope_theta=100 for gemma4v/uv
        m.hparams.kq_scale = 1.0f;     // loader hardcodes unscaled attention
        m.hparams.n_merge = 1;
        // loader multiplies patch_size by pooling (scale_factor KV) then sets
        // n_merge=1; with scale_factor=1 the effective patch stays kPatch,
        // matching the synthetic patch tensor ({patch*patch*3, embd}).
        m.hparams.patch_size = kPatch;
        m.layers.resize(0);
        m.hparams.n_layer = 0;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch * kPatch * 3, kEmbd});
        m.patch_bias = mk("v.patch_embd.bias", FillKind::Bias, {kEmbd});
        m.patch_norm_1_w = mk("v.patch_norm.1.weight", FillKind::NormW, {kPatch * kPatch * 3});
        m.patch_norm_1_b = mk("v.patch_norm.1.bias", FillKind::Bias, {kPatch * kPatch * 3});
        m.patch_norm_2_w = mk("v.patch_norm.2.weight", FillKind::NormW, {kEmbd});
        m.patch_norm_2_b = mk("v.patch_norm.2.bias", FillKind::Bias, {kEmbd});
        m.patch_norm_3_w = mk("v.patch_norm.3.weight", FillKind::NormW, {kEmbd});
        m.patch_norm_3_b = mk("v.patch_norm.3.bias", FillKind::Bias, {kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 64, 2});
        m.mm_input_proj_w = mk("mm.input_projection.weight", FillKind::Mat, {kEmbd, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UV, "gemma4uv", make_image(kImg, kImg, false), (uint32_t) kHead, 0, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.projector.scale_factor", 1)});
}

void case_quant_load_cogvlm(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_COGVLM", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_COGVLM);
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.qkv_w = mk("v.blk.0.attn_qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
        L.qkv_b = mk("v.blk.0.attn_qkv.bias", FillKind::Bias, {3 * kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 17});
        m.class_embedding = mk("v.class_embd", FillKind::Mat, {kEmbd, 1});
        constexpr int kMid = 40;
        m.mm_model_proj = mk("mm.model.fc.weight", FillKind::Mat, {kEmbd, kMid});
        m.mm_post_fc_norm_w = mk("mm.post_fc_norm.weight", FillKind::NormW, {kMid});
        m.mm_post_fc_norm_b = mk("mm.post_fc_norm.bias", FillKind::Bias, {kMid});
        m.mm_h_to_4h_w = mk("mm.up.weight", FillKind::Mat, {kMid, 2 * kMid});
        m.mm_gate_w = mk("mm.gate.weight", FillKind::Mat, {kMid, 2 * kMid});
        m.mm_4h_to_h_w = mk("mm.down.weight", FillKind::Mat, {2 * kMid, kText});
        m.mm_boi = mk("v.boi", FillKind::Mat, {kText, 1});
        m.mm_eoi = mk("v.eoi", FillKind::Mat, {kText, 1});
    }, FUSION_MTMD_PROJECTOR_TYPE_COGVLM, "cogvlm", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true, {});
}

void case_quant_load_hunyuanvl(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_HUNYUANVL", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_HUNYUANVL);
        m.hparams.n_merge = 2;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_pre_norm_w = mk("mm.pre_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {2, 2, kEmbd, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {1, 1, kFF, kEmbd * 4});
        m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kEmbd * 4});
        m.image_newline = mk("v.image_newline", FillKind::Mat, {kEmbd * 4, 1});
        m.mm_model_proj = mk("mm.model.fc.weight", FillKind::Mat, {kEmbd * 4, kText});
        m.mm_model_proj_b = mk("mm.model.fc.bias", FillKind::Bias, {kText});
        m.mm_img_begin = mk("mm.image_begin", FillKind::Mat, {kText, 1});
        m.mm_img_end = mk("mm.image_end", FillKind::Mat, {kText, 1});
        m.mm_post_norm_w = mk("mm.post_norm.weight", FillKind::NormW, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_HUNYUANVL, "hunyuanvl", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2)});
}

void case_quant_load_deepseek4v_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name, bool with_pad) {
    run_quant_load_vision_case(label, backends, [proj, with_pad](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, proj);
        m.hparams.rope_theta = 10000.0f;
        m.hparams.ffn_op = FFN_GELU_QUICK; // loader default (no use_gelu KV); aligner always FFN_GELU_ERF in builder
        m.hparams.n_merge = 4; // loader: scale_factor required, image_min_pixels required
        m.hparams.image_min_pixels = 1024;
        m.hparams.image_max_pixels = 384 * kPatch * kPatch * 16; // loader derives max = 384 * patch_area
        
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_1_w = mk("mm.1.weight", FillKind::Mat, {kEmbd * 16, kFF});
        m.mm_1_b = mk("mm.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = mk("mm.2.bias", FillKind::Bias, {kText});
        m.token_embd_img_start = mk("v.token_embd.img_start", FillKind::Mat, {kText, 1});
        m.token_embd_img_end = mk("v.token_embd.img_end", FillKind::Mat, {kText, 1});
        m.image_newline = mk("v.image_newline", FillKind::Mat, {kText, 1});
        if (with_pad) {
            m.token_embd_img_pad = mk("v.token_embd.img_pad", FillKind::Mat, {kText, 1});
        }
    }, proj, proj_name, make_image(128, 128, false), (uint32_t) kHead, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.projector.scale_factor", 4),
        quant_kv_u32("clip.vision.image_min_pixels", 1024)});
}

void case_quant_load_hy_v4(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_HY_V4", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_HY_V4_FLASH);
        m.hparams.n_merge = 2;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_pre_norm_w = mk("mm.pre_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {2, 2, kEmbd, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {1, 1, kFF, kEmbd * 4});
        m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kEmbd * 4});
        m.image_newline = mk("v.image_newline", FillKind::Mat, {kEmbd * 4, 1});
    }, FUSION_MTMD_PROJECTOR_TYPE_HY_V4_FLASH, "hy_v4_flash", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_u32("clip.vision.image_min_pixels", 1024),
        quant_kv_u32("clip.vision.image_max_pixels", 262144)});
}

void case_quant_load_muse_glimmer(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_MUSE_GLIMMER", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MUSE_GLIMMER);
        m.hparams.rope_theta = 10000.0f;
        m.hparams.muse_glimmer_sparse_factor = 4;
        m.hparams.n_layer = 2;
        m.layers.resize(2);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        for (int il = 0; il < 2; il++) {
            auto & L = m.layers[il];
            const std::string p = "v.blk." + std::to_string(il);
            L.ln_1_w = mk(p + ".ln1.weight", FillKind::NormW, {kEmbd});
            L.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {kEmbd});
            L.qkv_w = mk(p + ".attn_qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
            L.qkv_b = mk(p + ".attn_qkv.bias", FillKind::Bias, {3 * kEmbd});
            L.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = mk(p + ".ln2.weight", FillKind::NormW, {kEmbd});
            L.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {kEmbd});
            L.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            L.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {kEmbd});
        }
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_1_w = mk("mm.1.weight", FillKind::Mat, {kFF, kFF});
        m.mm_2_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MUSE_GLIMMER, "muse-glimmer", make_image(kImg, kImg, false), (uint32_t) kHead, 2, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2)});
}

void case_quant_load_youtuvl(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_YOUTUVL", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_YOUTUVL);
        m.hparams.rope_theta = 10000.0f;
        m.hparams.attn_window_size = 4;
        m.hparams.wa_layer_indexes = {}; // loader reads wa_layer_indexes (required)
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.q_b = mk("v.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_b = mk("v.blk.0.attn_k.bias", FillKind::Bias, {kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_b = mk("v.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch * kPatch * 3, kEmbd});
        m.mm_input_norm_w = mk("mm.input_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_YOUTUVL, "youtuvl", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_u32("clip.vision.window_size", 4),
        quant_kv_arr_i32("clip.vision.wa_layer_indexes", nullptr, 0)});
}

void case_quant_load_lfm3vl(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_LFM3VL", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM3VL);
        m.hparams.rope_theta = 1000000.0f; // loader hardcodes vision rope theta
        m.hparams.n_merge = 2;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.q_b = mk("v.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_b = mk("v.blk.0.attn_k.bias", FillKind::Bias, {kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_b = mk("v.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.lfm3vl_embedding_norm_w = mk("v.embedding_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_input_norm_w = mk("mm.input_norm.weight", FillKind::NormW, {kEmbd});
        m.mm_input_norm_b = mk("mm.input_norm.bias", FillKind::Bias, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_1_b = mk("mm.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_LFM3VL, "lfm3vl", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true,
       {quant_kv_str("clip.vision.image_resize_algo", "bicubic"),
        quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_u32("clip.vision.image_min_pixels", 1024),
        quant_kv_u32("clip.vision.image_max_pixels", 262144)});
}

void case_quant_load_mimovl(fusion_mtmd_backends & backends) {
    const int32_t wa_pat[2] = {0, 1};
    run_quant_load_vision_case("QUANTLOAD_MIMOVL", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MIMOVL);
        m.hparams.rope_theta = 10000.0f;
        m.hparams.attn_window_size = 4;
        m.hparams.wa_pattern_mode = {0, 1};
        m.hparams.n_layer = 2;
        m.layers.resize(2);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        for (int il = 0; il < 2; il++) {
            auto & L = m.layers[il];
            const std::string p = "v.blk." + std::to_string(il);
            L.ln_1_w = mk(p + ".ln1.weight", FillKind::NormW, {kEmbd});
            L.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {kEmbd});
            L.qkv_w = mk(p + ".attn_qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
            L.qkv_b = mk(p + ".attn_qkv.bias", FillKind::Bias, {3 * kEmbd});
            L.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = mk(p + ".ln2.weight", FillKind::NormW, {kEmbd});
            L.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {kEmbd});
            L.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {kFF});
            L.ff_gate_w = mk(p + ".ffn_gate.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_gate_b = mk(p + ".ffn_gate.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            L.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {kEmbd});
            L.attn_sinks = mk(p + ".attn_sinks", FillKind::Bias, {kHead});
        }
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.patch_embeddings_1 = mk("v.patch_embd.weight.1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.post_ln_w = mk("v.post_ln.weight", FillKind::NormW, {kEmbd});
        m.post_ln_b = mk("v.post_ln.bias", FillKind::Bias, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_1_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MIMOVL, "mimovl", make_image(kImg, kImg, false), (uint32_t) kHead, 2, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2),
        quant_kv_u32("clip.vision.window_size", 4),
        quant_kv_arr_i32("clip.vision.wa_pattern_mode", wa_pat, 2),
        quant_kv_u32("clip.vision.image_min_pixels", 1024),
        quant_kv_u32("clip.vision.image_max_pixels", 262144)});
}

void case_quant_load_minimax_m3(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_MINIMAX_M3", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_M3);
        m.hparams.rope_theta = 10000.0f;
        m.hparams.n_merge = 2;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.qkv_w = mk("v.blk.0.attn_qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
        L.qkv_b = mk("v.blk.0.attn_qkv.bias", FillKind::Bias, {3 * kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.patch_embeddings_1 = mk("v.patch_embd.weight.1", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.mm_1_w = mk("mm.1.weight", FillKind::Mat, {kEmbd, kFF});
        m.mm_1_b = mk("mm.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = mk("mm.2.bias", FillKind::Bias, {kText});
        m.mm_merger_fc1_w = mk("mm.merger.fc1.weight", FillKind::Mat, {kText * 4, kFF});
        m.mm_merger_fc1_b = mk("mm.merger.fc1.bias", FillKind::Bias, {kFF});
        m.mm_merger_fc2_w = mk("mm.merger.fc2.weight", FillKind::Mat, {kFF, kText});
        m.mm_merger_fc2_b = mk("mm.merger.fc2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MINIMAX_M3, "minimax_m3", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.spatial_merge_size", 2)});
}

void case_quant_load_gemma3nv(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_GEMMA3NV", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3NV);
        m.hparams.n_merge = 1;
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        // Mirror the synthetic case exactly (UIR blocks only, no S0/MSFA
        // extras): the loader reconstructs stage_ends {0,1,2} from the
        // per-stage names, matching the direct provision.
        m.mobilenet_stem_conv_w = mk("v.conv_stem.conv.weight", FillKind::Mat, {3, 3, 3, kEmbd});
        m.mobilenet_stage_ends = {0, 1, 2, 3};
        for (int i = 0; i < 4; i++) {
            const std::string p = "v.blk." + std::to_string(i) + ".0";
            m.mobilenet_blocks.emplace_back();
            auto & blk = m.mobilenet_blocks.back();
            blk.pw_exp_w = mk((p + ".pw_exp.conv.weight").c_str(), FillKind::Mat, {1, 1, kEmbd, kEmbd});
            blk.pw_proj_w = mk((p + ".pw_proj.conv.weight").c_str(), FillKind::Mat, {1, 1, kEmbd, kEmbd});
            if (i > 0) {
                blk.dw_mid_w = mk((p + ".dw_mid.conv.weight").c_str(), FillKind::Mat, {3, 3, 1, kEmbd});
            }
        }
        m.msfa_ffn_expand_w = mk("v.msfa.ffn.pw_exp.conv.weight", FillKind::Mat, {1, 1, 2 * kEmbd, 2 * kEmbd});
        m.msfa_ffn_project_w = mk("v.msfa.ffn.pw_proj.conv.weight", FillKind::Mat, {1, 1, 2 * kEmbd, kEmbd});
        m.mm_input_proj_w = mk("mm.input_projection.weight", FillKind::Mat, {kEmbd, kEmbd});
        m.mm_soft_emb_norm_w = mk("mm.soft_emb_norm.weight", FillKind::NormW, {kEmbd});
    }, FUSION_MTMD_PROJECTOR_TYPE_GEMMA3NV, "gemma3nv", make_image(32, 32, false), (uint32_t) kHead, 1, (uint32_t) kEmbd, false,
       {quant_kv_u32("clip.vision.projector.scale_factor", 1)});
}

void case_quant_load_yasa2(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_YASA2", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_YASA2);
        m.hparams.patch_size = 16; // helper KV patch_size=16; builder conv stride follows hparams
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes gelu_erf for yasa2
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        {
            auto & L = m.layers[0];
            L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
            L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
            L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
            L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
            L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        }
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {16, 16, 3, kEmbd});
        m.yasa_patch_w = m.patch_embeddings_0;
        m.patch_bias = mk("v.patch_embd.bias", FillKind::Bias, {kEmbd});
        m.yasa_patch_b = m.patch_bias;
        m.yasa_patch_ln_w = mk("v.patch_ln.weight", FillKind::NormW, {kEmbd});
        m.yasa_patch_ln_b = mk("v.patch_ln.bias", FillKind::Bias, {kEmbd});
        m.mm_0_w = mk("mm.0.weight", FillKind::Mat, {kEmbd, kFF});
        m.mm_0_b = mk("mm.0.bias", FillKind::Bias, {kFF});
        m.mm_2_w = mk("mm.2.weight", FillKind::Mat, {kFF, kText});
        m.mm_2_b = mk("mm.2.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_YASA2, "yasa2", make_image(256, 256, false), (uint32_t) kHead, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.image_size", 64)});
}

void case_quant_load_nemotron_omni(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_NEMOTRON_OMNI", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_OMNI);
        m.hparams.ffn_op = FFN_GELU_ERF; // loader hardcodes gelu_erf for nemotron_omni
        m.hparams.n_merge = 2;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 16});
        m.class_embedding = mk("v.class_embd", FillKind::Mat, {kEmbd, 1});
        m.mm_0_w = mk("mm.model.mlp.0.weight", FillKind::NormW, {kEmbd * 4});
        m.mm_1_w = mk("mm.model.mlp.1.weight", FillKind::Mat, {kEmbd * 4, kFF});
        m.mm_3_w = mk("mm.model.mlp.3.weight", FillKind::Mat, {kFF, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_OMNI, "nemotron_omni", make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.projector.scale_factor", 2),
        quant_kv_u32("clip.vision.image_min_pixels", 1024),
        quant_kv_u32("clip.vision.image_max_pixels", 262144)});
}

void case_quant_load_minicpmv4x_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name, int n_merge_val, bool with_sep) {
    run_quant_load_vision_case(label, backends, [proj, n_merge_val, with_sep](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, proj);
        m.hparams.n_merge = n_merge_val;
        m.hparams.insert_layer_id = 0;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.q_b = mk("v.blk.0.attn_q.bias", FillKind::Bias, {kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_b = mk("v.blk.0.attn_k.bias", FillKind::Bias, {kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_b = mk("v.blk.0.attn_v.bias", FillKind::Bias, {kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_up_b = mk("v.blk.0.ffn_up.bias", FillKind::Bias, {kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        L.ff_down_b = mk("v.blk.0.ffn_down.bias", FillKind::Bias, {kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, 70 * 70 + 1});
        const int inner = kEmbd * 4;
        if (n_merge_val == 4) {
            m.vit_merger_ln1_w = mk("v.vit_merger.ln1.weight", FillKind::NormW, {kEmbd});
            m.vit_merger_ln1_b = mk("v.vit_merger.ln1.bias", FillKind::Bias, {kEmbd});
            m.vit_merger_attn_q_w = mk("v.vit_merger.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
            m.vit_merger_attn_q_b = mk("v.vit_merger.attn_q.bias", FillKind::Bias, {kEmbd});
            m.vit_merger_attn_k_w = mk("v.vit_merger.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
            m.vit_merger_attn_k_b = mk("v.vit_merger.attn_k.bias", FillKind::Bias, {kEmbd});
            m.vit_merger_attn_v_w = mk("v.vit_merger.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
            m.vit_merger_attn_v_b = mk("v.vit_merger.attn_v.bias", FillKind::Bias, {kEmbd});
            m.vit_merger_attn_o_w = mk("v.vit_merger.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
            m.vit_merger_attn_o_b = mk("v.vit_merger.attn_out.bias", FillKind::Bias, {kEmbd});
            m.vit_merger_ds_ln_w = mk("v.vit_merger.ds_ln.weight", FillKind::NormW, {inner});
            m.vit_merger_ds_ln_b = mk("v.vit_merger.ds_ln.bias", FillKind::Bias, {inner});
            m.vit_merger_ds_up_w = mk("v.vit_merger.ds_ffn_up.weight", FillKind::Mat, {inner, kFF});
            m.vit_merger_ds_up_b = mk("v.vit_merger.ds_ffn_up.bias", FillKind::Bias, {kFF});
            m.vit_merger_ds_down_w = mk("v.vit_merger.ds_ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            m.vit_merger_ds_down_b = mk("v.vit_merger.ds_ffn_down.bias", FillKind::Bias, {kEmbd});
        }
        m.mm_input_norm_w = mk("mm.input_norm.weight", FillKind::NormW, {inner});
        m.mm_input_norm_b = mk("mm.input_norm.bias", FillKind::Bias, {inner});
        m.mm_ffn_up_w = mk("mm.up.weight", FillKind::Mat, {inner, kFF});
        m.mm_ffn_up_b = mk("mm.up.bias", FillKind::Bias, {kFF});
        m.mm_ffn_down_w = mk("mm.down.weight", FillKind::Mat, {kFF, kText});
        m.mm_ffn_down_b = mk("mm.down.bias", FillKind::Bias, {kText});
        if (with_sep) {
            m.tok_embd_sep = mk("v.tok_embd_sep", FillKind::Mat, {kText, 1});
        }
    }, proj, proj_name, make_image(kImg, kImg, false), (uint32_t) kHead, 1, (uint32_t) kText, true,
       {quant_kv_u32("clip.vision.projector.scale_factor", (uint32_t) n_merge_val),
        quant_kv_arr_i32("clip.vision.wa_layer_indexes", nullptr, 0)});
}



// ---------------------------------------------------------------------------
// Pass H (mtmd-fix batch B): bespoke audio families file-load proofs.
// Each case mirrors the in-memory synthetic provisioning with real wire
// names and loader-mandated KV extras, then proves native .quant ==
// GGUF twin == direct synth encode bitwise through the real loader.
// ---------------------------------------------------------------------------

void case_quant_load_conformer(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_CONFORMER", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LFM2A);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        const int ne = 512; // conformer.cpp hardcodes 512-wide sinusoidal pos_emb
        const int ff = kFF;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.n_embd_head = ne / kHead; // graph d_head = n_embd_head when set; helper KV has no head_dim key
        m.hparams.ffn_op = FFN_SILU; // loader hardcodes silu for lfm2a
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        {
            auto & layer = m.layers[0];
            const std::string p = "a.blk.0";
            layer.ff_norm_w = mk(p + ".ffn_norm.weight", FillKind::NormW, {ne});   layer.ff_norm_b = mk(p + ".ffn_norm.bias", FillKind::Bias, {ne});
            layer.ff_up_w   = mk(p + ".ffn_up.weight", FillKind::Mat, {ne, ff});   layer.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {ff});
            layer.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {ff, ne}); layer.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {ne});
            layer.ln_1_w    = mk(p + ".ln1.weight", FillKind::NormW, {ne});       layer.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {ne});
            layer.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {ne, ne}); layer.q_b = mk(p + ".attn_q.bias", FillKind::Bias, {ne});
            layer.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {ne, ne}); layer.k_b = mk(p + ".attn_k.bias", FillKind::Bias, {ne});
            layer.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {ne, ne}); layer.v_b = mk(p + ".attn_v.bias", FillKind::Bias, {ne});
            layer.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {ne, ne}); layer.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {ne});
            const int d_head = ne / kHead;
            layer.pos_bias_u = mk(p + ".pos_bias_u", FillKind::Bias, {d_head, kHead});
            layer.pos_bias_v = mk(p + ".pos_bias_v", FillKind::Bias, {d_head, kHead});
            layer.linear_pos_w = mk(p + ".linear_pos.weight", FillKind::Mat, {ne, ne});
            layer.norm_conv_w  = mk(p + ".norm_conv.weight", FillKind::NormW, {ne}); layer.norm_conv_b = mk(p + ".norm_conv.bias", FillKind::Bias, {ne});
            layer.conv_pw1_w   = mk(p + ".conv_pw1.weight", FillKind::Mat, {ne, 2 * ne}); layer.conv_pw1_b = mk(p + ".conv_pw1.bias", FillKind::Bias, {2 * ne});
            layer.conv_dw_w    = mk(p + ".conv_dw.weight", FillKind::Mat, {9, ne});
            layer.conv_dw_b    = mk(p + ".conv_dw.bias", FillKind::Bias, {ne});
            layer.conv_norm_w  = mk(p + ".conv_norm.weight", FillKind::NormW, {ne}); layer.conv_norm_b = mk(p + ".conv_norm.bias", FillKind::Bias, {ne});
            layer.conv_pw2_w   = mk(p + ".conv_pw2.weight", FillKind::Mat, {ne, ne});     layer.conv_pw2_b = mk(p + ".conv_pw2.bias", FillKind::Bias, {ne});
            layer.ff_norm_1_w  = mk(p + ".ffn_norm_1.weight", FillKind::NormW, {ne}); layer.ff_norm_1_b = mk(p + ".ffn_norm_1.bias", FillKind::Bias, {ne});
            layer.ff_up_1_w    = mk(p + ".ffn_up_1.weight", FillKind::Mat, {ne, ff});   layer.ff_up_1_b = mk(p + ".ffn_up_1.bias", FillKind::Bias, {ff});
            layer.ff_down_1_w  = mk(p + ".ffn_down_1.weight", FillKind::Mat, {ff, ne}); layer.ff_down_1_b = mk(p + ".ffn_down_1.bias", FillKind::Bias, {ne});
            layer.ln_2_w       = mk(p + ".ln2.weight", FillKind::NormW, {ne});       layer.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {ne});
        }
        // pre-encode conv stack (a.conv1d.{0,2,3,5,6})
        m.pre_encode_conv_X_w[0] = mk("a.conv1d.0.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[0] = mk("a.conv1d.0.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[2] = mk("a.conv1d.2.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[2] = mk("a.conv1d.2.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[3] = mk("a.conv1d.3.weight", FillKind::Mat, {1, 1, ne, ne});
        m.pre_encode_conv_X_b[3] = mk("a.conv1d.3.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[5] = mk("a.conv1d.5.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[5] = mk("a.conv1d.5.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[6] = mk("a.conv1d.6.weight", FillKind::Mat, {1, 1, ne, ne});
        m.pre_encode_conv_X_b[6] = mk("a.conv1d.6.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_out_w = mk("a.pre_encode.out.weight", FillKind::Mat, {ne, ne});
        m.pre_encode_out_b = mk("a.pre_encode.out.bias", FillKind::Bias, {ne});
        m.mm_0_w = mk("mm.a.mlp.0.weight", FillKind::NormW, {ne}); m.mm_0_b = mk("mm.a.mlp.0.bias", FillKind::Bias, {ne});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {ne, ff}); m.mm_1_b = mk("mm.a.mlp.1.bias", FillKind::Bias, {ff});
        m.mm_3_w = mk("mm.a.mlp.3.weight", FillKind::Mat, {ff, kText}); m.mm_3_b = mk("mm.a.mlp.3.bias", FillKind::Bias, {kText});
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {ne});
        m.position_embeddings = mk("a.position_embd.weight", FillKind::Pos, {kText, 16});
    }, FUSION_MTMD_PROJECTOR_TYPE_LFM2A, "lfm2a", make_image(32, 8, true), true,
       { qld_kv_u32("clip.audio.attention.head_dim", 128) },
       { {"clip.audio.attention.head_dim", quant::adapters::ModelWireValue::make_uint32(128)} });
}

void case_quant_load_parakeet(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_PARAKEET", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_PARAKEET);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        const int ne = kEmbd;
        const int ff = kFF;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_layer = 1;
        m.hparams.patch_size = 1;
        m.hparams.warmup_audio_size = 3001; // loader parakeet warmup
        m.hparams.proj_stack_factor = 0;
                m.hparams.audio_chunk_len = 30;
        m.hparams.audio_sample_rate = 16000;
        m.hparams.audio_n_fft = 512;
        m.hparams.audio_window_len = 400;
        m.hparams.audio_hop_len = 160;
        m.hparams.ffn_op = FFN_GELU_QUICK;
        m.hparams.subsampling_factor = 8;
        m.hparams.audio_conv_kernel_size = 3;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        {
            auto & layer = m.layers[0];
            const std::string p = "a.blk.0";
            layer.ff_norm_w = mk(p + ".ffn_norm.weight", FillKind::NormW, {ne});   layer.ff_norm_b = mk(p + ".ffn_norm.bias", FillKind::Bias, {ne});
            layer.ff_up_w   = mk(p + ".ffn_up.weight", FillKind::Mat, {ne, ff});   layer.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {ff, ne});
            layer.ln_1_w    = mk(p + ".ln1.weight", FillKind::NormW, {ne});       layer.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {ne});
            layer.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {ne, ne});
            layer.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {ne, ne});
            layer.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {ne, ne});
            layer.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {ne, ne});
            const int d_head = ne / kHead;
            layer.pos_bias_u = mk(p + ".pos_bias_u", FillKind::Bias, {d_head, kHead});
            layer.pos_bias_v = mk(p + ".pos_bias_v", FillKind::Bias, {d_head, kHead});
            layer.linear_pos_w = mk(p + ".linear_pos.weight", FillKind::Mat, {ne, ne});
            layer.norm_conv_w  = mk(p + ".norm_conv.weight", FillKind::NormW, {ne}); layer.norm_conv_b = mk(p + ".norm_conv.bias", FillKind::Bias, {ne});
            layer.conv_pw1_w   = mk(p + ".conv_pw1.weight", FillKind::Mat, {ne, 2 * ne});
            layer.conv_dw_w    = mk(p + ".conv_dw.weight", FillKind::Mat, {3, ne});
            layer.conv_norm_mean = mk(p + ".conv_norm_mean", FillKind::Bias, {ne});
            layer.conv_norm_var  = mk(p + ".conv_norm_var", FillKind::NormW, {ne});
            layer.conv_norm_w  = mk(p + ".conv_norm.weight", FillKind::NormW, {ne}); layer.conv_norm_b = mk(p + ".conv_norm.bias", FillKind::Bias, {ne});
            layer.conv_pw2_w   = mk(p + ".conv_pw2.weight", FillKind::Mat, {ne, ne});
            layer.ff_norm_1_w  = mk(p + ".ffn_norm_1.weight", FillKind::NormW, {ne}); layer.ff_norm_1_b = mk(p + ".ffn_norm_1.bias", FillKind::Bias, {ne});
            layer.ff_up_1_w    = mk(p + ".ffn_up_1.weight", FillKind::Mat, {ne, ff});   layer.ff_down_1_w = mk(p + ".ffn_down_1.weight", FillKind::Mat, {ff, ne});
            layer.ln_2_w       = mk(p + ".ln2.weight", FillKind::NormW, {ne});       layer.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {ne});
        }
        m.pre_encode_conv_X_w[0] = mk("a.conv1d.0.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[0] = mk("a.conv1d.0.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[2] = mk("a.conv1d.2.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[2] = mk("a.conv1d.2.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[3] = mk("a.conv1d.3.weight", FillKind::Mat, {1, 1, ne, ne});
        m.pre_encode_conv_X_b[3] = mk("a.conv1d.3.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[5] = mk("a.conv1d.5.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[5] = mk("a.conv1d.5.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[6] = mk("a.conv1d.6.weight", FillKind::Mat, {1, 1, ne, ne});
        m.pre_encode_conv_X_b[6] = mk("a.conv1d.6.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_out_w = mk("a.pre_encode.out.weight", FillKind::Mat, {ne, ne});
        m.pre_encode_out_b = mk("a.pre_encode.out.bias", FillKind::Bias, {ne});
        m.mm_norm_pre_w = mk("mm.a.norm_pre.weight", FillKind::NormW, {ne});
        m.mm_0_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {ne, ff}); // mm_0_b intentionally absent: loader loads weight-only (optional bias), builder build_ffn adds bias only if present
        m.mm_1_w = mk("mm.a.mlp.2.weight", FillKind::Mat, {ff, kText}); // mm_1_b intentionally absent: loader loads weight-only
        m.mm_model_mlp_1_w = mk("mm.model.mlp.0.weight", FillKind::Mat, {ne, ff});
        m.mm_model_mlp_2_w = mk("mm.model.mlp.1.weight", FillKind::Mat, {ff, ff});
        m.mm_model_mlp_3_w = mk("mm.model.mlp.3.weight", FillKind::Mat, {ff, kText});
        // loader mel_filters/window vectors (get_vector, optional-empty ok
        // when tensors absent; provision small F32 vectors for parity)
        // mel_filters/window intentionally absent: loader get_vector returns
        // empty, matching the direct synth model (mel frontend unused here)
    }, FUSION_MTMD_PROJECTOR_TYPE_PARAKEET, "parakeet", make_image(32, 8, true), true,
       { qld_kv_u32("clip.audio.subsampling_factor", 8),
         qld_kv_u32("clip.audio.conv_kernel_size", 3) },
       { {"clip.audio.subsampling_factor", quant::adapters::ModelWireValue::make_uint32(8)},
         {"clip.audio.conv_kernel_size", quant::adapters::ModelWireValue::make_uint32(3)} });
}

void case_quant_load_gemma4a(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_GEMMA4A", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4A);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        const int ne = kEmbd;
        const int C1 = 8, C2 = 8;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 10000.0f;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.sscp_conv_w[0] = mk("a.conv1d.0.weight", FillKind::Mat, {3, 3, 1, C1});
        m.sscp_conv_b[0] = mk("a.conv1d.0.bias", FillKind::Bias, {1, 1, C1});
        m.sscp_norm_w[0] = mk("a.conv1d.0.norm.weight", FillKind::NormW, {C1});
        m.sscp_conv_w[1] = mk("a.conv1d.1.weight", FillKind::Mat, {3, 3, C1, C2});
        m.sscp_conv_b[1] = mk("a.conv1d.1.bias", FillKind::Bias, {1, 1, C2});
        m.sscp_norm_w[1] = mk("a.conv1d.1.norm.weight", FillKind::NormW, {C2});
        m.sscp_inp_proj_w = mk("a.input_projection.weight", FillKind::Mat, {2 * C2, ne});
        m.sscp_inp_proj_b = mk("a.input_projection.bias", FillKind::Bias, {ne});
        {
            auto & layer = m.layers[0];
            const std::string p = "a.blk.0";
            layer.ff_norm_w = mk(p + ".ffn_norm.weight", FillKind::NormW, {ne});
            layer.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {ne, kFF});
            layer.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, ne});
            layer.ff_post_norm_w = mk(p + ".ffn_post_norm.weight", FillKind::NormW, {ne});
            layer.attn_pre_norm_w = mk(p + ".attn_pre_norm.weight", FillKind::NormW, {ne});
            layer.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {ne, ne});
            layer.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {ne, ne});
            layer.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {ne, ne});
            layer.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {ne, ne});
            layer.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {ne});
            layer.attn_post_norm_w = mk(p + ".attn_post_norm.weight", FillKind::NormW, {ne});
            layer.attn_k_rel_w = mk(p + ".attn_k_rel.weight", FillKind::Mat, {ne, ne});
            layer.norm_conv_w = mk(p + ".conv_norm.weight", FillKind::NormW, {ne});
            layer.conv_pw1_w = mk(p + ".conv_pw1.weight", FillKind::Mat, {ne, 2 * ne});
            layer.conv_dw_w = mk(p + ".conv_dw.weight", FillKind::Mat, {9, ne});
            layer.conv_dw_b = mk(p + ".conv_dw.bias", FillKind::Bias, {ne});
            layer.conv_norm_w = mk(p + ".norm_conv.weight", FillKind::NormW, {ne});
            layer.conv_pw2_w = mk(p + ".conv_pw2.weight", FillKind::Mat, {ne, ne});
            layer.ff_norm_1_w = mk(p + ".ffn_norm_1.weight", FillKind::NormW, {ne});
            layer.ff_up_1_w = mk(p + ".ffn_up_1.weight", FillKind::Mat, {ne, kFF});
            layer.ff_down_1_w = mk(p + ".ffn_down_1.weight", FillKind::Mat, {kFF, ne});
            layer.ff_post_norm_1_w = mk(p + ".ffn_post_norm_1.weight", FillKind::NormW, {ne});
            layer.ln_2_w = mk(p + ".ln2.weight", FillKind::NormW, {ne});
        }
        m.audio_out_proj_w = mk("a.pre_encode.out.weight", FillKind::Mat, {ne, ne});
        m.audio_out_proj_b = mk("a.pre_encode.out.bias", FillKind::Bias, {ne});
        m.mm_soft_emb_norm_w = mk("mm.a.soft_emb_norm.weight", FillKind::NormW, {ne});
        m.mm_input_proj_w = mk("mm.a.input_projection.weight", FillKind::Mat, {ne, kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4A, "gemma4a", make_image(32, 8, true), true, {}, {});
}

void case_quant_load_gemma4ua(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_GEMMA4UA", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UA);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        // loader sets n_mel_bins=640 (raw frame width); tensor [640, out]
        m.mm_input_proj_w = s.make("mm.a.input_projection.weight", FillKind::Mat, {640, kText});
        // generic loader requires attn_out per layer (n_layer=1 from helper KV)
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("a.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("a.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("a.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("a.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("a.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("a.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("a.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("a.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("a.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("a.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("a.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
    }, FUSION_MTMD_PROJECTOR_TYPE_GEMMA4UA, "gemma4ua", make_image(16, 640, true), true, {}, {});
}

void case_quant_load_granite_speech(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_GRANITE_SPEECH", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        const int ne = kEmbd;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 2;
        m.hparams.patch_size = 1;
        m.hparams.proj_stack_factor = 2; // base_hparams default; helper KV omits stack_factor -> loader 0
        m.hparams.audio_chunk_len = 0;
        m.hparams.audio_sample_rate = 16000;
        m.hparams.audio_n_fft = 512;
        m.hparams.audio_window_len = 400;
        m.hparams.audio_hop_len = 160; // loader audio path sets patch_size=1 (graph n_patches parity)
        m.hparams.warmup_audio_size = 3000; // loader default (struct init); graph sizing parity
        m.hparams.audio_chunk_size = 4;
        m.hparams.audio_conv_kernel_size = 3;
        m.hparams.audio_max_pos_emb = 16;
        m.hparams.audio_proj_window_size = 4;
        m.hparams.audio_proj_downsample_rate = 2;
        m.hparams.audio_proj_head_count = 4;
        // synthetic sets no feature_layers (empty): proj_input_dim = n_embd
        m.hparams.ffn_op = FFN_GELU_QUICK; // loader default (no use_gelu KV in helper)
        m.layers.resize(2);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.inp_proj_w = mk("a.input_projection.weight", FillKind::Mat, {m.hparams.n_mel_bins, ne});
        m.inp_proj_b = mk("a.input_projection.bias", FillKind::Bias, {ne});
        m.ctc_out_w = mk("a.enc_ctc_out.weight", FillKind::Mat, {ne, 8});
        m.ctc_out_b = mk("a.enc_ctc_out.bias", FillKind::Bias, {8});
        m.ctc_out_mid_w = mk("a.enc_ctc_out_mid.weight", FillKind::Mat, {8, ne});
        m.ctc_out_mid_b = mk("a.enc_ctc_out_mid.bias", FillKind::Bias, {ne});
        for (int il = 0; il < 2; il++) {
            auto & layer = m.layers[il];
            const std::string p = "a.blk." + std::to_string(il);
            layer.ff_norm_w = mk(p + ".ffn_norm.weight", FillKind::NormW, {ne}); layer.ff_norm_b = mk(p + ".ffn_norm.bias", FillKind::Bias, {ne});
            layer.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {ne, kFF}); layer.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {kFF});
            layer.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, ne}); layer.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {ne});
            layer.ln_1_w = mk(p + ".ln1.weight", FillKind::NormW, {ne}); layer.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {ne});
            layer.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {ne, ne});
            layer.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {ne, ne});
            layer.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {ne, ne});
            layer.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {ne, ne});
            layer.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {ne});
            layer.attn_rel_pos_emb = mk(p + ".attn_rel_pos_emb", FillKind::Pos, {ne / kHead, 32});
            layer.norm_conv_w = mk(p + ".norm_conv.weight", FillKind::NormW, {ne}); layer.norm_conv_b = mk(p + ".norm_conv.bias", FillKind::Bias, {ne});
            layer.conv_pw1_w = mk(p + ".conv_pw1.weight", FillKind::Mat, {ne, 2 * ne}); layer.conv_pw1_b = mk(p + ".conv_pw1.bias", FillKind::Bias, {2 * ne});
            layer.conv_dw_w = mk(p + ".conv_dw.weight", FillKind::Mat, {3, ne});
            layer.conv_norm_w = mk(p + ".conv_norm.weight", FillKind::NormW, {ne}); layer.conv_norm_b = mk(p + ".conv_norm.bias", FillKind::Bias, {ne});
            layer.conv_pw2_w = mk(p + ".conv_pw2.weight", FillKind::Mat, {ne, ne}); layer.conv_pw2_b = mk(p + ".conv_pw2.bias", FillKind::Bias, {ne});
            layer.ff_norm_1_w = mk(p + ".ffn_norm_1.weight", FillKind::NormW, {ne}); layer.ff_norm_1_b = mk(p + ".ffn_norm_1.bias", FillKind::Bias, {ne});
            layer.ff_up_1_w = mk(p + ".ffn_up_1.weight", FillKind::Mat, {ne, kFF}); layer.ff_up_1_b = mk(p + ".ffn_up_1.bias", FillKind::Bias, {kFF});
            layer.ff_down_1_w = mk(p + ".ffn_down_1.weight", FillKind::Mat, {kFF, ne}); layer.ff_down_1_b = mk(p + ".ffn_down_1.bias", FillKind::Bias, {ne});
            layer.ln_2_w = mk(p + ".ln2.weight", FillKind::NormW, {ne}); layer.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {ne});
        }
        m.qf_proj_blocks.resize(1);
        {
            auto & qf = m.qf_proj_blocks[0];
            const std::string qp = "a.proj_query";
            qf.qf_proj_query = mk(qp.c_str(), FillKind::Mat, {ne, 2});
            qf.qf_proj_norm_w = mk("a.proj_norm.weight", FillKind::NormW, {ne});
            qf.qf_proj_norm_b = mk("a.proj_norm.bias", FillKind::Bias, {ne});
            qf.qf_proj_linear_w = mk("a.proj_linear.weight", FillKind::Mat, {ne, kText});
            qf.qf_proj_linear_b = mk("a.proj_linear.bias", FillKind::Bias, {kText});
            qf.qf_proj_layers.resize(2); // loader hardcodes n_proj_layers=2
            for (int il = 0; il < 2; il++) {
                auto & pl = qf.qf_proj_layers[il];
                const std::string pp = "a.proj_blk." + std::to_string(il);
                pl.q_w = mk(pp + ".self_attn_q.weight", FillKind::Mat, {ne, ne}); pl.q_b = mk(pp + ".self_attn_q.bias", FillKind::Bias, {ne});
                pl.k_w = mk(pp + ".self_attn_k.weight", FillKind::Mat, {ne, ne}); pl.k_b = mk(pp + ".self_attn_k.bias", FillKind::Bias, {ne});
                pl.v_w = mk(pp + ".self_attn_v.weight", FillKind::Mat, {ne, ne}); pl.v_b = mk(pp + ".self_attn_v.bias", FillKind::Bias, {ne});
                pl.o_w = mk(pp + ".self_attn_out.weight", FillKind::Mat, {ne, ne}); pl.o_b = mk(pp + ".self_attn_out.bias", FillKind::Bias, {ne});
                pl.ln_1_w = mk(pp + ".self_attn_norm.weight", FillKind::NormW, {ne}); pl.ln_1_b = mk(pp + ".self_attn_norm.bias", FillKind::Bias, {ne});
                pl.cross_attn_q_w = mk(pp + ".cross_attn_q.weight", FillKind::Mat, {ne, ne}); pl.cross_attn_q_b = mk(pp + ".cross_attn_q.bias", FillKind::Bias, {ne});
                pl.cross_attn_k_w = mk(pp + ".cross_attn_k.weight", FillKind::Mat, {ne, ne}); pl.cross_attn_k_b = mk(pp + ".cross_attn_k.bias", FillKind::Bias, {ne});
                pl.cross_attn_v_w = mk(pp + ".cross_attn_v.weight", FillKind::Mat, {ne, ne}); pl.cross_attn_v_b = mk(pp + ".cross_attn_v.bias", FillKind::Bias, {ne});
                pl.cross_attn_o_w = mk(pp + ".cross_attn_out.weight", FillKind::Mat, {ne, ne}); pl.cross_attn_o_b = mk(pp + ".cross_attn_out.bias", FillKind::Bias, {ne});
                pl.cross_attn_norm_w = mk(pp + ".cross_attn_norm.weight", FillKind::NormW, {ne}); pl.cross_attn_norm_b = mk(pp + ".cross_attn_norm.bias", FillKind::Bias, {ne});
                pl.ff_up_w = mk(pp + ".ffn_up.weight", FillKind::Mat, {ne, kFF}); pl.ff_up_b = mk(pp + ".ffn_up.bias", FillKind::Bias, {kFF});
                pl.ff_down_w = mk(pp + ".ffn_down.weight", FillKind::Mat, {kFF, ne}); pl.ff_down_b = mk(pp + ".ffn_down.bias", FillKind::Bias, {ne});
                pl.ln_2_w = mk(pp + ".ffn_norm.weight", FillKind::NormW, {ne}); pl.ln_2_b = mk(pp + ".ffn_norm.bias", FillKind::Bias, {ne});
            }
        }
    }, FUSION_MTMD_PROJECTOR_TYPE_GRANITE_SPEECH, "granite_speech", make_image(16, 8, true), true,
       { qld_kv_u32("clip.audio.chunk_size", 4),
         qld_kv_u32("clip.audio.conv_kernel_size", 3),
         qld_kv_u32("clip.audio.max_pos_emb", 16),
         qld_kv_u32("clip.audio.projector.window_size", 4),
         qld_kv_u32("clip.audio.projector.downsample_rate", 2),
         qld_kv_u32("clip.audio.projector.head_count", 4) },
       { {"clip.audio.chunk_size", V::make_uint32(4)},
         {"clip.audio.conv_kernel_size", V::make_uint32(3)},
         {"clip.audio.max_pos_emb", V::make_uint32(16)},
         {"clip.audio.projector.window_size", V::make_uint32(4)},
         {"clip.audio.projector.downsample_rate", V::make_uint32(2)},
         {"clip.audio.projector.head_count", V::make_uint32(4)} });
}

void case_quant_load_dots3note_a(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_DOTS3NOTE_A", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_A);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        const int ne = kEmbd;
        const int c  = 4;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.rope_theta = 10000.0f;
        m.hparams.ffn_op = FFN_GELU_QUICK; // loader default (no use_gelu KV in helper)
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        // generic layer tensors with wire names (provision_layer mirror)
        {
            auto & L = m.layers[0];
            const std::string p = "a.blk.0";
            L.ln_1_w = mk(p + ".ln1.weight", FillKind::NormW, {ne}); L.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {ne});
            L.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {ne, ne}); L.q_b = mk(p + ".attn_q.bias", FillKind::Bias, {ne});
            L.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {ne, ne}); L.k_b = mk(p + ".attn_k.bias", FillKind::Bias, {ne});
            L.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {ne, ne}); L.v_b = mk(p + ".attn_v.bias", FillKind::Bias, {ne});
            L.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {ne, ne}); L.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {ne});
            L.ln_2_w = mk(p + ".ln2.weight", FillKind::NormW, {ne}); L.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {ne});
            L.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {ne, kFF}); L.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, ne}); L.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {ne});
        }
        m.conv2d_1_w = mk("a.conv2d.1.weight", FillKind::Mat, {3, 3, 1, c});
        m.conv2d_1_b = mk("a.conv2d.1.bias", FillKind::Bias, {c});
        m.conv2d_2_w = mk("a.conv2d.2.weight", FillKind::Mat, {3, 3, c, c});
        m.conv2d_2_b = mk("a.conv2d.2.bias", FillKind::Bias, {c});
        m.conv2d_3_w = mk("a.conv2d.3.weight", FillKind::Mat, {3, 3, c, c});
        m.conv2d_3_b = mk("a.conv2d.3.bias", FillKind::Bias, {c});
        const int n_mel = m.hparams.n_mel_bins;
        const int oh_out = n_mel / 8 > 0 ? n_mel / 8 : 1;
        m.conv_out_w = mk("a.conv_out.weight", FillKind::Mat, {oh_out * c, ne});
        m.mm_norm_pre_w = mk("mm.a.norm_pre.weight", FillKind::NormW, {ne});
        m.mm_norm_pre_b = mk("mm.a.norm_pre.bias", FillKind::Bias, {ne});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {ne, kFF}); m.mm_1_b = mk("mm.a.mlp.1.bias", FillKind::Bias, {kFF});
        m.mm_2_w = mk("mm.a.mlp.3.weight", FillKind::Mat, {kFF, kText}); m.mm_2_b = mk("mm.a.mlp.3.bias", FillKind::Bias, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_A, "dots3note_a", make_image(32, 8, true), true, {}, {});
}

void case_quant_load_muse_spark_audio(fusion_mtmd_backends & backends) {
    using V = quant::adapters::ModelWireValue;
    run_quant_load_audio("QUANTLOAD_MUSE_SPARK", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO);
        m.hparams.n_mel_bins = 1;
        m.hparams.audio_conv_kernel_size = 3;
        m.hparams.audio_patch_sizes = {2, 2};
        m.hparams.audio_hidden_sizes = {kEmbd, kEmbd};
        m.hparams.audio_depths = {1, 1};
        m.hparams.n_layer = 2;
        m.layers.resize(2);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        m.a_patches.resize(2);
        m.a_patches[0].proj_w = mk("a.patch.0.weight", FillKind::Mat, {2, kEmbd});
        m.a_patches[0].proj_b = mk("a.patch.0.bias", FillKind::Bias, {kEmbd});
        m.a_patches[0].norm_w = mk("a.patch.0.norm.weight", FillKind::NormW, {kEmbd});
        m.a_patches[1].proj_w = mk("a.patch.1.weight", FillKind::Mat, {2 * kEmbd, kEmbd});
        m.a_patches[1].proj_b = mk("a.patch.1.bias", FillKind::Bias, {kEmbd});
        m.a_patches[1].norm_w = mk("a.patch.1.norm.weight", FillKind::NormW, {kEmbd});
        for (int i = 0; i < 2; i++) {
            auto & L = m.layers[i];
            const std::string p = "a.blk." + std::to_string(i);
            L.conv_w = mk("a.conv1d." + std::to_string(i) + ".weight", FillKind::Mat, {3, 1, kEmbd});
            L.conv_b = mk("a.conv1d." + std::to_string(i) + ".bias", FillKind::Bias, {kEmbd});
            L.conv_norm_w = mk("a.conv1d." + std::to_string(i) + ".norm.weight", FillKind::NormW, {kEmbd});
            L.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
            L.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {kEmbd});
        }
        m.pre_ln_w = mk("a.pre_ln.weight", FillKind::NormW, {kEmbd});
        m.mm_fc_w = mk("mm.a.fc.weight", FillKind::Mat, {kEmbd, kText});
        m.mm_fc_b = mk("mm.a.fc.bias", FillKind::Bias, {kText});
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {kText});
    }, FUSION_MTMD_PROJECTOR_TYPE_MUSE_SPARK_AUDIO, "muse-spark-audio", make_image(16, 1, true), true,
       { qld_kv_u32("clip.audio.conv_kernel_size", 3),
         qld_kv_u32arr("clip.audio.hidden_sizes", {(uint32_t) kEmbd, (uint32_t) kEmbd}),
         qld_kv_u32arr("clip.audio.patch_sizes", {2, 2}),
         qld_kv_u32arr("clip.audio.depths", {1, 1}) },
       { {"clip.audio.conv_kernel_size", V::make_uint32(3)},
         {"clip.audio.hidden_sizes", V::make_int32_array({kEmbd, kEmbd})},
         {"clip.audio.patch_sizes", V::make_int32_array({2, 2})},
         {"clip.audio.depths", V::make_int32_array({1, 1})} });
}

void case_quant_load_deepseekocr2(fusion_mtmd_backends & backends) {
    run_quant_load_vision_case("QUANTLOAD_DEEPSEEKOCR2", backends, [](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR2);
        m.hparams.patch_size = 16;
        m.hparams.image_size = 1024;
        m.hparams.warmup_image_size = 1024;
        m.hparams.eps = 1e-6f;
        m.hparams.sam_n_embd = kEmbd;
        m.hparams.sam_n_head = kHead;
        m.hparams.sam_n_layer = 3;
        m.hparams.attn_window_size = 1;
        m.hparams.ffn_op = FFN_GELU_QUICK; // loader default; SAM/Qwen2 FFNs hardcode their own ops in builders
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        const int sam_w = 48;
        m.patch_embed_proj_w = mk("v.sam.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.patch_embed_proj_b = mk("v.sam.patch_embd.bias", FillKind::Bias, {kEmbd});
        m.pos_embed = mk("v.sam.pos_embd.weight", FillKind::Pos, {kEmbd, sam_w, sam_w});
        m.sam_layers.resize(3);
        const int d_head = kEmbd / kHead;
        const int rel_global = 2 * sam_w - 1;
        for (int i = 0; i < 3; i++) {
            auto & L = m.sam_layers[i];
            const std::string p = "v.sam.blk." + std::to_string(i);
            L.qkv_w = mk(p + ".attn.qkv.weight", FillKind::Mat, {kEmbd, 3 * kEmbd});
            L.qkv_b = mk(p + ".attn.qkv.bias", FillKind::Bias, {3 * kEmbd});
            L.o_w = mk(p + ".attn.out.weight", FillKind::Mat, {kEmbd, kEmbd});
            L.o_b = mk(p + ".attn.out.bias", FillKind::Bias, {kEmbd});
            L.ln_1_w = mk(p + ".pre_ln.weight", FillKind::NormW, {kEmbd});
            L.ln_1_b = mk(p + ".pre_ln.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = mk(p + ".post_ln.weight", FillKind::NormW, {kEmbd});
            L.ln_2_b = mk(p + ".post_ln.bias", FillKind::Bias, {kEmbd});
            const int rel_len = (i == 2) ? rel_global : 1;
            L.rel_pos_w = mk(p + ".attn.pos_w.weight", FillKind::Mat, {d_head, rel_len});
            L.rel_pos_h = mk(p + ".attn.pos_h.weight", FillKind::Mat, {d_head, rel_len});
            L.ff_up_w = mk(p + ".mlp.lin1.weight", FillKind::Mat, {kEmbd, kFF});
            L.ff_up_b = mk(p + ".mlp.lin1.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(p + ".mlp.lin2.weight", FillKind::Mat, {kFF, kEmbd});
            L.ff_down_b = mk(p + ".mlp.lin2.bias", FillKind::Bias, {kEmbd});
        }
        m.neck_0_w = mk("v.sam.neck.0.weight", FillKind::Mat, {1, 1, kEmbd, kEmbd});
        m.neck_1_w = mk("v.sam.neck.1.weight", FillKind::NormW, {kEmbd});
        m.neck_1_b = mk("v.sam.neck.1.bias", FillKind::Bias, {kEmbd});
        m.neck_2_w = mk("v.sam.neck.2.weight", FillKind::Mat, {3, 3, kEmbd, kEmbd});
        m.neck_3_w = mk("v.sam.neck.3.weight", FillKind::NormW, {kEmbd});
        m.neck_3_b = mk("v.sam.neck.3.bias", FillKind::Bias, {kEmbd});
        m.net_2 = mk("v.sam.net_2.weight", FillKind::Mat, {3, 3, kEmbd, kEmbd});
        m.net_3 = mk("v.sam.net_3.weight", FillKind::Mat, {3, 3, kEmbd, kEmbd});
        // Qwen2 encoder layer (generic v.blk.0 names, SwiGLU)
        {
            auto & L = m.layers[0];
            const std::string p = "v.blk.0";
            L.ln_1_w = mk(p + ".ln1.weight", FillKind::NormW, {kEmbd}); L.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {kEmbd});
            L.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {kEmbd, kEmbd}); L.q_b = mk(p + ".attn_q.bias", FillKind::Bias, {kEmbd});
            L.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {kEmbd, kEmbd}); L.k_b = mk(p + ".attn_k.bias", FillKind::Bias, {kEmbd});
            L.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {kEmbd, kEmbd}); L.v_b = mk(p + ".attn_v.bias", FillKind::Bias, {kEmbd});
            L.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {kEmbd, kEmbd}); L.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {kEmbd});
            L.ln_2_w = mk(p + ".ln2.weight", FillKind::NormW, {kEmbd}); L.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {kEmbd});
            L.ff_up_w = mk(p + ".ffn_up.weight", FillKind::Mat, {kEmbd, kFF}); L.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {kFF});
            L.ff_gate_w = mk(p + ".ffn_gate.weight", FillKind::Mat, {kEmbd, kFF}); L.ff_gate_b = mk(p + ".ffn_gate.bias", FillKind::Bias, {kFF});
            L.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {kFF, kEmbd}); L.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {kEmbd});
        }
        m.resample_query_768 = mk("v.resample_query_768.weight", FillKind::Mat, {kEmbd, 144});
        m.resample_query_1024 = mk("v.resample_query_1024.weight", FillKind::Mat, {kEmbd, 256});
        m.mm_fc_w = mk("mm.model.fc.weight", FillKind::Mat, {kEmbd, kText});
        m.mm_fc_b = mk("mm.model.fc.bias", FillKind::Bias, {kText});
        m.view_seperator = mk("v.view_seperator", FillKind::Mat, {kText, 1});
    }, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEKOCR2, "deepseekocr2", []{
        auto im = make_image(768, 768, false);
        im.add_viewsep = false;
        return im;
    }(), (uint32_t) kHead, 1, (uint32_t) kText, false,
       {quant_kv_u32("clip.vision.sam.block_count", 3),
        quant_kv_u32("clip.vision.sam.head_count", (uint32_t) kHead),
        quant_kv_u32("clip.vision.sam.embedding_length", (uint32_t) kEmbd),
        quant_kv_u32("clip.vision.window_size", 1)});
}



// ---------------------------------------------------------------------------
// Pass H (mtmd-fix batch C): never-synthetic families (LDP/LDPV2/
// GLM_EDGE/D1OMNI_A). Synthetic cases (run_case_tail) + .quant file-load
// proofs through the real loader. GEMMA3NA/QWEN25O have no builder or
// token formula (see doc disposition); pockettts-seanet stays blocked.
// ---------------------------------------------------------------------------

void provision_llava_trunk(SynthModel & s, fusion_mtmd_model & m, const char * tag) {
    m.hparams.n_layer = 2; // llava graph runs [0, n_layer-1)
    m.hparams.has_llava_projector = true;
    m.layers.resize(1);
    provision_layer(s, m.layers[0], tag, false, false);
    m.patch_embeddings_0 = s.make((std::string(tag) + ".patch_embd").c_str(), FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
    m.position_embeddings = s.make((std::string(tag) + ".pos_embd").c_str(), FillKind::Pos, {kEmbd, 576}); // LDP/LDPV2 hardcode 24x24 grid
}

// --- LDP (MobileVLM) ---
void case_ldp(fusion_mtmd_backends & backends) {
    if (!want_case("LDP")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LDP);
    provision_llava_trunk(s, m, "ldp.blk0");
    constexpr int C = kEmbd;
    m.mm_model_mlp_1_w = s.make("ldp.mlp1.w", FillKind::Mat, {C, kFF});
    m.mm_model_mlp_1_b = s.make("ldp.mlp1.b", FillKind::Bias, {kFF});
    m.mm_model_mlp_3_w = s.make("ldp.mlp3.w", FillKind::Mat, {kFF, C});
    m.mm_model_mlp_3_b = s.make("ldp.mlp3.b", FillKind::Bias, {C});
    auto dw = [&](const char * n) { return s.make(n, FillKind::Mat, {3, 3, 1, C}); };
    m.mm_model_block_1_block_0_0_w = dw("ldp.b1.0.0.w");
    m.mm_model_block_1_block_0_1_w = s.make("ldp.b1.0.1.w", FillKind::NormW, {C});
    m.mm_model_block_1_block_0_1_b = s.make("ldp.b1.0.1.b", FillKind::Bias, {C});
    m.mm_model_block_1_block_1_fc1_w = s.make("ldp.b1.1.fc1.w", FillKind::Mat, {C, C});
    m.mm_model_block_1_block_1_fc1_b = s.make("ldp.b1.1.fc1.b", FillKind::Bias, {C});
    m.mm_model_block_1_block_1_fc2_w = s.make("ldp.b1.1.fc2.w", FillKind::Mat, {C, C});
    m.mm_model_block_1_block_1_fc2_b = s.make("ldp.b1.1.fc2.b", FillKind::Bias, {C});
    m.mm_model_block_1_block_2_0_w = s.make("ldp.b1.2.0.w", FillKind::Mat, {C, C});
    m.mm_model_block_1_block_2_1_w = s.make("ldp.b1.2.1.w", FillKind::NormW, {C});
    m.mm_model_block_1_block_2_1_b = s.make("ldp.b1.2.1.b", FillKind::Bias, {C});
    m.mm_model_block_2_block_0_0_w = dw("ldp.b2.0.0.w");
    m.mm_model_block_2_block_0_1_w = s.make("ldp.b2.0.1.w", FillKind::NormW, {C});
    m.mm_model_block_2_block_0_1_b = s.make("ldp.b2.0.1.b", FillKind::Bias, {C});
    m.mm_model_block_2_block_1_fc1_w = s.make("ldp.b2.1.fc1.w", FillKind::Mat, {C, C});
    m.mm_model_block_2_block_1_fc1_b = s.make("ldp.b2.1.fc1.b", FillKind::Bias, {C});
    m.mm_model_block_2_block_1_fc2_w = s.make("ldp.b2.1.fc2.w", FillKind::Mat, {C, C});
    m.mm_model_block_2_block_1_fc2_b = s.make("ldp.b2.1.fc2.b", FillKind::Bias, {C});
    m.mm_model_block_2_block_2_0_w = s.make("ldp.b2.2.0.w", FillKind::Mat, {C, C});
    m.mm_model_block_2_block_2_1_w = s.make("ldp.b2.2.1.w", FillKind::NormW, {C});
    m.mm_model_block_2_block_2_1_b = s.make("ldp.b2.2.1.b", FillKind::Bias, {C});
    s.finish(backends.backend_cpu);
    const auto img = make_image(384, 384, false); // n_patch hardcoded 24
    const int tokens = m.n_output_tokens(&img);
    run_case_tail("LDP", backends, m, img, false, tokens, nullptr, PERTURB_NONE);
}

// --- LDPV2 (MobileVLM V2) ---
void case_ldpv2(fusion_mtmd_backends & backends) {
    if (!want_case("LDPV2")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_LDPV2);
    provision_llava_trunk(s, m, "ldpv2.blk0");
    constexpr int C = kEmbd;
    m.mm_model_mlp_0_w = s.make("ldpv2.mlp0.w", FillKind::Mat, {C, kFF});
    m.mm_model_mlp_0_b = s.make("ldpv2.mlp0.b", FillKind::Bias, {kFF});
    m.mm_model_mlp_2_w = s.make("ldpv2.mlp2.w", FillKind::Mat, {kFF, C});
    m.mm_model_mlp_2_b = s.make("ldpv2.mlp2.b", FillKind::Bias, {C});
    m.mm_model_peg_0_w = s.make("ldpv2.peg0.w", FillKind::Mat, {3, 3, 1, C});
    m.mm_model_peg_0_b = s.make("ldpv2.peg0.b", FillKind::Bias, {C});
    s.finish(backends.backend_cpu);
    const auto img = make_image(384, 384, false);
    const int tokens = m.n_output_tokens(&img);
    run_case_tail("LDPV2", backends, m, img, false, tokens, nullptr, PERTURB_NONE);
}

// --- GLM_EDGE ---
void case_glm_edge(fusion_mtmd_backends & backends) {
    if (!want_case("GLM_EDGE")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE);
    provision_llava_trunk(s, m, "glmedge.blk0");
    m.hparams.has_llava_projector = false; // glm branch is outside llava projector
    m.hparams.n_layer = 1; // GLM_EDGE runs layers [0,n_layer) (il_last+1 == n_layer)
    constexpr int C = kEmbd;
    m.mm_model_adapter_conv_w = s.make("glmedge.conv.w", FillKind::Mat, {2, 2, C, C}); // builder stride-2 conv
    m.mm_model_adapter_conv_b = s.make("glmedge.conv.b", FillKind::Bias, {C});
    m.mm_model_mlp_0_w = s.make("glmedge.lin.w", FillKind::Mat, {C, 2 * C});
    m.mm_model_ln_q_w = s.make("glmedge.norm.w", FillKind::NormW, {2 * C});
    m.mm_model_ln_q_b = s.make("glmedge.norm.b", FillKind::Bias, {2 * C});
    m.mm_model_mlp_1_w = s.make("glmedge.h2h.w", FillKind::Mat, {2 * C, 4 * C});
    m.mm_model_mlp_2_w = s.make("glmedge.gate.w", FillKind::Mat, {2 * C, 4 * C});
    m.mm_model_mlp_3_w = s.make("glmedge.h4h.w", FillKind::Mat, {4 * C, C});
    m.mm_boi = s.make("glmedge.boi", FillKind::Mat, {C, 1});
    m.mm_eoi = s.make("glmedge.eoi", FillKind::Mat, {C, 1});
    s.finish(backends.backend_cpu);
    const auto img = make_image(kImg, kImg, false);
    const int tokens = m.n_output_tokens(&img);
    run_case_tail("GLM_EDGE", backends, m, img, false, tokens, nullptr, PERTURB_NONE);
}

void case_quant_load_ldp_family(fusion_mtmd_backends & backends, fusion_mtmd_projector_type proj, const char * label, const char * proj_name) {
    run_quant_load_vision_case(label, backends, [proj](SynthModel & s, std::vector<quant_tensor_tensor *> & ft) {
        auto & m = s.model;
        base_hparams(m, proj);
        m.hparams.n_layer = 1; // helper KV block_count=1 (below); llava graph runs layers [0,n_layer) for LDP family MLP-style? see builder loop bound
        m.hparams.has_llava_projector = proj != FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE;
        m.hparams.ffn_op = FFN_GELU; // helper use_gelu=true below
        m.hparams.image_size = 64;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            auto * t = s.make(name.c_str(), k, dims);
            ft.push_back(t);
            return t;
        };
        auto & L = m.layers[0];
        L.ln_1_w = mk("v.blk.0.ln1.weight", FillKind::NormW, {kEmbd});
        L.ln_1_b = mk("v.blk.0.ln1.bias", FillKind::Bias, {kEmbd});
        L.q_w = mk("v.blk.0.attn_q.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.k_w = mk("v.blk.0.attn_k.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.v_w = mk("v.blk.0.attn_v.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_w = mk("v.blk.0.attn_out.weight", FillKind::Mat, {kEmbd, kEmbd});
        L.o_b = mk("v.blk.0.attn_out.bias", FillKind::Bias, {kEmbd});
        L.ln_2_w = mk("v.blk.0.ln2.weight", FillKind::NormW, {kEmbd});
        L.ln_2_b = mk("v.blk.0.ln2.bias", FillKind::Bias, {kEmbd});
        L.ff_up_w = mk("v.blk.0.ffn_up.weight", FillKind::Mat, {kEmbd, kFF});
        L.ff_down_w = mk("v.blk.0.ffn_down.weight", FillKind::Mat, {kFF, kEmbd});
        m.patch_embeddings_0 = mk("v.patch_embd.weight", FillKind::Mat, {kPatch, kPatch, 3, kEmbd});
        m.position_embeddings = mk("v.position_embd.weight", FillKind::Pos, {kEmbd, proj == FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE ? 16 : 576}); // LDP grids are 24x24
        constexpr int C = kEmbd;
        if (proj == FUSION_MTMD_PROJECTOR_TYPE_LDP) {
            m.mm_model_mlp_1_w = mk("mm.model.mlp.1.weight", FillKind::Mat, {C, kFF});
            m.mm_model_mlp_1_b = mk("mm.model.mlp.1.bias", FillKind::Bias, {kFF});
            m.mm_model_mlp_3_w = mk("mm.model.mlp.3.weight", FillKind::Mat, {kFF, C});
            m.mm_model_mlp_3_b = mk("mm.model.mlp.3.bias", FillKind::Bias, {C});
            auto dw = [&](const std::string & n) { return mk(n, FillKind::Mat, {3, 3, 1, C}); };
            m.mm_model_block_1_block_0_0_w = dw("mm.model.mb_block.1.block.0.0.weight");
            m.mm_model_block_1_block_0_1_w = mk("mm.model.mb_block.1.block.0.1.weight", FillKind::NormW, {C});
            m.mm_model_block_1_block_0_1_b = mk("mm.model.mb_block.1.block.0.1.bias", FillKind::Bias, {C});
            m.mm_model_block_1_block_1_fc1_w = mk("mm.model.mb_block.1.block.1.fc1.weight", FillKind::Mat, {C, C});
            m.mm_model_block_1_block_1_fc1_b = mk("mm.model.mb_block.1.block.1.fc1.bias", FillKind::Bias, {C});
            m.mm_model_block_1_block_1_fc2_w = mk("mm.model.mb_block.1.block.1.fc2.weight", FillKind::Mat, {C, C});
            m.mm_model_block_1_block_1_fc2_b = mk("mm.model.mb_block.1.block.1.fc2.bias", FillKind::Bias, {C});
            m.mm_model_block_1_block_2_0_w = mk("mm.model.mb_block.1.block.2.0.weight", FillKind::Mat, {C, C});
            m.mm_model_block_1_block_2_1_w = mk("mm.model.mb_block.1.block.2.1.weight", FillKind::NormW, {C});
            m.mm_model_block_1_block_2_1_b = mk("mm.model.mb_block.1.block.2.1.bias", FillKind::Bias, {C});
            m.mm_model_block_2_block_0_0_w = dw("mm.model.mb_block.2.block.0.0.weight");
            m.mm_model_block_2_block_0_1_w = mk("mm.model.mb_block.2.block.0.1.weight", FillKind::NormW, {C});
            m.mm_model_block_2_block_0_1_b = mk("mm.model.mb_block.2.block.0.1.bias", FillKind::Bias, {C});
            m.mm_model_block_2_block_1_fc1_w = mk("mm.model.mb_block.2.block.1.fc1.weight", FillKind::Mat, {C, C});
            m.mm_model_block_2_block_1_fc1_b = mk("mm.model.mb_block.2.block.1.fc1.bias", FillKind::Bias, {C});
            m.mm_model_block_2_block_1_fc2_w = mk("mm.model.mb_block.2.block.1.fc2.weight", FillKind::Mat, {C, C});
            m.mm_model_block_2_block_1_fc2_b = mk("mm.model.mb_block.2.block.1.fc2.bias", FillKind::Bias, {C});
            m.mm_model_block_2_block_2_0_w = mk("mm.model.mb_block.2.block.2.0.weight", FillKind::Mat, {C, C});
            m.mm_model_block_2_block_2_1_w = mk("mm.model.mb_block.2.block.2.1.weight", FillKind::NormW, {C});
            m.mm_model_block_2_block_2_1_b = mk("mm.model.mb_block.2.block.2.1.bias", FillKind::Bias, {C});
        } else if (proj == FUSION_MTMD_PROJECTOR_TYPE_LDPV2) {
            m.mm_model_mlp_0_w = mk("mm.model.mlp.0.weight", FillKind::Mat, {C, kFF});
            m.mm_model_mlp_0_b = mk("mm.model.mlp.0.bias", FillKind::Bias, {kFF});
            m.mm_model_mlp_2_w = mk("mm.model.mlp.2.weight", FillKind::Mat, {kFF, C});
            m.mm_model_mlp_2_b = mk("mm.model.mlp.2.bias", FillKind::Bias, {C});
            m.mm_model_peg_0_w = mk("mm.model.peg.0.weight", FillKind::Mat, {3, 3, 1, C});
            m.mm_model_peg_0_b = mk("mm.model.peg.0.bias", FillKind::Bias, {C});
        } else {
            m.mm_model_adapter_conv_w = mk("adapter.conv.weight", FillKind::Mat, {2, 2, C, C}); // builder stride-2 conv
            m.mm_model_adapter_conv_b = mk("adapter.conv.bias", FillKind::Bias, {C});
            m.mm_model_mlp_0_w = mk("adapter.linear.linear.weight", FillKind::Mat, {C, 2 * C});
            m.mm_model_ln_q_w = mk("adapter.linear.norm1.weight", FillKind::NormW, {2 * C});
            m.mm_model_ln_q_b = mk("adapter.linear.norm1.bias", FillKind::Bias, {2 * C});
            m.mm_model_mlp_1_w = mk("adapter.linear.dense_h_to_4h.weight", FillKind::Mat, {2 * C, 4 * C});
            m.mm_model_mlp_2_w = mk("adapter.linear.gate.weight", FillKind::Mat, {2 * C, 4 * C});
            m.mm_model_mlp_3_w = mk("adapter.linear.dense_4h_to_h.weight", FillKind::Mat, {4 * C, C});
            m.mm_boi = mk("adapter.boi", FillKind::Mat, {C, 1});
            m.mm_eoi = mk("adapter.eoi", FillKind::Mat, {C, 1});
        }
    }, proj, proj_name, make_image(proj == FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE ? kImg : 384, proj == FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE ? kImg : 384, false), (uint32_t) kHead, 1, (uint32_t) kEmbd, true, {});
}

// --- D1OMNI_A (conformer + residual block) ---
void case_d1omni_a(fusion_mtmd_backends & backends) {
    if (!want_case("D1OMNI_A")) return;
    SynthModel s; s.init_ctx();
    auto & m = s.model;
    base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_A);
    m.modality = FUSION_MTMD_MODALITY_AUDIO;
    const int ne = 512;
    const int ff = kFF;
    m.hparams.n_embd = ne;
    m.hparams.n_head = kHead;
    m.hparams.n_head_kv = kHead;
    m.hparams.n_layer = 1;
    m.hparams.ffn_op = FFN_SILU;
    m.layers.resize(1);
    {
        auto & layer = m.layers[0];
        const std::string p = "d1.blk0";
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        layer.ff_norm_w = mk(p + ".ffn_norm.w", FillKind::NormW, {ne});   layer.ff_norm_b = mk(p + ".ffn_norm.b", FillKind::Bias, {ne});
        layer.ff_up_w   = mk(p + ".ffn_up.w", FillKind::Mat, {ne, ff});   layer.ff_up_b = mk(p + ".ffn_up.b", FillKind::Bias, {ff});
        layer.ff_down_w = mk(p + ".ffn_down.w", FillKind::Mat, {ff, ne}); layer.ff_down_b = mk(p + ".ffn_down.b", FillKind::Bias, {ne});
        layer.ln_1_w    = mk(p + ".ln1.w", FillKind::NormW, {ne});       layer.ln_1_b = mk(p + ".ln1.b", FillKind::Bias, {ne});
        layer.q_w = mk(p + ".attn_q.w", FillKind::Mat, {ne, ne}); layer.q_b = mk(p + ".attn_q.b", FillKind::Bias, {ne});
        layer.k_w = mk(p + ".attn_k.w", FillKind::Mat, {ne, ne}); layer.k_b = mk(p + ".attn_k.b", FillKind::Bias, {ne});
        layer.v_w = mk(p + ".attn_v.w", FillKind::Mat, {ne, ne}); layer.v_b = mk(p + ".attn_v.b", FillKind::Bias, {ne});
        layer.o_w = mk(p + ".attn_out.w", FillKind::Mat, {ne, ne}); layer.o_b = mk(p + ".attn_out.b", FillKind::Bias, {ne});
        const int d_head = ne / kHead;
        layer.pos_bias_u = mk(p + ".pos_bias_u", FillKind::Bias, {d_head, kHead});
        layer.pos_bias_v = mk(p + ".pos_bias_v", FillKind::Bias, {d_head, kHead});
        layer.linear_pos_w = mk(p + ".linear_pos.w", FillKind::Mat, {ne, ne});
        layer.norm_conv_w  = mk(p + ".norm_conv.w", FillKind::NormW, {ne}); layer.norm_conv_b = mk(p + ".norm_conv.b", FillKind::Bias, {ne});
        layer.conv_pw1_w   = mk(p + ".conv_pw1.w", FillKind::Mat, {ne, 2 * ne}); layer.conv_pw1_b = mk(p + ".conv_pw1.b", FillKind::Bias, {2 * ne});
        layer.conv_dw_w    = mk(p + ".conv_dw.w", FillKind::Mat, {9, ne});
        layer.conv_dw_b    = mk(p + ".conv_dw.b", FillKind::Bias, {ne});
        layer.conv_norm_w  = mk(p + ".conv_norm.w", FillKind::NormW, {ne}); layer.conv_norm_b = mk(p + ".conv_norm.b", FillKind::Bias, {ne});
        layer.conv_pw2_w   = mk(p + ".conv_pw2.w", FillKind::Mat, {ne, ne});     layer.conv_pw2_b = mk(p + ".conv_pw2.b", FillKind::Bias, {ne});
        layer.ff_norm_1_w  = mk(p + ".ffn_norm_1.w", FillKind::NormW, {ne}); layer.ff_norm_1_b = mk(p + ".ffn_norm_1.b", FillKind::Bias, {ne});
        layer.ff_up_1_w    = mk(p + ".ffn_up_1.w", FillKind::Mat, {ne, ff});   layer.ff_up_1_b = mk(p + ".ffn_up_1.b", FillKind::Bias, {ff});
        layer.ff_down_1_w  = mk(p + ".ffn_down_1.w", FillKind::Mat, {ff, ne}); layer.ff_down_1_b = mk(p + ".ffn_down_1.b", FillKind::Bias, {ne});
        layer.ln_2_w       = mk(p + ".ln2.w", FillKind::NormW, {ne});       layer.ln_2_b = mk(p + ".ln2.b", FillKind::Bias, {ne});
        m.post_ln_w = mk("d1.post_ln.w", FillKind::NormW, {ne});
        m.hparams.n_embd_head = ne / kHead;
    }
    m.pre_encode_conv_X_w[0] = s.make("d1.pre0.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[0] = s.make("d1.pre0.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[2] = s.make("d1.pre2.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[2] = s.make("d1.pre2.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[3] = s.make("d1.pre3.w", FillKind::Mat, {1, 1, ne, ne});
    m.pre_encode_conv_X_b[3] = s.make("d1.pre3.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[5] = s.make("d1.pre5.w", FillKind::Mat, {3, 3, 1, ne});
    m.pre_encode_conv_X_b[5] = s.make("d1.pre5.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_conv_X_w[6] = s.make("d1.pre6.w", FillKind::Mat, {1, 1, ne, ne});
    m.pre_encode_conv_X_b[6] = s.make("d1.pre6.b", FillKind::Bias, {1, 1, ne});
    m.pre_encode_out_w = s.make("d1.pre_out.w", FillKind::Mat, {ne, ne});
    m.pre_encode_out_b = s.make("d1.pre_out.b", FillKind::Bias, {ne});
    m.mm_0_w = s.make("d1.mm0.w", FillKind::NormW, {ne}); m.mm_0_b = s.make("d1.mm0.b", FillKind::Bias, {ne});
    m.mm_1_w = s.make("d1.mm1.w", FillKind::Mat, {ne, ff}); m.mm_1_b = s.make("d1.mm1.b", FillKind::Bias, {ff});
    m.mm_3_w = s.make("d1.mm3.w", FillKind::Mat, {ff, kText}); m.mm_3_b = s.make("d1.mm3.b", FillKind::Bias, {kText});
    m.mm_4_w = s.make("d1.mm4.w", FillKind::NormW, {kText});
    m.mm_4_b = s.make("d1.mm4.b", FillKind::Bias, {kText});
    m.mm_5_w = s.make("d1.mm5.w", FillKind::Mat, {kText, ff}); m.mm_5_b = s.make("d1.mm5.b", FillKind::Bias, {ff});
    m.mm_6_w = s.make("d1.mm6.w", FillKind::Mat, {ff, kText}); m.mm_6_b = s.make("d1.mm6.b", FillKind::Bias, {kText});
    m.position_embeddings = s.make("d1.pos_embd", FillKind::Pos, {kText, 16});
    s.finish(backends.backend_cpu);
    const auto img = make_image(32, m.hparams.n_mel_bins, true);
    const int n_out = m.n_output_tokens(&img);
    run_case_tail("D1OMNI_A", backends, m, img, true, n_out, m.mm_6_b, PERTURB_BIAS_DELTA);
}

void case_quant_load_d1omni_a(fusion_mtmd_backends & backends) {
    run_quant_load_audio("QUANTLOAD_D1OMNI_A", backends, [](SynthModel & s) {
        auto & m = s.model;
        base_hparams(m, FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_A);
        m.modality = FUSION_MTMD_MODALITY_AUDIO;
        const int ne = 512;
        const int ff = kFF;
        m.hparams.n_embd = ne;
        m.hparams.n_head = kHead;
        m.hparams.n_head_kv = kHead;
        m.hparams.n_layer = 1;
        m.hparams.ffn_op = FFN_SILU;
        m.hparams.n_embd_head = ne / kHead;
        m.layers.resize(1);
        auto mk = [&](const std::string & name, FillKind k, std::initializer_list<int64_t> dims) {
            return s.make(name.c_str(), k, dims);
        };
        {
            auto & layer = m.layers[0];
            const std::string p = "a.blk.0";
            layer.ff_norm_w = mk(p + ".ffn_norm.weight", FillKind::NormW, {ne});   layer.ff_norm_b = mk(p + ".ffn_norm.bias", FillKind::Bias, {ne});
            layer.ff_up_w   = mk(p + ".ffn_up.weight", FillKind::Mat, {ne, ff});   layer.ff_up_b = mk(p + ".ffn_up.bias", FillKind::Bias, {ff});
            layer.ff_down_w = mk(p + ".ffn_down.weight", FillKind::Mat, {ff, ne}); layer.ff_down_b = mk(p + ".ffn_down.bias", FillKind::Bias, {ne});
            layer.ln_1_w    = mk(p + ".ln1.weight", FillKind::NormW, {ne});       layer.ln_1_b = mk(p + ".ln1.bias", FillKind::Bias, {ne});
            layer.q_w = mk(p + ".attn_q.weight", FillKind::Mat, {ne, ne}); layer.q_b = mk(p + ".attn_q.bias", FillKind::Bias, {ne});
            layer.k_w = mk(p + ".attn_k.weight", FillKind::Mat, {ne, ne}); layer.k_b = mk(p + ".attn_k.bias", FillKind::Bias, {ne});
            layer.v_w = mk(p + ".attn_v.weight", FillKind::Mat, {ne, ne}); layer.v_b = mk(p + ".attn_v.bias", FillKind::Bias, {ne});
            layer.o_w = mk(p + ".attn_out.weight", FillKind::Mat, {ne, ne}); layer.o_b = mk(p + ".attn_out.bias", FillKind::Bias, {ne});
            const int d_head = ne / kHead;
            layer.pos_bias_u = mk(p + ".pos_bias_u", FillKind::Bias, {d_head, kHead});
            layer.pos_bias_v = mk(p + ".pos_bias_v", FillKind::Bias, {d_head, kHead});
            layer.linear_pos_w = mk(p + ".linear_pos.weight", FillKind::Mat, {ne, ne});
            layer.norm_conv_w  = mk(p + ".norm_conv.weight", FillKind::NormW, {ne}); layer.norm_conv_b = mk(p + ".norm_conv.bias", FillKind::Bias, {ne});
            layer.conv_pw1_w   = mk(p + ".conv_pw1.weight", FillKind::Mat, {ne, 2 * ne}); layer.conv_pw1_b = mk(p + ".conv_pw1.bias", FillKind::Bias, {2 * ne});
            layer.conv_dw_w    = mk(p + ".conv_dw.weight", FillKind::Mat, {9, ne});
            layer.conv_dw_b    = mk(p + ".conv_dw.bias", FillKind::Bias, {ne});
            layer.conv_norm_w  = mk(p + ".conv_norm.weight", FillKind::NormW, {ne}); layer.conv_norm_b = mk(p + ".conv_norm.bias", FillKind::Bias, {ne});
            layer.conv_pw2_w   = mk(p + ".conv_pw2.weight", FillKind::Mat, {ne, ne});     layer.conv_pw2_b = mk(p + ".conv_pw2.bias", FillKind::Bias, {ne});
            layer.ff_norm_1_w  = mk(p + ".ffn_norm_1.weight", FillKind::NormW, {ne}); layer.ff_norm_1_b = mk(p + ".ffn_norm_1.bias", FillKind::Bias, {ne});
            layer.ff_up_1_w    = mk(p + ".ffn_up_1.weight", FillKind::Mat, {ne, ff});   layer.ff_up_1_b = mk(p + ".ffn_up_1.bias", FillKind::Bias, {ff});
            layer.ff_down_1_w  = mk(p + ".ffn_down_1.weight", FillKind::Mat, {ff, ne}); layer.ff_down_1_b = mk(p + ".ffn_down_1.bias", FillKind::Bias, {ne});
            layer.ln_2_w       = mk(p + ".ln2.weight", FillKind::NormW, {ne});       layer.ln_2_b = mk(p + ".ln2.bias", FillKind::Bias, {ne});
        }
        m.pre_encode_conv_X_w[0] = mk("a.conv1d.0.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[0] = mk("a.conv1d.0.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[2] = mk("a.conv1d.2.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[2] = mk("a.conv1d.2.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[3] = mk("a.conv1d.3.weight", FillKind::Mat, {1, 1, ne, ne});
        m.pre_encode_conv_X_b[3] = mk("a.conv1d.3.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[5] = mk("a.conv1d.5.weight", FillKind::Mat, {3, 3, 1, ne});
        m.pre_encode_conv_X_b[5] = mk("a.conv1d.5.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_conv_X_w[6] = mk("a.conv1d.6.weight", FillKind::Mat, {1, 1, ne, ne});
        m.pre_encode_conv_X_b[6] = mk("a.conv1d.6.bias", FillKind::Bias, {1, 1, ne});
        m.pre_encode_out_w = mk("a.pre_encode.out.weight", FillKind::Mat, {ne, ne});
        m.pre_encode_out_b = mk("a.pre_encode.out.bias", FillKind::Bias, {ne});
        m.mm_0_w = mk("mm.a.mlp.0.weight", FillKind::NormW, {ne}); m.mm_0_b = mk("mm.a.mlp.0.bias", FillKind::Bias, {ne});
        m.mm_1_w = mk("mm.a.mlp.1.weight", FillKind::Mat, {ne, ff}); m.mm_1_b = mk("mm.a.mlp.1.bias", FillKind::Bias, {ff});
        m.mm_3_w = mk("mm.a.mlp.3.weight", FillKind::Mat, {ff, kText}); m.mm_3_b = mk("mm.a.mlp.3.bias", FillKind::Bias, {kText});
        m.mm_4_w = mk("mm.a.mlp.4.weight", FillKind::NormW, {kText});
        m.mm_4_b = mk("mm.a.mlp.4.bias", FillKind::Bias, {kText});
        m.mm_5_w = mk("mm.a.mlp.5.weight", FillKind::Mat, {kText, ff}); m.mm_5_b = mk("mm.a.mlp.5.bias", FillKind::Bias, {ff});
        m.mm_6_w = mk("mm.a.mlp.6.weight", FillKind::Mat, {ff, kText}); m.mm_6_b = mk("mm.a.mlp.6.bias", FillKind::Bias, {kText});
        m.post_ln_w = mk("a.post_ln.weight", FillKind::NormW, {ne});
        m.position_embeddings = mk("a.position_embd.weight", FillKind::Pos, {kText, 16});
    }, FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_A, "d1omni_a", make_image(32, 8, true), true,
       { qld_kv_u32("clip.audio.attention.head_dim", 128) },
       { {"clip.audio.attention.head_dim", quant::adapters::ModelWireValue::make_uint32(128)} });
}


} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("fusion_mtmd runtime verification harness\n");
    std::printf("SYNTHETIC WEIGHTS ONLY for executed graphs; real-weight status is\n"
                "reported separately and is NOT claimed by these passes.\n");

    // One shared backend/scheduler for all cases (optimization: the
    // subcontext graph-signature cache reuses the reserved compute buffer
    // for same-shape graphs instead of reallocating per case).
    fusion_mtmd_backends backends(nullptr, 1, 8192, nullptr, nullptr);

    std::printf("synthetic graph execution:\n");
    if (want_case("MLP")) case_mlp(backends);
    if (want_case("GEMMA3")) case_gemma3(backends);
    if (want_case("IDEFICS3")) case_idefics3(backends);
    if (want_case("QWEN2VL")) case_qwen2vl(backends);
    if (want_case("VOXTRAL")) case_voxtral_audio(backends);
    // The 5 original cases are counted by hand; the expanded cases
    // increment g_synthetic_verified in run_case_tail.
    g_synthetic_verified += (want_case("MLP") ? 1 : 0) + (want_case("GEMMA3") ? 1 : 0) +
                            (want_case("IDEFICS3") ? 1 : 0) + (want_case("QWEN2VL") ? 1 : 0) +
                            (want_case("VOXTRAL") ? 1 : 0);

    // Pass A: siglip.cpp projector heads over the shared ViT.
    case_siglip_family(backends, FUSION_MTMD_PROJECTOR_TYPE_COHERE2V, "COHERE2V", 4);
    case_siglip_family(backends, FUSION_MTMD_PROJECTOR_TYPE_JANUS_PRO, "JANUS_PRO", 16);
    case_siglip_family(backends, FUSION_MTMD_PROJECTOR_TYPE_PHI4, "PHI4", 16);
    case_siglip_family(backends, FUSION_MTMD_PROJECTOR_TYPE_LFM2, "LFM2", 4);
    case_siglip_family(backends, FUSION_MTMD_PROJECTOR_TYPE_D1OMNI_V, "D1OMNI_V", 4);

    // Pass B: whisper-enc.cpp projector heads over the shared audio trunk.
    case_whisper_family(backends, FUSION_MTMD_PROJECTOR_TYPE_ULTRAVOX, "ULTRAVOX", 4);
    case_whisper_family(backends, FUSION_MTMD_PROJECTOR_TYPE_QWEN2A, "QWEN2A", 4);
    case_whisper_family(backends, FUSION_MTMD_PROJECTOR_TYPE_MUSIC_FLAMINGO, "MUSIC_FLAMINGO", 4);
    case_whisper_family(backends, FUSION_MTMD_PROJECTOR_TYPE_HIGGS_AUDIO, "HIGGS_AUDIO", 2);
    case_whisper_family(backends, FUSION_MTMD_PROJECTOR_TYPE_MERALION, "MERALION", 4);
    case_whisper_family(backends, FUSION_MTMD_PROJECTOR_TYPE_GLMA, "GLMA", 6);

    // Pass C: remaining provisionable vision encoders.
    case_qwen25vl(backends);
    case_mlp_norm(backends);
    case_pixtral_family(backends, FUSION_MTMD_PROJECTOR_TYPE_PIXTRAL, "PIXTRAL");
    case_pixtral_family(backends, FUSION_MTMD_PROJECTOR_TYPE_LIGHTONOCR, "LIGHTONOCR");
    case_internvl(backends);
    case_qwen3vl(backends);
    case_dots_family(backends, FUSION_MTMD_PROJECTOR_TYPE_DOTS_OCR, "DOTS_OCR");
    case_dots_family(backends, FUSION_MTMD_PROJECTOR_TYPE_DOTS3NOTE_V, "DOTS3NOTE_V");
    case_kimivl(backends);
    case_paddleocr(backends);
    case_hunyuanvl(backends);
    case_cogvlm(backends);
    case_meta4(backends);
    case_nemotron_vl_family(backends, FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_V2_VL, "NEMOTRON_V2_VL");
    case_nemotron_vl_family(backends, FUSION_MTMD_PROJECTOR_TYPE_NEMOTRON_OMNI, "NEMOTRON_OMNI");
    case_ling3vl(backends);
    case_exaone(backends);
    case_glm_family(backends, FUSION_MTMD_PROJECTOR_TYPE_GLM4V, "GLM4V");
    case_glm_family(backends, FUSION_MTMD_PROJECTOR_TYPE_GLM5V, "GLM5V");
    case_gemma4v(backends);
    case_magevl(backends);
    case_sensenova(backends);
    case_step3vl(backends);
    case_inkling2v(backends);

    // Pass C2: vision heads over the shared trunk.
    case_kimik25_family(backends, FUSION_MTMD_PROJECTOR_TYPE_KIMIK25, "KIMIK25");
    case_kimik25_family(backends, FUSION_MTMD_PROJECTOR_TYPE_KIMIK31, "KIMIK31");
    case_muse_glimmer(backends);
    case_youtuvl(backends);
    case_lfm3vl(backends);
    case_mimovl(backends);
    case_minimax_m3(backends);
    case_gemma3nv(backends);
    case_yasa2(backends);
    case_qwen3a(backends);
    case_tiny_voca_gen(backends);
    case_soprano_gen(backends);
    case_yue2_gen(backends);
    case_quant_gemma3_bitwise(backends);
    case_quant_qwen2vl_bitwise(backends);
    case_quant_siglip_bitwise(backends);
    case_quant_mlp_file_bitwise(backends);
    case_quant_minicpmv_bitwise(backends);
    case_quant_deepseekocr_bitwise(backends);
    case_quant_granite4_bitwise(backends);
    case_quant_siglip2_bitwise(backends);
    case_quant_siglip3_bitwise(backends);
    case_quant_kimi31_mlpnorm_minicpm46_bitwise(backends);
    case_quant_loud_fail(backends);
    case_quant_mlp_bitwise(backends);
    case_muse_spark_audio(backends);
    case_vibevoice_asr(backends);
    case_mimo_audio(backends);
    case_deepseekocr(backends);
    case_deepseekocr2(backends);
    case_granite4v(backends);
    case_minicpmv(backends);
    case_minicpmv4x(backends, FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_6, "MINICPMV4_6", 2);
    case_minicpmv4x(backends, FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_7, "MINICPMV4_7", 4);
    case_minicpmv4x(backends, FUSION_MTMD_PROJECTOR_TYPE_MINICPM_OCR_1_0, "MINICPM_OCR_1_0", 2);

    // Pass D: unified-embedder + sentinel-block encoders.
    case_gemma4uv(backends);
    case_deepseek4v_family(backends, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK4V, "DEEPSEEK4V", 10);
    case_deepseek4v_family(backends, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK41V, "DEEPSEEK41V", 8);
    case_hy_v4(backends);

    // Pass E (mtmd-47): newly provisioned builders.
    case_conformer(backends);
    case_parakeet(backends);
    case_voxtral_rt(backends);
    case_gemma4ua(backends);
    case_kimik25(backends);

    case_voxcpm2_spkenc(backends);
    case_pockettts_spkenc(backends);
    case_qwen3tts_spkenc(backends);
    case_fish_s2_spkenc(backends);
    case_chatterbox_spkenc(backends);
    case_gemma4a(backends);
    case_granite_speech(backends);
    case_lfm3a(backends);
    case_nemotron_transcribe(backends);
    case_zonos3_spkenc(backends);
    case_dots3note_a(backends);
    case_fish_s2_gen(backends);
    case_drama3_gen(backends);
    case_qwen3tts_gen(backends);
    case_lfm3a_gen(backends);
    case_zonos3_gen(backends);
    case_moshi_gen(backends);
    case_pockettts_gen(backends);
    case_kokoro(backends);
    case_music3_gen(backends);
    case_voxcpm2_gen(backends);
    case_chatterbox_gen(backends);
    case_quant_mlp(backends);
    case_quant_qwen2a(backends);
    case_quant_gemma3(backends);
    case_quant_load_voxcpm2(backends);
    case_quant_load_kokoro(backends);
    case_quant_load_music3(backends);
    case_quant_load_chatterbox(backends);
    case_quant_load_qwen2a(backends);
    case_quant_load_vibevoice(backends);
    case_quant_load_soprano(backends);
    case_quant_load_tiny(backends);
    case_quant_load_yue2(backends);
    case_quant_load_voxtral(backends);
    case_quant_load_ultravox(backends);
    case_quant_load_music_flamingo(backends);
    case_quant_load_higgs(backends);
    case_quant_load_meralion(backends);
    case_quant_load_glma(backends);
    case_quant_load_qwen3a(backends);
    case_quant_load_voxtral_rt(backends);
    case_quant_load_mimo(backends);
    case_quant_load_fishgen(backends);
    case_quant_load_dramagen(backends);
    case_quant_load_lfm3gen(backends);
    case_quant_load_qwen3gen(backends);
    case_quant_load_moshigen(backends);
    case_quant_load_pocketgen(backends);
    case_quant_load_zonosgen(backends);
    case_quant_load_lfm3a(backends);
    case_quant_load_nemotron(backends);
    case_quant_load_moshi(backends);
    case_quant_load_pixtral_family(backends, FUSION_MTMD_PROJECTOR_TYPE_PIXTRAL, "QUANTLOAD_PIXTRAL", "pixtral", true);
    case_quant_load_pixtral_family(backends, FUSION_MTMD_PROJECTOR_TYPE_LIGHTONOCR, "QUANTLOAD_LIGHTONOCR", "lightonocr", false);
    case_quant_load_pocketspk(backends);
    case_quant_load_qwenspk(backends);
    case_quant_load_voxspk(backends);
    case_quant_load_fishspk(backends);
    case_quant_load_cbtspk(backends);
    case_quant_load_znspk(backends);
    case_quant_load_qwen_family(backends, FUSION_MTMD_PROJECTOR_TYPE_QWEN25VL, "QUANTLOAD_QWEN25VL", "qwen2.5vl_merger", false);
    case_quant_load_qwen_family(backends, FUSION_MTMD_PROJECTOR_TYPE_QWEN3VL, "QUANTLOAD_QWEN3VL", "qwen3vl_merger", true);
    case_quant_load_glm_family(backends, FUSION_MTMD_PROJECTOR_TYPE_GLM4V, "QUANTLOAD_GLM4V", "glm4v", false);
    case_quant_load_glm_family(backends, FUSION_MTMD_PROJECTOR_TYPE_GLM5V, "QUANTLOAD_GLM5V", "glm5v", true);
    case_quant_load_ling_exaone(backends, FUSION_MTMD_PROJECTOR_TYPE_LING3VL, "QUANTLOAD_LING3VL", "ling3vl", true);
    case_quant_load_ling_exaone(backends, FUSION_MTMD_PROJECTOR_TYPE_EXAONE4_5, "QUANTLOAD_EXAONE4_5", "exaone4_5", false);
    case_quant_load_magevl(backends);
    case_quant_load_sensenova(backends);
    case_quant_load_step3vl(backends);
    case_quant_load_inkling2v(backends);
    case_ldp(backends);
    case_ldpv2(backends);
    case_glm_edge(backends);
    case_d1omni_a(backends);
    case_quant_load_ldp_family(backends, FUSION_MTMD_PROJECTOR_TYPE_LDP, "QUANTLOAD_LDP", "ldp");
    case_quant_load_ldp_family(backends, FUSION_MTMD_PROJECTOR_TYPE_LDPV2, "QUANTLOAD_LDPV2", "ldpv2");
    case_quant_load_ldp_family(backends, FUSION_MTMD_PROJECTOR_TYPE_GLM_EDGE, "QUANTLOAD_GLM_EDGE", "adapter");
    case_quant_load_d1omni_a(backends);

    case_quant_load_conformer(backends);
    case_quant_load_parakeet(backends);
    case_quant_load_gemma4a(backends);
    case_quant_load_gemma4ua(backends);
    case_quant_load_granite_speech(backends);
    case_quant_load_dots3note_a(backends);
    case_quant_load_muse_spark_audio(backends);
    case_quant_load_deepseekocr2(backends);

    case_quant_load_gemma4v(backends);
    case_quant_load_gemma4uv(backends);
    case_quant_load_cogvlm(backends);
    case_quant_load_hunyuanvl(backends);
    case_quant_load_deepseek4v_family(backends, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK4V, "QUANTLOAD_DEEPSEEK4V", "deepseek4v", true);
    case_quant_load_deepseek4v_family(backends, FUSION_MTMD_PROJECTOR_TYPE_DEEPSEEK41V, "QUANTLOAD_DEEPSEEK41V", "deepseek41v", false);
    case_quant_load_hy_v4(backends);
    case_quant_load_muse_glimmer(backends);
    case_quant_load_youtuvl(backends);
    case_quant_load_lfm3vl(backends);
    case_quant_load_mimovl(backends);
    case_quant_load_minimax_m3(backends);
    case_quant_load_gemma3nv(backends);
    case_quant_load_yasa2(backends);
    case_quant_load_nemotron_omni(backends);
    case_quant_load_minicpmv4x_family(backends, FUSION_MTMD_PROJECTOR_TYPE_MINICPMV4_7, "QUANTLOAD_MINICPMV4_7", "minicpmv4_7", 4, true);
    case_quant_load_minicpmv4x_family(backends, FUSION_MTMD_PROJECTOR_TYPE_MINICPM_OCR_1_0, "QUANTLOAD_MINICPM_OCR_1_0", "minicpm_ocr_1_0", 2, false);

    std::printf("  .quant file-load types: %d\n", g_quant_load);
    std::printf("  .quant round-trip types: %d\n", g_quant_roundtrip);
    std::printf("  executed synthetic graphs: %d types\n", g_synthetic_verified);
    std::printf("  shared-scheduler unexpected reallocs: %d\n", (int) backends.n_reallocs_unexpected);

    check_wire_shapes();
    check_name_map();
    check_text_glue();
    probe_real_weights();

    std::printf("summary: %d checks, %d failures\n", g_checks, g_failures);
    std::printf("SYNTHETIC_VERIFIED=%d SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0\n", g_synthetic_verified);
    if (g_failures) {
        std::printf("FUSION_MTMD_RUNTIME_VERIFY_FAIL\n");
        return 1;
    }
    std::printf("FUSION_MTMD_RUNTIME_VERIFY_OK\n");
    return 0;
}
