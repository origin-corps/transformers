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

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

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
    case_mlp(backends);
    case_gemma3(backends);
    case_idefics3(backends);
    case_qwen2vl(backends);
    case_voxtral_audio(backends);
    std::printf("  executed synthetic graphs: 5 (MLP, GEMMA3, IDEFICS3, QWEN2VL, VOXTRAL-audio)\n");
    std::printf("  shared-scheduler unexpected reallocs: %d\n", (int) backends.n_reallocs_unexpected);

    check_wire_shapes();
    check_name_map();
    check_text_glue();
    probe_real_weights();

    std::printf("summary: %d checks, %d failures\n", g_checks, g_failures);
    std::printf("SYNTHETIC_VERIFIED=5 SHAPE_TYPES=94 NAME_MAP=99 REAL_WEIGHT_VERIFIED=0\n");
    if (g_failures) {
        std::printf("FUSION_MTMD_RUNTIME_VERIFY_FAIL\n");
        return 1;
    }
    std::printf("FUSION_MTMD_RUNTIME_VERIFY_OK\n");
    return 0;
}
