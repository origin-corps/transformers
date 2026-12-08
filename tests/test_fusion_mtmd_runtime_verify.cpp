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
