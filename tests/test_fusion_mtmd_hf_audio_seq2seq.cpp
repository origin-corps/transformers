// Synthetic verification for the HF audio + seq2seq slice
// (src/fusion_mtmd/fusion_mtmd_hf_audio_seq2seq.{h,cpp}).
//
// HONESTY LABEL: all executed graphs use SYNTHETIC weights (seeded xorshift
// fill at tiny dims) pushed through the real generic encoder/decoder graph
// builder in this tree. Passing proves graph execution numerics for the
// covered configurations (BART-style post-LN/GELU, T5-style RMS-pre/ReLU,
// uMT5-style RMS-pre/gated-GELU, Pegasus-style pre-LN/GELU, T5Gemma-style
// RMS-pre/gated-GELU+qk-norm+softcap+window-mask) plus the bidirectional /
// causal / cross-attention semantics, RVQ lookup, and expand-by-indices
// helpers. It does NOT verify
// real checkpoint weights:
// no GGUF wire provisioning for these families exists yet (the registry in
// fusion_mtmd_hf_audio_seq2seq.cpp states, per family, exactly what is
// verified, what is formula/name-map only, and which exact op is missing).
//
// Checks:
//   - registry completeness (36 GAP-AUDIO + 18 GAP-SEQ2SEQ rows, statuses,
//     blocker strings on blocked rows);
//   - token-shape formulas (known-good tables + invalid inputs);
//   - HF safetensors name -> role map (T5 + BART spellings);
//   - mel front-end reuse: fusion_mtmd_audio_cache helpers (hann window,
//     mel filterbank, log-mel frame frequency ordering) and the whisper
//     preprocessor's shape-only tokenization through the real code path;
//   - seq2seq graphs: finite, bitwise deterministic, causal masking
//     (future-token perturbation leaves past outputs bitwise unchanged),
//     bidirectional encoder (first-token perturbation moves the last
//     encoder output), cross-attention propagation (encoder perturbation
//     and score-bias injection move decoder outputs).

#include "fusion_mtmd_hf_audio_seq2seq.h"
#include "fusion_mtmd_audio.h"
#include "fusion_mtmd_subcontext.h"

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

void check(bool ok, const char * what) {
    g_checks++;
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) {
        g_failures++;
    }
}

struct FillRng {
    uint64_t s;
    explicit FillRng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    float next(float scale) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t v = s * 0x2545F4914F6CDD1Dull;
        const double u = (double) (v >> 11) / (double) (1ull << 53);
        return (float) ((u * 2.0 - 1.0) * scale);
    }
};

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return !v.empty();
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b, size_t begin, size_t end) {
    float m = 0.0f;
    for (size_t i = begin; i < end && i < a.size() && i < b.size(); i++) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// ---------------------------------------------------------------------------
// Registry + formulas + name map
// ---------------------------------------------------------------------------

void check_registry() {
    std::printf("family registry (GAP-AUDIO=36, GAP-SEQ2SEQ=18):\n");
    size_t n = 0;
    const auto * table = fusion_mtmd_hf_family_table(&n);
    check(table != nullptr && n == 54, "registry holds exactly 54 families");
    int n_audio = 0, n_s2s = 0, n_generic = 0, n_existing = 0, n_formula = 0, n_blocked = 0;
    bool blockers_ok = true;
    bool lookup_ok   = true;
    for (size_t i = 0; i < n; i++) {
        const auto & row = table[i];
        if (std::strcmp(row.category, "GAP-AUDIO") == 0) {
            n_audio++;
        } else if (std::strcmp(row.category, "GAP-SEQ2SEQ") == 0) {
            n_s2s++;
        }
        switch (row.status) {
            case FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER: n_generic++; break;
            case FUSION_MTMD_HF_VERIFIED_EXISTING_GRAPH:  n_existing++; break;
            case FUSION_MTMD_HF_FORMULA_NAME_ONLY:        n_formula++; break;
            case FUSION_MTMD_HF_BLOCKED_OP:               n_blocked++; break;
            default: lookup_ok = false; break;
        }
        if (row.status == FUSION_MTMD_HF_BLOCKED_OP && (!row.blocker || !row.blocker[0])) {
            blockers_ok = false;
            std::printf("    blocked row without blocker text: %s\n", row.hf_name);
        }
        if (fusion_mtmd_hf_family_lookup(row.hf_name) != &row) {
            lookup_ok = false;
        }
    }
    check(n_audio == 36, "36 GAP-AUDIO rows");
    check(n_s2s == 18, "18 GAP-SEQ2SEQ rows");
    check(lookup_ok, "every row lookup returns itself; statuses are valid enum values");
    check(blockers_ok, "every BLOCKED_OP row names the exact missing op/step");
    check(fusion_mtmd_hf_family_lookup("whisper") != nullptr &&
              fusion_mtmd_hf_family_lookup("whisper")->status == FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
          "whisper: existing trunk + generic decoder builder");
    check(fusion_mtmd_hf_family_lookup("led") != nullptr &&
              fusion_mtmd_hf_family_lookup("led")->status == FUSION_MTMD_HF_BLOCKED_OP,
          "led: proven-blocker row (local-window attention op)");
    check(fusion_mtmd_hf_family_lookup("t5gemma") != nullptr &&
              fusion_mtmd_hf_family_lookup("t5gemma")->status == FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
          "t5gemma: generic builder verified (softcap + qk-norm + window mask, case E)");
    check(fusion_mtmd_hf_family_lookup("t5gemma2") != nullptr &&
              fusion_mtmd_hf_family_lookup("t5gemma2")->status == FUSION_MTMD_HF_VERIFIED_GENERIC_BUILDER,
          "t5gemma2: generic builder verified (same config as t5gemma)");
    check(fusion_mtmd_hf_family_lookup("does_not_exist") == nullptr, "unknown family lookup fails cleanly");
    bool wire_ok = true;
    for (size_t i = 0; i < n; i++) {
        if (!table[i].wire || !table[i].wire[0]) {
            wire_ok = false;
            std::printf("    row without wire provisioning spec: %s\n", table[i].hf_name);
        }
    }
    check(wire_ok, "every row carries a wire provisioning spec");
    const auto * granite = fusion_mtmd_hf_family_lookup("granite_speech");
    check(granite && std::strstr(granite->wire, "TN_ATTN_REL_POS_EMB") != nullptr &&
              std::strstr(granite->wire, "TN_QF_PROJ") != nullptr,
          "granite_speech wire spec names Shaw-RPE + QFormer tensors");
    const auto * whisper = fusion_mtmd_hf_family_lookup("whisper");
    check(whisper && std::strstr(whisper->wire, "conv1d_1") != nullptr,
          "whisper wire spec names conv1d trunk tensors");
    check(n_generic == 15 && n_existing == 2 && n_formula == 22 && n_blocked == 15,
          "status split pinned: generic=15 existing=2 formula=22 blocked=15");
    std::printf("  status counts: generic=%d existing=%d formula=%d blocked=%d\n",
                n_generic, n_existing, n_formula, n_blocked);
}

void check_formulas() {
    std::printf("token-shape formulas:\n");
    check(fusion_mtmd_hf_conv1d_out_len(3000, 3, 2, 1) == 1500, "conv1d 3000 k3 s2 p1 -> 1500");
    check(fusion_mtmd_hf_conv1d_out_len(1600, 10, 5, 0) == 319, "conv1d 1600 k10 s5 p0 -> 319");
    check(fusion_mtmd_hf_conv1d_out_len(0, 3, 2, 1) == -1, "conv1d rejects empty input");
    check(fusion_mtmd_hf_conv1d_out_len(10, 0, 2, 1) == -1, "conv1d rejects kernel 0");
    check(fusion_mtmd_hf_whisper_tokens(3000) == 1500, "whisper 3000 mel frames -> 1500 tokens");
    check(fusion_mtmd_hf_whisper_tokens(3001) == 1501, "whisper 3001 mel frames -> 1501 tokens");
    check(fusion_mtmd_hf_whisper_tokens(0) == -1, "whisper rejects 0 frames");
    // Independent hand-folded table for the 7-layer stride stack at 16000:
    // 3199 -> 1599 -> 799 -> 399 -> 199 -> 99 -> 49.
    check(fusion_mtmd_hf_wav2vec2_frames(16000) == 49, "wav2vec2 16000 samples -> 49 frames");
    check(fusion_mtmd_hf_wav2vec2_frames(160000) == 499, "wav2vec2 160000 samples -> 499 frames");
    check(fusion_mtmd_hf_wav2vec2_frames(100) == -1, "wav2vec2 rejects too-short input");
    check(fusion_mtmd_hf_conformer_tokens(100) == 50, "conformer 100 frames -> 50 tokens");
    check(fusion_mtmd_hf_ast_tokens(128, 1024, 16) == 512, "AST 128x1024 patch16 -> 512 tokens");
    check(fusion_mtmd_hf_ast_tokens(128, 1024, 0) == -1, "AST rejects patch 0");
    check(fusion_mtmd_hf_seq2seq_src_tokens(7) == 7 && fusion_mtmd_hf_seq2seq_tgt_tokens(3) == 3,
          "seq2seq token counts are passthrough");
    check(fusion_mtmd_hf_seq2seq_src_tokens(0) == -1, "seq2seq rejects 0 source tokens");
}

void check_name_map() {
    std::printf("HF name -> role map:\n");
    struct Case { const char * name; const char * role; };
    const Case cases[] = {
        {"model.shared.weight", "embed.shared"},
        {"lm_head.weight", "lm_head"},
        {"model.encoder.block.0.layer.0.SelfAttention.q.weight", "encoder.layer.self_attn.q"},
        {"model.encoder.block.0.layer.0.SelfAttention.k.weight", "encoder.layer.self_attn.k"},
        {"model.encoder.block.0.layer.0.SelfAttention.v.weight", "encoder.layer.self_attn.v"},
        {"model.encoder.block.0.layer.0.SelfAttention.o.weight", "encoder.layer.self_attn.o"},
        {"model.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", "relative_bias"},
        {"model.encoder.block.0.layer.1.DenseReluDense.wi_0.weight", "encoder.layer.ffn.up"},
        {"model.encoder.block.0.layer.1.DenseReluDense.wo.weight", "encoder.layer.ffn.down"},
        {"model.decoder.block.0.layer.1.EncDecAttention.k.weight", "decoder.layer.cross_attn.k"},
        {"model.decoder.block.0.layer.1.EncDecAttention.o.weight", "decoder.layer.cross_attn.o"},
        {"model.decoder.block.0.layer.0.SelfAttention.q.weight", "decoder.layer.self_attn.q"},
        {"model.encoder.final_layer_norm.weight", "encoder.final_norm"},
        {"encoder.layers.0.self_attn.q_proj.weight", "encoder.layer.self_attn.q"},
        {"encoder.layers.0.self_attn.out_proj.weight", "encoder.layer.self_attn.o"},
        {"encoder.layers.0.fc1.weight", "encoder.layer.ffn.up"},
        {"encoder.layers.0.fc2.weight", "encoder.layer.ffn.down"},
        {"decoder.layers.2.encoder_attn.k_proj.weight", "decoder.layer.cross_attn.k"},
        {"decoder.embed_tokens.weight", "decoder.embed_tokens"},
        {"", "unknown"},
        {"some.unrelated.tensor", "unknown"},
    };
    bool ok = true;
    for (const auto & c : cases) {
        const std::string got = fusion_mtmd_hf_tensor_role(c.name);
        if (got != c.role) {
            ok = false;
            std::printf("    FAIL role(%s) = %s, want %s\n", c.name, got.c_str(), c.role);
        }
    }
    check(ok, "name map resolves T5 + BART spellings (21 cases)");
}

// ---------------------------------------------------------------------------
// Mel front-end reuse (existing fusion_mtmd_audio helpers)
// ---------------------------------------------------------------------------

void check_mel_frontend() {
    std::printf("mel front-end (existing fusion_mtmd_audio_cache helpers):\n");
    fusion_mtmd_audio_cache cache;
    constexpr int n_fft  = 400;
    constexpr int n_mel  = 80;
    constexpr int sr     = 16000;
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, sr);

    check((int) cache.hann_window.size() == n_fft, "hann window filled to n_fft");
    check(std::fabs(cache.hann_window[0]) < 1e-6f, "periodic hann starts at 0");
    const float hmid = cache.hann_window[n_fft / 2];
    check(hmid > 0.99f && hmid < 1.01f, "periodic hann peaks at 1 in the middle");

    const int64_t n_bins = n_fft / 2 + 1;
    check(cache.filters.n_mel == n_mel && cache.filters.n_fft == n_fft &&
              (int64_t) cache.filters.data.size() == (int64_t) n_mel * n_bins,
          "mel filterbank is [n_mel x (n_fft/2+1)]");
    bool rows_ok = true;
    int prev_argmax = -1;
    bool mono = true;
    for (int j = 0; j < n_mel; j++) {
        float sum = 0.0f;
        int argmax = -1;
        float best = -1.0f;
        for (int64_t k = 0; k < n_bins; k++) {
            const float v = cache.filters.data[(size_t) j * n_bins + (size_t) k];
            sum += v;
            if (!std::isfinite(v) || v < 0.0f) {
                rows_ok = false;
            }
            if (v > best) {
                best = v;
                argmax = (int) k;
            }
        }
        if (sum <= 0.0f) {
            rows_ok = false;
        }
        if (argmax < prev_argmax) {
            mono = false;
        }
        prev_argmax = argmax;
    }
    check(rows_ok, "every mel filter row is finite, non-negative, with positive mass");
    check(mono, "mel filter argmax bin is non-decreasing with mel index");

    // log-mel frame: a 1 kHz sine must peak at a lower mel bin than 4 kHz.
    auto mel_of = [&](float freq_hz) {
        std::vector<float> frame(n_fft);
        for (int i = 0; i < n_fft; i++) {
            frame[i] = 0.5f * std::sin(2.0f * 3.141592653589793f * freq_hz * (float) i / (float) sr);
        }
        std::vector<float> out(n_mel, 0.0f);
        fusion_mtmd_audio_log_mel_frame(cache, frame.data(), n_fft, n_mel, out.data());
        return out;
    };
    const auto lo  = mel_of(1000.0f);
    const auto hi  = mel_of(4000.0f);
    const auto lo2 = mel_of(1000.0f);
    auto argmax_bin = [&](const std::vector<float> & v) {
        int best = 0;
        for (int j = 1; j < n_mel; j++) {
            if (v[j] > v[best]) {
                best = j;
            }
        }
        return best;
    };
    check(all_finite(lo) && all_finite(hi), "log-mel frames are finite for both tones");
    check(argmax_bin(lo) < argmax_bin(hi), "higher tone peaks at a higher mel bin");
    check(lo == lo2, "log-mel frame computation is deterministic");

    // Whisper preprocessor shape path (real code, shape_only deferred entries):
    // 1 s of 16 kHz audio must tokenize into the padded 3000-frame window and
    // the whisper token formula must agree with the encoder-side stride.
    fusion_mtmd_hparams hp{};
    hp.audio_n_fft       = n_fft;
    hp.audio_window_len  = n_fft;
    hp.audio_hop_len     = 160;
    hp.audio_sample_rate = sr;
    hp.n_mel_bins        = n_mel;
    fusion_mtmd_audio_preprocessor_whisper pre(hp, nullptr);
    pre.initialize();
    std::vector<float> samples(sr, 0.0f); // 1 s silence: shapes only
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = 0.3f * std::sin(2.0f * 3.141592653589793f * 440.0f * (float) i / (float) sr);
    }
    auto out = pre.preprocess(samples.data(), samples.size());
    check(!out.entries.empty(), "whisper preprocessor produces a chunk for 1 s audio");
    if (!out.entries.empty()) {
        const auto & e = out.entries[0];
        std::printf("    whisper chunk: nx=%d ny=%d tokens(formula)=%lld\n", e.nx(), e.ny(),
                    (long long) fusion_mtmd_hf_whisper_tokens(e.nx()));
        check(e.ny() == n_mel, "whisper chunk mel bins == 80");
        check(e.nx() == 3000, "whisper chunk is the padded 3000-frame window");
        check(fusion_mtmd_hf_whisper_tokens(e.nx()) == 1500, "whisper tokens == 1500 for the padded window");
    }
}

// ---------------------------------------------------------------------------
// Synthetic seq2seq execution harness
// ---------------------------------------------------------------------------

constexpr int64_t kEmbd = 32;
constexpr int64_t kHead = 4;
constexpr int64_t kFF   = 64;
constexpr int64_t kSrc  = 5;
constexpr int64_t kTgt  = 4;

struct SynthTensors {
    quant_tensor_context * ctx = nullptr;
    quant_tensor_backend_buffer_type_t buft = nullptr;
    std::vector<quant_tensor_backend_buffer_t> buffers;
    std::vector<quant_tensor_tensor *> all;

    // Creates host-side tensors; call alloc() once all tensors exist, because
    // quant_tensor_backend_alloc_ctx_tensors_from_buft only covers tensors
    // that already exist in the context.
    quant_tensor_tensor * make(int64_t ne0, int64_t ne1, float scale, float offset, uint64_t seed) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_2d(ctx, QUANT_TENSOR_TYPE_F32, ne0, ne1);
        FillRng rng(seed);
        std::vector<float> vals((size_t) ne0 * (size_t) ne1);
        for (auto & v : vals) {
            v = rng.next(scale) + offset;
        }
        pending.push_back({t, std::move(vals)});
        all.push_back(t);
        return t;
    }
    void stage(quant_tensor_tensor * t, const std::vector<float> & vals) {
        for (auto & p : pending) {
            if (p.t == t) {
                p.vals = vals;
                return;
            }
        }
        quant_tensor_backend_tensor_set(t, vals.data(), 0, quant_tensor_nbytes(t));
    }
    quant_tensor_tensor * vec(int64_t n, float scale, float offset, uint64_t seed) {
        return make(n, 1, scale, offset, seed);
    }
    quant_tensor_tensor * make3(int64_t ne0, int64_t ne1, int64_t ne2, float scale, float offset, uint64_t seed) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_3d(ctx, QUANT_TENSOR_TYPE_F32, ne0, ne1, ne2);
        std::vector<float> vals((size_t) ne0 * (size_t) ne1 * (size_t) ne2);
        FillRng rng(seed);
        for (auto & v : vals) {
            v = rng.next(scale) + offset;
        }
        pending.push_back({t, std::move(vals)});
        all.push_back(t);
        return t;
    }
    quant_tensor_tensor * make4(int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, float scale, float offset, uint64_t seed) {
        quant_tensor_tensor * t = quant_tensor_new_tensor_4d(ctx, QUANT_TENSOR_TYPE_F32, ne0, ne1, ne2, ne3);
        std::vector<float> vals((size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3);
        FillRng rng(seed);
        for (auto & v : vals) {
            v = rng.next(scale) + offset;
        }
        pending.push_back({t, std::move(vals)});
        all.push_back(t);
        return t;
    }
    // Snapshot of tensor contents (pending value if not yet uploaded).
    std::vector<float> host(quant_tensor_tensor * t) {
        for (auto & p : pending) {
            if (p.t == t) {
                return p.vals;
            }
        }
        std::vector<float> v((size_t) quant_tensor_nelements(t));
        quant_tensor_backend_tensor_get(t, v.data(), 0, quant_tensor_nbytes(t));
        return v;
    }
    struct Pending {
        quant_tensor_tensor * t;
        std::vector<float> vals;
    };
    std::vector<Pending> pending;

    void init(quant_tensor_backend_t cpu) {
        struct quant_tensor_init_params p = {(size_t) 4096 * quant_tensor_tensor_overhead(), nullptr, true};
        ctx = quant_tensor_init(p);
        buft = quant_tensor_backend_get_default_buffer_type(cpu);
    }
    // Allocate every tensor created so far and upload its seeded values.
    bool alloc() {
        quant_tensor_backend_buffer_t buf = quant_tensor_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            return false;
        }
        buffers.push_back(buf);
        for (auto & p : pending) {
            quant_tensor_backend_tensor_set(p.t, p.vals.data(), 0, quant_tensor_nbytes(p.t));
        }
        pending.clear();
        return true;
    }
};

void write_tensor(quant_tensor_tensor * t, const std::vector<float> & vals) {
    quant_tensor_backend_tensor_set(t, vals.data(), 0, quant_tensor_nbytes(t));
}
std::vector<float> read_tensor(quant_tensor_tensor * t) {
    std::vector<float> v((size_t) quant_tensor_nelements(t));
    quant_tensor_backend_tensor_get(t, v.data(), 0, quant_tensor_nbytes(t));
    return v;
}

// Build + compute one graph through the shared fusion_mtmd_backends sched
// (the same alloc_graph path fusion_mtmd_subcontext uses). The graph ctx
// is rebuilt per run and kept alive in a thread_local holder until the
// outputs have been read back.
template <typename BuildFn>
bool run_graph(fusion_mtmd_backends & backends, BuildFn && build_fn, std::vector<float> & out) {
    struct Holder {
        std::vector<char> meta;
        quant_tensor_context * ctx = nullptr;
        quant_tensor_tensor * out_t = nullptr;
        ~Holder() {
            if (ctx) {
                quant_tensor_free(ctx);
            }
        }
    };
    static thread_local std::unique_ptr<Holder> holder;
    quant_tensor_backend_sched_reset(backends.sched.get());
    quant_tensor_cgraph * gf = backends.alloc_graph([&]() -> quant_tensor_cgraph * {
        holder = std::make_unique<Holder>();
        holder->meta.assign((size_t) 8192 * quant_tensor_tensor_overhead(), 0);
        struct quant_tensor_init_params p = {holder->meta.size(), holder->meta.data(), true};
        holder->ctx = quant_tensor_init(p);
        quant_tensor_cgraph * g = quant_tensor_new_graph_custom(holder->ctx, 8192, false);
        holder->out_t = build_fn(holder->ctx);
        if (!holder->out_t) {
            return g;
        }
        quant_tensor_build_forward_expand(g, holder->out_t);
        return g;
    });
    if (!gf || !holder || !holder->out_t) {
        return false;
    }
    const auto status = quant_tensor_backend_sched_graph_compute(backends.sched.get(), gf);
    if (status != QUANT_TENSOR_STATUS_SUCCESS) {
        std::printf("    graph compute status=%d\n", (int) status);
        return false;
    }
    out = read_tensor(holder->out_t);
    return true;
}

struct SeqCase {
    fusion_mtmd_hf_seq2seq_config cfg{};
    SynthTensors synth;
    quant_tensor_tensor * src_emb = nullptr;
    quant_tensor_tensor * pos_src = nullptr;
    quant_tensor_tensor * tgt_emb = nullptr;
    quant_tensor_tensor * pos_tgt = nullptr;
    quant_tensor_tensor * causal_mask = nullptr;   // [kTgt, kTgt]
    quant_tensor_tensor * cross_bias = nullptr;    // [kSrc, kTgt], optional
    quant_tensor_tensor * enc_rel_bias = nullptr;  // [kSrc, kSrc], optional
    std::vector<fusion_mtmd_hf_encoder_layer_weights> enc_layers;
    std::vector<fusion_mtmd_hf_decoder_layer_weights> dec_layers;
    quant_tensor_tensor * enc_final_w = nullptr;
    quant_tensor_tensor * dec_final_w = nullptr;
    std::vector<float> src_host, tgt_host;

    uint64_t seed_ctr = 1000;
    uint64_t next_seed() { return seed_ctr += 0x9e3779b97f4a7c15ull; }

    void provision_attn(fusion_mtmd_hf_attn_weights & a, bool biases, bool qk_norm = false) {
        a.q_w = synth.make(kEmbd, kEmbd, 0.05f, 0.0f, next_seed());
        a.k_w = synth.make(kEmbd, kEmbd, 0.05f, 0.0f, next_seed());
        a.v_w = synth.make(kEmbd, kEmbd, 0.05f, 0.0f, next_seed());
        a.o_w = synth.make(kEmbd, kEmbd, 0.05f, 0.0f, next_seed());
        if (qk_norm) {
            a.q_norm_w = synth.vec(kEmbd / kHead, 0.01f, 1.0f, next_seed());
            a.k_norm_w = synth.vec(kEmbd / kHead, 0.01f, 1.0f, next_seed());
        }
        if (biases) {
            a.q_b = synth.vec(kEmbd, 0.01f, 0.0f, next_seed());
            a.k_b = synth.vec(kEmbd, 0.01f, 0.0f, next_seed());
            a.v_b = synth.vec(kEmbd, 0.01f, 0.0f, next_seed());
            a.o_b = synth.vec(kEmbd, 0.01f, 0.0f, next_seed());
        }
    }
    void provision_ffn(fusion_mtmd_hf_ffn_weights & f, bool biases, bool gated) {
        f.up_w = synth.make(kEmbd, kFF, 0.05f, 0.0f, next_seed());
        f.down_w = synth.make(kFF, kEmbd, 0.05f, 0.0f, next_seed());
        if (gated) {
            f.gate_w = synth.make(kEmbd, kFF, 0.05f, 0.0f, next_seed());
        }
        if (biases) {
            f.up_b = synth.vec(kFF, 0.01f, 0.0f, next_seed());
            f.down_b = synth.vec(kEmbd, 0.01f, 0.0f, next_seed());
            if (gated) {
                f.gate_b = synth.vec(kFF, 0.01f, 0.0f, next_seed());
            }
        }
    }
    void provision_norm(quant_tensor_tensor *& w, quant_tensor_tensor *& b, bool with_bias) {
        w = synth.vec(kEmbd, 0.01f, 1.0f, next_seed());
        b = with_bias ? synth.vec(kEmbd, 0.01f, 0.0f, next_seed()) : nullptr;
    }
};

SeqCase make_case(fusion_mtmd_backends & backends, int norm_kind, int act, bool biases, bool gated,
                  bool with_pos, bool cross_bias_on, bool enc_bias_on,
                  bool qk_norm = false, bool band_mask = false) {
    SeqCase c;
    c.cfg.n_embd    = kEmbd;
    c.cfg.n_head    = kHead;
    c.cfg.eps       = 1e-5f;
    c.cfg.norm_kind = norm_kind;
    c.cfg.act       = act;
    c.synth.init(backends.backend_cpu);

    c.src_emb = c.synth.make(kEmbd, kSrc, 0.3f, 0.0f, 42);
    c.tgt_emb = c.synth.make(kEmbd, kTgt, 0.3f, 0.0f, 43);
    c.src_host = c.synth.host(c.src_emb);
    c.tgt_host = c.synth.host(c.tgt_emb);
    if (with_pos) {
        c.pos_src = c.synth.make(kEmbd, kSrc, 0.05f, 0.0f, c.next_seed());
        c.pos_tgt = c.synth.make(kEmbd, kTgt, 0.05f, 0.0f, c.next_seed());
    }

    // Decoder mask in kq layout [n_kv, n_q]: element (kv, q) at q*n_kv+kv.
    // band_mask: causal + sliding window of 2 (kv in [q-1, q]) — the dense
    // additive-mask form of T5Gemma/LED-style local attention semantics.
    {
        std::vector<float> mask((size_t) kTgt * (size_t) kTgt, 0.0f);
        for (int64_t q = 0; q < kTgt; q++) {
            for (int64_t kv = 0; kv < kTgt; kv++) {
                const bool allowed = band_mask ? (kv <= q && kv >= q - 1) : (kv <= q);
                mask[(size_t) q * (size_t) kTgt + (size_t) kv] = allowed ? 0.0f : -1e9f;
            }
        }
        c.causal_mask = c.synth.make(kTgt, kTgt, 0.0f, 0.0f, 7);
        c.synth.stage(c.causal_mask, mask);
    }
    if (cross_bias_on) {
        c.cross_bias = c.synth.make(kSrc, kTgt, 0.05f, 0.0f, c.next_seed());
    }
    if (enc_bias_on) {
        c.enc_rel_bias = c.synth.make(kSrc, kSrc, 0.05f, 0.0f, c.next_seed());
    }

    for (int il = 0; il < 2; il++) {
        fusion_mtmd_hf_encoder_layer_weights L{};
        c.provision_norm(L.norm1_w, L.norm1_b, biases);
        c.provision_attn(L.attn, biases, qk_norm);
        if (il == 0 && enc_bias_on) {
            L.attn.score_bias = c.enc_rel_bias;
        }
        c.provision_norm(L.norm2_w, L.norm2_b, biases);
        c.provision_ffn(L.ffn, biases, gated);
        c.enc_layers.push_back(L);
    }
    for (int il = 0; il < 2; il++) {
        fusion_mtmd_hf_decoder_layer_weights L{};
        c.provision_norm(L.norm1_w, L.norm1_b, biases);
        c.provision_attn(L.self_attn, biases, qk_norm);
        L.self_attn.score_bias = c.causal_mask;
        c.provision_norm(L.norm2_w, L.norm2_b, biases);
        c.provision_attn(L.cross_attn, biases, qk_norm);
        if (il == 0 && cross_bias_on) {
            L.cross_attn.score_bias = c.cross_bias;
        }
        c.provision_norm(L.norm3_w, L.norm3_b, biases);
        c.provision_ffn(L.ffn, biases, gated);
        c.dec_layers.push_back(L);
    }
    c.enc_final_w = c.synth.vec(kEmbd, 0.01f, 1.0f, c.next_seed());
    c.dec_final_w = c.synth.vec(kEmbd, 0.01f, 1.0f, c.next_seed());
    // One allocation pass now that every tensor of the case exists.
    c.synth.alloc();
    return c;
}

void check_batch2_frontends(fusion_mtmd_backends & backends) {
    std::printf("batch-2 frontends (wav2vec2 CNN, AST patch, ngram shift, HiFiGAN primitive):\n");
    char msg[192];

    // --- Wav2Vec2 feature extractor (3 of the 7 HF layers, tiny channels) ---
    {
        SynthTensors synth;
        synth.init(backends.backend_cpu);
        // conv_1d layout: data [n_samples, in_ch], kernel [k, in_ch, out_ch].
        auto * wave = synth.make(1600, 1, 0.5f, 0.0f, 11);
        std::vector<fusion_mtmd_hf_wav2vec_layer> layers;
        const int64_t kernels[3] = {10, 3, 3};
        const int64_t strides[3] = {5, 2, 2};
        const int64_t chans[4]   = {1, 4, 4, 4};
        for (int i = 0; i < 3; i++) {
            fusion_mtmd_hf_wav2vec_layer L{};
            L.conv_w   = synth.make3(kernels[i], chans[i], chans[i + 1], 0.05f, 0.0f, 100 + i);
            L.conv_b   = synth.make(1, chans[i + 1], 0.01f, 0.0f, 200 + i);
            L.norm_w   = synth.make(1, chans[i + 1], 0.01f, 1.0f, 300 + i);
            L.norm_b   = synth.make(1, chans[i + 1], 0.01f, 0.0f, 400 + i);
            L.stride   = strides[i];
            L.n_groups = chans[i + 1];
            layers.push_back(L);
        }
        synth.alloc();
        std::vector<float> o1;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_build_wav2vec_frontend(ctx, layers, wave);
                        },
                        o1),
              "wav2vec frontend builds + computes");
        int64_t expect_len = 1600;
        for (int i = 0; i < 3; i++) {
            expect_len = fusion_mtmd_hf_conv1d_out_len(expect_len, kernels[i], strides[i], 0);
        }
        std::snprintf(msg, sizeof(msg), "wav2vec frontend output len == conv formula (%lld)", (long long) expect_len);
        check((int64_t) o1.size() == 4 * expect_len, msg);
        check(all_finite(o1), "wav2vec frontend outputs finite");
        std::vector<float> o2;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_build_wav2vec_frontend(ctx, layers, wave);
                        },
                        o2) &&
                  o1 == o2,
              "wav2vec frontend deterministic");
        auto host = read_tensor(wave);
        host[0] += 5.0f;
        write_tensor(wave, host);
        std::vector<float> o3;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_build_wav2vec_frontend(ctx, layers, wave);
                        },
                        o3) &&
                  max_abs_diff(o1, o3, 0, o1.size()) > 1e-3f,
              "wav2vec frontend propagates input perturbation");
    }

    // --- AST patch embed + cls/distill ---
    {
        SynthTensors synth;
        synth.init(backends.backend_cpu);
        auto * mel = synth.make(16, 8, 0.3f, 0.0f, 21); // [frames=16, mel=8]
        auto * convw = synth.make4(4, 4, 1, 6, 0.05f, 0.0f, 22);
        auto * cls = synth.make(6, 1, 0.05f, 0.0f, 23);
        auto * distill = synth.make(6, 1, 0.05f, 0.0f, 24);
        synth.alloc();
        std::vector<float> o1;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_build_ast_patch(ctx, mel, convw, 4, cls, distill);
                        },
                        o1),
              "AST patch graph builds + computes");
        const int64_t toks = fusion_mtmd_hf_ast_tokens(8, 16, 4); // (8/4)*(16/4)=8
        std::snprintf(msg, sizeof(msg), "AST tokens == formula+cls+distill (%lld+2)", (long long) toks);
        check((int64_t) o1.size() == 6 * (toks + 2) && all_finite(o1), msg);
        std::vector<float> o2;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_build_ast_patch(ctx, mel, convw, 4, cls, distill);
                        },
                        o2) &&
                  o1 == o2,
              "AST patch deterministic");
    }

    // --- ProphetNet ngram shift head (identity lm head) ---
    {
        SynthTensors synth;
        synth.init(backends.backend_cpu);
        auto * hidden = synth.make(4, 4, 0.0f, 0.0f, 31);
        synth.stage(hidden, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
        auto * lm = synth.make(4, 4, 0.0f, 0.0f, 32);
        synth.stage(lm, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        auto * idx = quant_tensor_new_tensor_1d(synth.ctx, QUANT_TENSOR_TYPE_I32, 4);
        synth.alloc();
        const int32_t shift1[4] = {1, 2, 3, 3};
        quant_tensor_backend_tensor_set(idx, shift1, 0, quant_tensor_nbytes(idx));
        std::vector<float> o1;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_ngram_shift_head(ctx, hidden, lm, idx);
                        },
                        o1),
              "ngram shift head builds + computes");
        const std::vector<float> expect = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 13, 14, 15, 16};
        check(o1 == expect, "ngram shift-1 output == head(hidden[t+1] clamped)");
    }

    // --- HiFiGAN conv-transpose upsample primitive ---
    {
        SynthTensors synth;
        synth.init(backends.backend_cpu);
        auto * x = synth.make(5, 2, 0.3f, 0.0f, 41); // [len=5, in=2]
        auto * convw = synth.make3(4, 3, 2, 0.3f, 0.0f, 42); // [k=4, out=3, in=2]
        auto * bias = synth.make(1, 3, 0.01f, 0.0f, 43);
        synth.alloc();
        std::vector<float> o1;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_conv_transpose1d(ctx, x, convw, bias, 2, 0, 0.1f);
                        },
                        o1),
              "conv_transpose1d primitive builds + computes");
        // out_len = (in-1)*stride + kernel = 4*2+4 = 12 (pad must be 0); channels 3.
        check(o1.size() == 36 && all_finite(o1), "conv_transpose1d output shape [12, 3] finite");
        std::vector<float> o2;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_conv_transpose1d(ctx, x, convw, bias, 2, 0, 0.1f);
                        },
                        o2) &&
                  o1 == o2,
              "conv_transpose1d deterministic");
        auto host = read_tensor(x);
        host[0] += 2.0f;
        write_tensor(x, host);
        std::vector<float> o3;
        check(run_graph(backends,
                        [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                            return fusion_mtmd_hf_conv_transpose1d(ctx, x, convw, bias, 2, 0, 0.1f);
                        },
                        o3) &&
                  max_abs_diff(o1, o3, 0, o1.size()) > 1e-3f,
              "conv_transpose1d propagates perturbation");
    }
}

void check_rvq_expand(fusion_mtmd_backends & backends) {
    std::printf("RVQ lookup + expand_by_indices (existing ops):\n");
    SynthTensors synth;
    synth.init(backends.backend_cpu);

    // Codebook [d=4, C=3]: c0=(1,0,0,0) c1=(0,1,0,0) c2=(0,0,1,0).
    auto * codebook = synth.make(4, 3, 0.0f, 0.0f, 1);
    synth.stage(codebook, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0});
    auto * bias = synth.make(3, 1, 0.0f, 0.0f, 2);
    synth.stage(bias, {-0.5f, -0.5f, -0.5f});
    // x [4, 2]: col0 near c1, col1 near c2.
    auto * x = synth.make(4, 2, 0.0f, 0.0f, 3);
    synth.stage(x, {0.1f, 0.9f, 0, 0, 0, 0, 0.8f, 0});
    // Expand tensors created pre-alloc so the buffer covers them.
    auto * xe = synth.make(2, 3, 0.0f, 0.0f, 4);
    synth.stage(xe, {1, 2, 3, 4, 5, 6}); // cols (1,2) (3,4) (5,6)
    auto * idx = quant_tensor_new_tensor_1d(synth.ctx, QUANT_TENSOR_TYPE_I32, 6);
    synth.alloc();
    const int32_t idx_host[6] = {0, 0, 1, 2, 2, 2};
    quant_tensor_backend_tensor_set(idx, idx_host, 0, quant_tensor_nbytes(idx));

    std::vector<float> o1, o2;
    const bool ok1 = run_graph(backends,
                               [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                                   return fusion_mtmd_hf_rvq_lookup(ctx, x, codebook, bias);
                               },
                               o1);
    check(ok1, "rvq_lookup graph builds + computes");
    const std::vector<float> expect_rvq = {0, 1, 0, 0, 0, 0, 1, 0};
    check(o1 == expect_rvq, "rvq_lookup selects exact nearest codes (c1, c2)");
    check(run_graph(backends,
                    [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                        return fusion_mtmd_hf_rvq_lookup(ctx, x, codebook, bias);
                    },
                    o2) &&
              o1 == o2,
          "rvq_lookup is deterministic");

    // Perturbation: move col0 next to c0 -> selection flips to c0.
    write_tensor(x, {1, 0.1f, 0, 0, 0, 0, 0.8f, 0});
    std::vector<float> o3;
    check(run_graph(backends,
                    [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                        return fusion_mtmd_hf_rvq_lookup(ctx, x, codebook, bias);
                    },
                    o3),
          "rvq_lookup computes after input perturbation");
    check(o3.size() == 8 && o3[0] == 1.0f && o3[1] == 0.0f,
          "rvq_lookup selection flips to c0 after perturbation");
    // Restore col0 (not needed further, but keep host copy honest).
    write_tensor(x, {0.1f, 0.9f, 0, 0, 0, 0, 0.8f, 0});

    std::vector<float> e1, e2;
    check(run_graph(backends,
                    [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                        return fusion_mtmd_hf_expand_by_indices(ctx, xe, idx);
                    },
                    e1),
          "expand_by_indices graph builds + computes");
    const std::vector<float> expect_exp = {1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 5, 6};
    check(e1 == expect_exp, "expand_by_indices repeats columns per durations [2,1,3]");
    check(run_graph(backends,
                    [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                        return fusion_mtmd_hf_expand_by_indices(ctx, xe, idx);
                    },
                    e2) &&
              e1 == e2,
          "expand_by_indices is deterministic");
}

bool run_full(fusion_mtmd_backends & backends, SeqCase & c, std::vector<float> & out) {
    return run_graph(backends,
                     [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                         auto * enc = fusion_mtmd_hf_build_encoder_stack(ctx, c.cfg, c.enc_layers, c.src_emb,
                                                                         c.pos_src, c.enc_final_w, nullptr);
                         if (!enc) {
                             return nullptr;
                         }
                         return fusion_mtmd_hf_build_decoder_stack(ctx, c.cfg, c.dec_layers, c.tgt_emb, enc,
                                                                    c.pos_tgt, c.dec_final_w, nullptr);
                     },
                     out);
}

bool run_encoder_only(fusion_mtmd_backends & backends, SeqCase & c, std::vector<float> & out) {
    return run_graph(backends,
                     [&](quant_tensor_context * ctx) -> quant_tensor_tensor * {
                         return fusion_mtmd_hf_build_encoder_stack(ctx, c.cfg, c.enc_layers, c.src_emb, c.pos_src,
                                                                    c.enc_final_w, nullptr);
                     },
                     out);
}

void perturb_token(SeqCase & c, bool src_side, int64_t token, float delta, std::vector<float> & host_copy) {
    quant_tensor_tensor * t = src_side ? c.src_emb : c.tgt_emb;
    std::vector<float> & host = src_side ? c.src_host : c.tgt_host;
    // Channel-varying perturbation (not a uniform offset): a uniform shift
    // is exactly cancelled by LayerNorm mean-subtraction on the residual
    // stream (found via case D LN_PRE, max diff ~4e-6), so it would make a
    // vacuous sensitivity probe for pre-LN stacks. Mean ~0 pattern keeps
    // the non-uniform component visible through every norm kind.
    for (int64_t d = 0; d < kEmbd; d++) {
        const float f = (d % 3 == 0) ? 1.0f : ((d % 3 == 1) ? -0.5f : 0.25f);
        host[(size_t) token * (size_t) kEmbd + (size_t) d] += delta * f;
    }
    write_tensor(t, host);
    host_copy = host;
}

void check_seq2seq_case(const char * label, fusion_mtmd_backends & backends, SeqCase & c, bool use_cross_bias_probe) {
    std::printf("%s (synthetic weights):\n", label);
    char msg[192];

    std::vector<float> o1, o2;
    check(run_full(backends, c, o1), "full seq2seq graph builds + computes (pass 1)");
    check((int64_t) o1.size() == kEmbd * kTgt, "decoder output shape is [n_embd, n_tgt]");
    check(all_finite(o1), "decoder outputs are finite");
    check(run_full(backends, c, o2), "graph builds + computes (pass 2)");
    check(o1 == o2, "repeat execution is bitwise deterministic");

    // Causal masking: perturbing the LAST target token must not move any
    // earlier decoder position (bitwise; masked softmax weights are exactly 0).
    {
        auto saved = c.tgt_host;
        std::vector<float> junk;
        perturb_token(c, false, kTgt - 1, 5.0f, junk);
        std::vector<float> o3;
        check(run_full(backends, c, o3), "graph computes after last-target-token perturbation");
        const float early = max_abs_diff(o1, o3, 0, (size_t) (kTgt - 1) * (size_t) kEmbd);
        const float last  = max_abs_diff(o1, o3, (size_t) (kTgt - 1) * (size_t) kEmbd, o1.size());
        std::snprintf(msg, sizeof(msg), "causal: earlier positions unchanged (max diff %.3g)", (double) early);
        check(early == 0.0f, msg);
        std::snprintf(msg, sizeof(msg), "causal: perturbed position itself moves (max diff %.3g)", (double) last);
        check(last > 1e-3f, msg);
        write_tensor(c.tgt_emb, saved);
        c.tgt_host = saved;
    }

    // Cross-attention: perturbing any source token must move decoder outputs.
    {
        auto saved = c.src_host;
        std::vector<float> junk;
        perturb_token(c, true, 0, 5.0f, junk);
        std::vector<float> o4;
        check(run_full(backends, c, o4), "graph computes after source-token perturbation");
        const float d = max_abs_diff(o1, o4, 0, o1.size());
        std::snprintf(msg, sizeof(msg), "cross-attention: source perturbation propagates (max diff %.3g)", (double) d);
        check(d > 1e-3f, msg);
        write_tensor(c.src_emb, saved);
        c.src_host = saved;
    }

    if (use_cross_bias_probe && c.cross_bias) {
        // Zero the cross score bias, then inject +8 on source row 0: the
        // builder must route score_bias into the cross-attention softmax.
        std::vector<float> zero((size_t) kSrc * (size_t) kTgt, 0.0f);
        write_tensor(c.cross_bias, zero);
        std::vector<float> obase;
        check(run_full(backends, c, obase), "graph computes with zeroed cross score bias");
        auto biased = zero;
        for (int64_t q = 0; q < kTgt; q++) {
            biased[(size_t) q * (size_t) kSrc + 0] = 8.0f;
        }
        write_tensor(c.cross_bias, biased);
        std::vector<float> obias;
        check(run_full(backends, c, obias), "graph computes with injected cross score bias");
        const float d = max_abs_diff(obase, obias, 0, obase.size());
        std::snprintf(msg, sizeof(msg), "cross score-bias input reaches softmax (max diff %.3g)", (double) d);
        check(d > 1e-3f, msg);
    }
}

void check_encoder_bidirectional(fusion_mtmd_backends & backends, SeqCase & c) {
    std::printf("encoder bidirectionality (BART-style case):\n");
    std::vector<float> e1, e2;
    check(run_encoder_only(backends, c, e1), "encoder stack builds + computes");
    check((int64_t) e1.size() == kEmbd * kSrc && all_finite(e1), "encoder output shape/finite");
    auto saved = c.src_host;
    std::vector<float> junk;
    perturb_token(c, true, 0, 5.0f, junk);
    check(run_encoder_only(backends, c, e2), "encoder computes after first-token perturbation");
    // Last encoder position must move when the FIRST token changes: that is
    // only possible with bidirectional (unmasked) self-attention.
    const float last = max_abs_diff(e1, e2, (size_t) (kSrc - 1) * (size_t) kEmbd, e1.size());
    char msg[192];
    std::snprintf(msg, sizeof(msg), "bidirectional: last position sees first token (max diff %.3g)", (double) last);
    check(last > 1e-3f, msg);
    write_tensor(c.src_emb, saved);
    c.src_host = saved;
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("fusion_mtmd HF audio + seq2seq slice verification\n");
    std::printf("SYNTHETIC WEIGHTS ONLY; no real checkpoint claim is made.\n");

    check_registry();
    check_formulas();
    check_name_map();
    check_mel_frontend();

    fusion_mtmd_backends backends(nullptr, 1, 8192, nullptr, nullptr);

    // Case A: BART-style (post-LN + GELU + biases + learned positions).
    {
        auto c = make_case(backends, FUSION_MTMD_HF_NORM_LN_POST, FUSION_MTMD_HF_ACT_GELU_ERF,
                           true, false, true, true, false);
        check_seq2seq_case("case A BART-style LN_POST/GELU", backends, c, true);
        check_encoder_bidirectional(backends, c);
    }
    // Case B: T5-style (RMS pre-norm + ReLU, bias-free, relative-bias-style
    // score_bias tensor on encoder layer 0).
    {
        auto c = make_case(backends, FUSION_MTMD_HF_NORM_RMS_PRE, FUSION_MTMD_HF_ACT_RELU,
                           false, false, false, false, true);
        check_seq2seq_case("case B T5-style RMS_PRE/ReLU", backends, c, false);
        // Encoder score-bias probe: zero vs injected bias must move outputs.
        std::vector<float> base;
        check(run_encoder_only(backends, c, base), "T5-style encoder computes (bias probe base prep)");
        std::vector<float> zero((size_t) kSrc * (size_t) kSrc, 0.0f);
        write_tensor(c.enc_rel_bias, zero);
        std::vector<float> zb;
        check(run_encoder_only(backends, c, zb), "encoder computes with zeroed score bias");
        auto biased = zero;
        for (int64_t q = 0; q < kSrc; q++) {
            biased[(size_t) q * (size_t) kSrc + (size_t) (kSrc - 1)] = 8.0f;
        }
        write_tensor(c.enc_rel_bias, biased);
        std::vector<float> bb;
        check(run_encoder_only(backends, c, bb), "encoder computes with injected score bias");
        const float d = max_abs_diff(zb, bb, 0, zb.size());
        char msg[192];
        std::snprintf(msg, sizeof(msg), "encoder score-bias (relative-position surrogate) reaches softmax (max diff %.3g)", (double) d);
        check(bb.size() == zb.size() && d > 1e-3f, msg);
    }
    // Case C: uMT5-style (RMS pre-norm + gated GELU FFN, bias-free).
    {
        auto c = make_case(backends, FUSION_MTMD_HF_NORM_RMS_PRE, FUSION_MTMD_HF_ACT_GELU_ERF,
                           false, true, false, false, false);
        check_seq2seq_case("case C uMT5-style RMS_PRE/gated-GELU", backends, c, false);
    }

    // Case D: Pegasus-style (pre-LN + GELU + biases + learned positions).
    // Closes the evidence gap left by bd65406: the LN_PRE branch claimed
    // by the pegasus/pegasus_x registry rows was never executed there
    // (cases A-C covered LN_POST and RMS_PRE only).
    {
        auto c = make_case(backends, FUSION_MTMD_HF_NORM_LN_PRE, FUSION_MTMD_HF_ACT_GELU_ERF,
                           true, false, true, false, false);
        check_seq2seq_case("case D Pegasus-style LN_PRE/GELU", backends, c, false);
    }
    // Case E: T5Gemma-style (RMS pre-norm + gated GELU, qk-norm, attention
    // logit softcap, causal sliding-window mask of width 2). Proves the
    // t5gemma/t5gemma2 config executes; sparse/ring execution is NOT
    // claimed (dense additive-mask semantics only, per registry).
    {
        auto c = make_case(backends, FUSION_MTMD_HF_NORM_RMS_PRE, FUSION_MTMD_HF_ACT_GELU_ERF,
                           false, true, false, false, false, true, true);
        c.cfg.softcap = 5.0f;
        check_seq2seq_case("case E T5Gemma-style RMS_PRE/gated-GELU+qknorm+softcap+window", backends, c, false);
        // Softcap probe: amplify decoder layer-0 self Q x8 so scores are
        // large; softcap on/off must differ (and both stay finite).
        auto * qw = c.dec_layers[0].self_attn.q_w;
        const auto qw_host = read_tensor(qw);
        std::vector<float> qw_big = qw_host;
        for (auto & v : qw_big) {
            v *= 8.0f;
        }
        write_tensor(qw, qw_big);
        std::vector<float> o_nocap, o_cap;
        c.cfg.softcap = 0.0f;
        check(run_full(backends, c, o_nocap) && all_finite(o_nocap), "case E computes with softcap off (amplified Q)");
        c.cfg.softcap = 5.0f;
        check(run_full(backends, c, o_cap) && all_finite(o_cap), "case E computes with softcap on (amplified Q)");
        const float dcap = max_abs_diff(o_nocap, o_cap, 0, o_nocap.size());
        char msg[192];
        std::snprintf(msg, sizeof(msg), "softcap reaches scores: on/off max diff %.3g", (double) dcap);
        check(dcap > 1e-3f, msg);
        write_tensor(qw, qw_host);
        // Window locality: with band width 2 over 2 layers, perturbing
        // target token 0 must not move position 3, but must move position 1.
        std::vector<float> obase;
        check(run_full(backends, c, obase), "case E base computes (window probe)");
        auto saved = c.tgt_host;
        std::vector<float> junk;
        perturb_token(c, false, 0, 5.0f, junk);
        std::vector<float> opert;
        check(run_full(backends, c, opert), "case E computes after token-0 perturbation");
        const float dw3 = max_abs_diff(obase, opert, (size_t) 3 * (size_t) kEmbd, obase.size());
        const float dw1 = max_abs_diff(obase, opert, (size_t) kEmbd, (size_t) 2 * (size_t) kEmbd);
        std::snprintf(msg, sizeof(msg), "window: position 3 untouched by token 0 (max diff %.3g)", (double) dw3);
        check(dw3 == 0.0f, msg);
        std::snprintf(msg, sizeof(msg), "window: position 1 moves with token 0 (max diff %.3g)", (double) dw1);
        check(dw1 > 1e-3f, msg);
        write_tensor(c.tgt_emb, saved);
        c.tgt_host = saved;
    }
    // Case F: encoder local-window (band +-1) dense-mask semantics
    // (LED/LongT5/BigBird-style locality; sparse execution NOT claimed).
    // 2 layers reach at most 2 positions, so token 0 must not move
    // encoder position 4, but must move position 1.
    {
        auto c = make_case(backends, FUSION_MTMD_HF_NORM_RMS_PRE, FUSION_MTMD_HF_ACT_RELU,
                           false, false, false, false, true);
        std::vector<float> band((size_t) kSrc * (size_t) kSrc, 0.0f);
        for (int64_t q = 0; q < kSrc; q++) {
            for (int64_t kv = 0; kv < kSrc; kv++) {
                const bool allowed = (kv >= q - 1) && (kv <= q + 1);
                band[(size_t) q * (size_t) kSrc + (size_t) kv] = allowed ? 0.0f : -1e9f;
            }
        }
        write_tensor(c.enc_rel_bias, band);
        // Band must apply at BOTH encoder layers (make_case only attaches
        // the bias tensor at layer 0); with a full-attention layer 1 the
        // last position would still see token 0 via position 1.
        c.enc_layers[1].attn.score_bias = c.enc_rel_bias;
        std::printf("case F encoder band-mask semantics (synthetic weights):\n");
        std::vector<float> ebase;
        check(run_encoder_only(backends, c, ebase) && all_finite(ebase), "encoder band-mask computes (base)");
        auto saved = c.src_host;
        std::vector<float> junk;
        perturb_token(c, true, 0, 5.0f, junk);
        std::vector<float> epert;
        check(run_encoder_only(backends, c, epert), "encoder band-mask computes (perturbed)");
        const float d4 = max_abs_diff(ebase, epert, (size_t) (kSrc - 1) * (size_t) kEmbd, ebase.size());
        const float d1 = max_abs_diff(ebase, epert, (size_t) kEmbd, (size_t) 2 * (size_t) kEmbd);
        char msg[192];
        std::snprintf(msg, sizeof(msg), "encoder band: position 4 untouched by token 0 (max diff %.3g)", (double) d4);
        check(d4 == 0.0f, msg);
        std::snprintf(msg, sizeof(msg), "encoder band: position 1 moves with token 0 (max diff %.3g)", (double) d1);
        check(d1 > 1e-3f, msg);
        write_tensor(c.src_emb, saved);
        c.src_host = saved;
    }
    check_batch2_frontends(backends);
    check_rvq_expand(backends);

    std::printf("summary: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        std::printf("FUSION_MTMD_HF_AUDIO_SEQ2SEQ_FAIL\n");
        return 1;
    }
    std::printf("FUSION_MTMD_HF_AUDIO_SEQ2SEQ_OK\n");
    return 0;
}
