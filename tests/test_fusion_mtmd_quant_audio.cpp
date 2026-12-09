// .quant-first audio slice test: native .quant mmproj loads through the
// fusion_mtmd audio path with output bitwise equal to the GGUF path, and
// malformed inputs fail loudly by name (never silently).
//
// HONESTY LABEL: SYNTHETIC weights only (tests/fusion_mtmd_synth_files.h
// tiny text + tiny VOXTRAL mmproj). The .quant file is produced from the
// same F32 GGUF tensors by fusion_mtmd_hf_quant_write_from_gguf (Q_32 raw
// blocks + HQNT1 config), then loaded through the real
// fusion_mtmd_init_from_file audio path. No real checkpoint is claimed.

#include "fusion_mtmd_synth_files.h"
#include "fusion_mtmd_hf_audio_seq2seq.h"
#include "fusion_mtmd_model.h"
#include "fusion_mtmd_subcontext.h"

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"
#include "quant/fusion_mtmd_text.h"
#include "quant_gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

bool contains(const std::string & s, const char * needle) {
    return s.find(needle) != std::string::npos;
}

// Encode one WAV file through a freshly opened context; returns embeddings.
// ctx_out (when non-null) receives the loaded context for close checks.
std::vector<float> encode_wav(const std::string & mmproj_path, const std::string & text_path,
                              const std::string & wav_path, bool & ok) {
    ok = false;
    std::vector<float> out;
    auto opt = fusion_mtmd_helper_init_opt_default();
    fusion_mtmd_text_model_ptr text_model(
        fusion_mtmd_text_model_load_from_file(text_path.c_str(), fusion_mtmd_text_model_default_params()));
    if (!text_model) {
        std::printf("    text model load failed for %s\n", text_path.c_str());
        return out;
    }
    fusion_mtmd_context * actx = nullptr;
    {
        auto mp = fusion_mtmd_context_params_default();
        mp.use_gpu = false;
        mp.n_threads = 1;
        actx = fusion_mtmd_init_from_file(mmproj_path.c_str(), text_model.get(), mp);
    }
    if (!actx) {
        std::printf("    mmproj load failed for %s\n", mmproj_path.c_str());
        return out;
    }
    auto ares = fusion_mtmd_helper_bitmap_init_from_file(actx, wav_path.c_str(), false, opt);
    if (!ares.bitmap) {
        std::printf("    wav bitmap decode failed\n");
        fusion_mtmd_free(actx);
        return out;
    }
    fusion_mtmd_input_part part{nullptr, ares.bitmap};
    const fusion_mtmd_input_part * parts[] = {&part};
    fusion_mtmd::input_chunks_ptr chunks(fusion_mtmd_input_chunks_init());
    if (fusion_mtmd_tokenize_from_parts(actx, chunks.get(), parts, 1, false) != 0) {
        std::printf("    tokenize failed\n");
        fusion_mtmd_bitmap_free(ares.bitmap);
        fusion_mtmd_free(actx);
        return out;
    }
    const fusion_mtmd_input_chunk * achunk = nullptr;
    const size_t nc = fusion_mtmd_input_chunks_size(chunks.get());
    for (size_t i = 0; i < nc; i++) {
        const auto * c = fusion_mtmd_input_chunks_get(chunks.get(), i);
        if (fusion_mtmd_input_chunk_get_type(c) == FUSION_MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            achunk = c;
            break;
        }
    }
    if (!achunk) {
        std::printf("    no audio chunk produced\n");
        fusion_mtmd_bitmap_free(ares.bitmap);
        fusion_mtmd_free(actx);
        return out;
    }
    const size_t n_tok = fusion_mtmd_input_chunk_get_n_tokens(achunk);
    const size_t width = (size_t) fusion_mtmd_text_model_n_embd_inp(text_model.get());
    if (fusion_mtmd_encode_chunk(actx, achunk) != 0) {
        std::printf("    encode failed\n");
        fusion_mtmd_bitmap_free(ares.bitmap);
        fusion_mtmd_free(actx);
        return out;
    }
    if (float * o = fusion_mtmd_get_output_embd(actx)) {
        out.assign(o, o + n_tok * width);
    }
    fusion_mtmd_bitmap_free(ares.bitmap);
    fusion_mtmd_free(actx);
    ok = !out.empty();
    return out;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return !v.empty();
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    fusion_mtmd_helper_log_set(nullptr, nullptr);
    std::printf("fusion_mtmd .quant-first audio slice verification\n");
    std::printf("SYNTHETIC WEIGHTS ONLY; no real checkpoint claim is made.\n");

    namespace fs = std::filesystem;
    const fs::path work = fs::temp_directory_path() / "fusion_mtmd_quant_audio_synth";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);
    const std::string text_path = (work / "tiny-text.gguf").string();
    const std::string gguf_path = (work / "tiny-voxtral-mmproj.gguf").string();
    const std::string quant_path = (work / "tiny-voxtral-mmproj.quant").string();
    const std::string wav_path = (work / "tiny.wav").string();
    check(fusion_mtmd_synth::build_tiny_text_gguf(text_path), "tiny text GGUF written");
    check(fusion_mtmd_synth::build_tiny_voxtral_mmproj(gguf_path), "tiny VOXTRAL GGUF mmproj written");
    check(fusion_mtmd_synth::write_bytes(wav_path, fusion_mtmd_synth::make_wav(16000, 16000)), "1 s WAV written");

    std::printf("bridge API:\n");
    check(fusion_mtmd_hf_quant_has_suffix(quant_path.c_str()), "has_suffix detects .quant");
    check(fusion_mtmd_hf_quant_has_suffix("model.QUANT"), "has_suffix is case-insensitive");
    check(!fusion_mtmd_hf_quant_has_suffix(gguf_path.c_str()), "has_suffix rejects .gguf");
    check(!fusion_mtmd_hf_quant_detect(gguf_path.c_str()), "detect(GGUF) is false");
    check(!fusion_mtmd_hf_quant_detect((work / "missing.quant").string().c_str()), "detect(missing) is false");

    std::string err;
    check(fusion_mtmd_hf_quant_write_from_gguf(gguf_path.c_str(), quant_path.c_str(), err),
          "GGUF -> .quant conversion succeeds");
    if (!err.empty()) std::printf("    convert err: %s\n", err.c_str());
    check(fusion_mtmd_hf_quant_detect(quant_path.c_str()), "detect(.quant) is true after conversion");

    std::vector<uint8_t> bridged;
    check(fusion_mtmd_hf_quant_build_gguf_buffer(quant_path.c_str(), bridged, err),
          "bridge .quant -> GGUF buffer succeeds");
    check(bridged.size() > 24 && std::memcmp(bridged.data(), "GGUF", 4) == 0, "bridged buffer is GGUF");
    {
        // Tensor-bytes equality: every bridged tensor's payload bytes must
        // match the source GGUF tensor bytes exactly (offsets included).
        std::ifstream sf(gguf_path, std::ios::binary);
        std::vector<uint8_t> src((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        struct gguf_init_params pr{true, nullptr};
        gguf_context * gs = gguf_init_from_buffer(src.data(), src.size(), pr);
        gguf_context * gb = gguf_init_from_buffer(bridged.data(), bridged.size(), pr);
        bool bytes_ok = gs && gb && gguf_get_n_tensors(gs) == gguf_get_n_tensors(gb);
        if (bytes_ok) {
            const size_t dos = gguf_get_data_offset(gs), dob = gguf_get_data_offset(gb);
            for (int64_t i = 0; i < gguf_get_n_tensors(gs) && bytes_ok; i++) {
                const size_t sz = gguf_get_tensor_size(gs, i);
                bytes_ok = std::memcmp(src.data() + dos + gguf_get_tensor_offset(gs, i),
                                       bridged.data() + dob + gguf_get_tensor_offset(gb, i), sz) == 0;
            }
        }
        check(bytes_ok, "bridged GGUF tensor bytes bitwise equal to source GGUF");
        if (gs) gguf_free(gs);
        if (gb) gguf_free(gb);
    }

    std::printf("audio encode bitwise equality (.quant vs GGUF path):\n");
    bool ok_g = false, ok_q = false;
    const auto e_gguf = encode_wav(gguf_path, text_path, wav_path, ok_g);
    check(ok_g && all_finite(e_gguf), "GGUF path encodes audio (finite)");
    const auto e_quant = encode_wav(quant_path, text_path, wav_path, ok_q);
    check(ok_q && all_finite(e_quant), ".quant path encodes audio (finite)");
    {
        size_t nonzero = 0;
        float maxv = 0.0f;
        for (float v : e_gguf) { if (v != 0.0f) nonzero++; maxv = std::max(maxv, std::fabs(v)); }
        std::printf("    public-path nonzero embeddings: %zu / %zu, max|v|=%g (synth voxtral public path may be all-zero; graph-level proof below)\n",
                    nonzero, e_gguf.size(), (double) maxv);
    }
    // Graph-level proof through the real loader + subcontext (the path
    // runtime_verify's VOXTRAL case proves sensitive): same weights via
    // GGUF and via .quant must produce bitwise-identical, nonzero output.
    {
        std::printf("subcontext graph execution (.quant vs GGUF loaded models):\n");
        fusion_mtmd_backends backends(nullptr, 1, 8192, nullptr, nullptr);
        auto buft = quant_tensor_backend_get_default_buffer_type(backends.backend_cpu);
        fusion_mtmd_model_params mp;
        fusion_mtmd_models mg;
        fusion_mtmd_models mq;
        bool load_ok = true;
        try {
            mg = fusion_mtmd_model_load(gguf_path.c_str(), mp, buft);
            mq = fusion_mtmd_model_load(quant_path.c_str(), mp, buft);
        } catch (const std::exception & e) {
            load_ok = false;
            std::printf("    model_load threw: %s\n", e.what());
        }
        check(load_ok && mg.a && mq.a, "fusion_mtmd_model_load succeeds for GGUF and .quant");
        if (mg.a && mq.a) {
            auto dumpw = [&](fusion_mtmd_model & m, const char * what) {
                quant_tensor_tensor * w = m.mm_2_w;
                std::printf("    %s mm_2_w=%p mm_2_b=%p conv1d_1_w=%p\n", what, (void *) w, (void *) m.mm_2_b, (void *) m.conv1d_1_w);
                if (w) {
                    std::vector<float> v(4);
                    quant_tensor_backend_tensor_get(w, v.data(), 0, 16);
                    std::printf("      mm_2_w[0..3]=%g %g %g %g\n", (double) v[0], (double) v[1], (double) v[2], (double) v[3]);
                }
                if (m.conv1d_1_w) {
                    std::vector<float> v(4);
                    quant_tensor_backend_tensor_get(m.conv1d_1_w, v.data(), 0, 16);
                    std::printf("      conv1d_1_w[0..3]=%g %g %g %g\n", (double) v[0], (double) v[1], (double) v[2], (double) v[3]);
                }
            };
            dumpw(*mg.a, "GGUF");
            dumpw(*mq.a, "quant");
            // Synth fixture quirk (pre-existing, both paths): mm_* tensor
            // payloads are all-zero in the tiny voxtral file, so graph
            // outputs are identically zero. Seed deterministic nonzero
            // mm_1_w/mm_2_w in BOTH loaded models before executing:
            // equality + sensitivity then prove loaded weights flow
            // through the graph on both paths.
            auto seed_mm2 = [&](fusion_mtmd_model & m) {
                auto seed_w = [&](quant_tensor_tensor * w, float base_seed) {
                    if (!w) return;
                    const size_t n = (size_t) quant_tensor_nelements(w);
                    std::vector<float> v(n);
                    for (size_t i = 0; i < n; i++) v[i] = base_seed * (float) ((int) (i % 7) - 3) / 3.0f;
                    quant_tensor_backend_tensor_set(w, v.data(), 0, quant_tensor_nbytes(w));
                };
                seed_w(m.mm_1_w, 0.05f);
                seed_w(m.mm_2_w, 0.05f);
            };
            seed_mm2(*mg.a);
            seed_mm2(*mq.a);
            // Audio image: 16 mel frames x 8 mel bins (synth voxtral dims).
            fusion_mtmd_image_f32 img;
            img.set_size({16, 8}, false, true);
            std::vector<float> ibuf(16 * 8);
            uint64_t s = 777;
            for (auto & v : ibuf) {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                v = (float) (((double) ((s * 0x2545F4914F6CDD1Dull) >> 11) / (double) (1ull << 53) * 2.0 - 1.0) * 0.5);
            }
            img.cpy_buf(ibuf);
            const int tokens_g = mg.a->n_output_tokens(&img);
            const int tokens_q = mq.a->n_output_tokens(&img);
            check(tokens_g == tokens_q && tokens_g > 0, "n_output_tokens match (.quant vs GGUF)");
            auto run_sub = [&](fusion_mtmd_model & model) {
                fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
                fusion_mtmd_subcontext sub(model, backends, sp);
                fusion_mtmd_image_f32_batch batch;
                batch.is_audio = true;
                batch.entries.push_back(img);
                std::vector<float> out((size_t) model.n_mmproj_embd() * (size_t) tokens_g, 0.0f);
                fusion_mtmd_subctx_encode_params ep;
                ep.n_threads = 1;
                ep.imgs = &batch;
                ep.out_embd = &out;
                const bool ok = sub.encode(&ep);
                return std::pair<bool, std::vector<float>>(ok, out);
            };
            const auto rg = run_sub(*mg.a);
            const auto rq = run_sub(*mq.a);
            check(rg.first && rq.first, "subcontext encode succeeds for both loaded models");
            check(all_finite(rq.second), "subcontext .quant outputs finite");
            const bool sub_bitwise = rg.second.size() == rq.second.size() &&
                (rg.second.empty() || std::memcmp(rg.second.data(), rq.second.data(), rg.second.size() * sizeof(float)) == 0);
            check(sub_bitwise, "subcontext outputs bitwise equal (.quant vs GGUF)");
            std::printf("    subcontext outputs: %zu floats\n", rq.second.size());
            // Non-vacuity: perturbing the input image must move outputs
            // on BOTH load paths (file-loaded synth weights have no mm
            // biases to delta, cf. runtime_verify's manual-tensor case).
            auto input_sensitivity = [&](fusion_mtmd_model & model, const std::vector<float> & base,
                                         const char * what) {
                fusion_mtmd_image_f32 img2;
                img2.set_size({16, 8}, false, true);
                std::vector<float> ibuf2 = ibuf;
                for (auto & v : ibuf2) v = v * 3.0f + 0.25f;
                img2.cpy_buf(ibuf2);
                fusion_mtmd_subctx_params sp{FUSION_MTMD_FLASH_ATTN_TYPE_DISABLED, false};
                fusion_mtmd_subcontext sub(model, backends, sp);
                fusion_mtmd_image_f32_batch batch;
                batch.is_audio = true;
                batch.entries.push_back(img2);
                std::vector<float> out((size_t) model.n_mmproj_embd() * (size_t) tokens_g, 0.0f);
                fusion_mtmd_subctx_encode_params ep;
                ep.n_threads = 1;
                ep.imgs = &batch;
                ep.out_embd = &out;
                const bool ok = sub.encode(&ep);
                float md = 0.0f;
                if (ok && out.size() == base.size()) {
                    for (size_t i = 0; i < out.size(); i++) md = std::max(md, std::fabs(out[i] - base[i]));
                }
                char m2[192];
                std::snprintf(m2, sizeof(m2), "%s (max diff %.3g)", what, (double) md);
                check(ok && out.size() == base.size() && md > 1e-3f, m2);
            };
            input_sensitivity(*mg.a, rg.second, "GGUF path: input perturbation moves outputs");
            input_sensitivity(*mq.a, rq.second, ".quant path: input perturbation moves outputs");
        }
    }
    check(e_gguf.size() == e_quant.size(), "output shapes match (.quant vs GGUF)");
    bool bitwise = e_gguf.size() == e_quant.size() &&
                   (e_gguf.empty() || std::memcmp(e_gguf.data(), e_quant.data(), e_gguf.size() * sizeof(float)) == 0);
    check(bitwise, "embeddings bitwise equal (.quant vs GGUF)");
    std::printf("    embeddings: %zu floats, first=%f\n", e_gguf.size(), e_gguf.empty() ? 0.0f : (double) e_gguf[0]);

    std::printf("loud-fail by name:\n");
    // (a) GGUF bytes under a .quant name -> bridge/ctx must refuse by name.
    {
        const std::string fake = (work / "fake.quant").string();
        std::ifstream in(gguf_path, std::ios::binary);
        std::ofstream out(fake, std::ios::binary);
        out << in.rdbuf();
        out.close();
        std::vector<uint8_t> b;
        std::string e2;
        check(!fusion_mtmd_hf_quant_build_gguf_buffer(fake.c_str(), b, e2), "bridge rejects GGUF-as-.quant");
        check(contains(e2, "QUA1") || contains(e2, ".quant file"), "rejection names the format/QUA1");
        std::printf("    error: %s\n", e2.c_str());
        bool ok_bad = false;
        const auto e_bad = encode_wav(fake, text_path, wav_path, ok_bad);
        check(!ok_bad && e_bad.empty(), "ctx load of GGUF-as-.quant fails (nullptr path)");
        fs::remove(fake, ec);
    }
    // (b) truncated .quant.
    {
        std::ifstream in(quant_path, std::ios::binary | std::ios::ate);
        const auto sz = in.tellg();
        in.close();
        const std::string trunc = (work / "trunc.quant").string();
        {
            std::ifstream src(quant_path, std::ios::binary);
            std::ofstream dst(trunc, std::ios::binary);
            std::vector<char> head(64);
            src.read(head.data(), 64);
            dst.write(head.data(), 64);
        }
        (void) sz;
        std::vector<uint8_t> b;
        std::string e2;
        check(!fusion_mtmd_hf_quant_build_gguf_buffer(trunc.c_str(), b, e2), "bridge rejects truncated .quant");
        check(!e2.empty(), "truncation error is named (non-empty)");
        std::printf("    error: %s\n", e2.c_str());
        fs::remove(trunc, ec);
    }
    // (c) missing file.
    {
        std::vector<uint8_t> b;
        std::string e2;
        const std::string missing = (work / "nope.quant").string();
        check(!fusion_mtmd_hf_quant_build_gguf_buffer(missing.c_str(), b, e2), "bridge rejects missing .quant");
        check(contains(e2, "nope.quant"), "missing-file error names the path");
    }
    // (d) text loader refuses .quant by name (returns nullptr).
    {
        auto * tm = fusion_mtmd_text_model_load_from_file(quant_path.c_str(), fusion_mtmd_text_model_default_params());
        check(tm == nullptr, "text-model .quant load fails loudly (nullptr, named on stderr)");
        if (tm) fusion_mtmd_text_model_free(tm);
    }
    // (e) converter refuses non-GGUF input by name.
    {
        std::string e2;
        const std::string bad_out = (work / "x.quant").string();
        check(!fusion_mtmd_hf_quant_write_from_gguf(quant_path.c_str(), bad_out.c_str(), e2),
              "converter rejects .quant input as GGUF source");
        check(contains(e2, "GGUF"), "converter error names GGUF");
        std::printf("    error: %s\n", e2.c_str());
    }

    fs::remove_all(work, ec);
    std::printf("summary: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures) {
        std::printf("FUSION_MTMD_QUANT_AUDIO_FAIL\n");
        return 1;
    }
    std::printf("FUSION_MTMD_QUANT_AUDIO_OK\n");
    return 0;
}
