// ============================================================================
// fusion-tts - text-to-speech through the fusion_mtmd audio-generation APIs.
//
// Real path (default): load a backbone text model plus a multimodal
// projector file, ask the projector for its audio-generation info, render
// the prompt through the helper generation pipeline (prompt decode, then
// per-frame semantic-code generation), and write the resulting WAV. The
// stage flow mirrors the reference TTS tool in the pinned upstream tree
// (@4f96610): speaker/voice selection first, then prompt processing, then
// frame generation reusing the server's TTS loop shape.
//
// HONEST LIMITS (read before claiming speech output):
//   * The text-model glue behind fusion_mtmd_text is real (GAP-L4-TEXT-01
//     backend landed: GGUF load via arch factory + vocab, graph decode via
//     FusionExecutor), but only for F32/I32 tensor files in the 20
//     implemented architectures -- quantized publisher checkpoints fail to
//     load cleanly (dequantize-on-load is a named follow-up). This tool
//     exits 2 on load failure and writes no fake audio. Real-voice
//     verification additionally needs real TTS weights (backbone + mmproj);
//     no speech claim is made without them.
//   * There is no chat-template layer in the Fusion tools yet, so the -p
//     text is passed to the pipeline verbatim. Models that require a
//     rendered "tts" template prompt are rejected by the pipeline itself.
//   * Sampling is implemented locally (greedy / temp+top-k+top-p over the
//     ctx logits with the pipeline logit bias applied); there is no shared
//     sampler in the tool layer yet.
//
// Synthetic smoke (--synthetic): exercises the landed audio surface that
// works without weights - audio bitmap construction, WAV writing, media
// metadata probing, and the PCM resampler - on a locally generated sine
// tone. The output is a tone, NOT speech and NOT model output.
// ============================================================================
#include "fusion_common.h"

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"
#include "quant/fusion_mtmd_text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace {

const char* kUsage =
    "Usage: fusion-tts -m <backbone.gguf> --mmproj <mmproj.gguf> -p \"<text to speak>\" [-o out.wav]\n"
    "       fusion-tts --synthetic [-o out.wav] [--seconds <s>] [--rate <Hz>] [--freq <Hz>]\n"
    "       fusion-tts --caps <mmproj.gguf>\n"
    "  -m, --model <file>        Backbone text model (GGUF)\n"
    "  --mmproj <file>           Multimodal projector with audio generation (GGUF)\n"
    "  -p, --prompt <text>       Text to speak\n"
    "  -o, --output <file>       WAV output (default: tts-output.wav)\n"
    "  -n <frames>               Max audio frames (default: model limit)\n"
    "  --tts-voice <name>        Predefined voice (models with named voices)\n"
    "  --tts-lang <lang>         Language hint, model-dependent\n"
    "  --tts-speaker-file <wav>  Speaker reference audio for voice cloning\n"
    "  --speaker-text <text>     Transcript of the speaker reference\n"
    "  --list-voices             List predefined voices and exit (needs -m/--mmproj)\n"
    "  --temp/--top-k/--top-p/--seed <v>  Sampling controls (--temp <= 0 = greedy)\n"
    "  --synthetic               Smoke mode: synthetic tone through the audio APIs (NOT speech)\n"
    "  --caps <file>             Probe a projector file's capabilities (header only) and exit\n"
    "  --version                 Print version and exit\n"
    "Real-voice output needs a loadable backbone (F32/I32 GGUF, implemented arch)\n"
    "plus TTS weights (mmproj); on load failure the real path exits 2 and writes no audio.";

struct Params {
    std::string model;
    std::string mmproj;
    std::string prompt;
    std::string output = "tts-output.wav";
    std::string voice;
    std::string lang;
    std::string speaker_file;
    std::string speaker_text;
    int n_predict = 0;
    float temp = -1.0f;  // < 0: pipeline default handled as greedy locally when set 0
    int top_k = 0;
    float top_p = 1.0f;
    uint32_t seed = UINT32_MAX;
    bool list_voices = false;
    bool synthetic = false;
    std::string caps;
    double seconds = 1.0;
    int rate = 24000;
    double freq = 440.0;
};

bool parse_params(int argc, char** argv, Params& p) {
    using namespace quant::cli_parse;
    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        auto val = [&]() { return std::string(next_value(argc, argv, i)); };
        if (std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0) p.model = val();
        else if (std::strcmp(a, "--mmproj") == 0) p.mmproj = val();
        else if (std::strcmp(a, "-p") == 0 || std::strcmp(a, "--prompt") == 0) p.prompt = val();
        else if (std::strcmp(a, "-o") == 0 || std::strcmp(a, "--output") == 0) p.output = val();
        else if (std::strcmp(a, "-n") == 0) p.n_predict = parse_int(a, val().c_str());
        else if (std::strcmp(a, "--tts-voice") == 0) p.voice = val();
        else if (std::strcmp(a, "--tts-lang") == 0) p.lang = val();
        else if (std::strcmp(a, "--tts-speaker-file") == 0) p.speaker_file = val();
        else if (std::strcmp(a, "--speaker-text") == 0) p.speaker_text = val();
        else if (std::strcmp(a, "--list-voices") == 0) p.list_voices = true;
        else if (std::strcmp(a, "--synthetic") == 0) p.synthetic = true;
        else if (std::strcmp(a, "--caps") == 0) p.caps = val();
        else if (std::strcmp(a, "--temp") == 0) p.temp = std::stof(val());
        else if (std::strcmp(a, "--top-k") == 0) p.top_k = parse_int(a, val().c_str());
        else if (std::strcmp(a, "--top-p") == 0) p.top_p = std::stof(val());
        else if (std::strcmp(a, "--seed") == 0) p.seed = (uint32_t)parse_int(a, val().c_str());
        else if (std::strcmp(a, "--seconds") == 0) p.seconds = std::stod(val());
        else if (std::strcmp(a, "--rate") == 0) p.rate = parse_int(a, val().c_str());
        else if (std::strcmp(a, "--freq") == 0) p.freq = std::stod(val());
        else { unknown_argument(a); return false; }
    }
    return true;
}

// --- WAV16 mono writer (synthetic mode only; real mode gets WAV bytes from
// --- the pipeline directly). ---
void append_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)(v & 0xff));
    out.push_back((uint8_t)((v >> 8) & 0xff));
}
void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    append_u16(out, (uint16_t)(v & 0xffff));
    append_u16(out, (uint16_t)((v >> 16) & 0xffff));
}
void append_tag(std::vector<uint8_t>& out, const char* tag) {
    for (int i = 0; i < 4; i++) out.push_back((uint8_t)tag[i]);
}

std::vector<uint8_t> make_wav16(const std::vector<float>& samples, int rate) {
    const uint32_t data_bytes = (uint32_t)(samples.size() * 2);
    std::vector<uint8_t> wav;
    wav.reserve(44 + data_bytes);
    append_tag(wav, "RIFF");
    append_u32(wav, 36 + data_bytes);
    append_tag(wav, "WAVE");
    append_tag(wav, "fmt ");
    append_u32(wav, 16);
    append_u16(wav, 1);  // PCM
    append_u16(wav, 1);  // mono
    append_u32(wav, (uint32_t)rate);
    append_u32(wav, (uint32_t)rate * 2);
    append_u16(wav, 2);
    append_u16(wav, 16);
    append_tag(wav, "data");
    append_u32(wav, data_bytes);
    for (float s : samples) {
        const float c = std::max(-1.0f, std::min(1.0f, s));
        append_u16(wav, (uint16_t)(int16_t)std::lround(c * 32767.0f));
    }
    return wav;
}

bool write_file(const std::string& path, const uint8_t* data, size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t w = std::fwrite(data, 1, n, f);
    std::fclose(f);
    return w == n;
}

// Local sampler over ctx logits: greedy argmax, or temp/top-k/top-p sampling
// with the pipeline logit bias applied on a reusable logits copy.
struct Sampler {
    std::vector<float> logits;  // reused across frames (perf: no per-frame alloc)
    std::mt19937 rng;

    int32_t sample(const float* src, int32_t n_vocab,
                   const std::vector<fusion_mtmd_text_logit_bias>& bias,
                   float temp, int top_k, float top_p) {
        if ((int32_t)logits.size() != n_vocab) logits.assign((size_t)n_vocab, 0.0f);
        std::copy_n(src, n_vocab, logits.data());
        for (const auto& b : bias)
            if (b.token >= 0 && b.token < n_vocab) logits[(size_t)b.token] += b.bias;

        if (temp <= 0.0f) {  // greedy
            int32_t best = 0;
            for (int32_t i = 1; i < n_vocab; i++)
                if (logits[(size_t)i] > logits[(size_t)best]) best = i;
            return best;
        }
        float mx = logits[0];
        for (int32_t i = 1; i < n_vocab; i++) mx = std::max(mx, logits[(size_t)i]);
        std::vector<int32_t> idx((size_t)n_vocab);
        for (int32_t i = 0; i < n_vocab; i++) idx[(size_t)i] = i;
        if (top_k > 0 && top_k < n_vocab) {
            std::nth_element(idx.begin(), idx.begin() + top_k, idx.end(),
                             [&](int32_t x, int32_t y) { return logits[(size_t)x] > logits[(size_t)y]; });
            idx.resize((size_t)top_k);
        }
        // Perf pass: exponentiate once per candidate; top-p filtering and
        // the weighted draw reuse the stored weights (no repeated exp()).
        std::vector<double> weights;
        weights.reserve(idx.size());
        double sum = 0.0;
        for (int32_t id : idx) {
            const double w = std::exp((double)(logits[(size_t)id] - mx) / temp);
            weights.push_back(w);
            sum += w;
        }
        std::vector<size_t> kept_idx;  // positions into idx/weights
        if (top_p < 1.0f && sum > 0.0) {
            std::vector<size_t> order(weights.size());
            for (size_t i = 0; i < order.size(); i++) order[i] = i;
            std::sort(order.begin(), order.end(),
                      [&](size_t x, size_t y) { return weights[x] > weights[y]; });
            double cum = 0.0;
            for (size_t o : order) {
                kept_idx.push_back(o);
                cum += weights[o] / sum;
                if (cum >= top_p) break;
            }
        } else {
            for (size_t i = 0; i < idx.size(); i++) kept_idx.push_back(i);
        }
        double kept_sum = 0.0;
        for (size_t k : kept_idx) kept_sum += weights[k];
        std::uniform_real_distribution<double> uni(0.0, kept_sum);
        double r = uni(rng);
        for (size_t k : kept_idx) {
            r -= weights[k];
            if (r <= 0.0) return idx[k];
        }
        return kept_idx.empty() ? 0 : idx[kept_idx.back()];
    }
};

int run_synthetic(const Params& p) {
    if (p.seconds <= 0.0 || p.rate <= 0) {
        std::fprintf(stderr, "error: --seconds and --rate must be > 0\n");
        return 1;
    }
    const size_t n_samples = (size_t)std::lround(p.seconds * p.rate);
    std::vector<float> samples(n_samples);
    const double step = 2.0 * 3.141592653589793 * p.freq / p.rate;
    for (size_t i = 0; i < n_samples; i++)
        samples[i] = 0.5f * (float)std::sin(step * (double)i);

    // Landed API 1: audio bitmap construction/queries.
    fusion_mtmd_bitmap* bmp = fusion_mtmd_bitmap_init_from_audio(n_samples, samples.data());
    if (!bmp) {
        std::fprintf(stderr, "FAIL: fusion_mtmd_bitmap_init_from_audio returned null\n");
        return 1;
    }
    const bool bmp_ok = fusion_mtmd_bitmap_is_audio(bmp) &&
                        fusion_mtmd_bitmap_get_nx(bmp) == n_samples &&
                        fusion_mtmd_bitmap_get_ny(bmp) == 1 &&
                        fusion_mtmd_bitmap_get_n_bytes(bmp) == n_samples * sizeof(float);
    fusion_mtmd_bitmap_free(bmp);
    if (!bmp_ok) {
        std::fprintf(stderr, "FAIL: audio bitmap shape/flag mismatch after init_from_audio\n");
        return 1;
    }

    // WAV write + landed API 2: media metadata probe over the written bytes.
    const std::vector<uint8_t> wav = make_wav16(samples, p.rate);
    if (!write_file(p.output, wav.data(), wav.size())) {
        std::fprintf(stderr, "error: cannot write %s\n", p.output.c_str());
        return 1;
    }
    fusion_mtmd_helper_media_meta meta = {};
    const fusion_mtmd_helper_init_opt opt = fusion_mtmd_helper_init_opt_default();
    if (fusion_mtmd_helper_get_media_meta(wav.data(), wav.size(), opt, &meta) != 0 ||
        meta.type != FUSION_MTMD_HELPER_MEDIA_TYPE_AUDIO || meta.sample_rate != p.rate) {
        std::fprintf(stderr, "FAIL: media meta probe did not recognize written WAV as %d Hz audio\n",
                     p.rate);
        return 1;
    }

    // Landed API 3: PCM resampler to the common 16 kHz audio-input rate.
    fusion_mtmd_helper_resampler* rs = fusion_mtmd_helper_resampler_init(p.rate, 16000);
    if (!rs) {
        std::fprintf(stderr, "FAIL: resampler init (%d -> 16000) returned null\n", p.rate);
        return 1;
    }
    const float* rs_out = nullptr;
    const int64_t rs_n = fusion_mtmd_helper_resampler_process(rs, samples.data(), samples.size(), &rs_out);
    fusion_mtmd_helper_resampler_free(rs);
    if (rs_n <= 0 || !rs_out) {
        std::fprintf(stderr, "FAIL: resampler produced no output\n");
        return 1;
    }

    std::printf("SYNTHETIC SMOKE PASS: wrote %s (%zu samples, %d Hz, %.1f Hz tone, %zu WAV bytes); "
                "bitmap/meta/resampler(->16000 Hz: %lld samples) verified\n",
                p.output.c_str(), n_samples, p.rate, p.freq, wav.size(), (long long)rs_n);
    std::printf("NOTE: synthetic tone only - NOT speech, NOT model output. Real-voice TTS "
                "verification needs a loadable backbone plus real TTS weights.\n");
    return 0;
}

int run_caps(const Params& p) {
    fusion_mtmd_caps caps = fusion_mtmd_get_cap_from_file(p.caps.c_str());
    std::printf("caps %s: vision=%d audio_in=%d audio_gen=%d\n", p.caps.c_str(),
                caps.inp_vision ? 1 : 0, caps.inp_audio ? 1 : 0, caps.gen_audio ? 1 : 0);
    if (!caps.inp_vision && !caps.inp_audio && !caps.gen_audio)
        std::fprintf(stderr, "warning: no capabilities reported (missing file, not a projector, "
                             "or no media support in this file)\n");
    return 0;
}

const char* gen_type_name(enum fusion_mtmd_gen_audio_type t) {
    switch (t) {
        case FUSION_MTMD_GEN_AUDIO_TYPE_NONE: return "none";
        case FUSION_MTMD_GEN_AUDIO_TYPE_QWEN3TTS: return "qwen3tts";
        case FUSION_MTMD_GEN_AUDIO_TYPE_POCKETTTS: return "pockettts";
        case FUSION_MTMD_GEN_AUDIO_TYPE_SOPRANO: return "soprano";
        case FUSION_MTMD_GEN_AUDIO_TYPE_LFM3A: return "lfm3a";
        case FUSION_MTMD_GEN_AUDIO_TYPE_CHATTERBOX: return "chatterbox";
        case FUSION_MTMD_GEN_AUDIO_TYPE_DRAMA3: return "drama3";
        case FUSION_MTMD_GEN_AUDIO_TYPE_ZONOS3: return "zonos3";
        case FUSION_MTMD_GEN_AUDIO_TYPE_YUE2: return "yue2";
        case FUSION_MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3: return "minimax_music3";
        case FUSION_MTMD_GEN_AUDIO_TYPE_FISH_S2: return "fish_s2";
        case FUSION_MTMD_GEN_AUDIO_TYPE_MOSHI: return "moshi";
        case FUSION_MTMD_GEN_AUDIO_TYPE_KOKORO: return "kokoro";
        case FUSION_MTMD_GEN_AUDIO_TYPE_TINY_VOCA: return "tiny_voca";
        case FUSION_MTMD_GEN_AUDIO_TYPE_VOXCPM2: return "voxcpm2";
    }
    return "unknown";
}

int run_real(const Params& p) {
    if (p.prompt.empty()) {
        std::fprintf(stderr, "error: no prompt provided, use -p \"text\"\n");
        return 1;
    }
    if (p.mmproj.empty()) {
        std::fprintf(stderr, "error: no mmproj provided, use --mmproj\n");
        return 1;
    }
    if (p.model.empty()) {
        std::fprintf(stderr, "error: no backbone model provided, use -m/--model\n");
        return 1;
    }

    fusion_mtmd_helper_log_set(nullptr, nullptr);
    quant_tensor_backend_load_all();

    // Text load goes through the fusion_mtmd_text glue (real backend):
    // a missing file, an unimplemented architecture, or non-F32/I32 tensors
    // fail cleanly here; real speech generation additionally needs the
    // mmproj weights loaded below.
    fusion_mtmd_text_model_params mparams = fusion_mtmd_text_model_default_params();
    fusion_mtmd_text_model_ptr model(
        fusion_mtmd_text_model_load_from_file(p.model.c_str(), mparams));
    if (!model) {
        std::fprintf(stderr,
                     "error: text model load failed for %s\n"
                     "       (missing file, unsupported architecture, or non-F32/I32\n"
                     "        tensors -- the glue materializes F32/I32 only)\n"
                     "note: no audio was written. Use --synthetic for the audio-surface smoke.\n",
                     p.model.c_str());
        return 2;
    }

    fusion_mtmd_text_context_params cparams = fusion_mtmd_text_context_default_params();
    cparams.embeddings = true;  // hidden states feed the audio pipeline
    fusion_mtmd_text_context_ptr lctx(fusion_mtmd_text_init_from_model(model.get(), cparams));
    if (!lctx) {
        std::fprintf(stderr, "error: failed to create text context\n");
        return 2;
    }

    fusion_mtmd_context_params mcparams = fusion_mtmd_context_params_default();
    fusion_mtmd::context_ptr mctx(fusion_mtmd_init_from_file(p.mmproj.c_str(), model.get(), mcparams));
    if (!mctx) {
        std::fprintf(stderr, "error: failed to load mmproj %s\n", p.mmproj.c_str());
        return 1;
    }
    const fusion_mtmd_gen_audio_info info = fusion_mtmd_gen_audio_get_info(mctx.get());
    if (info.type == FUSION_MTMD_GEN_AUDIO_TYPE_NONE) {
        std::fprintf(stderr, "error: mmproj does not support audio generation\n");
        return 1;
    }
    std::fprintf(stderr, "fusion-tts: gen-audio type=%s sample_rate=%d channels=%d voices=%d\n",
                 gen_type_name(info.type), info.sample_rate, info.n_channels, info.n_voices);

    if (p.list_voices) {
        for (int32_t i = 0; const char* name = fusion_mtmd_gen_audio_voice_name(mctx.get(), i); i++)
            std::printf("voice %d: %s\n", (int)i, name);
        if (info.n_voices == 0) std::printf("(no predefined voices; use --tts-speaker-file or model default)\n");
        return 0;
    }

    // Speaker reference: cloned audio file, or a predefined voice bitmap.
    fusion_mtmd::bitmap_ptr speaker_bitmap;
    fusion_mtmd_helper_video* speaker_video = nullptr;
    if (!p.speaker_file.empty()) {
        auto wrapper = fusion_mtmd_helper_bitmap_init_from_file(
            mctx.get(), p.speaker_file.c_str(), false, fusion_mtmd_helper_init_opt_default());
        if (!wrapper.bitmap) {
            std::fprintf(stderr, "error: failed to load speaker file %s\n", p.speaker_file.c_str());
            return 1;
        }
        speaker_bitmap.reset(wrapper.bitmap);
        speaker_video = wrapper.video_ctx;
    }
    if (info.n_voices > 0 && (!p.voice.empty() || !speaker_bitmap)) {
        if (speaker_bitmap) {
            std::fprintf(stderr, "error: --tts-voice and --tts-speaker-file cannot be used together\n");
            return 1;
        }
        std::string voice = p.voice;
        if (voice.empty()) {
            voice = fusion_mtmd_gen_audio_voice_name(mctx.get(), 0);
            std::fprintf(stderr, "fusion-tts: no --tts-voice given, speaking with \"%s\"\n", voice.c_str());
        }
        speaker_bitmap.reset(fusion_mtmd_gen_audio_get_voice(mctx.get(), voice.c_str()));
        if (!speaker_bitmap) {
            std::fprintf(stderr, "error: unknown voice \"%s\", the model has:", voice.c_str());
            for (int32_t i = 0; const char* name = fusion_mtmd_gen_audio_voice_name(mctx.get(), i); i++)
                std::fprintf(stderr, " %s", name);
            std::fprintf(stderr, "\n");
            return 1;
        }
    }

    fusion_mtmd_helper::gen_audio gen;
    gen.init(lctx.get(), mctx.get());
    if (!gen.valid()) {
        std::fprintf(stderr, "error: the context cannot run the audio generation of this model\n");
        return 1;
    }

    fusion_mtmd_helper::gen_audio::inp inp;
    inp.set_prompt(p.prompt);  // verbatim; no chat-template layer in tools yet (see header)
    inp.set_lang(p.lang);
    inp.set_speaker_ref_text(p.speaker_text);
    inp.speaker_ref_ptr = std::move(speaker_bitmap);
    inp.data.seq_id = 0;
    inp.data.top_k = p.top_k;
    inp.data.top_p = p.top_p;
    inp.data.temp = p.temp;  // < 0 = pipeline default for audio frames
    inp.data.seed = p.seed;
    inp.data.out_type = FUSION_MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    const int32_t set_rc = gen.set_input(inp.get());
    if (speaker_video) fusion_mtmd_helper_video_free(speaker_video);  // ref consumed by set_input
    if (set_rc != 0) {
        std::fprintf(stderr, "error: set_input failed (pipeline rejected the prompt/settings)\n");
        return 1;
    }

    const int32_t n_batch = fusion_mtmd_text_n_batch(lctx.get());
    for (;;) {
        const int32_t ret = gen.step_prompt(n_batch);
        if (ret < 0) {
            std::fprintf(stderr, "error: prompt processing failed\n");
            return 1;
        }
        if (ret == 0) break;
    }

    Sampler sampler;
    sampler.rng.seed(p.seed == UINT32_MAX ? 0x9e3779b9u : p.seed);
    const int32_t n_vocab = fusion_mtmd_text_vocab_n_tokens(fusion_mtmd_text_model_get_vocab(model.get()));
    const int32_t n_embd = fusion_mtmd_text_model_n_embd(model.get());
    auto sample_token = [&]() -> int32_t {
        const float* logits = fusion_mtmd_text_get_logits_ith(lctx.get(), -1);
        if (!logits || n_vocab <= 0) return FUSION_MTMD_TEXT_TOKEN_NULL;
        return sampler.sample(logits, n_vocab, gen.logit_bias(),
                              p.temp < 0.0f ? 0.0f : p.temp, p.top_k, p.top_p);
    };

    // Copy the prompt hidden state: step_gen may re-enter the text context,
    // invalidating the ctx-owned embedding buffer (same reason the server
    // TTS loop copies it).
    std::vector<float> h_state((size_t)std::max(0, n_embd));
    {
        const float* embd = fusion_mtmd_text_get_embeddings_ith(lctx.get(), -1);
        if (!embd) {
            std::fprintf(stderr, "error: no prompt hidden state from text context\n");
            return 1;
        }
        std::copy_n(embd, (size_t)n_embd, h_state.data());
    }
    int32_t sampled = sample_token();
    const int32_t max_new = gen.max_frames(p.n_predict);
    int32_t n_frames = 0;
    bool stop = false;
    while (!stop && n_frames < max_new) {
        const float* h_next = nullptr;
        if (gen.step_gen(sampled, h_state.data(), &h_next, &stop) != 0) {
            std::fprintf(stderr, "error: step_gen failed at frame %d\n", (int)n_frames);
            return 1;
        }
        if (!h_next) break;  // stopped without a new frame
        n_frames++;
        h_state.assign(h_next, h_next + n_embd);
        sampled = sample_token();
    }

    int32_t sample_rate = 0;
    const char* data = nullptr;
    size_t data_len = 0;
    int64_t n_samples = 0;
    if (gen.get_output(&sample_rate, &data, &data_len, &n_samples) != 0 || !data) {
        std::fprintf(stderr, "error: get_output failed\n");
        return 1;
    }
    if (!write_file(p.output, (const uint8_t*)data, data_len)) {
        std::fprintf(stderr, "error: failed to open %s\n", p.output.c_str());
        return 1;
    }
    std::fprintf(stderr, "fusion-tts: generated %d frames, %zu bytes of WAV audio (%d Hz), %lld samples\n",
                 (int)n_frames, data_len, sample_rate, (long long)n_samples);
    std::fprintf(stderr, "fusion-tts: wrote %s\n", p.output.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (fusion_tools::handle_help_version(argc, argv, kUsage)) return 0;
    Params p;
    if (!parse_params(argc, argv, p)) return 1;
    if (!p.caps.empty()) return run_caps(p);
    if (p.synthetic) return run_synthetic(p);
    return run_real(p);
}
