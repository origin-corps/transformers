/*
 * fusion_mtmd_cli -- command-line front end for the multimodal library.
 *
 * Change notice: adapted from the upstream multimodal CLI
 * (tools/mtmd/mtmd-cli.cpp @ 4f96610ea3b7f35e27e16664dd5f3ece21cde843,
 * MIT; see THIRD_PARTY_NOTICES.md). The upstream tool builds on the
 * common/arg/chat/sampling layer, which belongs to other Fusion slices
 * (L1/L2), so this file keeps the same user-visible flow (load a text
 * model + a projector file, feed media + prompt, generate) but parses
 * arguments itself and talks to the text model only through the
 * fusion_mtmd_text_* glue (include/quant/fusion_mtmd_text.h).
 *
 * Text-model loading goes through the real fusion_mtmd_text glue
 * (GAP-L4-TEXT-01 backend landed: F32/I32 GGUF files in implemented
 * architectures load; anything else fails cleanly and the tool says so).
 * The generation loop is implemented on the public helper path:
 * media files are decoded into bitmaps (video through the lazy helper
 * video decoder), tokenized with the prompt into input chunks, run
 * through fusion_mtmd_helper_eval_chunks (projector encode -> embedding
 * decode on the text context), then generated greedily: argmax over
 * the last logits row, piece printed to stdout, token fed back until
 * EOS or --predict tokens. The --probe-media mode loads a projector
 * file without a text model and decodes one media file, printing its
 * shape. Synthetic end-to-end proof of this loop (tiny text GGUF +
 * tiny synthetic mmproj + generated BMP, no real weights) lives in
 * tests/test_fusion_mtmd_cli_smoke.cpp.
 */

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"
#include "quant/fusion_mtmd_text.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct cli_params {
    std::string model_path;
    std::string mmproj_path;
    std::string prompt;
    std::string probe_media;
    std::vector<std::string> media; // --image / --audio / --video paths, in order
    std::vector<bool> media_is_video; // parallel to media: true for --video entries
    int n_predict = 128;
    int n_threads = 4;
    bool no_mmproj_offload = false;
    bool use_gpu = true;
    bool help = false;
    bool version = false;
};

void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "Experimental CLI for multimodal (fusion_mtmd_cli)\n\n"
        "Usage: %s [options] -m <model> --mmproj <mmproj> [--image <image> ...] [-p <prompt>]\n"
        "       %s --mmproj <mmproj> --probe-media <media-file>\n\n"
        "Options:\n"
        "  -m, --model <path>        text model file (GGUF)\n"
        "  --mmproj <path>           projector (mmproj) file (GGUF) [required]\n"
        "  --image <path>            image media (repeatable)\n"
        "  --audio <path>            audio media (repeatable)\n"
        "  --video <path>            video media (repeatable, needs ffmpeg/ffprobe in PATH\n"
        "                            when the FUSION_MTMD_VIDEO build option is on)\n"
        "  -p, --prompt <text>       prompt text (media marker is added automatically)\n"
        "  --probe-media <path>      decode one media file and print its shape, then exit\n"
        "  -n, --predict <n>         max tokens to generate (default 128)\n"
        "  -t, --threads <n>         threads for the projector (default 4)\n"
        "  --no-mmproj-offload       run the projector on CPU\n"
        "  --version                 print version and exit\n"
        "  -h, --help                show this help and exit\n",
        argv0, argv0);
}

bool take_value(int argc, char ** argv, int & i, const char * flag, std::string & out) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "error: %s needs a value\n", flag);
        return false;
    }
    out = argv[++i];
    return true;
}

bool parse_params(int argc, char ** argv, cli_params & p) {
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto eq = arg.find('=');
        const std::string key = eq == std::string::npos ? arg : arg.substr(0, eq);
        std::string inline_value = eq == std::string::npos ? std::string() : arg.substr(eq + 1);
        auto value = [&](const char * flag, std::string & out) {
            if (!inline_value.empty()) {
                out = inline_value;
                return true;
            }
            return take_value(argc, argv, i, flag, out);
        };
        if (key == "-h" || key == "--help") {
            p.help = true;
        } else if (key == "--version") {
            p.version = true;
        } else if (key == "-m" || key == "--model") {
            if (!value(key.c_str(), p.model_path)) return false;
        } else if (key == "--mmproj") {
            if (!value(key.c_str(), p.mmproj_path)) return false;
        } else if (key == "--image" || key == "--audio" || key == "--video") {
            std::string f;
            if (!value(key.c_str(), f)) return false;
            p.media.push_back(f);
            p.media_is_video.push_back(key == "--video");
        } else if (key == "--probe-media") {
            if (!value(key.c_str(), p.probe_media)) return false;
        } else if (key == "-p" || key == "--prompt") {
            if (!value(key.c_str(), p.prompt)) return false;
        } else if (key == "-n" || key == "--predict") {
            std::string v;
            if (!value(key.c_str(), v)) return false;
            p.n_predict = std::atoi(v.c_str());
        } else if (key == "-t" || key == "--threads") {
            std::string v;
            if (!value(key.c_str(), v)) return false;
            p.n_threads = std::atoi(v.c_str());
        } else if (key == "--no-mmproj-offload") {
            p.no_mmproj_offload = true;
        } else {
            std::fprintf(stderr, "error: unknown option %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

fusion_mtmd_context * load_projector(const cli_params & p, const fusion_mtmd_text_model * text_model) {
    fusion_mtmd_context_params mparams = fusion_mtmd_context_params_default();
    mparams.use_gpu = p.use_gpu && !p.no_mmproj_offload;
    mparams.print_timings = true;
    mparams.n_threads = p.n_threads;
    fusion_mtmd_context * ctx = fusion_mtmd_init_from_file(p.mmproj_path.c_str(), text_model, mparams);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to load projector from %s\n", p.mmproj_path.c_str());
    }
    return ctx;
}

int probe_media(const cli_params & p) {
    fusion_mtmd_helper_log_set(nullptr, nullptr);
    fusion_mtmd_context * ctx = load_projector(p, nullptr);
    if (!ctx) {
        return 1;
    }
    auto opt = fusion_mtmd_helper_init_opt_default();
    auto res = fusion_mtmd_helper_bitmap_init_from_file(ctx, p.probe_media.c_str(), false, opt);
    if (!res.bitmap) {
        std::fprintf(stderr, "error: failed to decode media from %s\n", p.probe_media.c_str());
        fusion_mtmd_free(ctx);
        return 1;
    }
    fusion_mtmd_bitmap * bmp = res.bitmap;
    const bool is_audio = fusion_mtmd_bitmap_is_audio(bmp);
    const bool is_voice = fusion_mtmd_bitmap_is_voice(bmp);
    std::printf("media: %s\n", p.probe_media.c_str());
    std::printf("  audio: %s, voice: %s\n", is_audio ? "yes" : "no", is_voice ? "yes" : "no");
    if (is_audio) {
        std::printf("  samples: %u\n", fusion_mtmd_bitmap_get_n_bytes(bmp) / (unsigned) sizeof(float));
        std::printf("  sample_rate: %d\n", fusion_mtmd_get_audio_sample_rate(ctx));
    } else {
        std::printf("  nx: %d, ny: %d\n", (int) fusion_mtmd_bitmap_get_nx(bmp), (int) fusion_mtmd_bitmap_get_ny(bmp));
    }
    std::printf("  id: %s\n", fusion_mtmd_bitmap_get_id(bmp) ? fusion_mtmd_bitmap_get_id(bmp) : "(none)");
    if (res.video_ctx) {
        std::printf("  video: lazy decoder attached\n");
        fusion_mtmd_helper_video_free(res.video_ctx);
    }
    fusion_mtmd_bitmap_free(bmp);
    fusion_mtmd_free(ctx);
    return 0;
}

// Lazy-bitmap callback for --video: forwards to the helper video decoder
// (one frame bitmap or text piece per call, -1 at EOF), which is the
// contract fusion_mtmd_bitmap_init_lazy expects.
int video_lazy_callback(size_t /* chunk_idx */, void * user_data,
                        fusion_mtmd_bitmap ** out_bitmap, char ** out_text) {
    auto * video = static_cast<fusion_mtmd_helper_video *>(user_data);
    return fusion_mtmd_helper_video_read_next(video, out_bitmap, out_text);
}

std::string token_piece(const fusion_mtmd_text_vocab * vocab, fusion_mtmd_text_token token) {
    std::string piece(64, '\0');
    int n = fusion_mtmd_text_token_to_piece(vocab, token, piece.data(), (int32_t) piece.size(), 0, false);
    if (n < 0) {
        piece.resize((size_t) -n);
        n = fusion_mtmd_text_token_to_piece(vocab, token, piece.data(), (int32_t) piece.size(), 0, false);
        if (n < 0) {
            return {};
        }
    }
    piece.resize((size_t) n);
    return piece;
}

size_t count_occurrences(const std::string & text, const std::string & needle) {
    if (needle.empty()) {
        return 0;
    }
    size_t count = 0;
    for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) {
        count++;
    }
    return count;
}

// Greedy generation loop on the text glue: argmax of the last logits row
// -> print piece -> feed the token back at the next position, until EOS
// or n_predict tokens. Returns 0 on a clean stop, 1 on failure.
int generate_loop(fusion_mtmd_text_context * lctx, const fusion_mtmd_text_model * model,
                  int n_predict, fusion_mtmd_text_pos n_past) {
    const fusion_mtmd_text_vocab * vocab = fusion_mtmd_text_model_get_vocab(model);
    const int32_t n_vocab = fusion_mtmd_text_vocab_n_tokens(vocab);
    const fusion_mtmd_text_token eos = fusion_mtmd_text_vocab_eos(vocab);
    if (n_vocab <= 0) {
        std::fprintf(stderr, "error: text vocab reports 0 tokens; cannot generate\n");
        return 1;
    }
    fusion_mtmd_text_batch_ext_ptr batch(fusion_mtmd_text_batch_ext_init(lctx));
    if (!batch) {
        std::fprintf(stderr, "error: failed to create generation batch\n");
        return 1;
    }
    for (int i = 0; i < n_predict; i++) {
        const float * logits = fusion_mtmd_text_get_logits_ith(lctx, -1);
        if (!logits) {
            std::fprintf(stderr, "error: no logits available at generation step %d\n", i);
            return 1;
        }
        fusion_mtmd_text_token next = 0;
        float best = logits[0];
        for (int32_t t = 1; t < n_vocab; t++) {
            if (logits[t] > best) {
                best = logits[t];
                next = t;
            }
        }
        if (next == eos) {
            std::fprintf(stderr, "\n[EOS after %d generated tokens]\n", i);
            break;
        }
        const std::string piece = token_piece(vocab, next);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        if (i + 1 >= n_predict) {
            break;
        }
        fusion_mtmd_text_batch_ext_clear(batch.get());
        const int32_t idx = fusion_mtmd_text_batch_ext_add_token(batch.get(), 0, next);
        if (idx < 0 || !fusion_mtmd_text_batch_ext_set_pos(batch.get(), idx, &n_past)) {
            std::fprintf(stderr, "error: failed to stage generated token %d\n", (int) next);
            return 1;
        }
        fusion_mtmd_text_batch_ext_set_output_logits(batch.get(), idx, true);
        if (fusion_mtmd_text_process(lctx, FUSION_MTMD_TEXT_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            std::fprintf(stderr, "error: text decode failed at generation step %d\n", i);
            return 1;
        }
        n_past++;
    }
    std::fputc('\n', stdout);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    cli_params params;
    if (!parse_params(argc, argv, params)) {
        print_usage(argv[0]);
        return 1;
    }
    if (params.help) {
        print_usage(argv[0]);
        return 0;
    }
    if (params.version) {
        std::printf("fusion_mtmd_cli (Fusion L4 slice)\n");
#ifdef FUSION_MTMD_VIDEO
        std::printf("video: built in (ffmpeg/ffprobe external binaries)\n");
#else
        std::printf("video: disabled (FUSION_MTMD_VIDEO off)\n");
#endif
        return 0;
    }
    if (params.mmproj_path.empty()) {
        print_usage(argv[0]);
        std::fprintf(stderr, "error: Missing --mmproj argument\n");
        return 1;
    }
    if (!params.probe_media.empty()) {
        return probe_media(params);
    }
    if (params.model_path.empty()) {
        print_usage(argv[0]);
        std::fprintf(stderr, "error: Missing -m/--model argument (or use --probe-media)\n");
        return 1;
    }

    fusion_mtmd_helper_log_set(nullptr, nullptr);
    quant_tensor_backend_load_all();

    // Text-model loading goes through the fusion_mtmd_text glue (real
    // backend): missing files, unimplemented architectures and non-F32/I32
    // tensor files fail cleanly here.
    fusion_mtmd_text_model_params mparams = fusion_mtmd_text_model_default_params();
    fusion_mtmd_text_model_ptr model(fusion_mtmd_text_model_load_from_file(params.model_path.c_str(), mparams));
    if (!model) {
        std::fprintf(stderr,
            "error: text model load failed for %s\n"
            "       (missing file, unsupported architecture, or non-F32/I32 tensors)\n",
            params.model_path.c_str());
        return 2;
    }

    fusion_mtmd_text_context_params cparams = fusion_mtmd_text_context_default_params();
    cparams.n_threads = params.n_threads;
    cparams.n_threads_batch = params.n_threads;
    fusion_mtmd_text_context_ptr lctx(fusion_mtmd_text_init_from_model(model.get(), cparams));
    if (!lctx) {
        std::fprintf(stderr, "error: failed to create text context\n");
        return 2;
    }

    fusion_mtmd_context * ctx_vision = load_projector(params, model.get());
    if (!ctx_vision) {
        return 1;
    }

    // ---- media: decode every --image/--audio/--video file into a bitmap ----
    // Video goes through the lazy helper decoder so frames stream through
    // tokenize/encode one by one instead of materializing the whole clip.
    const auto opt = fusion_mtmd_helper_init_opt_default();
    std::vector<fusion_mtmd_bitmap *> bitmaps;
    std::vector<fusion_mtmd_helper_video *> videos; // owned until tokenize expands them
    struct bitmap_guard {
        std::vector<fusion_mtmd_bitmap *> & v;
        ~bitmap_guard() { for (auto * b : v) fusion_mtmd_bitmap_free(b); }
    } guard{bitmaps};

    for (size_t mi = 0; mi < params.media.size(); mi++) {
        const std::string & path = params.media[mi];
        const bool looks_video = params.media_is_video[mi];
        fusion_mtmd_bitmap * bmp = nullptr;
        if (looks_video) {
            fusion_mtmd_helper_video_init_params vparams = fusion_mtmd_helper_video_init_params_default();
            fusion_mtmd_helper_video * video = fusion_mtmd_helper_video_init(ctx_vision, path.c_str(), vparams);
            if (!video) {
                std::fprintf(stderr, "error: failed to open video %s (ffmpeg/ffprobe in PATH required)\n", path.c_str());
                fusion_mtmd_free(ctx_vision);
                return 1;
            }
            videos.push_back(video);
            bmp = fusion_mtmd_bitmap_init_lazy(ctx_vision, path.c_str(), video, video_lazy_callback);
            if (!bmp) {
                std::fprintf(stderr, "error: failed to create lazy video bitmap for %s\n", path.c_str());
                fusion_mtmd_free(ctx_vision);
                return 1;
            }
        } else {
            auto res = fusion_mtmd_helper_bitmap_init_from_file(ctx_vision, path.c_str(), false, opt);
            if (!res.bitmap) {
                std::fprintf(stderr, "error: failed to decode media from %s\n", path.c_str());
                fusion_mtmd_free(ctx_vision);
                return 1;
            }
            bmp = res.bitmap;
            if (res.video_ctx) {
                // a video container decoded as a still: treat as unsupported
                // here rather than silently using one frame.
                std::fprintf(stderr, "error: %s decoded as video; pass it with --video\n", path.c_str());
                fusion_mtmd_bitmap_free(bmp);
                fusion_mtmd_helper_video_free(res.video_ctx);
                fusion_mtmd_free(ctx_vision);
                return 1;
            }
        }
        bitmaps.push_back(bmp);
    }

    // ---- tokenize prompt + media into input chunks ----
    fusion_mtmd::input_chunks_ptr chunks(fusion_mtmd_input_chunks_init());
    if (!chunks) {
        std::fprintf(stderr, "error: failed to create input chunks\n");
        fusion_mtmd_free(ctx_vision);
        return 1;
    }
    const std::string marker = fusion_mtmd_get_marker(ctx_vision) ? fusion_mtmd_get_marker(ctx_vision) : "";
    const size_t n_markers = count_occurrences(params.prompt, marker);
    int32_t tok_res;
    if (!marker.empty() && n_markers > 0) {
        if (n_markers != bitmaps.size()) {
            std::fprintf(stderr, "error: prompt has %zu media markers but %zu media files were given\n",
                         n_markers, bitmaps.size());
            fusion_mtmd_free(ctx_vision);
            return 1;
        }
        fusion_mtmd_input_text text{params.prompt.c_str(), params.prompt.size(), true, true};
        tok_res = fusion_mtmd_tokenize(ctx_vision, chunks.get(), &text, bitmaps.data(), bitmaps.size());
    } else {
        // No (matching) marker in the prompt: prompt text first, then the
        // media parts in order. This is the "-p <text> --image <file>"
        // flow documented in the usage text.
        std::vector<fusion_mtmd_input_part> parts;
        std::vector<fusion_mtmd_input_text> texts;
        if (!params.prompt.empty()) {
            texts.push_back(fusion_mtmd_input_text{params.prompt.c_str(), params.prompt.size(), true, true});
            parts.push_back(fusion_mtmd_input_part{&texts.back(), nullptr});
        }
        for (auto * bmp : bitmaps) {
            parts.push_back(fusion_mtmd_input_part{nullptr, bmp});
        }
        if (parts.empty()) {
            parts.push_back(fusion_mtmd_input_part{&texts.emplace_back("", 0, true, true), nullptr});
        }
        std::vector<const fusion_mtmd_input_part *> part_ptrs;
        for (auto & part : parts) {
            part_ptrs.push_back(&part);
        }
        tok_res = fusion_mtmd_tokenize_from_parts(ctx_vision, chunks.get(), part_ptrs.data(), part_ptrs.size(), true);
    }
    // lazy video bitmaps are fully expanded by tokenize; release decoders now
    for (auto * video : videos) {
        fusion_mtmd_helper_video_free(video);
    }
    videos.clear();
    if (tok_res != 0) {
        std::fprintf(stderr, "error: media/prompt tokenization failed (%d)\n", (int) tok_res);
        fusion_mtmd_free(ctx_vision);
        return 1;
    }

    // ---- eval prompt+media through projector encode -> text decode ----
    const int32_t n_batch = std::max<int32_t>(1, (int32_t) fusion_mtmd_text_n_batch(lctx.get()));
    fusion_mtmd_text_pos n_past = 0;
    const int32_t eval_res = fusion_mtmd_helper_eval_chunks(ctx_vision, lctx.get(), chunks.get(),
                                                            0, 0, n_batch, true, &n_past);
    if (eval_res != 0) {
        std::fprintf(stderr, "error: prompt/media evaluation failed (%d)\n", (int) eval_res);
        fusion_mtmd_free(ctx_vision);
        return 1;
    }

    // ---- greedy generation on stdout ----
    const int gen_res = generate_loop(lctx.get(), model.get(), params.n_predict, n_past);
    fusion_mtmd_free(ctx_vision);
    return gen_res;
}
