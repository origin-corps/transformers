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
 * The generation loop itself is not implemented in this front-end yet --
 * after loading model + projector it exits 2 naming that, instead of
 * pretending to generate. The --probe-media mode is fully functional
 * today: it loads a projector file without a text model and decodes
 * image/audio/video media through the library helpers, which is also how
 * the media paths are smoked in tests/test_fusion_mtmd_media.cpp.
 */

#include "quant/fusion_mtmd.h"
#include "quant/fusion_mtmd_helper.h"
#include "quant/fusion_mtmd_text.h"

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
    std::vector<std::string> media; // --image / --audio / --video, in order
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
    fusion_mtmd_free(ctx_vision);
    std::fprintf(stderr, "error: generation loop is not implemented in this front-end yet "
                         "(text glue + projector load succeeded; media/prompt generation pending)\n");
    return 2;
}
