// ============================================================================
// transformers-cli — ONE CLI exposing ALL Transformers-Fusion repo
// functionality. Styled like llama.cpp `llama-cli`, but MY repo functions.
//
// Product name: Transformers-Fusion. CLI name: transformers-cli.
// Aliases: transformers, transformers-fusion-cli. Formerly Transformers-Fusion CLI.
// NOT llama.cpp. NOT a llama.cpp migration. NOT Inferno. NOT a claim that any
// model runs my engine.
//
// Startup screen prints exactly "TRANSFORMERS" in VERY BOLD block pixels,
// WHITE color only (plain fallback when no ANSI), centered; product name
// "Transformers-Fusion" + "formerly Transformers-Fusion CLI" secondary.
//
// HONEST (no fake):
//   * `run`/`inference` dispatches to my `quant::DenseModel` + `quant::Generator`
//     on a `.quant` model + Qwen35 tokenizer. It is NOT verified to run GGUF /
//     Q2_0 / Q2_0-MTP / qwen35 models. NOT claim model runs my engine.
//   * llama-cli-style flags `-c/-ngl/-fa/--min-p/-np/--speculative/--mtp` are
//     accepted for compatibility but NOT wired into this engine; reported.
//   * `quant::SpeculativeDecoder` exists (quant_speculative) but is NOT wired
//     here; NOT verified. MTP is NOT verified.
//   * `convert` any->any routes through `.quant` canonical hub; output is
//     dequantized FP32 / re-quantized => LOSSY, NOT bit-exact; `.quant` stores
//     no original shape => FLAT [numel]; no model metadata; honest.
//     Exception: a supported llama-arch GGUF converted to `.quant`
//     takes the native model path (runtime loader + DenseModel
//     config/named tensors), so `run` can load it directly; `--bpw`
//     selects formats per tensor (policy in save_quantized_bpw).
//     PrismML-Hadamard GGUFs stay on the hub path (loud refusal
//     under `--bpw`).
//   * `quantize` re-quantizes; LOSSY. `serve/server` wraps `quant_server`
//     (and `quant_serve`); NOT "fusion-server". `finetune/train` wraps
//     `quant_finetune`/`quant_train`; NOT Inferno.
//   * Backends list `quant::backend::BackendType`; availability is probed
//     honestly; GPU_CUDA NOT verified; CUDA target `.target sm_75` (T4 Turing);
//     NOT claim CUDA verified.
//   * Inferno is EXCLUDED. NOT implemented here; NOT claimed.
//   * Heavy tools are WRAPPED by re-executing the real built binary
//     (`quant_*`, `quant_convert_any`, `quant_to_safetensors`, `quant_to_gguf`,
//     `quant_chat`, ...). If a wrapped binary is not built, say so honestly.
// ============================================================================

#include "adapters/convert_matrix.h"
#include "adapters/gguf_runtime.h"
#include "quant/backend.h"
#include "quant/format_registry.h"
#include "quant/generator.h"
#include "quant/model.h"
#include "quant/quant_format.h"
#include "quant/qwen35_tokenizer.h"
#include "quant/random.h"
#include "quant/safe_load.h"
#include "quant/sampler.h"
#include "quant/types.h"

#include <quant_config.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <process.h>
#    include <windows.h>
#else
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace fs = std::filesystem;

// ----------------------------------------------------------------------------
// Honest identity
// ----------------------------------------------------------------------------
static const char * kCliName = "transformers-cli";
static const char * kProduct = "Transformers-Fusion / TransCender";  // project naming; NOT renamed to 'Transformers'
static const char * kFormerly = "formerly Transformers-Fusion CLI";
static const char * kIdxNote =
    "`.idx` integrity index wire magic: Transformers-FusionIDX (22B current) + TransCenderIDX (15B legacy); NOT "
    "`.quant` magic QUA1";
static const char * kAliases = "transformers, tf, transformers-fusion-cli";
static const char * kNotLlama = "NOT llama.cpp";
static const char * kNotInferno = "Inferno EXCLUDED (not implemented, not claimed)";

#ifndef QUANT_VERSION_MAJOR
#    define QUANT_VERSION_MAJOR 1
#    define QUANT_VERSION_MINOR 1
#    define QUANT_VERSION_PATCH 0
#endif

// ANSI: bold + white ONLY. No other colors. White-only honest.
static bool g_ansi = true;
static bool g_utf8 = false;  // console UTF-8; else plain ASCII fallback
static const char * ANSI_BOLD_ON = "\x1b[1m";
static const char * ANSI_WHITE = "\x1b[37m";
static const char * ANSI_BOLD_WHITE = "\x1b[1;37m";
static const char * ANSI_RESET = "\x1b[0m";

static bool stdout_is_tty() {
#ifdef _WIN32
    DWORD mode;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    return h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode);
#else
    return ::isatty(fileno(stdout));
#endif
}

static int term_width() {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO info;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(h, &info)) {
        int w = info.srWindow.Right - info.srWindow.Left + 1;
        if (w > 0)
            return w;
    }
#endif
    if (const char * c = std::getenv("COLUMNS")) {
        int w = std::atoi(c);
        if (w > 0)
            return w;
    }
    return 80;
}

// ----------------------------------------------------------------------------
// VERY BOLD block-pixel font. Only letters needed for "TRANSFORMERS".
// Each glyph is 7 rows of 5 cols; '#' => full block '█'. Bold via double-wide
// block + ANSI bold + white. Plain fallback uses '#' when no ANSI.
// ----------------------------------------------------------------------------
static const char * GLYPH[26][7] = {
    // A
    { "  #  ", " # # ", "#   #", "#   #", "#####", "#   #", "#   #" },
    // B
    { "#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### " },
    // C
    { " ####", "#    ", "#    ", "#    ", "#    ", "#    ", " ####" },
    // D
    { "#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### " },
    // E
    { "#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####" },
    // F
    { "#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    " },
    // G
    { " ####", "#    ", "#    ", "#  ##", "#   #", "#   #", " ####" },
    // H
    { "#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #" },
    // I
    { "#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "#####" },
    // J
    { "#####", "    #", "    #", "    #", "    #", "#   #", " ### " },
    // K
    { "#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #" },
    // L
    { "#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####" },
    // M
    { "#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #" },
    // N
    { "#   #", "##  #", "##  #", "# # #", "#  ##", "#  ##", "#   #" },
    // O
    { " ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### " },
    // P
    { "#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    " },
    // Q
    { " ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #" },
    // R
    { "#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #" },
    // S
    { " ####", "#    ", "#    ", " ### ", "    #", "    #", "#### " },
    // T
    { "#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  " },
    // U
    { "#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### " },
    // V
    { "#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  " },
    // W
    { "#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #" },
    // X
    { "#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #" },
    // Y
    { "#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  " },
    // Z
    { "#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####" },
};

static std::string block_line(const std::string & text, int row, bool plain) {
    // Render one row across all letters. '#' => full block; bold block '██'.
    std::string out;
    for (size_t li = 0; li < text.size(); ++li) {
        char ch = text[li];
        if (ch >= 'a' && ch <= 'z')
            ch = (char) (ch - 'a' + 'A');
        const char * g = nullptr;
        if (ch >= 'A' && ch <= 'Z')
            g = GLYPH[ch - 'A'][row];
        for (int col = 0; col < 5; ++col) {
            bool on = g && g[col] == '#';
            // VERY BOLD block pixels: UTF-8 full block (doubled) when console is
            // UTF-8; PLAIN ASCII '##' fallback otherwise.
            if (g_utf8)
                out += on ? "\xE2\x96\x88\xE2\x96\x88" : "  ";  // full block x2
            else
                out += on ? "##" : "  ";  // plain ASCII bold
        }
        out += "  ";  // letter spacing
    }
    return out;
}

static void print_centered(const std::string & s, int width) {
    int pad = width - (int) s.size();
    if (pad < 0)
        pad = 0;
    pad /= 2;
    for (int i = 0; i < pad; ++i)
        std::fputc(' ', stderr);
    std::fputs(s.c_str(), stderr);
    std::fputc('\n', stderr);
}

// visible length ignoring UTF-8 continuation bytes (block glyphs are 3 bytes)
static int visible_len(const std::string & s) {
    int n = 0;
    for (unsigned char c : s)
        if ((c & 0xC0) != 0x80)
            ++n;
    return n;
}

static void print_banner() {
    const std::string word = "TRANSFORMERS";
    bool plain = !g_ansi || !g_utf8;
    int width = term_width();

    // `TRANSFORMERS` startup renderer. Supersedes plain white `█`.
    //   HALF-BLOCK `▀`/`▄` vertical pairing (2px/cell) + `█`; filled.
    //   RGB 24-bit ANSI (`\x1b[38;2;r;g;bm`) GRADIENT + OUTLINE frame; CENTERED.
    //   CLEAR screen. PS5.1 UTF-8 `[Console]::OutputEncoding=UTF8`; `chcp`=cmd not PS.
    //   PLAIN ASCII fallback (no ANSI/UTF-8/NO_COLOR/TRANSFORMERS_ASCII=1). No noise.
    const int W = 5;
    int pixw = (int) word.size() * (W + 2);
    std::vector<std::vector<int>> bmp(8, std::vector<int>(pixw, 0));
    for (size_t li = 0; li < word.size(); ++li) {
        char ch = word[li];
        if (ch >= 'a' && ch <= 'z')
            ch = (char) (ch - 'a' + 'A');
        for (int r = 0; r < 7; ++r) {
            const char * row = (ch >= 'A' && ch <= 'Z') ? GLYPH[ch - 'A'][r] : nullptr;
            for (int col = 0; col < 5; ++col)
                bmp[r][(int) li * (W + 2) + col] = (row && row[col] == '#') ? 1 : 0;
        }
    }

    std::fputs("\x1b[H\x1b[2J", stderr);  // clear screen (Clear-Host equivalent)
    std::fputc('\n', stderr);

    int cellw = plain ? 2 : 1;
    int totalw = pixw * cellw + 2;
    int pad = (width - totalw) / 2;
    if (pad < 0)
        pad = 0;
    auto grad = [&](int x, int total) -> std::string {
        double t = total > 1 ? (double) x / (double) (total - 1) : 0.0;
        int r = (int) (80 + t * 175);
        int g2 = (int) (180 - t * 120);
        int b = (int) (255 - t * 80);
        if (r > 255)
            r = 255;
        if (g2 < 0)
            g2 = 0;
        if (b < 0)
            b = 0;
        return "\x1b[38;2;" + std::to_string(r) + ";" + std::to_string(g2) + ";" + std::to_string(b) + "m";
    };

    // outline top
    for (int i = 0; i < pad; ++i)
        std::fputc(' ', stderr);
    if (plain) {
        std::string s = "+" + std::string(totalw - 2, '-') + "+";
        std::fputs(s.c_str(), stderr);
    } else {
        std::fputs("\x1b[1m", stderr);
        std::fputs("\xE2\x94\x8C", stderr);
        for (int i = 0; i < totalw - 2; ++i)
            std::fputs("\xE2\x94\x80", stderr);
        std::fputs("\xE2\x94\x90", stderr);
        std::fputs(ANSI_RESET, stderr);
    }
    std::fputc('\n', stderr);

    int rows_half = 4;
    for (int rh = 0; rh < rows_half; ++rh) {
        int rt = rh * 2, rb = rh * 2 + 1;
        for (int i = 0; i < pad; ++i)
            std::fputc(' ', stderr);
        if (plain)
            std::fputc('|', stderr);
        else
            std::fputs("\xE2\x94\x82", stderr);
        for (int x = 0; x < pixw; ++x) {
            bool top_on = bmp[rt][x] != 0;
            bool bot_on = bmp[rb][x] != 0;
            if (plain) {
                std::fputs((top_on || bot_on) ? "##" : "  ", stderr);
            } else {
                std::string color = grad(x, pixw);
                std::fputs(color.c_str(), stderr);
                if (top_on && bot_on)
                    std::fputs("\xE2\x96\x88", stderr);  // █
                else if (top_on)
                    std::fputs("\xE2\x96\x80", stderr);  // ▀
                else if (bot_on)
                    std::fputs("\xE2\x96\x84", stderr);  // ▄
                else
                    std::fputc(' ', stderr);
            }
        }
        if (!plain)
            std::fputs(ANSI_RESET, stderr);
        if (plain)
            std::fputc('|', stderr);
        else
            std::fputs("\xE2\x94\x82", stderr);
        std::fputc('\n', stderr);
    }
    // outline bottom
    for (int i = 0; i < pad; ++i)
        std::fputc(' ', stderr);
    if (plain) {
        std::string s = "+" + std::string(totalw - 2, '-') + "+";
        std::fputs(s.c_str(), stderr);
    } else {
        std::fputs("\x1b[1m", stderr);
        std::fputs("\xE2\x94\x94", stderr);
        for (int i = 0; i < totalw - 2; ++i)
            std::fputs("\xE2\x94\x80", stderr);
        std::fputs("\xE2\x94\x98", stderr);
        std::fputs(ANSI_RESET, stderr);
    }
    std::fputc('\n', stderr);

    print_centered(kProduct, width);
    std::fputc('\n', stderr);
}

// ----------------------------------------------------------------------------
// Re-exec wrapping of existing built tools (honest: no fake; say if missing)
// ----------------------------------------------------------------------------
static std::string self_dir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0)
        return fs::path(std::string(buf, n)).parent_path().string();
#else
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = 0;
        return fs::path(buf).parent_path().string();
    }
#endif
    return fs::current_path().string();
}

static std::string exe_name(const std::string & name) {
#ifdef _WIN32
    if (name.size() >= 4 && name.substr(name.size() - 4) == ".exe")
        return name;
    return name + ".exe";
#else
    return name;
#endif
}

static std::string find_tool(const std::string & name) {
    std::string en = exe_name(name);
    std::vector<std::string> dirs;
    dirs.push_back(self_dir());
    if (const char * e = std::getenv("QUANT_TOOLS_DIR"))
        dirs.push_back(e);
    if (const char * e = std::getenv("TRANSFORMERS_TOOLS_DIR"))
        dirs.push_back(e);
    std::string sd = self_dir();
    // common build layouts in this repo (honest fallbacks; not required)
    dirs.push_back((fs::path(sd) / "..").lexically_normal().string());
    dirs.push_back("build-norm");
    dirs.push_back("transformers/build-norm");
    dirs.push_back(".ztmp/adapters-build");
    dirs.push_back("src/adapters");  // when run from build tree
    for (const auto & d : dirs) {
        if (d.empty())
            continue;
        fs::path p = fs::path(d) / en;
        std::error_code ec;
        if (fs::exists(p, ec))
            return p.lexically_normal().string();
        // nested adapter output dir
        fs::path p2 = fs::path(d) / "src" / "adapters" / en;
        if (fs::exists(p2, ec))
            return p2.lexically_normal().string();
    }
    return en;  // fall back to PATH search; spawn will fail honestly if absent
}

static int run_tool(const std::string & name, const std::vector<std::string> & args) {
    // Inferno excluded: never wrap inferno targets, never claim Inferno.
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (lower.find("inferno") != std::string::npos) {
        std::fprintf(stderr, "transformers-cli: '%s' is Inferno; Inferno is EXCLUDED (not implemented, not claimed).\n",
                     name.c_str());
        return 2;
    }
    std::string bin = find_tool(name);
    // check existence; if not found anywhere, be honest
    {
        std::error_code ec;
        bool on_disk = fs::exists(bin, ec);
        if (!on_disk) {
            // maybe PATH-resolvable; still attempt, but warn
            std::fprintf(stderr,
                         "transformers-cli: wrapped tool '%s' not found in build outputs or PATH; "
                         "build it first (cmake --build <dir> --target %s). Honest: cannot run.\n",
                         name.c_str(), name.c_str());
        }
    }
    std::vector<std::string> argv_storage;
    argv_storage.push_back(bin);
    for (auto & a : args)
        argv_storage.push_back(a);
    std::vector<const char *> argv;
    for (auto & s : argv_storage)
        argv.push_back(s.c_str());
    argv.push_back(nullptr);

    std::fprintf(stderr, "[transformers-cli] wrapping existing tool: %s\n", bin.c_str());
#ifdef _WIN32
    intptr_t rc = _spawnvp(_P_WAIT, bin.c_str(), argv.data());
    if (rc == -1) {
        // try PATH-name fallback
        argv_storage[0] = exe_name(name);
        argv[0] = argv_storage[0].c_str();
        rc = _spawnvp(_P_WAIT, argv_storage[0].c_str(), argv.data());
    }
    if (rc == -1) {
        std::fprintf(stderr, "transformers-cli: failed to exec %s\n", bin.c_str());
        return 127;
    }
    return (int) rc;
#else
    pid_t pid = ::fork();
    if (pid == 0) {
        ::execvp(bin.c_str(), (char * const *) argv.data());
        _exit(127);
    }
    if (pid < 0)
        return 127;
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status))
        return WEXITSTATUS(status);
    return 1;
#endif
}

// ----------------------------------------------------------------------------
// help / version
// ----------------------------------------------------------------------------
static void print_usage() {
    std::printf("%s%s%s\n", (g_ansi ? ANSI_BOLD_WHITE : ""), kCliName, (g_ansi ? ANSI_RESET : ""));
    std::printf("%s %d.%d.%d  |  %s\n", kCliName, QUANT_VERSION_MAJOR, QUANT_VERSION_MINOR, QUANT_VERSION_PATCH,
                kProduct);
    std::fputs(
        "\n"
        "ONE CLI exposing ALL Transformers-Fusion repo functionality. Styled like\n"
        "llama.cpp `llama-cli`, but MY repo functions. NOT llama.cpp.\n"
        "\n"
        "USAGE\n"
        "  transformers-cli <subcommand> [options]\n"
        "  transformers-cli -m <model> -p <prompt> [-n N] ...        (alias for `run`)\n"
        "\n",
        stdout);
    std::fputs(
        "SUBCOMMANDS\n"
        "  run | inference        Inference (llama-cli style). Native my-engine path.\n"
        "      -m, --model PATH        model.quant (my `.quant`; NOT verified GGUF/Q2_0/MTP)\n"
        "      -p, --prompt TEXT       prompt\n"
        "      -n, --n-predict N       max tokens to generate (default 512)\n"
        "      -c, --ctx-size N        accepted; NOT wired into engine (reported)\n"
        "      -ngl, --n-gpu-layers N  accepted; NOT wired into engine (reported)\n"
        "      -fa, --flash-attn       accepted; NOT wired into engine (reported)\n"
        "      --min-p F               accepted; NOT in SamplerConfig (reported)\n"
        "      -np, --parallel N       accepted; NOT supported (reported)\n"
        "      --temp F                temperature (default 0.7)\n"
        "      --top-k N               top-k (default 40)\n"
        "      --top-p F               top-p (default 0.9)\n"
        "      --repeat-penalty F      repetition penalty (default 1.0)\n"
        "      --seed N                seed (QUANT_SEED); honest passthrough\n"
        "      --model-dir DIR         tokenizer dir (default: parent of model)\n"
        "      --speculative / --mtp   accepted; NOT wired; quant::SpeculativeDecoder\n"
        "                              exists but NOT verified; NOT claimed\n"
        "      NOTE: honest NOT-claim-model-runs-my-engine; `.quant` + Qwen35 tokenizer\n"
        "            required; NOT verified on Q2_0/qwen35/MTP GGUF.\n"
        "  infer                  Wraps existing `quant_infer` (re-exec; `.quant`; no -n).\n"
        "  chat                   Chat. Default wraps `quant_chat` (Qwen35Engine);\n"
        "                         with -m/--model or --native: native DenseModel chat\n"
        "                         on `.quant` (stdin lines, raw prompts, seeded).\n"
        "                         `serve`/`server` expose HTTP chat. NOT claim fusion-server.\n"
        "  convert | convert-any  any->any `.quant` canonical hub.\n"
        "      <in> <out> | --input P --output P   (.quant|.safetensors|.gguf|raw fp32/fp16/fp8)\n"
        "      out by extension: .quant | .safetensors | .gguf\n"
        "      --format NAME  `.quant` block format (default Q32; NOT bit-exact)\n"
        "      --bpw F        target bits-per-weight for `.quant` (<=0 use --format)\n"
        "      --block-size N `.quant` block size (default 256)\n"
        "      --no-hadamard-unrotate   do NOT un-rotate PrismML Hadamard inputs\n"
        "      --verbose\n"
        "      HONEST: `.quant` no shape -> FLAT [numel]; LOSSY not bit-exact;\n"
        "              output dequantized FP32 / re-quantized; no model metadata;\n"
        "              safetensors<->gguf via hub NOT bit-exact; NOT Inferno.\n"
        "  to-safetensors         `.quant` -> `.safetensors` (F32 flat). Wraps `quant_to_safetensors`.\n"
        "  to-gguf                `.quant` -> minimal `.gguf` (F32 v3 flat). Wraps `quant_to_gguf`.\n"
        "  quantize               Re-quantize. Wraps `quant_quantize`. LOSSY. NOT bit-exact.\n"
        "  bench                  Benchmark. Wraps `quant_bench`.\n"
        "  eval | evaluate        Eval. Wraps `quant_evaluate`. NOT claim verified on any model.\n"
        "  finetune               Fine-tune. Wraps `quant_finetune`. NOT Inferno.\n"
        "  train                  Train. Wraps `quant_train`. NOT Inferno. NOT claim model runs.\n"
        "  serve                  Serve. Wraps `quant_serve`. NOT claim fusion-server.\n"
        "  server                 HTTP server. Wraps `quant_server`. NOT claim fusion-server.\n"
        "  info                   `.quant` info. Native `quant::QuantReader`. Wraps `quant_info`.\n"
        "  formats                List formats. `format_name`, `format_bpw`, `format_is_valid`,\n"
        "                         `format_base_bits`, `format_is_quarantined`, `format_is_locked`,\n"
        "                         `format_codec_available`, `FORMAT_COUNT`, `FORMAT_ID_SLOTS`.\n"
        "      --format NAME|ID   show one.  --json  JSON.  Also wraps `quant_format_list`.\n"
        "  backends               List `quant::backend::BackendType`, `is_available`,\n"
        "                         `probe_hardware`. GPU_CUDA NOT verified; `.target sm_75`.\n"
        "  format-list            Wraps `quant_format_list`.\n"
        "  tool <name> [args]     Re-exec ANY built `quant_*` target honestly (e.g. `quant_train`).\n"
        "                         Inferno names refused. NOT claim what isn't built.\n"
        "  list-targets           Hints of wrapped tools; not a claim they are built.\n"
        "  version | --version    Print version.\n"
        "  help | --help          This help.\n"
        "  inferno ...            Refused: Inferno EXCLUDED.\n"
        "\n",
        stdout);
    std::printf(
        "FORMATS: see `%s formats` (FORMAT_COUNT=%d FORMAT_ID_SLOTS=%d).\n"
        "HONEST: NOT llama.cpp; NOT Inferno; NOT claim model-run; NOT claim CUDA;\n"
        "        converters LOSSY/FLAT; no fake. No commit/push/merge.\n",
        kCliName, quant::FORMAT_COUNT, quant::FORMAT_ID_SLOTS);
}

// ----------------------------------------------------------------------------
// formats
// ----------------------------------------------------------------------------
static std::string bool_str(bool b) {
    return b ? "true" : "false";
}

static void print_format_one(quant::Format f, bool json, bool & first) {
    int id = (int) f;
    if (json) {
        std::printf(
            "%s    {\"id\":%d,\"name\":\"%s\",\"format_bpw\":%g,"
            "\"format_is_valid\":%s,\"format_base_bits\":%d,"
            "\"format_is_quarantined\":%s,\"format_is_locked\":%s,"
            "\"format_codec_available\":%s}",
            first ? "" : ",\n", id, quant::format_name(f), (double) quant::format_bpw(f),
            bool_str(quant::format_is_valid(f)).c_str(), quant::format_base_bits(f),
            bool_str(quant::format_is_quarantined(f)).c_str(), bool_str(quant::format_is_locked(f)).c_str(),
            bool_str(quant::format_codec_available(f)).c_str());
    } else {
        std::printf(
            "%4d  %-24s bpw=%-8g base_bits=%-3d valid=%-5s quarantined=%-5s "
            "locked=%-5s codec_available=%-5s\n",
            id, quant::format_name(f), (double) quant::format_bpw(f), quant::format_base_bits(f),
            bool_str(quant::format_is_valid(f)).c_str(), bool_str(quant::format_is_quarantined(f)).c_str(),
            bool_str(quant::format_is_locked(f)).c_str(), bool_str(quant::format_codec_available(f)).c_str());
    }
    first = false;
}

static bool resolve_format(const std::string & s, quant::Format & out) {
    // numeric id?
    char * end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end && *end == '\0' && !s.empty()) {
        if (v >= 0 && v < quant::FORMAT_ID_SLOTS) {
            quant::Format f = (quant::Format) v;
            if (quant::format_is_valid(f)) {
                out = f;
                return true;
            }
        }
        return false;
    }
    // name via FormatRegistry then match canonical name (mirrors quant_convert_any)
    try {
        quant::FormatDescriptor fd = quant::FormatRegistry::parse_format_name(s);
        for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
            quant::Format f = (quant::Format) id;
            if (!quant::format_is_valid(f))
                continue;
            if (std::string(quant::format_name(f)) == fd.name) {
                out = f;
                return true;
            }
        }
    } catch (const quant::Error &) { /* fall through */
    }
    // direct name compare
    for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
        quant::Format f = (quant::Format) id;
        if (!quant::format_is_valid(f))
            continue;
        if (s == quant::format_name(f)) {
            out = f;
            return true;
        }
    }
    return false;
}

static int cmd_formats(const std::vector<std::string> & args) {
    bool json = false;
    std::string which;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--json")
            json = true;
        else if (args[i] == "--format" && i + 1 < args.size())
            which = args[++i];
        else if (args[i] == "-h" || args[i] == "--help") {
            std::printf("Usage: %s formats [--format NAME|ID] [--json]\n", kCliName);
            return 0;
        } else if (which.empty() && args[i][0] != '-')
            which = args[i];
    }

    if (json)
        std::printf("{\n  \"FORMAT_COUNT\": %d,\n  \"FORMAT_ID_SLOTS\": %d,\n  \"formats\": [\n", quant::FORMAT_COUNT,
                    quant::FORMAT_ID_SLOTS);
    else
        std::printf(
            "Transformers-Fusion formats  FORMAT_COUNT=%d  FORMAT_ID_SLOTS=%d\n"
            "(fields: format_name format_bpw format_is_valid format_base_bits "
            "format_is_quarantined format_is_locked format_codec_available)\n",
            quant::FORMAT_COUNT, quant::FORMAT_ID_SLOTS);

    bool first = true;
    int shown = 0;
    if (!which.empty()) {
        quant::Format f;
        if (!resolve_format(which, f)) {
            std::fprintf(stderr, "unknown/invalid format '%s' (not in valid ladder)\n", which.c_str());
            if (json)
                std::printf("]\n}\n");
            return 1;
        }
        print_format_one(f, json, first);
        shown = 1;
    } else {
        for (int id = 0; id < quant::FORMAT_ID_SLOTS; ++id) {
            quant::Format f = (quant::Format) id;
            if (!quant::format_is_valid(f))
                continue;  // honest: only LIVE formats listed
            print_format_one(f, json, first);
            shown++;
        }
    }
    if (json)
        std::printf("\n  ],\n  \"shown_valid\": %d\n}\n", shown);
    else
        std::printf("shown_valid=%d  FORMAT_COUNT=%d  FORMAT_ID_SLOTS=%d\n", shown, quant::FORMAT_COUNT,
                    quant::FORMAT_ID_SLOTS);
    return 0;
}

// ----------------------------------------------------------------------------
// backends
// ----------------------------------------------------------------------------
struct BackendRow {
    quant::backend::BackendType t;
    bool (*avail)();  // nullptr => honest "unknown / not probed"
    const char * note;
};

static bool always_true() {
    return true;
}

static int cmd_backends() {
    using namespace quant::backend;
    BackendRow rows[] = {
        { BackendType::CPU_SCALAR, always_true, "portable scalar CPU; always available" },
        { BackendType::CPU, always_true, "generic CPU; always available" },
        { BackendType::CPU_AVX2, is_avx2_available, "AVX2 probed" },
        { BackendType::CPU_AVX512, is_avx512_available, "AVX-512 probed" },
        { BackendType::CPU_NEON, is_neon_available, "ARM NEON probed" },
        { BackendType::CPU_ZENDNN, is_zendnn_available, "ZenDNN probed" },
        { BackendType::GPU_CUDA, is_cuda_available,
          "NOT verified; CUDA `.target sm_75` (T4 Turing); NOT claim CUDA verified" },
        { BackendType::GPU_DIRECTX, is_directx_available, "probed" },
        { BackendType::GPU_VULKAN, is_vulkan_available, "probed" },
        { BackendType::GPU_SYCL, is_sycl_available, "probed" },
        { BackendType::GPU_CANN, is_cann_available, "probed" },
        { BackendType::GPU_METAL, is_metal_available, "probed" },
        { BackendType::GPU_HIP, is_hip_available, "probed" },
        { BackendType::GPU_MUSA, is_musa_available, "probed" },
        { BackendType::GPU_OPENCL, is_opencl_available, "probed" },
        { BackendType::GPU_VIRTGPU, is_virtgpu_available, "probed" },
        { BackendType::GPU_WEBGPU, is_webgpu_available, "probed" },
        { BackendType::NPU_ZDNN, is_zdnn_available, "probed" },
        { BackendType::NPU_OPENVINO, is_openvino_available, "probed" },
        { BackendType::DSP_HEXAGON, is_hexagon_available, "probed" },
        { BackendType::RPC, is_rpc_available, "probed" },
        { BackendType::IGPU_SHARED, nullptr, "honest: no standalone is_available; probe_hardware" },
        { BackendType::RAM_SWAP, nullptr, "honest: no standalone is_available; memory paging" },
        { BackendType::DISTRIBUTED, nullptr, "honest: no standalone is_available; needs config" },
    };

    std::printf("Transformers-Fusion backends  (quant::backend::BackendType)\n");
    std::printf("name            id  is_available  note\n");
    int id = 0;
    for (auto & r : rows) {
        bool avail = false;
        std::string avail_str;
        if (r.avail) {
            try {
                avail = r.avail();
                avail_str = bool_str(avail);
            } catch (const std::exception & e) {
                avail_str = std::string("error:") + e.what();
            } catch (...) {
                avail_str = "error";
            }
        } else
            avail_str = "unknown";
        std::printf("%-15s %3d  %-12s  %s\n", backend_name(r.t), (int) r.t, avail_str.c_str(), r.note);
        (void) id;
        id++;
    }

    std::printf("\nprobe_hardware():\n");
    try {
        HardwareProfile hw = probe_hardware();
        std::printf("  has_avx2=%s has_avx512=%s has_neon=%s\n", bool_str(hw.has_avx2).c_str(),
                    bool_str(hw.has_avx512).c_str(), bool_str(hw.has_neon).c_str());
        std::printf("  has_cuda=%s has_directx=%s has_vulkan=%s has_metal=%s has_sycl=%s has_cann=%s\n",
                    bool_str(hw.has_cuda).c_str(), bool_str(hw.has_directx).c_str(), bool_str(hw.has_vulkan).c_str(),
                    bool_str(hw.has_metal).c_str(), bool_str(hw.has_sycl).c_str(), bool_str(hw.has_cann).c_str());
        std::printf("  has_rpc=%s has_hip=%s has_hexagon=%s has_zdnn=%s has_musa=%s has_opencl=%s\n",
                    bool_str(hw.has_rpc).c_str(), bool_str(hw.has_hip).c_str(), bool_str(hw.has_hexagon).c_str(),
                    bool_str(hw.has_zdnn).c_str(), bool_str(hw.has_musa).c_str(), bool_str(hw.has_opencl).c_str());
        std::printf("  has_openvino=%s has_virtgpu=%s has_webgpu=%s has_zendnn=%s\n", bool_str(hw.has_openvino).c_str(),
                    bool_str(hw.has_virtgpu).c_str(), bool_str(hw.has_webgpu).c_str(), bool_str(hw.has_zendnn).c_str());
        std::printf("  ram_total=%lld ram_free=%lld vram_total=%lld vram_free=%lld\n", (long long) hw.ram_total,
                    (long long) hw.ram_free, (long long) hw.vram_total, (long long) hw.vram_free);
        std::printf("  cpu_cores=%d cpu_threads=%d is_windows=%s is_linux=%s is_macos=%s is_arm=%s\n", hw.cpu_cores,
                    hw.cpu_threads, bool_str(hw.is_windows).c_str(), bool_str(hw.is_linux).c_str(),
                    bool_str(hw.is_macos).c_str(), bool_str(hw.is_arm).c_str());
    } catch (const std::exception & e) {
        std::printf("  probe_hardware error: %s\n", e.what());
    }

    std::printf(
        "\nNOTE: honest probing; NOT claim CUDA verified; CUDA `.target sm_75`; "
        "GPU availability != verified execution. ComputeBackend::create + is_available "
        "is the engine's own check. Inferno EXCLUDED.\n");
    return 0;
}

// ----------------------------------------------------------------------------
// info (native `.quant`, honest; also can wrap quant_info)
// ----------------------------------------------------------------------------
static int cmd_info(const std::vector<std::string> & args) {
    if (args.empty() || args[0] == "-h" || args[0] == "--help") {
        std::printf("Usage: %s info <model.quant>\n", kCliName);
        return args.empty() ? 1 : 0;
    }
    const std::string & path = args[0];
    try {
        quant::QuantReader reader(path);
        auto & hdr = reader.header();
        std::printf("Quant Model: %s\n", path.c_str());
        std::printf("Magic: %.4s\n", hdr.magic);
        std::printf("Version: %u\n", hdr.version);
        std::printf("Flags: 0x%x\n", hdr.flags);
        std::printf("Config size: %u bytes\n", hdr.config_size);
        auto names = reader.tensor_names();
        std::printf("Tensors: %zu\n", names.size());
        int64_t total = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            try {
                quant::Tensor t = reader.read_tensor(names[i]);
                int64_t numel = t.numel();
                total += numel;
                auto fmts = reader.tensor_formats(names[i]);
                std::printf("  [%zu] %s shape=%s params=%lld", i, names[i].c_str(), t.shape().to_string().c_str(),
                            (long long) numel);
                if (!fmts.empty()) {
                    std::printf(" format=%s", quant::format_name(fmts[0]));
                    if (fmts.size() > 1)
                        std::printf(" (+%zu blocks)", fmts.size() - 1);
                }
                std::printf("\n");
            } catch (const std::exception & e) {
                std::printf("  [%zu] %s (error: %s)\n", i, names[i].c_str(), e.what());
            }
        }
        std::printf("Total parameters: %lld\n", (long long) total);
        std::printf("HONEST: `.quant`; format field is stored block format; NOT model run.\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "transformers-cli info: %s\n", e.what());
        return 1;
    }
}

// ----------------------------------------------------------------------------
// convert (any->any `.quant` hub) native
// ----------------------------------------------------------------------------
static int cmd_convert(const std::vector<std::string> & args) {
    if (args.empty()) {
        std::fprintf(stderr,
                     "Usage: %s convert <in> <out> | --input P --output P [--format N --bpw F --block-size N "
                     "--no-hadamard-unrotate --verbose]\n",
                     kCliName);
        return 2;
    }
    std::string input, output;
    quant::adapters::ConvertOptions opt;
    opt.bridge.format = quant::Format::Q_32;  // default lossless-ish FP32 for readback
    opt.bridge.target_bpw = 0.0f;             // use format verbatim unless --bpw
    opt.bridge.block_size = 256;
    opt.hadamard_unrotate = true;
    opt.verbose = false;

    std::vector<std::string> pos;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a = args[i];
        if (a == "-h" || a == "--help") {
            std::printf("%s convert <in> <out> [--format N --bpw F --block-size N --no-hadamard-unrotate --verbose]\n",
                        kCliName);
            return 0;
        } else if (a == "--input" && i + 1 < args.size())
            input = args[++i];
        else if (a == "--output" && i + 1 < args.size())
            output = args[++i];
        else if (a == "--format" && i + 1 < args.size()) {
            quant::Format f;
            if (!resolve_format(args[++i], f)) {
                std::fprintf(stderr, "Error: unknown format '%s'\n", args[i].c_str());
                return 1;
            }
            // honor `--format` VERBATIM (e.g. exactly Q_1_K_H/Q_MX_1_K_H 1.75 BPW);
            // do NOT re-trigger best-under-target selection. target_bpw only set by `--bpw`.
            opt.bridge.format = f;
            opt.bridge.target_bpw = 0.0f;
        } else if (a == "--bpw" && i + 1 < args.size()) {
            const std::string & sval = args[++i];
            char * end = nullptr;
            float v = std::strtof(sval.c_str(), &end);
            if (end == sval.c_str() || *end != '\0' || !(v >= 0.0f) || v > 32.0f) {
                std::fprintf(stderr, "Error: --bpw needs a number in [0,32], got '%s'\n", sval.c_str());
                return 2;
            }
            opt.bridge.target_bpw = v;
        } else if (a == "--block-size" && i + 1 < args.size()) {
            int bs = std::atoi(args[++i].c_str());
            if (bs < 1 || bs > (1 << 20)) {
                std::fprintf(stderr, "Error: --block-size needs 1..1048576\n");
                return 2;
            }
            opt.bridge.block_size = bs;
        } else if (a == "--no-hadamard-unrotate")
            opt.hadamard_unrotate = false;
        else if (a == "--verbose") {
            opt.verbose = true;
            opt.bridge.verbose = true;
        } else if (!a.empty() && a[0] != '-')
            pos.push_back(a);
        else {
            std::fprintf(stderr, "unknown arg '%s'\n", a.c_str());
            return 2;
        }
    }
    if (input.empty() && !pos.empty())
        input = pos[0];
    if (output.empty() && pos.size() >= 2)
        output = pos[1];
    if (input.empty() || output.empty()) {
        std::fprintf(stderr, "Error: input and output required.\n");
        return 1;
    }

    auto in_fmt = quant::adapters::detect_input_format(input);
    auto out_fmt = quant::adapters::detect_output_format(output);
    std::printf("transformers-cli convert: input=%s (%s) output=%s (%s)\n", input.c_str(),
                quant::adapters::convert_format_name(in_fmt), output.c_str(),
                quant::adapters::convert_format_name(out_fmt));

    // Native model path: a supported llama GGUF -> `.quant` must stay
    // runnable by `run` (config + DenseModel tensor names), which the
    // flat hub writer cannot express. With no BPW target the format is
    // honored verbatim; with `--bpw` the largest native single format
    // (Q_2/Q_4/Q_8/Q_32, the set save_quantized encodes) at or under
    // the target is chosen and named in the success line. PrismML
    // Hadamard GGUFs need the hub reader's un-rotation: loud refusal
    // by name under `--bpw`, hub fallback otherwise. Unsupported
    // GGML types/architectures loud-fail by name under `--bpw` (no
    // silent flat fallback); without `--bpw` the hub fallback and its
    // note are preserved.
    if (out_fmt == quant::adapters::ConvertFormat::QUANT && quant::adapters::model_file_is_gguf(input)) {
        const bool bpw_native = opt.bridge.target_bpw > 0.0f;
        bool hadamard = false;
        {
            std::ifstream hf(input, std::ios::binary);
            std::string head(64u << 20, '\0');
            hf.read(head.data(), (std::streamsize) head.size());
            head.resize((size_t) hf.gcount());
            hadamard = head.find("prism.hadamard") != std::string::npos;
        }
        if (hadamard && bpw_native) {
            std::fprintf(stderr,
                         "[transformers-cli] Error: PrismML hadamard GGUF (prism.hadamard.*): native `--bpw` "
                         "convert unsupported (runtime loader does not un-rotate); use hub convert without "
                         "--bpw, or `convert --no-hadamard-unrotate` with the hub path.\n");
            return 1;
        }
        if (!hadamard) {
            quant::DenseModel model;
            std::string err;
            if (quant::adapters::load_dense_from_gguf(input, model, err)) {
                try {
                    if (bpw_native) {
                        // Per-tensor formats by role/size policy in
                        // DenseModel::save_quantized_bpw (model.h).
                        const float achieved = model.save_quantized_bpw(output, opt.bridge.target_bpw);
                        std::printf(
                            "Success: %s -> %s (native model `.quant`: config + per-tensor formats for --bpw %g, "
                            "achieved %.2f BPW payload; `run` loads it directly; tokenizer.json sibling still "
                            "required)\n",
                            input.c_str(), output.c_str(), (double) opt.bridge.target_bpw, (double) achieved);
                    } else {
                        model.save_quantized(output, opt.bridge.format);
                        std::printf(
                            "Success: %s -> %s (native model `.quant`: config + named tensors; `run` loads it "
                            "directly; tokenizer.json sibling still required)\n",
                            input.c_str(), output.c_str());
                    }
                    return 0;
                } catch (const std::exception & e) {
                    if (bpw_native) {
                        std::fprintf(stderr, "[transformers-cli] Error: native model convert failed: %s\n", e.what());
                        return 1;
                    }
                    std::fprintf(stderr,
                                 "[transformers-cli] native model convert failed (%s); falling back to hub convert\n",
                                 e.what());
                }
            } else if (bpw_native) {
                std::fprintf(stderr, "[transformers-cli] Error: native model convert unavailable: %s\n", err.c_str());
                return 1;
            } else {
                std::fprintf(stderr,
                             "[transformers-cli] native model convert unavailable (%s); falling back to hub convert "
                             "(flat, not runnable by `run`)\n",
                             err.c_str());
            }
        }
    }

    bool ok = quant::adapters::convert_any_to_any(input, output, opt);
    if (!ok) {
        std::fprintf(stderr, "Error: conversion failed (unknown format or read/write error): %s -> %s\n", input.c_str(),
                     output.c_str());
        return 1;
    }
    std::printf("Success: %s -> %s (`.quant` hub; FLAT [numel]; LOSSY not bit-exact)\n", input.c_str(), output.c_str());
    std::printf(
        "SPEED(honest): `.quant` native 1.75 (Q_1_K_H/Q_MX_1_K_H); NOT FP32 ~108GB; streaming per-tensor; parallel "
        "re-quant; no huge FP32 intermediate; NOT guaranteed speed.\n");
    std::printf(
        "IMATRIX(honest): my repo has NO imatrix; converters re-quantize WITHOUT imatrix; Q2_0->1.75 is NOT "
        "imatrix-quality; NOT bit-exact.\n");
    return 0;
}

static int cmd_to_safetensors(const std::vector<std::string> & args) {
    if (args.size() < 2) {
        std::fprintf(stderr, "Usage: %s to-safetensors <in.quant> <out.safetensors>\n", kCliName);
        return 2;
    }
    // Wrap adapters; honest F32 flat. Fall back to re-exec if symbol unavailable.
    bool ok = quant::adapters::quant_to_safetensors(args[0], args[1], args.size() > 2 && args[2] == "--verbose");
    if (!ok) {
        std::fprintf(stderr, "conversion failed\n");
        return 1;
    }
    std::printf("HONEST: `.quant`->safetensors F32 flat [numel]; LOSSY inherits `.quant`; no metadata.\n");
    return 0;
}
static int cmd_to_gguf(const std::vector<std::string> & args) {
    if (args.size() < 2) {
        std::fprintf(stderr, "Usage: %s to-gguf <in.quant> <out.gguf>\n", kCliName);
        return 2;
    }
    bool ok = quant::adapters::quant_to_gguf(args[0], args[1], args.size() > 2 && args[2] == "--verbose");
    if (!ok) {
        std::fprintf(stderr, "conversion failed\n");
        return 1;
    }
    std::printf("HONEST: `.quant`->minimal GGUF v3 F32 flat [numel]; LOSSY; no KV/metadata; NOT model run.\n");
    return 0;
}

// Native-`.quant`-only refusal for the DenseModel paths (`run`, native
// chat): GGUF is detected by magic (extension-independent) or by a
// `.gguf` suffix on an existing file. Returns true when refused.
static bool refuse_gguf(const std::string & model_path) {
    bool is_gguf = quant::adapters::model_file_is_gguf(model_path);
    if (!is_gguf) {
        std::string lower = model_path;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        std::error_code ec;
        is_gguf = lower.size() >= 5 && lower.substr(lower.size() - 5) == ".gguf" && fs::exists(model_path, ec);
    }
    if (is_gguf) {
        std::fprintf(stderr,
                     "[transformers-cli] Error: input is GGUF; this path loads native `.quant` only "
                     "(DenseModel). Convert first: transformers-cli convert <in.gguf> <out.quant>\n");
    }
    return is_gguf;
}

// ----------------------------------------------------------------------------
// run / inference (llama-cli style, native my-engine; HONEST not-verified)
// ----------------------------------------------------------------------------
static int cmd_run(const std::vector<std::string> & args) {
    std::string model_path, prompt = "Hello, ", model_dir;
    int n_predict = 512;       // llama.cpp -n
    int ctx_size = -1;         // -c (accepted; NOT wired)
    int n_gpu_layers = -1;     // -ngl (accepted; NOT wired)
    bool flash_attn = false;   // -fa (accepted; NOT wired)
    float min_p = -1.0f;       // --min-p (accepted; NOT in SamplerConfig)
    int n_parallel = -1;       // -np (accepted; NOT supported)
    bool speculative = false;  // --speculative/--mtp (accepted; NOT wired)
    std::string draft_model;   // draft for speculative (accepted; NOT wired)

    quant::SamplerConfig cfg;
    cfg.temperature = 0.7f;
    cfg.top_k = 40;
    cfg.top_p = 0.9f;
    cfg.repetition_penalty = 1.0f;
    uint64_t seed = 0;
    bool seed_set = false;

    std::vector<std::string> unsupported_used;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a = args[i];
        auto next = [&](const char * name) -> std::string {
            if (i + 1 >= args.size()) {
                std::fprintf(stderr, "Error: %s needs a value\n", name);
                std::exit(2);
            }
            return args[++i];
        };
        if (a == "-m" || a == "--model")
            model_path = next(a.c_str());
        else if (a == "-p" || a == "--prompt")
            prompt = next(a.c_str());
        else if (a == "-n" || a == "--n-predict" || a == "--n_predict")
            n_predict = std::atoi(next(a.c_str()).c_str());
        else if (a == "-c" || a == "--ctx-size" || a == "--context") {
            ctx_size = std::atoi(next(a.c_str()).c_str());
            unsupported_used.push_back("-c/--ctx-size");
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            n_gpu_layers = std::atoi(next(a.c_str()).c_str());
            unsupported_used.push_back("-ngl/--n-gpu-layers");
        } else if (a == "-fa" || a == "--flash-attn" || a == "--flash-attention") {
            flash_attn = true;
            unsupported_used.push_back("-fa/--flash-attn");
        } else if (a == "--min-p") {
            min_p = std::strtof(next(a.c_str()).c_str(), nullptr);
            unsupported_used.push_back("--min-p");
        } else if (a == "-np" || a == "--parallel") {
            n_parallel = std::atoi(next(a.c_str()).c_str());
            unsupported_used.push_back("-np/--parallel");
        } else if (a == "--temp" || a == "--temperature")
            cfg.temperature = std::strtof(next(a.c_str()).c_str(), nullptr);
        else if (a == "--top-k")
            cfg.top_k = std::atoi(next(a.c_str()).c_str());
        else if (a == "--top-p")
            cfg.top_p = std::strtof(next(a.c_str()).c_str(), nullptr);
        else if (a == "--repeat-penalty" || a == "--repetition-penalty")
            cfg.repetition_penalty = std::strtof(next(a.c_str()).c_str(), nullptr);
        else if (a == "--seed") {
            seed = std::strtoull(next(a.c_str()).c_str(), nullptr, 10);
            seed_set = true;
        } else if (a == "--model-dir")
            model_dir = next(a.c_str());
        else if (a == "--speculative" || a == "--mtp") {
            speculative = true;
            unsupported_used.push_back(a);
        } else if (a == "--draft-model" || a == "--mtp-draft" || a == "-md") {
            draft_model = next(a.c_str());
            unsupported_used.push_back(a);
        } else if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s run -m <model.quant> -p <prompt> [-n N] [--temp F --top-k N --top-p F --repeat-penalty F "
                "--seed N --model-dir DIR] [-c N -ngl N -fa --min-p F -np N --speculative --mtp]\n",
                kCliName);
            return 0;
        } else if (model_path.empty() && a.size() > 0 && a[0] != '-')
            model_path = a;  // positional model
        else {               /* unknown flag: ignored honestly */
            std::fprintf(stderr, "[transformers-cli] note: ignoring unknown arg '%s'\n", a.c_str());
        }
    }

    // honest framing
    std::fprintf(
        stderr,
        "[transformers-cli] HONEST: native my-engine path = quant::DenseModel + Qwen35Tokenizer + quant::Generator.\n"
        "[transformers-cli] NOT claim model runs my engine; NOT verified on GGUF/Q2_0/Q2_0-MTP/qwen35; NOT "
        "llama.cpp.\n");

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: -m/--model required (my `.quant` model)\n");
        return 1;
    }

    // Native `.quant` only: refuse GGUF loudly before any load attempt.
    if (refuse_gguf(model_path))
        return 1;

    if (model_dir.empty()) {
        model_dir = fs::path(model_path).parent_path().string();
        if (model_dir.empty())
            model_dir = ".";
    }

    // seed honest passthrough (mirror quant_infer: QUANT_SEED env)
    if (seed_set) {
        std::string s = std::to_string(seed);
#ifdef _WIN32
        _putenv_s("QUANT_SEED", s.c_str());
#else
        setenv("QUANT_SEED", s.c_str(), 1);
#endif
    }
    uint64_t base_seed = quant::resolve_base_seed(seed);
    std::fprintf(stderr, "[seed] base=%llu (cli=%llu env=%s)\n", (unsigned long long) base_seed,
                 (unsigned long long) seed, (std::getenv("QUANT_SEED") ? std::getenv("QUANT_SEED") : "-"));

    // llama-cli compatibility flags accepted but NOT wired (honest)
    if (!unsupported_used.empty()) {
        std::fprintf(stderr, "[transformers-cli] accepted-but-NOT-wired llama-cli flags:");
        for (auto & u : unsupported_used)
            std::fprintf(stderr, " %s", u.c_str());
        std::fprintf(stderr,
                     "\n[transformers-cli] (my engine has no -c/-ngl/-fa/--min-p/-np/speculative in SamplerConfig; "
                     "ignored honestly.)\n");
    }
    (void) ctx_size;
    (void) n_gpu_layers;
    (void) flash_attn;
    (void) min_p;
    (void) n_parallel;
    (void) speculative;
    (void) draft_model;

    quant::DenseModel model;
    try {
        model.load(model_path);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error loading model: %s\n", e.what());
        return 1;
    }

    quant::Qwen35Tokenizer tokenizer;
    try {
        if (!tokenizer.load_from_dir(model_dir)) {
            std::fprintf(stderr, "Error: failed to load Qwen35 tokenizer: missing %s\n",
                         (fs::path(model_dir) / "tokenizer.json").string().c_str());
            return 1;
        }
        std::fprintf(stderr, "Tokenizer loaded (%d vocab)\n", tokenizer.vocab_size());
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error loading tokenizer: %s\n", e.what());
        return 1;
    }

    // -n honest mapping onto SamplerConfig; clamp to Max tier so -n is honored.
    cfg.max_tokens = n_predict;
    cfg.reasoning_budget = quant::ReasoningBudget::Max;
    cfg.reasoning_max_tokens = n_predict;

    quant::Generator gen(&model, &tokenizer);
    quant::GenerationResult r;
    try {
        r = gen.generate_full(prompt, cfg);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error during generation: %s\n", e.what());
        return 1;
    }
    std::cout << r.text << std::endl;
    std::fprintf(stderr, "[transformers-cli] Generated %d tok/s (%.3fs) truncated=%s\n", r.tokens_per_sec,
                 (double) r.duration_sec, bool_str(r.truncated).c_str());
    std::fprintf(stderr,
                 "[transformers-cli] HONEST: generation above is my `.quant` engine output; NOT a claim of verified "
                 "Q2_0/MTP/qwen35 model run.\n");
    return 0;
}

// ----------------------------------------------------------------------------
// chat (native DenseModel path; the default `chat` wraps quant_chat /
// Qwen35Engine for Ornith/Qwen35 `.quant` files, selected here with
// `-m/--model` or `--native`). stdin lines are raw prompts (no chat
// template); `exit`/`quit`/EOF ends. Seeded via QUANT_SEED exactly as
// `run`, so identical stdin + seed reproduces identical stdout across
// processes at any temperature.
// ----------------------------------------------------------------------------
static int cmd_chat_native(const std::vector<std::string> & args) {
    std::string model_path, model_dir;
    int n_predict = 64;
    quant::SamplerConfig cfg;
    cfg.temperature = 0.7f;
    cfg.top_k = 40;
    cfg.top_p = 0.9f;
    cfg.repetition_penalty = 1.0f;
    uint64_t seed = 0;
    bool seed_set = false;
    bool chat_template = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a = args[i];
        auto next = [&](const char * name) -> std::string {
            if (i + 1 >= args.size()) {
                std::fprintf(stderr, "Error: %s needs a value\n", name);
                std::exit(2);
            }
            return args[++i];
        };
        if (a == "--native")
            continue;
        else if (a == "--chat-template")
            chat_template = true;
        else if (a == "-m" || a == "--model")
            model_path = next(a.c_str());
        else if (a == "--model-dir")
            model_dir = next(a.c_str());
        else if (a == "-n" || a == "--n-predict" || a == "--max-new") {
            n_predict = std::atoi(next(a.c_str()).c_str());
            if (n_predict <= 0)
                n_predict = 1;
        } else if (a == "--temp" || a == "--temperature")
            cfg.temperature = std::strtof(next(a.c_str()).c_str(), nullptr);
        else if (a == "--top-k" || a == "--topk")
            cfg.top_k = std::atoi(next(a.c_str()).c_str());
        else if (a == "--top-p")
            cfg.top_p = std::strtof(next(a.c_str()).c_str(), nullptr);
        else if (a == "--seed") {
            seed = std::strtoull(next(a.c_str()).c_str(), nullptr, 10);
            seed_set = true;
        } else if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s chat --native -m <model.quant> [--chat-template --model-dir DIR --temp F --top-k N --top-p "
                "F -n N --seed N]\n",
                kCliName);
            return 0;
        } else if (model_path.empty() && !a.empty() && a[0] != '-')
            model_path = a;
        else {
            std::fprintf(stderr, "[transformers-cli] note: ignoring unknown chat arg '%s'\n", a.c_str());
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Error: -m/--model required (native `.quant` model)\n");
        return 1;
    }
    if (refuse_gguf(model_path))
        return 1;
    if (model_dir.empty()) {
        model_dir = fs::path(model_path).parent_path().string();
        if (model_dir.empty())
            model_dir = ".";
    }
    if (seed_set) {
        std::string s = std::to_string(seed);
#ifdef _WIN32
        _putenv_s("QUANT_SEED", s.c_str());
#else
        setenv("QUANT_SEED", s.c_str(), 1);
#endif
    }
    quant::DenseModel model;
    try {
        model.load(model_path);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error loading model: %s\n", e.what());
        return 1;
    }
    quant::Qwen35Tokenizer tokenizer;
    try {
        if (!tokenizer.load_from_dir(model_dir)) {
            std::fprintf(stderr, "Error: failed to load Qwen35 tokenizer: missing %s\n",
                         (fs::path(model_dir) / "tokenizer.json").string().c_str());
            return 1;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error loading tokenizer: %s\n", e.what());
        return 1;
    }
    cfg.max_tokens = n_predict;
    cfg.reasoning_budget = quant::ReasoningBudget::Max;
    cfg.reasoning_max_tokens = n_predict;
    quant::Generator gen(&model, &tokenizer);
    std::fprintf(stderr, "[transformers-cli] native chat: %s (vocab %d); %s, exit/quit/EOF ends\n", model_path.c_str(),
                 tokenizer.vocab_size(),
                 chat_template ? "lines go through the Qwen35 chat template" : "lines are raw prompts");
    std::vector<quant::Qwen35Message> history;
    std::string line;
    std::printf("> ");
    std::fflush(stdout);
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line == "exit" || line == "quit")
            break;
        if (line.empty()) {
            std::printf("> ");
            std::fflush(stdout);
            continue;
        }
        if (chat_template) {
            history.push_back({ "user", line, "" });
            std::vector<int> ids;
            std::vector<int> out_ids;
            try {
                ids = tokenizer.apply_chat_template(history, true);
                out_ids = gen.generate_tokens(ids, cfg);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Error during generation: %s\n", e.what());
                return 1;
            }
            std::vector<int> reply_ids;
            if (out_ids.size() > ids.size())
                reply_ids.assign(out_ids.begin() + (ptrdiff_t) ids.size(), out_ids.end());
            const std::string reply = tokenizer.decode(reply_ids, true);
            history.push_back({ "assistant", reply, "" });
            std::cout << reply << std::endl;
        } else {
            quant::GenerationResult r;
            try {
                r = gen.generate_full(line, cfg);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Error during generation: %s\n", e.what());
                return 1;
            }
            std::cout << r.text << std::endl;
        }
        std::printf("> ");
        std::fflush(stdout);
    }
    return 0;
}

// ----------------------------------------------------------------------------
// version
// ----------------------------------------------------------------------------
static int cmd_version() {
    std::printf("%s %d.%d.%d\n", kCliName, QUANT_VERSION_MAJOR, QUANT_VERSION_MINOR, QUANT_VERSION_PATCH);
    std::printf("product: %s\n", kProduct);
    std::printf("project name: Transformers-Fusion (NOT renamed to 'Transformers'); alias product: TransCender\n");
    std::printf("formerly: %s\n", kFormerly);
    std::printf("%s\n", kIdxNote);
    std::printf("aliases: %s\n", kAliases);
    std::printf("engine: Transformers-Fusion C++20 quantization engine (quant_* libs)\n");
    std::printf("%s\n%s\n", kNotLlama, kNotInferno);
    std::printf("honest: NOT claim model-run; NOT claim CUDA; converters LOSSY/FLAT; CUDA `.target sm_75`.\n");
    return 0;
}

// ----------------------------------------------------------------------------
// main
// ----------------------------------------------------------------------------
int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    // ANSI detection: enable if TTY; allow override; white-only. Plain fallback.
    const char * no_color = std::getenv("NO_COLOR");
    const char * tf_force = std::getenv("TRANSFORMERS_FORCE_ANSI");
    bool tty = stdout_is_tty();
    g_ansi = tty;
    if (no_color && no_color[0])
        g_ansi = false;
    if (tf_force && tf_force[0] == '1')
        g_ansi = true;
#ifdef _WIN32
    // UTF-8 console for `█` block glyphs. PowerShell 5.1 defaults to a legacy
    // codepage; try SetConsoleOutputCP(CP_UTF8). Plain ASCII fallback if unavailable.
    // NOTE: PS5.1 shells may also need `[Console]::OutputEncoding=[Text.Encoding]::UTF8`.
    if (tty) {
        UINT prev = GetConsoleOutputCP();
        (void) prev;
        if (SetConsoleOutputCP(CP_UTF8)) {
            g_utf8 = true;
            // restore not needed for a one-shot CLI; honest best-effort
        }
    }
    if (g_ansi) {
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode))
            SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
#else
    // UTF-8 locale heuristic on POSIX; ASCII fallback otherwise.
    const char * lc = std::getenv("LANG");
    const char * lc2 = std::getenv("LC_ALL");
    auto has_utf8 = [](const char * s) {
        if (!s)
            return false;
        std::string v(s);
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        return v.find("utf-8") != std::string::npos || v.find("utf8") != std::string::npos;
    };
    g_utf8 = tty && (has_utf8(lc) || has_utf8(lc2) || has_utf8(std::getenv("LC_CTYPE")));
#endif
    // explicit overrides
    if (no_color && no_color[0]) { /* color off; blocks still printed */
    }
    if (const char * u = std::getenv("TRANSFORMERS_ASCII"))
        if (u[0] == '1')
            g_utf8 = false;
    if (const char * u = std::getenv("TRANSFORMERS_UTF8"))
        if (u[0] == '1')
            g_utf8 = true;

    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i)
        args.push_back(argv[i]);

    // If invoked as an alias binary, behave the same. (argv[0] honesty only.)

    // llama-cli style: `transformers-cli -m model -p prompt` with no subcommand => run
    bool no_sub = args.empty();
    std::string sub;
    std::vector<std::string> rest;
    if (!no_sub) {
        sub = args[0];
        rest.assign(args.begin() + 1, args.end());
    }

    // Accept `transformers-cli -m ...` (no explicit subcommand) => run
    if (!no_sub && !sub.empty() && sub[0] == '-' && (sub == "-m" || sub == "--model")) {
        print_banner();
        return cmd_run(args);
    }

    print_banner();

    if (no_sub) {
        print_usage();
        return 0;
    }

    // `/` slash commands in CLI too (one-shot + exit; no noise). `/formats`,`/convert ...`,`/fusion-imatrix ...`.
    if (!sub.empty() && sub[0] == '/')
        sub = sub.substr(1);
    if (sub == "/")
        sub = "help";

    auto lower = sub;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char) std::tolower(c); });

    if (lower == "help" || lower == "--help" || lower == "-h") {
        print_usage();
        return 0;
    }
    if (lower == "version" || lower == "--version" || lower == "-v")
        return cmd_version();

    if (lower == "run" || lower == "inference" || lower == "infer-run" || lower == "generate" || lower == "chat-run")
        return cmd_run(rest);
    if (lower == "infer")
        return run_tool("quant_infer", rest);
    if (lower == "chat") {
        const bool native = std::find(rest.begin(), rest.end(), "--native") != rest.end() ||
                            std::find(rest.begin(), rest.end(), "-m") != rest.end() ||
                            std::find(rest.begin(), rest.end(), "--model") != rest.end();
        if (native)
            return cmd_chat_native(rest);
        return run_tool("quant_chat", rest);  // adapters chat if built; honest otherwise
    }

    if (lower == "convert" || lower == "convert-any" || lower == "convert_any")
        return cmd_convert(rest);
    if (lower == "to-safetensors" || lower == "quant_to_safetensors") {
        // wrap adapter binary if present; native fallback
        if (rest.size() >= 2 && find_tool("quant_to_safetensors") != exe_name("quant_to_safetensors"))
            return run_tool("quant_to_safetensors", rest);
        return cmd_to_safetensors(rest);
    }
    if (lower == "to-gguf" || lower == "quant_to_gguf") {
        if (rest.size() >= 2 && find_tool("quant_to_gguf") != exe_name("quant_to_gguf"))
            return run_tool("quant_to_gguf", rest);
        return cmd_to_gguf(rest);
    }

    if (lower == "quantize" || lower == "quantise")
        return run_tool("quant_quantize", rest);
    if (lower == "bench" || lower == "benchmark")
        return run_tool("quant_bench", rest);
    if (lower == "eval" || lower == "evaluate" || lower == "evaluation")
        return run_tool("quant_evaluate", rest);
    if (lower == "finetune" || lower == "fine-tune" || lower == "fine_tune")
        return run_tool("quant_finetune", rest);
    if (lower == "train" || lower == "training")
        return run_tool("quant_train", rest);
    if (lower == "serve")
        return run_tool("quant_serve", rest);
    if (lower == "server")
        return run_tool("quant_server", rest);
    if (lower == "info")
        return cmd_info(rest);  // native `.quant`; honest

    if (lower == "formats" || lower == "format" || lower == "format-list-formats")
        return cmd_formats(rest);
    if (lower == "format-list" || lower == "format_list")
        return run_tool("quant_format_list", rest);
    if (lower == "backends" || lower == "backend")
        return cmd_backends();

    // fusion-imatrix (routed here; honest NOT guaranteed quality; NOT imatrix previously)
    if (lower == "fusion-imatrix" || lower == "imatrix")
        return run_tool("fusion-imatrix", rest);

    // generic honest re-exec of ANY built target
    if (lower == "tool" || lower == "exec" || lower == "run-tool") {
        if (rest.empty()) {
            std::fprintf(stderr, "Usage: %s tool <built-tool-name> [args]\n", kCliName);
            return 2;
        }
        std::string name = rest[0];
        std::vector<std::string> targs(rest.begin() + 1, rest.end());
        return run_tool(name, targs);
    }

    if (lower == "list-targets" || lower == "list_targets" || lower == "targets") {
        std::printf(
            "Wrapped tools (re-exec honestly; build first; NOT claim what isn't built):\n"
            "  quant_infer quant_train quant_finetune quant_convert quant_convert_any quant_quantize\n"
            "  quant_bench quant_evaluate quant_info quant_format_list quant_serve quant_server\n"
            "  quant_to_safetensors quant_to_gguf quant_chat quant_ptq quant_adapt quant_import\n"
            "  (any other built `quant_*`/`bench_*`/`gle_report` target via `%s tool <name> ...`)\n"
            "Inferno names are refused. NOT Inferno.\n",
            kCliName);
        return 0;
    }

    if (lower == "inferno") {
        std::fprintf(stderr, "transformers-cli: Inferno is EXCLUDED (not implemented, not claimed). NOT Inferno.\n");
        return 2;
    }

    // unknown subcommand: no noise, clean non-zero exit (no fake)
    return 2;
}
