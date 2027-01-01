// ============================================================================
// quant_convert_any.cpp - maximal any->any converter CLI, `.quant` canonical hub
// ============================================================================
// Usage:
//   quant_convert_any --input <in> --output <out> [options]
//
// INPUT  (auto-detected): .quant | .safetensors | .gguf (GGUF v2/v3, Q2_0=42,
//         Q4_0 MTP draft head, PrismML Hadamard un-rotate) | raw FP32/FP16/
//         FP8-E4M3/FP8-E5M2.
// OUTPUT (by extension):  .quant | .safetensors | .gguf
//
// `.quant` is the canonical hub: any->any == any->`.quant` + `.quant`->any.
//   any->.quant, .quant->.quant (re-quant), .quant->safetensors, .quant->gguf,
//   safetensors->gguf, gguf->safetensors (via hub), any->any dispatch.
//
// HONEST LIMITS: `.quant` stores no original shape -> output FLAT [numel];
// output is dequantized FP32 / re-quantized -> LOSSY, NOT bit-exact;
// safetensors<->gguf via hub NOT bit-exact; minimal writers synthesize no model
// metadata; NOT Inferno.
//
// Options:
//   --format <name>   `.quant` block format, canonical name (e.g. Q_32, Q_2,
//                     Q_G_2, Q_4, Q_8; default Q_32 lossless-ish FP32 readback)
//   --bpw <float>     target bits-per-weight for `.quant` output (<=0 = use --format)
//   --block-size <N>  `.quant` block size (default 256)
//   --no-hadamard-unrotate   do NOT un-rotate PrismML Hadamard-folded inputs
//   --hub-tmp <path>  scratch `.quant` path for hub routing
//   --verbose
//   -h/--help
// ============================================================================
#include "adapters/convert_matrix.h"
#include "quant/detail/cli_parse.h"
#include "quant/format_registry.h"
#include "quant/safe_load.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace quant;
using namespace quant::adapters;

// Single source for usage text; honest banners. `argc<2` -> stderr + rc 2;
// `-h/--help` -> stdout + rc 0 (a help request is not an error).
static void print_usage(std::FILE * out) {
    std::fprintf(out,
                 "quant_convert_any - maximal any->any converter, `.quant` canonical hub\n\n"
                 "Usage: quant_convert_any --input <in> --output <out> [options]\n\n"
                 "  INPUT  (auto-detect): .quant | .safetensors | .gguf | raw fp32/fp16/fp8\n"
                 "  OUTPUT (by ext):      .quant | .safetensors | .gguf\n\n"
                 "Options:\n"
                 "  --format <name>   `.quant` block format, canonical e.g. Q_32/Q_2/Q_G_2/Q_4/Q_8 (default Q_32)\n"
                 "  --bpw <float>     target bits-per-weight for `.quant` (<=0 use --format)\n"
                 "  --block-size <N>  `.quant` block size (default 256)\n"
                 "  --no-hadamard-unrotate\n"
                 "  --hub-tmp <path>\n"
                 "  --verbose\n"
                 "  -h/--help\n\n"
                 "HONEST: `.quant` stores no shape -> FLAT output; LOSSY not bit-exact; NOT Inferno.\n");
}

static bool parse_format(const char * name, Format & out) {
    try {
        const FormatDescriptor fd = FormatRegistry::parse_format_name(name);
        for (int id = 0; id < FORMAT_ID_SLOTS; ++id) {
            Format f = static_cast<Format>(id);
            if (!format_is_valid(f))
                continue;
            if (std::string(format_name(f)) == fd.name) {
                out = f;
                return true;
            }
        }
    } catch (const quant::Error &) {
        return false;
    }
    return false;
}

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }

    ConvertOptions opt;
    opt.bridge.format = Format::Q_32;
    opt.bridge.target_bpw = 0.0f;  // use --format verbatim unless --bpw given
    opt.bridge.block_size = 256;
    std::string input, output;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--input") == 0 && i + 1 < argc)
            input = argv[++i];
        else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc)
            output = argv[++i];
        else if (std::strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            Format f;
            if (!parse_format(argv[++i], f)) {
                std::fprintf(stderr, "Error: unknown format '%s'\n", argv[i]);
                return 1;
            }
            opt.bridge.format = f;
            opt.bridge.target_bpw = format_bpw(f);
        } else if (std::strcmp(argv[i], "--bpw") == 0 && i + 1 < argc) {
            float v = quant::cli_parse::parse_float("--bpw", argv[++i]);
            if (!(v >= 0.0f) || v > 32.0f) {
                std::fprintf(stderr, "Error: --bpw needs 0..32\n");
                return 2;
            }
            opt.bridge.target_bpw = v;
        } else if (std::strcmp(argv[i], "--block-size") == 0 && i + 1 < argc) {
            int bs = quant::cli_parse::parse_int("--block-size", argv[++i]);
            if (bs < 1 || bs > (1 << 20)) {
                std::fprintf(stderr, "Error: --block-size needs 1..1048576\n");
                return 2;
            }
            opt.bridge.block_size = bs;
        } else if (std::strcmp(argv[i], "--no-hadamard-unrotate") == 0)
            opt.hadamard_unrotate = false;
        else if (std::strcmp(argv[i], "--hub-tmp") == 0 && i + 1 < argc)
            opt.hub_tmp_path = argv[++i];
        else if (std::strcmp(argv[i], "--verbose") == 0) {
            opt.verbose = true;
            opt.bridge.verbose = true;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(stdout);
            return 0;
        }
    }

    if (input.empty() || output.empty()) {
        std::fprintf(stderr, "Error: --input and --output required.\n");
        return 1;
    }

    ConvertFormat in_fmt = detect_input_format(input);
    ConvertFormat out_fmt = detect_output_format(output);
    std::fprintf(stdout, "quant_convert_any: input=%s (%s) output=%s (%s)\n", input.c_str(),
                 convert_format_name(in_fmt), output.c_str(), convert_format_name(out_fmt));

    bool ok = convert_any_to_any(input, output, opt);
    if (!ok) {
        std::fprintf(stderr, "Error: conversion failed (unknown format or read/write error): %s -> %s\n", input.c_str(),
                     output.c_str());
        return 1;
    }
    std::fprintf(stdout, "Success: %s -> %s (`.quant` hub; FLAT [numel]; LOSSY not bit-exact)\n", input.c_str(),
                 output.c_str());
    return 0;
}
