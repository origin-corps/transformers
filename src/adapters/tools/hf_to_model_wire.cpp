// ============================================================================
// hf_to_model_wire.cpp — CLI: HF model directory -> model wire file
// ----------------------------------------------------------------------------
// Translation notice: Fusion-native CLI front-end for the C++20 converter in
// hf_model_converter.cpp (itself translated from the pinned upstream Python
// conversion logic, pinned commit 4f96610). Supported wire architectures
// are listed by hf_supported_wire_architectures(); everything else fails
// with a tracked-follow-up message.
// ============================================================================

#include "adapters/hf_model_converter.h"
#include "quant/safe_load.h"

#include <cstdio>
#include <string>

int main(int argc, char ** argv) {
    quant::safe_load::harden_process_search_path();
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: hf_to_model_wire <hf-dir> <output-file> [--arch <wire-arch>] [--allow-unmapped] "
                     "[--target-model-dir <dir>]\n");
        std::fprintf(stderr, "wire architectures:");
        for (const std::string & arch : quant::adapters::hf_supported_wire_architectures()) {
            std::fprintf(stderr, " %s", arch.c_str());
        }
        std::fprintf(stderr, "\n");
        return 2;
    }
    quant::adapters::HfConversionOptions options;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--allow-unmapped") {
            options.allow_unmapped = true;
        } else if (arg == "--arch" && i + 1 < argc) {
            options.architecture = argv[++i];
        } else if (arg == "--target-model-dir" && i + 1 < argc) {
            options.target_model_dir = argv[++i];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    quant::adapters::HfConversionReport report;
    quant::adapters::convert_hf_dir_to_model_wire(argv[1], argv[2], options, report);
    for (const auto & pair : report.mapped) {
        std::printf("mapped %s -> %s\n", pair.source_name.c_str(), pair.wire_name.c_str());
    }
    for (const std::string & name : report.unmapped_tensors) {
        std::printf("unmapped %s\n", name.c_str());
    }
    for (const std::string & name : report.skipped_tensors) {
        std::printf("skipped %s\n", name.c_str());
    }
    for (const std::string & error : report.errors) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
    }
    if (!report.ok)
        return 1;
    std::printf("wrote %s (arch=%s, %zu tensors)\n", argv[2], report.architecture.c_str(), report.mapped.size());
    return 0;
}
