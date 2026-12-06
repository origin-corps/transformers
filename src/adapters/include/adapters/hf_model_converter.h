// ============================================================================
// hf_model_converter.h — HF directory -> model wire file (llama, qwen2)
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream Python conversion logic for the llama and qwen2
// architectures (tensor-name mapping used by the shared tensor-mapping
// table, the llama q/k row permutation, dimension reversal on write, and
// vocab export from tokenizer.json), pinned commit
// 4f96610ea3b7f35e27e16664dd5f3ece21cde843. Identifiers are Fusion-native;
// only wire-format strings (tensor names, metadata keys, architecture
// names) are kept byte-identical. Scope is deliberately whole-file for
// these two architectures only: every other architecture is a tracked
// follow-up (see docs/llama-converters-examples-triage.md), never a
// silently half-converted tensor.
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace adapters {

struct HfConversionOptions {
    std::string architecture; // empty = detect from config.json architectures[0]
    bool allow_unmapped = false;
};

struct HfMappedPair {
    std::string source_name;
    std::string wire_name;
};

struct HfConversionReport {
    bool ok = false;
    std::string architecture;
    std::vector<std::string> errors;
    std::vector<std::string> unmapped_tensors;
    std::vector<HfMappedPair> mapped;
};

// Pure name mapping for one HF tensor name under `architecture`
// ("llama" or "qwen2"). Returns false when the name has no mapping.
bool map_hf_tensor_name(const std::string& hf_name, const std::string& architecture,
                        std::string& wire_name);

// Llama q/k row permutation (undo the interleaved RoPE layout):
// reshape(rows, cols) -> (n_head, 2, rows/(2*n_head), cols) with axes 1/2
// swapped, flattened back. `data` is row-major floats with `cols` columns.
bool permute_attention_rows(std::vector<float>& data, uint64_t rows, uint64_t cols, uint64_t n_head);

// Convert a Hugging Face model directory (config.json + model.safetensors
// + tokenizer.json) into a model wire file at `output_path`.
void convert_hf_dir_to_model_wire(const std::string& input_dir, const std::string& output_path,
                                  const HfConversionOptions& options, HfConversionReport& report);

} // namespace adapters
} // namespace quant
