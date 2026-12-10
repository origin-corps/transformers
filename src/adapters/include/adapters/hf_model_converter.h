// ============================================================================
// hf_model_converter.h — HF directory -> model wire file (multi-arch)
// ----------------------------------------------------------------------------
// Translation notice: rewritten in C++20 for Transformers-Fusion from the
// pinned upstream Python conversion logic (pinned commit
// 4f96610ea3b7f35e27e16664dd5f3ece21cde843). Identifiers are Fusion-native;
// only wire-format strings (tensor names, metadata keys, architecture
// names) are kept byte-identical. The shared tensor-name mapping table and
// per-architecture metadata writers follow the pinned conversion/ classes
// and gguf-py tables; see docs/llama-converters-examples-triage.md for the
// per-architecture coverage register (done / partial / deferred).
//
// Scope: single-file or sharded (model.safetensors.index.json) safetensors
// input with F32/F16/BF16 dtypes (plus packed GPTQ/AWQ/bitsandbytes-4bit and
// FP8 checkpoints, dequantized to F32 by the third_party/quant-format-adapters
// input-side adapters selected from config.json quantization_config; see
// docs/hf-quant-adapters.md) and either a tokenizer.json vocab export or
// a SentencePiece tokenizer.model binary (parsed directly: piece/score/type
// triples, added_tokens.json and added_tokens_decoder overrides following
// the pinned sentencepiece vocab builder, emitting tokenizer.ggml.pre,
// tokenizer.ggml.scores and tokenizer.ggml.token_type).
// PyTorch .bin checkpoints and LoRA adapters are tracked follow-ups:
// architectures whose upstream converter requires them fail loudly here
// instead of approximating.
// Every other architecture is a tracked follow-up, never a silently
// half-converted tensor: unmapped tensors fail the conversion unless the
// caller explicitly allows them.
// ============================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace quant {
namespace adapters {

struct HfConversionOptions {
    std::string architecture; // empty = detect from config.json architectures[0] / model_type;
                              // otherwise a wire architecture name (e.g. "llama", "qwen3")
    bool allow_unmapped = false;
    // Eagle3 draft checkpoints only (pinned --target-model-dir): directory
    // of the target model whose config.json supplies vocab_size /
    // num_hidden_layers / hidden_size and whose tokenizer supplies the
    // vocab. Empty for every other architecture.
    std::string target_model_dir;
};

struct HfMappedPair {
    std::string source_name;
    std::string wire_name;
};

struct HfConversionReport {
    bool ok = false;
    std::string architecture;
    // Input-side checkpoint format adapter that dequantized packed weights
    // before the normal pipeline ("gptq", "awq", "bitsandbytes-nf4",
    // "bitsandbytes-fp4", "fp8"), or empty for a plain FP checkpoint.
    // Adapters are input formats only; output wire/native types are the
    // existing Fusion representations (no new format codes).
    std::string quant_adapter;
    std::vector<std::string> errors;
    std::vector<std::string> unmapped_tensors;
    std::vector<std::string> skipped_tensors; // filtered by the pinned class (e.g. gemma lm_head), plus consumed quant sidecars (activation scales)
    std::vector<HfMappedPair> mapped;
};

// Wire architecture names this converter can emit (GGUF general.architecture
// values), in registry order. Detection additionally accepts the pinned HF
// architecture class names (config.json architectures[0]).
std::vector<std::string> hf_supported_wire_architectures();

// Pure name mapping for one HF tensor name under `architecture` (a wire
// architecture name). Returns false when the name has no mapping. This is
// the name-only mapping: per-architecture tensor transforms (permutation,
// fused splits, norm shifts) are applied by convert_hf_dir_to_model_wire.
bool map_hf_tensor_name(const std::string& hf_name, const std::string& architecture,
                        std::string& wire_name);

// Llama q/k row permutation (undo the interleaved RoPE layout):
// reshape(rows, cols) -> (n_head, 2, rows/(2*n_head), cols) with axes 1/2
// swapped, flattened back. `data` is row-major floats with `cols` columns.
bool permute_attention_rows(std::vector<float>& data, uint64_t rows, uint64_t cols, uint64_t n_head);

// Convert a Hugging Face model directory (config.json + model.safetensors
// or sharded safetensors + tokenizer.json) into a model wire file at
// `output_path`.
void convert_hf_dir_to_model_wire(const std::string& input_dir, const std::string& output_path,
                                  const HfConversionOptions& options, HfConversionReport& report);

} // namespace adapters
} // namespace quant
