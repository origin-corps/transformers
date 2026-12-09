#pragma once

// quant_arch_load.h - native .quant (QUA1) load path for arch models.
//
// Change notice: new Fusion-native slice. The core model path loads
// arch models from native .quant containers directly; GGUF remains only
// in adapters/third_party bridge code. This header provides the
// FusionFileManifest equivalent for .quant files:
//
//   QuantHeader ("QUA1", version 1) || config section || format table ||
//   tensor table || block payloads [|| SHA256 trailer]
//
// Two manifest carriers are supported, dispatched by header flags:
//   1. QMN1 config section (this slice's writer): kv metadata +
//      tensor dims + native ArchElemType codes serialized from
//      FusionFileManifest.
//   2. QW01 wire section (QUANT_FLAG_WIRE_SECTION, converter output
//      per adapters/quant_wire.h FORMAT DECISION): authoritative
//      ModelWire metadata + wire-order dims + wire type codes,
//      converted to a FusionFileManifest here (dims reversed to
//      Fusion order, values mapped to FusionKvValue kinds).
// Bare bridge files with neither section (config_size=0, no wire
// flag) fail loudly by name - the arch loader needs dims/metadata
// those containers do not store.
//
// Tensor payloads in .quant are block-coded data; this slice validates
// the container structure and cross-checks the tensor table against
// the manifest (names, block ranges, native format bytes). Execution
// typing comes from the manifest, exactly as on the GGUF-wire path, so
// a model loaded either way executes identically.

#include <quant/arch_executor.h>
#include <quant/arch_model.h>
#include <quant/arch_registry.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace quant {

// Serialize a manifest into the QMN1 config-section blob (LE,
// bounds-checked on read). Returns false with a named error on
// unserializable input (overlong names/keys).
bool quant_manifest_serialize(const FusionFileManifest& manifest,
                              std::vector<uint8_t>& out,
                              std::string* error);

// Parse a QMN1 config blob. Loud named errors on bad magic/version,
// truncation, or out-of-range kind/type codes.
bool quant_manifest_deserialize(const uint8_t* data, size_t size,
                                FusionFileManifest& out,
                                std::string* error);

// Write a complete QUA1 file: header (version 1) + QMN1 config +
// format/tensor tables + one structural block per tensor. Block
// payloads are empty structural blocks (num_weights=cb=idx=0):
// manifests carry no tensor data by design (same as the GGUF mock
// path); execution data arrives via executor named inputs.
bool write_quant_arch_file(const FusionFileManifest& manifest,
                           const std::string& path,
                           std::string* error);

// Payload-carrying variant: tensors named in `f32_payloads` (F32 or
// untyped manifest entries, buffer size == element count) are written
// as real Q_32 blocks readable by load_quant_arch_file; all other
// tensors keep structural empty blocks and fail loudly by name on
// payload load. Named loud failures: unknown tensor name, size
// mismatch, payload for a non-F32/I32 manifest type.
bool write_quant_arch_file(const FusionFileManifest& manifest,
                           const std::unordered_map<std::string, std::vector<float>>& f32_payloads,
                           const std::string& path,
                           std::string* error);

// Read a QUA1 file into a FusionFileManifest. Validates magic/version,
// SHA256 trailer (when tagged), config section, and tensor-table vs
// manifest consistency. All failures are named in `error`.
bool load_quant_arch_manifest(const std::string& path,
                              FusionFileManifest& out,
                              std::string* error);

// In-memory variant of load_quant_arch_manifest (QMN1 config blob or QW01
// wire section, dispatched by header flags). No tensor-table cross-check
// (same trust level as the GGUF mock-bytes path).
bool load_quant_arch_manifest_from_bytes(const std::vector<uint8_t>& bytes,
                                         FusionFileManifest& out,
                                         std::string* error);

// Factory: in-memory QUA1 bytes -> loaded arch model.
ArchFactoryResult make_arch_model_from_quant_bytes(const std::vector<uint8_t>& bytes);

// Factory: .quant path -> loaded arch model (resolves
// general.architecture from the manifest config section).
ArchFactoryResult make_arch_model_from_quant(const std::string& path);

// ---- QW01 payload consumption (dequantize-on-load) ----
//
// Converter .quant files carry raw wire tensor payloads in the QW01
// section. load_quant_arch_file dequantizes them (wire_dequant,
// quant/wire_dequant.h) into owning F32/I32 buffers so a
// converter-written file decodes end-to-end with no external weight
// injection: build the model (make_arch_model_from_quant), build its
// graph, feed quant_arch_payload_inputs() plus runtime inputs
// (tokens/positions). Manifest tensor types in a payload load are
// the decoded types (F32 for every float/quant code, I32 for code
// 26), matching the server GGUF glue precedent.
//
// Supported payload codes: every live layout in the pinned
// wire_dequant table (0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1,
// 8 Q8_0, 9 Q8_1, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K,
// 15 Q8_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 19 IQ1_S, 20 IQ4_NL,
// 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 24 I8, 25 I16, 26 I32, 27 I64,
// 28 F64, 29 IQ1_M, 30 BF16, 34 TQ1_0, 35 TQ2_0, 39 MXFP4,
// 40 NVFP4, 41 Q1_0, 42 Q2_0, 43 F8_E4M3), each numerically verified
// with hand-encoded block fixtures in test_quant_arch_load.
// Removed codes (4,5,31,32,33,36,37,38) and unknown codes fail
// loudly by name. QMN1 payload loads read Q_32 blocks written by
// write_quant_arch_file's payload overload; structural (empty)
// blocks fail loudly by tensor name. I32-typed QMN1 tensors have no
// payload path (loud by name).
struct QuantArchPayloads {
    FusionFileManifest manifest; // decoded tensor types (F32/I32)
    std::unordered_map<std::string, std::vector<float>> f32_tensors;
    std::unordered_map<std::string, std::vector<int32_t>> i32_tensors;
};

bool load_quant_arch_file(const std::string& path, QuantArchPayloads& out,
                          std::string* error);

// Executor named-input views over payload buffers (buffers owned by
// `payloads`, which must outlive the run).
std::unordered_map<std::string, FusionExecutorInput> quant_arch_payload_inputs(
    const QuantArchPayloads& payloads);

// ---- Universal .quant adapter (ONE entry surface) ----
//
// classify_quant_file sniffs QUA1 magic + header flags + config-section
// magic without loading, so ANY .quant file routes to exactly one
// consumer class:
//   kQmn1Manifest  QMN1 config (this slice's writer; manifest-only or
//                  Q_32 payload blocks)          -> arch factory
//   kQw01Wire      QUANT_FLAG_WIRE_SECTION       -> arch factory (payload)
//   kFqm1Envelope  config "FQM1" + JSON           -> arch factory (manifest
//                  derived; tensor payloads via QuantReader Q_32 blocks)
//   kMtmdq1        config "MTMDQ1\0\0"           -> mtmd loader (mmproj)
//   kHqnt1         config "HQNT..."              -> mtmd loader (audio)
//   kBareFlat      config_size=0, no wire section -> loud by name
//   kUnknown       not QUA1 / unreadable          -> loud by name
//   kInvalid       corrupt header/tables          -> loud by name
enum class QuantFileClass : int32_t {
    kUnknown = 0,
    kInvalid,
    kBareFlat,
    kQmn1Manifest,
    kQw01Wire,
    kFqm1Envelope,
    kMtmdq1,
    kHqnt1,
};

const char* quant_file_class_name(QuantFileClass cls);

QuantFileClass classify_quant_file(const std::string& path);

// ONE entry surface: loads ANY .quant file and routes it. Text archs
// (QMN1/QW01/FQM1) open through the arch factory with decoded F32/I32
// payloads filled; mmproj classes (MTMDQ1/HQNT1) are classified and
// named for the mtmd loader (this core surface never fakes a vision/
// audio model: `error` names the mtmd consumer and `cls` carries the
// class). Bare/unknown/invalid files fail loudly by name.
struct QuantUniversalLoad {
    QuantFileClass cls = QuantFileClass::kUnknown;
    QuantArchPayloads payloads; // valid for text-arch classes on success
};

bool load_quant_universal(const std::string& path, QuantUniversalLoad& out,
                          std::string* error);
ArchFactoryResult make_arch_model_from_quant_universal(const std::string& path,
                                                       QuantUniversalLoad* load_out = nullptr);

} // namespace quant
