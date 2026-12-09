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

#include <quant/arch_model.h>
#include <quant/arch_registry.h>

#include <cstdint>
#include <string>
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

// Read a QUA1 file into a FusionFileManifest. Validates magic/version,
// SHA256 trailer (when tagged), config section, and tensor-table vs
// manifest consistency. All failures are named in `error`.
bool load_quant_arch_manifest(const std::string& path,
                              FusionFileManifest& out,
                              std::string* error);

// Factory: .quant path -> loaded arch model (resolves
// general.architecture from the manifest config section).
ArchFactoryResult make_arch_model_from_quant(const std::string& path);

} // namespace quant
