#pragma once

// arch_registry.h - registry + factory over the QuantArch catalog (W0).
//
// Change notice: new Fusion registry for the pinned upstream
// architecture wave (pin 4f96610ea3b7f35e27e16664dd5f3ece21cde843).
// Changed: catalog mechanism completed honestly - implemented archs
// resolve to concrete models; every other catalog entry resolves to an
// explicit Unsupported result carrying its target wave and test tag
// (no placeholder implementations). GGUF wire strings unchanged.

#include <quant/arch_catalog.h>
#include <quant/arch_model.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace quant {

enum class ArchStatus : int32_t {
    kImplemented = 0, // concrete model + builder in this slice, mock-verified
    kPending,         // catalogued, builder lands in a later wave
    kExcludedUpstreamTest, // upstream arch test skips this arch (see note)
    kNoImplementation,     // enum-only slot upstream (no builder exists)
    kUnknownSentinel,
};

struct ArchRegistryEntry {
    QuantArch arch = QuantArch::Unknown;
    const char* wire_name = "unknown"; // GGUF general.architecture value
    int32_t wave = 3;                  // target implementation wave
    ArchStatus status = ArchStatus::kPending;
    const char* test_tag = "pending-mock";
    const char* note = "";
};

const ArchRegistryEntry& arch_registry_entry(QuantArch arch);
bool arch_is_implemented(QuantArch arch);
std::optional<QuantArch> arch_from_wire_name(const std::string& wire);
const char* arch_wire_name(QuantArch arch);

// count of catalog entries with the given status (186 total incl. sentinel)
int arch_status_count(ArchStatus status);

struct ArchFactoryResult {
    std::unique_ptr<FusionArchModelBase> model;
    std::string error; // set when model is null (unsupported/invalid/load failure)
    const ArchRegistryEntry* entry = nullptr;
};

// Create + load a model. Unimplemented archs return an honest
// Unsupported error (wave/test-tag included); never a fake model.
ArchFactoryResult make_arch_model(QuantArch arch, const FusionFileManifest& manifest);

// Parse in-memory GGUF-shaped bytes, resolve wire arch, create + load.
ArchFactoryResult make_arch_model_from_bytes(const std::vector<uint8_t>& bytes);

} // namespace quant
