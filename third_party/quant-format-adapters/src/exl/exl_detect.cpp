// EXL3 checkpoint detection helpers (see exl3_dequant.cpp for the classic
// trellis dequantizer). Tensor-name detection stays exact; the q4nx/r4nx
// EXL3 variants and the embedding n-gram trellis table are not covered by
// dequant_exl3 and fail loudly in the converter.
#include "quant_format_adapters/hf_quant_adapters.h"

namespace quant_format_adapters {

bool is_exl3_trellis_tensor_name(const std::string& name) {
    const std::string suffix = ".trellis";
    return name.size() >= suffix.size() &&
           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string exl3_adapter_blocker_reason() {
    return "exl3 variant unsupported (q4nx/r4nx trellis layouts and embedding "
           "n-gram tables are not covered; see "
           "third_party/quant-format-adapters/README.md)";
}

} // namespace quant_format_adapters
