// EXL3 checkpoint detection — clean-room, detection only (see README).
// Genuine-attempt record: the pinned exllamav3 reference was studied
// read-only. Its EXL3 loader (.ref/exllamav3/exllamav3/modules/linear.py
// load_exl3) accepts per-linear ".trellis"/".su"/".sv"/".mcg"/".mul1"
// tensors, and every dequant path funnels into the native extension
// (modules/quant/exl3.py _reconstruct_inner -> ext.reconstruct), whose
// implementation is CUDA tensor-core fragment code
// (exllamav3_ext/quant/reconstruct.cu dq_dispatch -> exl3_dq.cuh) with the
// codebook tables embedded beside it. No scalar/CPU reference decode exists
// in the pinned checkout, and transcribing the CUDA fragment layout and
// tables would be copying alternative-project code, which the licence
// verdicts bar (ideas only). EXL3 dequant is therefore a proven blocker
// here: detection is exact, values are never guessed.
#include "quant_format_adapters/hf_quant_adapters.h"

namespace quant_format_adapters {

bool is_exl3_trellis_tensor_name(const std::string& name) {
    const std::string suffix = ".trellis";
    return name.size() >= suffix.size() &&
           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string exl3_adapter_blocker_reason() {
    return "exl3 trellis dequant unsupported: pinned reference decode is CUDA-only "
           "(exl3_dq.cuh/reconstruct.cu, no scalar spec); see "
           "third_party/quant-format-adapters/README.md proven-blocker row";
}

} // namespace quant_format_adapters
