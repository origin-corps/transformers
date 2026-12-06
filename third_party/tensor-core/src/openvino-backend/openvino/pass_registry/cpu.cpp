#include "pipeline.h"

namespace ov {
namespace frontend {
namespace quant_tensor {
namespace pipeline {

// The CPU plugin runs the device-neutral model as is.
void register_cpu_passes(ov::pass::Manager & manager, const GraphTraits & traits) {
    (void) manager;
    (void) traits;
}

}  // namespace pipeline
}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
