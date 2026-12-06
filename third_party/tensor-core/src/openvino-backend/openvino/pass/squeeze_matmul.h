#include "openvino/pass/matcher_pass.hpp"

namespace ov {
namespace frontend {
namespace quant_tensor {
namespace pass {

class SqueezeMatmul : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::quant_tensor::pass::SqueezeMatmul")
    SqueezeMatmul();
};

}  // namespace pass
}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
