#pragma once

#include <openvino/pass/matcher_pass.hpp>

namespace ov {
namespace frontend {
namespace quant_tensor {
namespace pass {

class FuseArgsortTopK : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::frontend::quant_tensor::pass::FuseArgsortTopK")
    FuseArgsortTopK();
};

}  // namespace pass
}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
