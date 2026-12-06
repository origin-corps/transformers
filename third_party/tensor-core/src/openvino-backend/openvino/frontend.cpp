#include "frontend.h"

#include "input_model.h"
#include "op_table.h"
#include "translate_session.h"
#include <openvino/core/type.hpp>

namespace ov {
namespace frontend {
namespace quant_tensor {

FrontEnd::FrontEnd() {}

std::shared_ptr<Model> FrontEnd::convert(const InputModel::Ptr & model, bool naive) {
    auto quant_tensor_model = ov::as_type_ptr<quant_tensor::InputModel>(model);
    FRONT_END_GENERAL_CHECK(quant_tensor_model, "Invalid input model");
    std::shared_ptr<Model> converted_model;
    const auto & supported_ops = get_supported_ops();
    {
        TranslateSession translate_session(model, supported_ops, naive);
        converted_model = translate_session.get_converted_model();
    }
    return converted_model;
}

}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
