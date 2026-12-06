#pragma once

#include "decoder.h"

#include <openvino/frontend/input_model.hpp>

namespace ov {
namespace frontend {
namespace quant_tensor {

class FrontEnd;
class Quant-tensorDecoder;
using ov::frontend::quant_tensor::Quant-tensorDecoder;

class InputModel : public ov::frontend::InputModel {
    friend class ::ov::frontend::quant_tensor::FrontEnd;

public:
    explicit InputModel(const std::shared_ptr<Quant-tensorDecoder> & gdecoder);

    const std::shared_ptr<Quant-tensorDecoder> & get_model_decoder() const;

private:
    std::shared_ptr<Quant-tensorDecoder> m_decoder;
};

}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
