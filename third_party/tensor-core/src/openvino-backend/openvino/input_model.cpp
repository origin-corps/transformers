#include "input_model.h"

#include "decoder.h"

namespace ov {
namespace frontend {
namespace quant_tensor {

InputModel::InputModel(const std::shared_ptr<Quant-tensorDecoder> & gdecoder) : m_decoder(gdecoder) {}

const std::shared_ptr<Quant-tensorDecoder> & InputModel::get_model_decoder() const {
    return m_decoder;
}

}  // namespace quant_tensor
}  // namespace frontend
}  // namespace ov
