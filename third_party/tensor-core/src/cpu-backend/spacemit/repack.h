#pragma once

#include "quant_tensor_common.h"
#include "quant_tensor.h"

#include <cstddef>
#include <cstdint>

namespace quant_tensor::cpu::riscv64_spacemit {

template <typename BLOC_TYPE, int64_t INTER_SIZE, int64_t NB_COLS>
int repack(quant_tensor_tensor * t, const void * data, size_t data_size);

}  // namespace quant_tensor::cpu::riscv64_spacemit
