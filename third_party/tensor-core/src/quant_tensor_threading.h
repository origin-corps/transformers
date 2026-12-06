#pragma once

#include "quant_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

QUANT_TENSOR_API void quant_tensor_critical_section_start(void);
QUANT_TENSOR_API void quant_tensor_critical_section_end(void);

#ifdef __cplusplus
}
#endif
