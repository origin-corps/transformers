#include "quant_tensor_backend.h"
#include "cpu-backend-impl.h"

// QUANT_TENSOR internal header

#if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
quant_tensor_backend_buffer_type_t quant_tensor_backend_amx_buffer_type(void);
#endif
