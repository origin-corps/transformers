// Note: this description is outdated
//
// An interface allowing to compute quant_tensor_cgraph with Metal
//
// This is a fully functional interface that extends quant_tensor with GPU support for Apple devices.
// A similar interface can be created for other GPU backends (e.g. Vulkan, CUDA, etc.)
//
// How it works?
//
// As long as your program can create and evaluate a quant_tensor_cgraph on the CPU, you can use this
// interface to evaluate the same graph on the GPU. Instead of using quant_tensor_graph_compute(), you
// use quant_tensor_metal_graph_compute() (or quant_tensor_vulkan_graph_compute(), etc.)
//
// You only need to make sure that all memory buffers that you used during the graph creation
// are mapped to the device memory with the quant_tensor_metal_add_buffer() function. This mapping is
// used during the graph evaluation to determine the arguments of the compute kernels.
//
// Synchronization between device and host memory (for example for input and output tensors)
// is done with the quant_tensor_metal_set_tensor() and quant_tensor_metal_get_tensor() functions.
//

#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#include <stddef.h>
#include <stdbool.h>

struct quant_tensor_tensor;
struct quant_tensor_cgraph;

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
// user-code should use only these functions
//

// QT-TRACKED-REFACTOR: remove in the future
QUANT_TENSOR_BACKEND_API quant_tensor_backend_t quant_tensor_backend_metal_init(void);

QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_is_metal(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API void quant_tensor_backend_metal_set_abort_callback(quant_tensor_backend_t backend, quant_tensor_abort_callback abort_callback, void * user_data);

// helper to check if the device supports a specific family
// ideally, the user code should be doing these checks
// ref: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
QUANT_TENSOR_BACKEND_API bool quant_tensor_backend_metal_supports_family(quant_tensor_backend_t backend, int family);

// capture all command buffers committed the next time `quant_tensor_backend_graph_compute` is called
QUANT_TENSOR_BACKEND_API void quant_tensor_backend_metal_capture_next_compute(quant_tensor_backend_t backend);

QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_metal_reg(void);

#ifdef __cplusplus
}
#endif
