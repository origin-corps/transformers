#pragma once

#include "quant_tensor.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef struct quant_tensor_backend_buffer_type * quant_tensor_backend_buffer_type_t;
typedef struct      quant_tensor_backend_buffer * quant_tensor_backend_buffer_t;
typedef struct             quant_tensor_backend * quant_tensor_backend_t;

// Tensor allocator
struct quant_tensor_tallocr {
    quant_tensor_backend_buffer_t buffer;
    void * base;
    size_t alignment;
    size_t offset;
};

QUANT_TENSOR_API struct quant_tensor_tallocr quant_tensor_tallocr_new(quant_tensor_backend_buffer_t buffer);
QUANT_TENSOR_API enum quant_tensor_status    quant_tensor_tallocr_alloc(struct quant_tensor_tallocr * talloc, struct quant_tensor_tensor * tensor);

// Graph allocator
/*
  Example usage:
    quant_tensor_gallocr_t galloc = quant_tensor_gallocr_new(quant_tensor_backend_cpu_buffer_type());

    // optional: create a worst-case graph and reserve the buffers to avoid reallocations
    quant_tensor_gallocr_reserve(galloc, build_graph(max_batch));

    // allocate the graph
    struct quant_tensor_cgraph * graph = build_graph(batch);
    quant_tensor_gallocr_alloc_graph(galloc, graph);

    printf("compute buffer size: %zu bytes\n", quant_tensor_gallocr_get_buffer_size(galloc, 0));

    // evaluate the graph
    quant_tensor_backend_graph_compute(backend, graph);
*/

// special tensor flags for use with the graph allocator:
//   quant_tensor_set_input(): all input tensors are allocated at the beginning of the graph in non-overlapping addresses
//   quant_tensor_set_output(): output tensors are never freed and never overwritten

typedef struct quant_tensor_gallocr * quant_tensor_gallocr_t;

QUANT_TENSOR_API quant_tensor_gallocr_t quant_tensor_gallocr_new(quant_tensor_backend_buffer_type_t buft);
QUANT_TENSOR_API quant_tensor_gallocr_t quant_tensor_gallocr_new_n(quant_tensor_backend_buffer_type_t * bufts, int n_bufs);
QUANT_TENSOR_API void           quant_tensor_gallocr_free(quant_tensor_gallocr_t galloc);

// pre-allocate buffers from a measure graph - does not allocate or modify the graph
// call with a worst-case graph to avoid buffer reallocations
// not strictly required for single buffer usage: quant_tensor_gallocr_alloc_graph will reallocate the buffers automatically if needed
// returns false if the buffer allocation failed
// quant_tensor_gallocr_resrve_n_size writes the buffer sizes per galloc buffer that would be allocated by quant_tensor_gallocr_reserve_n to sizes
QUANT_TENSOR_API bool quant_tensor_gallocr_reserve(quant_tensor_gallocr_t galloc, struct quant_tensor_cgraph * graph);
QUANT_TENSOR_API void quant_tensor_gallocr_reserve_n_size(
    quant_tensor_gallocr_t galloc,
    struct quant_tensor_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
QUANT_TENSOR_API bool quant_tensor_gallocr_reserve_n(
    quant_tensor_gallocr_t galloc,
    struct quant_tensor_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

// automatic reallocation if the topology changes when using a single buffer
// returns false if using multiple buffers and a re-allocation is needed (call quant_tensor_gallocr_reserve_n first to set the node buffers)
QUANT_TENSOR_API bool quant_tensor_gallocr_alloc_graph(quant_tensor_gallocr_t galloc, struct quant_tensor_cgraph * graph);

QUANT_TENSOR_API size_t quant_tensor_gallocr_get_buffer_size(quant_tensor_gallocr_t galloc, int buffer_id);

// Utils
// Create a buffer and allocate all the tensors in a quant_tensor_context

// returns the size of the buffer that would be allocated by quant_tensor_backend_alloc_ctx_tensors_from_buft. returns 0 on failure
QUANT_TENSOR_API size_t                       quant_tensor_backend_alloc_ctx_tensors_from_buft_size(struct quant_tensor_context * ctx, quant_tensor_backend_buffer_type_t buft);
// returns NULL on failure or if all tensors in ctx are already allocated or zero-sized
QUANT_TENSOR_API struct quant_tensor_backend_buffer * quant_tensor_backend_alloc_ctx_tensors_from_buft(struct quant_tensor_context * ctx, quant_tensor_backend_buffer_type_t buft);
QUANT_TENSOR_API struct quant_tensor_backend_buffer * quant_tensor_backend_alloc_ctx_tensors(struct quant_tensor_context * ctx, quant_tensor_backend_t backend);

#ifdef  __cplusplus
}
#endif
