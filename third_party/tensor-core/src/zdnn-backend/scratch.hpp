#ifndef QUANT_TENSOR_ZDNN_SCRATCH_HPP
#define QUANT_TENSOR_ZDNN_SCRATCH_HPP

#include "quant_tensor.h"

#include <cstddef>
#include <vector>

// 4K aligned host buffers that are cached for reuse, see quant_tensor_cuda_pool_leg
struct quant_tensor_zdnn_pool {
    struct buffer {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    std::vector<buffer> cached;

    ~quant_tensor_zdnn_pool();

    void * alloc(size_t size, size_t * actual_size);
    void   free(void * ptr, size_t size);
};

// a buffer of the pool that goes back to it at the end of its scope, see quant_tensor_cuda_pool_alloc
template <typename T>
struct quant_tensor_zdnn_pool_alloc {
    quant_tensor_zdnn_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    quant_tensor_zdnn_pool_alloc() = default;

    quant_tensor_zdnn_pool_alloc(quant_tensor_zdnn_pool & pool, size_t size) {
        alloc(pool, size);
    }

    ~quant_tensor_zdnn_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(quant_tensor_zdnn_pool & pool, size_t size) {
        QUANT_TENSOR_ASSERT(ptr == nullptr);
        this->pool = &pool;
        ptr = (T *) pool.alloc(size * sizeof(T), &actual_size);
        return ptr;
    }

    T * get() {
        return ptr;
    }

    quant_tensor_zdnn_pool_alloc(const quant_tensor_zdnn_pool_alloc &) = delete;
    quant_tensor_zdnn_pool_alloc(quant_tensor_zdnn_pool_alloc &&) = delete;
    quant_tensor_zdnn_pool_alloc & operator=(const quant_tensor_zdnn_pool_alloc &) = delete;
    quant_tensor_zdnn_pool_alloc & operator=(quant_tensor_zdnn_pool_alloc &&) = delete;
};

#endif  // QUANT_TENSOR_ZDNN_SCRATCH_HPP
