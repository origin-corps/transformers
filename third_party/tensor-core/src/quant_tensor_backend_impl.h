#pragma once

// quant-tensor-backend internal header

#include "quant_tensor_backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    #define QUANT_TENSOR_BACKEND_API_VERSION 3

    //
    // Backend buffer type
    //

    struct quant_tensor_backend_buffer_type_i {
        const char *          (*get_name)        (quant_tensor_backend_buffer_type_t buft);
        // allocate a buffer of this type
        quant_tensor_backend_buffer_t (*alloc_buffer)    (quant_tensor_backend_buffer_type_t buft, size_t size);
        // (optional) allocate tensors from a list into a buffer of this type (defaults to alloc_buffer + linear allocator)
        quant_tensor_backend_buffer_t (*alloc_buffer_n)  (quant_tensor_backend_buffer_type_t buft, struct quant_tensor_tensor ** tensors, int n_tensors);
        // tensor alignment
        size_t                (*get_alignment)   (quant_tensor_backend_buffer_type_t buft);
        // (optional) max buffer size that can be allocated (defaults to SIZE_MAX)
        size_t                (*get_max_size)    (quant_tensor_backend_buffer_type_t buft);
        // (optional) data size needed to allocate the tensor, including padding (defaults to quant_tensor_nbytes)
        size_t                (*get_alloc_size)  (quant_tensor_backend_buffer_type_t buft, const struct quant_tensor_tensor * tensor);
        // (optional) total data size needed to allocate the given tensors, including padding and splitting (defaults to per-tensor get_alloc_size)
        size_t                (*get_alloc_size_n)(quant_tensor_backend_buffer_type_t buft, struct quant_tensor_tensor ** tensors, int n_tensors);
        // (optional) check if tensor data is in host memory and uses standard quant_tensor tensor layout (defaults to false)
        bool                  (*is_host)         (quant_tensor_backend_buffer_type_t buft);
    };

    struct quant_tensor_backend_buffer_type {
        struct quant_tensor_backend_buffer_type_i  iface;
        quant_tensor_backend_dev_t device;
        void * context;
    };

    // [TAG_ALLOC_SIZE_EXPAND]
    // returns true for ops that may require additional memory for fleeting data on some backends,
    // i.e. the backend buffer type's get_alloc_size may return more than quant_tensor_nbytes for the output tensor
    QUANT_TENSOR_API bool quant_tensor_op_alloc_size_may_expand(enum quant_tensor_op op);

    //
    // Backend buffer
    //

    // QT-TRACKED-REFACTOR: remove `set_tensor`, `get_tensor`, `set_tensor_2d`, `get_tensor_2d` and `cpy_tensor` from the buffer interface
    //       they are superseded by the `set_tensor_n`, `get_tensor_n`, `cpy_tensor_n` interface
    //       ref: https://github.com/quant-tensor-org/llama.cpp/pull/30881#discussion_r4400299490
    struct quant_tensor_backend_buffer_i {
        // (optional) free the buffer
        void         (*free_buffer)  (quant_tensor_backend_buffer_t buffer);
        // base address of the buffer
        void *       (*get_base)     (quant_tensor_backend_buffer_t buffer);
        // (optional) initialize a tensor in the buffer (eg. add tensor extras)
        enum quant_tensor_status (*init_tensor)(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor);
        // (optional) fill tensor data with a value, quant_tensor_backend_tensor_memset falls back to set_tensor
        void         (*memset_tensor)(quant_tensor_backend_buffer_t buffer,       struct quant_tensor_tensor * tensor,     uint8_t value, size_t offset, size_t size);
        // tensor data access
        void         (*set_tensor)   (quant_tensor_backend_buffer_t buffer,       struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
        void         (*get_tensor)   (quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size);
        // (optional) 2d data copies
        void         (*set_tensor_2d)(quant_tensor_backend_buffer_t buffer,       struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void         (*get_tensor_2d)(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

        // (optional) tensor copy: dst is in the buffer, src may be in any buffer, including buffers from a different backend (return false if not supported)
        bool         (*cpy_tensor)   (quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);
        // clear the entire buffer
        void         (*clear)        (quant_tensor_backend_buffer_t buffer, uint8_t value);
        // (optional) reset any internal state due to tensor initialization, such as tensor extras
        void         (*reset)        (quant_tensor_backend_buffer_t buffer);
        // (optional) batched tensor data copies
        void         (*set_tensor_n) (quant_tensor_backend_buffer_t buffer,       struct quant_tensor_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
        void         (*get_tensor_n) (quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
        // (optional) batched tensor copies: returns true if all copies were performed, false if unsupported and no copies were performed
        bool         (*cpy_tensor_n) (quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * const * srcs, struct quant_tensor_tensor * const * dsts, size_t n_tensors);
    };

    struct quant_tensor_backend_buffer {
        struct quant_tensor_backend_buffer_i  iface;
        quant_tensor_backend_buffer_type_t    buft;
        void * context;
        size_t size;
        enum quant_tensor_backend_buffer_usage usage;
    };

    QUANT_TENSOR_API quant_tensor_backend_buffer_t quant_tensor_backend_buffer_init(
                   quant_tensor_backend_buffer_type_t buft,
            struct quant_tensor_backend_buffer_i      iface,
                   void *                     context,
                   size_t                     size);

    // do not use directly, use quant_tensor_backend_tensor_copy instead
    QUANT_TENSOR_API bool quant_tensor_backend_buffer_copy_tensor(const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);

    // multi-buffer
    // buffer that contains a collection of buffers
    QUANT_TENSOR_API quant_tensor_backend_buffer_t quant_tensor_backend_multi_buffer_alloc_buffer(quant_tensor_backend_buffer_t * buffers, size_t n_buffers);
    QUANT_TENSOR_API bool                  quant_tensor_backend_buffer_is_multi_buffer(quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API void                  quant_tensor_backend_multi_buffer_set_usage(quant_tensor_backend_buffer_t buffer, enum quant_tensor_backend_buffer_usage usage);
    QUANT_TENSOR_API void                  quant_tensor_backend_meta_buffer_set_usage (quant_tensor_backend_buffer_t buffer, enum quant_tensor_backend_buffer_usage usage);

    //
    // Backend (meta)
    //

    QUANT_TENSOR_API bool quant_tensor_backend_is_meta       (quant_tensor_backend_t backend);
    QUANT_TENSOR_API bool quant_tensor_backend_buffer_is_meta(quant_tensor_backend_buffer_t buf);
    QUANT_TENSOR_API bool quant_tensor_backend_buft_is_meta  (quant_tensor_backend_buffer_type_t buft);

    QUANT_TENSOR_API size_t         quant_tensor_backend_meta_n_backends    (quant_tensor_backend_t meta_backend);
    QUANT_TENSOR_API quant_tensor_backend_t quant_tensor_backend_meta_simple_backend(quant_tensor_backend_t meta_backend, size_t index);

    //
    // Backend (stream)
    //

    // passed to graph_optimize so the backend can add allocation dependencies:
    // if the backend executes parts of the graph out of order (e.g. on concurrent streams),
    // it must keep the affected tensors allocated until a node where execution is known to have joined
    struct quant_tensor_backend_graph_optimize_params {
        // keep `tensor` allocated at least until `until` (a node of the same graph) has been computed
        // can be called multiple times for the same tensor: the longest lifetime applies
        void (*add_alloc_dep)(void * user_data, struct quant_tensor_tensor * tensor, struct quant_tensor_tensor * until);

        // reserve `nbytes` of memory in the compute buffer of the backend, e.g. for data that several nodes share
        // the memory is reserved from before `first` is computed until `last` has been computed: outside of that range the
        // allocator can give it to other tensors, so its contents do not carry over between evaluations of the graph
        // `first` and `last` are nodes of the same graph, and `last` must not come before `first` in the optimized graph
        // returns a 1-d QUANT_TENSOR_TYPE_I8 tensor that is not a node of the graph, its data is set when the graph is allocated
        // the backend can keep references to the tensor itself until the scheduler splits the next graph
        struct quant_tensor_tensor * (*add_scratch)(void * user_data, size_t nbytes, struct quant_tensor_tensor * first, struct quant_tensor_tensor * last);

        void * user_data;
    };

    struct quant_tensor_backend_i {
        const char * (*get_name)(quant_tensor_backend_t backend);

        void (*free)(quant_tensor_backend_t backend);

        // (optional) asynchronous tensor data access
        void (*set_tensor_async)   (quant_tensor_backend_t backend,       struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
        void (*get_tensor_async)   (quant_tensor_backend_t backend, const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size);
        void (*set_tensor_2d_async)(quant_tensor_backend_t backend,       struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void (*get_tensor_2d_async)(quant_tensor_backend_t backend, const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        bool (*cpy_tensor_async)(quant_tensor_backend_t backend_src, quant_tensor_backend_t backend_dst, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);

        // (optional) complete all pending operations (required if the backend supports async operations)
        void (*synchronize)(quant_tensor_backend_t backend);

        // (optional) graph plans (not used currently)
        // compute graph with a plan
        quant_tensor_backend_graph_plan_t (*graph_plan_create) (quant_tensor_backend_t backend, const struct quant_tensor_cgraph * cgraph);
        void                      (*graph_plan_free)   (quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan);
        // update the plan with a new graph - this should be faster than creating a new plan when the graph has the same topology
        void                      (*graph_plan_update) (quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan, const struct quant_tensor_cgraph * cgraph);
        // compute the graph with the plan
        enum quant_tensor_status          (*graph_plan_compute)(quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan);

        // compute graph (always async if supported by the backend)
        enum quant_tensor_status          (*graph_compute)     (quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph);

        // (optional) event synchronization
        // record an event on this stream
        void (*event_record)(quant_tensor_backend_t backend, quant_tensor_backend_event_t event);
        // wait for an event on on a different stream
        void (*event_wait)  (quant_tensor_backend_t backend, quant_tensor_backend_event_t event);

        // (optional) sort/optimize the nodes in the graph
        void                      (*graph_optimize)    (quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph, struct quant_tensor_backend_graph_optimize_params * params);
    };

    struct quant_tensor_backend {
        quant_tensor_guid_t guid;
        struct quant_tensor_backend_i iface;
        quant_tensor_backend_dev_t device;
        void * context;
    };

    struct quant_tensor_backend_event {
        struct quant_tensor_backend_device * device;
        void * context;
    };

    //
    // Backend device
    //

    // Note: if additional properties are needed, we should add a struct with all of them
    //       the current functions to obtain the properties can remain, since they are more convenient for often used properties
    struct quant_tensor_backend_device_i {
        // device name: short identifier for this device, such as "CPU" or "CUDA0"
        const char * (*get_name)(quant_tensor_backend_dev_t dev);

        // device description: short informative description of the device, could be the model name
        const char * (*get_description)(quant_tensor_backend_dev_t dev);

        // device memory in bytes: 0 bytes to indicate no memory to report
        void         (*get_memory)(quant_tensor_backend_dev_t dev, size_t * free, size_t * total);

        // device type
        enum quant_tensor_backend_dev_type (*get_type)(quant_tensor_backend_dev_t dev);

        // device properties
        void (*get_props)(quant_tensor_backend_dev_t dev, struct quant_tensor_backend_dev_props * props);

        // backend (stream) initialization
        quant_tensor_backend_t (*init_backend)(quant_tensor_backend_dev_t dev, const char * params);

        // preferred buffer type
        quant_tensor_backend_buffer_type_t (*get_buffer_type)(quant_tensor_backend_dev_t dev);

        // (optional) host buffer type (in system memory, typically this is a pinned memory buffer for faster transfers between host and device)
        quant_tensor_backend_buffer_type_t (*get_host_buffer_type)(quant_tensor_backend_dev_t dev);

        // (optional) buffer from pointer: create a buffer from a host pointer (useful for memory mapped models and importing data from other libraries)
        quant_tensor_backend_buffer_t (*buffer_from_host_ptr)(quant_tensor_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size);

        // check if the backend can compute an operation
        bool (*supports_op)(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op);

        // check if the backend can use tensors allocated in a buffer type
        bool (*supports_buft)(quant_tensor_backend_dev_t dev, quant_tensor_backend_buffer_type_t buft);

        // (optional) check if the backend wants to run an operation, even if the weights are allocated in an incompatible buffer
        // these should be expensive operations that may benefit from running on this backend instead of the CPU backend
        bool (*offload_op)(quant_tensor_backend_dev_t dev, const struct quant_tensor_tensor * op);

        // (optional) event synchronization
        quant_tensor_backend_event_t (*event_new)         (quant_tensor_backend_dev_t dev);
        void                 (*event_free)        (quant_tensor_backend_dev_t dev, quant_tensor_backend_event_t event);
        void                 (*event_synchronize) (quant_tensor_backend_dev_t dev, quant_tensor_backend_event_t event);
    };

    struct quant_tensor_backend_device {
        struct quant_tensor_backend_device_i iface;
        quant_tensor_backend_reg_t reg;
        void * context;
    };

    //
    // Backend (reg)
    //

    struct quant_tensor_backend_reg_i {
        const char * (*get_name)(quant_tensor_backend_reg_t reg);

        // enumerate available devices
        size_t             (*get_device_count)(quant_tensor_backend_reg_t reg);
        quant_tensor_backend_dev_t (*get_device)(quant_tensor_backend_reg_t reg, size_t index);

        // (optional) get a pointer to a function in the backend
        // backends can add custom functions that are not part of the standard quant-tensor-backend interface
        void * (*get_proc_address)(quant_tensor_backend_reg_t reg, const char * name);
    };

    struct quant_tensor_backend_reg {
        int api_version; // initialize to QUANT_TENSOR_BACKEND_API_VERSION
        struct quant_tensor_backend_reg_i iface;
        void * context;
    };

    // Add backend dynamic loading support to the backend

    // Initialize the backend
    typedef quant_tensor_backend_reg_t (*quant_tensor_backend_init_t)(void);
    // Optional: obtain a score for the backend based on the system configuration
    // Higher scores are preferred, 0 means the backend is not supported in the current system
    typedef int                (*quant_tensor_backend_score_t)(void);

#ifdef QUANT_TENSOR_BACKEND_DL
#    ifdef __cplusplus
#        define QUANT_TENSOR_BACKEND_DL_IMPL(reg_fn)                             \
            extern "C" {                                                 \
            QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_init(void); \
            }                                                            \
            quant_tensor_backend_reg_t quant_tensor_backend_init(void) {                 \
                return reg_fn();                                         \
            }
#        define QUANT_TENSOR_BACKEND_DL_SCORE_IMPL(score_fn)       \
            extern "C" {                                   \
            QUANT_TENSOR_BACKEND_API int quant_tensor_backend_score(void); \
            }                                              \
            int quant_tensor_backend_score(void) {                 \
                return score_fn();                         \
            }
#    else
#        define QUANT_TENSOR_BACKEND_DL_IMPL(reg_fn)                              \
            QUANT_TENSOR_BACKEND_API quant_tensor_backend_reg_t quant_tensor_backend_init(void);  \
            quant_tensor_backend_reg_t                  quant_tensor_backend_init(void) { \
                return reg_fn();                                          \
            }
#        define QUANT_TENSOR_BACKEND_DL_SCORE_IMPL(score_fn)        \
            QUANT_TENSOR_BACKEND_API int quant_tensor_backend_score(void);  \
            int                  quant_tensor_backend_score(void) { \
                return score_fn();                          \
            }
#    endif
#else
#    define QUANT_TENSOR_BACKEND_DL_IMPL(reg_fn)
#    define QUANT_TENSOR_BACKEND_DL_SCORE_IMPL(score_fn)
#endif

#ifdef  __cplusplus
}
#endif
