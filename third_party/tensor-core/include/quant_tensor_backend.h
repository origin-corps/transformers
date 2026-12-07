#pragma once

#include "quant_tensor.h"
#include "quant_tensor_alloc.h"

#ifdef QUANT_TENSOR_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef QUANT_TENSOR_BACKEND_BUILD
#            define QUANT_TENSOR_BACKEND_API __declspec(dllexport) extern
#        else
#            define QUANT_TENSOR_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define QUANT_TENSOR_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define QUANT_TENSOR_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct quant_tensor_backend_buffer_type * quant_tensor_backend_buffer_type_t;
    typedef struct quant_tensor_backend_buffer * quant_tensor_backend_buffer_t;
    typedef struct quant_tensor_backend_event * quant_tensor_backend_event_t;
    typedef struct quant_tensor_backend * quant_tensor_backend_t;
    typedef void * quant_tensor_backend_graph_plan_t;
    typedef struct quant_tensor_backend_reg * quant_tensor_backend_reg_t;
    typedef struct quant_tensor_backend_device * quant_tensor_backend_dev_t;


    //
    // Backend buffer type
    //

    QUANT_TENSOR_API const char *          quant_tensor_backend_buft_name            (quant_tensor_backend_buffer_type_t buft);
    QUANT_TENSOR_API quant_tensor_backend_buffer_t quant_tensor_backend_buft_alloc_buffer    (quant_tensor_backend_buffer_type_t buft, size_t size);
    QUANT_TENSOR_API quant_tensor_backend_buffer_t quant_tensor_backend_buft_alloc_buffer_n  (quant_tensor_backend_buffer_type_t buft, struct quant_tensor_tensor ** tensors, int n_tensors);
    QUANT_TENSOR_API size_t                quant_tensor_backend_buft_get_alignment   (quant_tensor_backend_buffer_type_t buft);
    QUANT_TENSOR_API size_t                quant_tensor_backend_buft_get_max_size    (quant_tensor_backend_buffer_type_t buft);
    QUANT_TENSOR_API size_t                quant_tensor_backend_buft_get_alloc_size  (quant_tensor_backend_buffer_type_t buft, const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API size_t                quant_tensor_backend_buft_get_alloc_size_n(quant_tensor_backend_buffer_type_t buft, struct quant_tensor_tensor ** tensors, int n_tensors);
    QUANT_TENSOR_API bool                  quant_tensor_backend_buft_is_host         (quant_tensor_backend_buffer_type_t buft);
    QUANT_TENSOR_API quant_tensor_backend_dev_t    quant_tensor_backend_buft_get_device      (quant_tensor_backend_buffer_type_t buft);

    //
    // Backend buffer
    //

    enum quant_tensor_backend_buffer_usage {
        QUANT_TENSOR_BACKEND_BUFFER_USAGE_ANY = 0,
        QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        QUANT_TENSOR_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    QUANT_TENSOR_API const char *                   quant_tensor_backend_buffer_name          (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API void                           quant_tensor_backend_buffer_free          (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API void *                         quant_tensor_backend_buffer_get_base      (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API size_t                         quant_tensor_backend_buffer_get_size      (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API enum quant_tensor_status               quant_tensor_backend_buffer_init_tensor   (quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API size_t                         quant_tensor_backend_buffer_get_alignment (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API size_t                         quant_tensor_backend_buffer_get_max_size  (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API size_t                         quant_tensor_backend_buffer_get_alloc_size(quant_tensor_backend_buffer_t buffer, const struct quant_tensor_tensor * tensor);
    QUANT_TENSOR_API void                           quant_tensor_backend_buffer_clear         (quant_tensor_backend_buffer_t buffer, uint8_t value);
    QUANT_TENSOR_API bool                           quant_tensor_backend_buffer_is_host       (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API void                           quant_tensor_backend_buffer_set_usage     (quant_tensor_backend_buffer_t buffer, enum quant_tensor_backend_buffer_usage usage);
    QUANT_TENSOR_API enum quant_tensor_backend_buffer_usage quant_tensor_backend_buffer_get_usage     (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API quant_tensor_backend_buffer_type_t     quant_tensor_backend_buffer_get_type      (quant_tensor_backend_buffer_t buffer);
    QUANT_TENSOR_API void                           quant_tensor_backend_buffer_reset         (quant_tensor_backend_buffer_t buffer);

    // tensor copy between different backends
    QUANT_TENSOR_API void quant_tensor_backend_tensor_copy  (const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_copy_n(const struct quant_tensor_tensor * const * srcs, struct quant_tensor_tensor * const * dsts, size_t n_tensors);

    //
    // Backend (stream)
    //

    QUANT_TENSOR_API quant_tensor_guid_t  quant_tensor_backend_guid(quant_tensor_backend_t backend);
    QUANT_TENSOR_API const char * quant_tensor_backend_name(quant_tensor_backend_t backend);
    QUANT_TENSOR_API void         quant_tensor_backend_free(quant_tensor_backend_t backend);

    QUANT_TENSOR_API quant_tensor_backend_buffer_type_t quant_tensor_backend_get_default_buffer_type(quant_tensor_backend_t backend);
    QUANT_TENSOR_API quant_tensor_backend_buffer_t      quant_tensor_backend_alloc_buffer(quant_tensor_backend_t backend, size_t size);
    QUANT_TENSOR_API size_t                     quant_tensor_backend_get_alignment(quant_tensor_backend_t backend);
    QUANT_TENSOR_API size_t                     quant_tensor_backend_get_max_size(quant_tensor_backend_t backend);

    QUANT_TENSOR_API void quant_tensor_backend_tensor_set_async   (quant_tensor_backend_t backend,       struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_get_async   (quant_tensor_backend_t backend, const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_set_2d_async(quant_tensor_backend_t backend,       struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_get_2d_async(quant_tensor_backend_t backend, const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    QUANT_TENSOR_API void quant_tensor_backend_tensor_set   (      struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_get   (const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_set_2d(      struct quant_tensor_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_get_2d(const struct quant_tensor_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_set_n (      struct quant_tensor_tensor * const * tensors, const void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_get_n (const struct quant_tensor_tensor * const * tensors,       void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    QUANT_TENSOR_API void quant_tensor_backend_tensor_memset(      struct quant_tensor_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    QUANT_TENSOR_API void quant_tensor_backend_synchronize(quant_tensor_backend_t backend);

    QUANT_TENSOR_API quant_tensor_backend_graph_plan_t quant_tensor_backend_graph_plan_create(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph);
    QUANT_TENSOR_API void                      quant_tensor_backend_graph_plan_free  (quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan);

    QUANT_TENSOR_API enum quant_tensor_status quant_tensor_backend_graph_plan_compute (quant_tensor_backend_t backend, quant_tensor_backend_graph_plan_t plan);
    QUANT_TENSOR_API enum quant_tensor_status quant_tensor_backend_graph_compute      (quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph);
    QUANT_TENSOR_API enum quant_tensor_status quant_tensor_backend_graph_compute_async(quant_tensor_backend_t backend, struct quant_tensor_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    QUANT_TENSOR_API bool quant_tensor_backend_supports_op(quant_tensor_backend_t backend, const struct quant_tensor_tensor * op);
    QUANT_TENSOR_API bool quant_tensor_backend_supports_buft(quant_tensor_backend_t backend, quant_tensor_backend_buffer_type_t buft);
    QUANT_TENSOR_API bool quant_tensor_backend_offload_op(quant_tensor_backend_t backend, const struct quant_tensor_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    QUANT_TENSOR_API void quant_tensor_backend_tensor_copy_async(quant_tensor_backend_t backend_src, quant_tensor_backend_t backend_dst, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst);

    QUANT_TENSOR_API quant_tensor_backend_dev_t quant_tensor_backend_get_device(quant_tensor_backend_t backend);

    //
    // Events
    //

    QUANT_TENSOR_API quant_tensor_backend_event_t quant_tensor_backend_event_new(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API void                 quant_tensor_backend_event_free(quant_tensor_backend_event_t event);
    QUANT_TENSOR_API void                 quant_tensor_backend_event_record(quant_tensor_backend_event_t event, quant_tensor_backend_t backend);
    QUANT_TENSOR_API void                 quant_tensor_backend_event_synchronize(quant_tensor_backend_event_t event);
    QUANT_TENSOR_API void                 quant_tensor_backend_event_wait(quant_tensor_backend_t backend, quant_tensor_backend_event_t event);

    //
    // Backend device
    //

    enum quant_tensor_backend_dev_type {
        // CPU device using system memory
        QUANT_TENSOR_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        QUANT_TENSOR_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        QUANT_TENSOR_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        QUANT_TENSOR_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        QUANT_TENSOR_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct quant_tensor_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
        // mmap is supported for loading
        bool mmap_support;
        // set_tensor_async from host memory can be ordered with the graph computation and can therefore be faster than a blocking write
        bool fast_async_host_input;
    };

    // all the device properties
    struct quant_tensor_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum quant_tensor_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct quant_tensor_backend_dev_caps caps;
    };

    QUANT_TENSOR_API const char *                  quant_tensor_backend_dev_name(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API const char *                  quant_tensor_backend_dev_description(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API void                          quant_tensor_backend_dev_memory(quant_tensor_backend_dev_t device, size_t * free, size_t * total);
    QUANT_TENSOR_API enum quant_tensor_backend_dev_type    quant_tensor_backend_dev_type(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API void                          quant_tensor_backend_dev_get_props(quant_tensor_backend_dev_t device, struct quant_tensor_backend_dev_props * props);
    QUANT_TENSOR_API quant_tensor_backend_reg_t            quant_tensor_backend_dev_backend_reg(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API quant_tensor_backend_t                quant_tensor_backend_dev_init(quant_tensor_backend_dev_t device, const char * params);
    QUANT_TENSOR_API quant_tensor_backend_buffer_type_t    quant_tensor_backend_dev_buffer_type(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API quant_tensor_backend_buffer_type_t    quant_tensor_backend_dev_host_buffer_type(quant_tensor_backend_dev_t device);
    QUANT_TENSOR_API quant_tensor_backend_buffer_t         quant_tensor_backend_dev_buffer_from_host_ptr(quant_tensor_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    QUANT_TENSOR_API bool                          quant_tensor_backend_dev_supports_op(quant_tensor_backend_dev_t device, const struct quant_tensor_tensor * op);
    QUANT_TENSOR_API bool                          quant_tensor_backend_dev_supports_buft(quant_tensor_backend_dev_t device, quant_tensor_backend_buffer_type_t buft);
    QUANT_TENSOR_API bool                          quant_tensor_backend_dev_offload_op(quant_tensor_backend_dev_t device, const struct quant_tensor_tensor * op);

    //
    // Backend (reg)
    //

    QUANT_TENSOR_API const char *       quant_tensor_backend_reg_name(quant_tensor_backend_reg_t reg);
    QUANT_TENSOR_API size_t             quant_tensor_backend_reg_dev_count(quant_tensor_backend_reg_t reg);
    QUANT_TENSOR_API quant_tensor_backend_dev_t quant_tensor_backend_reg_dev_get(quant_tensor_backend_reg_t reg, size_t index);
    QUANT_TENSOR_API void *             quant_tensor_backend_reg_get_proc_address(quant_tensor_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using quant_tensor_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*quant_tensor_backend_comm_init_t)(quant_tensor_backend_t * backends, size_t n_backends);

    // Builds the communicator for the case where each rank is a separate process, so a process
    // owns one backend of the communicator rather than all of them.
    //
    // The caller provides bootstrap_callback, which moves bytes between the ranks before the
    // communicator exists. Each rank passes size bytes in send_buf, and recv_buf receives
    // world_size * size bytes in rank order. The backend decides what to exchange and how many
    // times to call it, and every rank must make the same calls in the same order.
    // comm_init_rank blocks until all world_size ranks have joined.
    typedef bool   (*quant_tensor_backend_comm_bootstrap_callback)(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    typedef void * (*quant_tensor_backend_comm_init_rank_t)(quant_tensor_backend_t backend, int rank, int world_size, quant_tensor_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data);

    typedef void   (*quant_tensor_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*quant_tensor_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct quant_tensor_tensor ** tensors);

    // Split buffer type for tensor parallelism (old)
    typedef quant_tensor_backend_buffer_type_t   (*quant_tensor_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*quant_tensor_backend_set_n_threads_t)(quant_tensor_backend_t backend, int n_threads);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef quant_tensor_backend_buffer_type_t * (*quant_tensor_backend_dev_get_extra_bufts_t)(quant_tensor_backend_dev_t device);
    // Preprocess a graph before scheduling, e.g. to prefetch supports_op results for all nodes so that later calls are cheap
    typedef void                         (*quant_tensor_backend_dev_graph_preprocess_t)(quant_tensor_backend_dev_t device, const struct quant_tensor_cgraph * graph);
    // Set the abort callback for the backend
    typedef void                         (*quant_tensor_backend_set_abort_callback_t)(quant_tensor_backend_t backend, quant_tensor_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct quant_tensor_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct quant_tensor_backend_feature * (*quant_tensor_backend_get_features_t)(quant_tensor_backend_reg_t reg);

    //
    // Backend registry
    //

    QUANT_TENSOR_API void quant_tensor_backend_register(quant_tensor_backend_reg_t reg);

    QUANT_TENSOR_API void quant_tensor_backend_device_register(quant_tensor_backend_dev_t device);

    // Backend (reg) enumeration
    QUANT_TENSOR_API size_t             quant_tensor_backend_reg_count(void);
    QUANT_TENSOR_API quant_tensor_backend_reg_t quant_tensor_backend_reg_get(size_t index);
    QUANT_TENSOR_API quant_tensor_backend_reg_t quant_tensor_backend_reg_by_name(const char * name);

    // Device enumeration
    QUANT_TENSOR_API size_t             quant_tensor_backend_dev_count(void);
    QUANT_TENSOR_API quant_tensor_backend_dev_t quant_tensor_backend_dev_get(size_t index);
    QUANT_TENSOR_API quant_tensor_backend_dev_t quant_tensor_backend_dev_by_name(const char * name);
    QUANT_TENSOR_API quant_tensor_backend_dev_t quant_tensor_backend_dev_by_type(enum quant_tensor_backend_dev_type type);

    // Direct backend (stream) initialization
    // = quant_tensor_backend_dev_init(quant_tensor_backend_dev_by_name(name), params)
    QUANT_TENSOR_API quant_tensor_backend_t quant_tensor_backend_init_by_name(const char * name, const char * params);
    // = quant_tensor_backend_dev_init(quant_tensor_backend_dev_by_type(type), params)
    QUANT_TENSOR_API quant_tensor_backend_t quant_tensor_backend_init_by_type(enum quant_tensor_backend_dev_type type, const char * params);
    // = quant_tensor_backend_dev_init(quant_tensor_backend_dev_by_type(GPU) OR quant_tensor_backend_dev_by_type(CPU), NULL)
    QUANT_TENSOR_API quant_tensor_backend_t quant_tensor_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    QUANT_TENSOR_API quant_tensor_backend_reg_t quant_tensor_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    QUANT_TENSOR_API void               quant_tensor_backend_unload(quant_tensor_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    QUANT_TENSOR_API void               quant_tensor_backend_load_all(void);
    QUANT_TENSOR_API void               quant_tensor_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        quant_tensor_backend_buffer_set_usage(buf_weights, QUANT_TENSOR_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = quant_tensor_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, QUANT_TENSOR_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct quant_tensor_tensor * node = quant_tensor_mul_mat(ctx, ...);
        quant_tensor_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        quant_tensor_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            quant_tensor_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once quant_tensor_free is called)
        quant_tensor_backend_sched_reset(sched); // clear the allocation of the previous graph
        quant_tensor_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        quant_tensor_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        quant_tensor_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via quant_tensor_backend_alloc_ctx_tensors
    }
    */

    typedef struct quant_tensor_backend_sched * quant_tensor_backend_sched_t;

    // Evaluation callback for each node in the graph (set with quant_tensor_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*quant_tensor_backend_sched_eval_callback)(struct quant_tensor_tensor * t, bool ask, void * user_data);

    // Callback while copying input weights of a split
    // if the user returns false the scheduler simply copies the entire weight
    // the callback is called only for input weights in host buffers
    // the callback is called after all non-weight inputs of the split have been copied
    // `src` is the tensor in the previous split
    // `dst` is the copy of `src` in the split
    // `graph` is the compute graph of the split
    typedef bool (*quant_tensor_backend_sched_copy_callback)(quant_tensor_backend_t backend, const struct quant_tensor_tensor * src, struct quant_tensor_tensor * dst, struct quant_tensor_cgraph * graph, void * user_data);

    // Callback when the buffers reserved for a graph are not sufficient and have to be reserved again
    // it happens on the graph allocation path and costs a synchronization of the backends
    // `sched` is the scheduler
    // `graph` is the compute graph being allocated
    // `backend_ids_changed` is true if the backend assignment of the graph nodes changed since the last allocation
    // `graph_size_changed` is true if the graph size changed since the last allocation
    typedef void (*quant_tensor_backend_sched_realloc_callback)(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    QUANT_TENSOR_API quant_tensor_backend_sched_t quant_tensor_backend_sched_new(quant_tensor_backend_t * backends, quant_tensor_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_free(quant_tensor_backend_sched_t sched);

    // Initialize backend buffers from a measure graph
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_reserve_size(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * measure_graph, size_t * sizes);
    QUANT_TENSOR_API bool                 quant_tensor_backend_sched_reserve(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * measure_graph); // returns success

    QUANT_TENSOR_API int                  quant_tensor_backend_sched_get_n_backends(quant_tensor_backend_sched_t sched);
    QUANT_TENSOR_API quant_tensor_backend_t       quant_tensor_backend_sched_get_backend(quant_tensor_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    QUANT_TENSOR_API int                  quant_tensor_backend_sched_get_n_splits(quant_tensor_backend_sched_t sched);
    QUANT_TENSOR_API int                  quant_tensor_backend_sched_get_n_copies(quant_tensor_backend_sched_t sched);

    QUANT_TENSOR_API quant_tensor_backend_buffer_type_t quant_tensor_backend_sched_get_buffer_type(quant_tensor_backend_sched_t sched, quant_tensor_backend_t backend);
    QUANT_TENSOR_API size_t                     quant_tensor_backend_sched_get_buffer_size(quant_tensor_backend_sched_t sched, quant_tensor_backend_t backend);

    QUANT_TENSOR_API void                 quant_tensor_backend_sched_set_tensor_backend(quant_tensor_backend_sched_t sched, struct quant_tensor_tensor * node, quant_tensor_backend_t backend);
    QUANT_TENSOR_API quant_tensor_backend_t       quant_tensor_backend_sched_get_tensor_backend(quant_tensor_backend_sched_t sched, struct quant_tensor_tensor * node);

    // Split graph without allocating it
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_split_graph(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    QUANT_TENSOR_API bool                 quant_tensor_backend_sched_alloc_graph(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * graph); // returns success
    QUANT_TENSOR_API enum quant_tensor_status     quant_tensor_backend_sched_graph_compute(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * graph);
    QUANT_TENSOR_API enum quant_tensor_status     quant_tensor_backend_sched_graph_compute_async(quant_tensor_backend_sched_t sched, struct quant_tensor_cgraph * graph);
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_synchronize(quant_tensor_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_reset(quant_tensor_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_set_eval_callback(quant_tensor_backend_sched_t sched, quant_tensor_backend_sched_eval_callback callback, void * user_data);

    // Set a callback to be called when the inputs weights of a split are being copied
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_set_copy_callback(quant_tensor_backend_sched_t sched, quant_tensor_backend_sched_copy_callback callback, void * user_data);

    // Set a callback to be called when the compute buffers of a graph are being reallocated
    QUANT_TENSOR_API void                 quant_tensor_backend_sched_set_realloc_callback(quant_tensor_backend_sched_t sched, quant_tensor_backend_sched_realloc_callback callback, void * user_data);

    //
    // Meta backend
    //

#define QUANT_TENSOR_BACKEND_META_MAX_DEVICES 16

    enum quant_tensor_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_0 = 0,
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_1 = 1,
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_2 = 2,
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_3 = 3,

        QUANT_TENSOR_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_NONE     = 98, // the entire data is on a single device, effectively running without parallelization

        // for internal bookkeeping only:
        QUANT_TENSOR_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    QUANT_TENSOR_API const char * quant_tensor_backend_meta_split_axis_name(enum quant_tensor_backend_meta_split_axis split_axis);

    struct quant_tensor_backend_meta_split_state {
        enum quant_tensor_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < QUANT_TENSOR_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //     (this usually happens when multiple tensors are fused into a single one)
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to quant_tensor_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        // for tensors with axis == MIRRORED || axis == PARTIAL || axis == NONE:
        //   - n_segments == 1
        //   - nr[0] == 1
        // for tensors with axis == NONE:
        //   - ne[i] is nonzero if and only if the ith device holds the data
        int64_t  ne[16*QUANT_TENSOR_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct quant_tensor_backend_meta_split_state(*quant_tensor_backend_meta_get_split_state_t)(const struct quant_tensor_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // QT-TRACKED: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    QUANT_TENSOR_API quant_tensor_backend_dev_t quant_tensor_backend_meta_device(
        quant_tensor_backend_dev_t * devs, size_t n_devs, quant_tensor_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    //
    // Utils
    //

    struct quant_tensor_backend_graph_copy {
        quant_tensor_backend_buffer_t buffer;
        struct quant_tensor_context * ctx_allocated;
        struct quant_tensor_context * ctx_unallocated;
        struct quant_tensor_cgraph * graph;
    };

    // Copy a graph to a different backend
    QUANT_TENSOR_API struct quant_tensor_backend_graph_copy quant_tensor_backend_graph_copy(quant_tensor_backend_t backend, struct quant_tensor_cgraph * graph);
    QUANT_TENSOR_API void                           quant_tensor_backend_graph_copy_free(struct quant_tensor_backend_graph_copy copy);

    typedef bool (*quant_tensor_backend_eval_callback)(int node_index, struct quant_tensor_tensor * t1, struct quant_tensor_tensor * t2, void * user_data);

    // Compare the output of two backends
    QUANT_TENSOR_API bool quant_tensor_backend_compare_graph_backend(quant_tensor_backend_t backend1, quant_tensor_backend_t backend2, struct quant_tensor_cgraph * graph, quant_tensor_backend_eval_callback callback, void * user_data, struct quant_tensor_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    QUANT_TENSOR_API enum quant_tensor_status quant_tensor_backend_tensor_alloc(quant_tensor_backend_buffer_t buffer, struct quant_tensor_tensor * tensor, void * addr);
    QUANT_TENSOR_API enum quant_tensor_status quant_tensor_backend_view_init(struct quant_tensor_tensor * tensor);

    // CPU buffer types are always available
    QUANT_TENSOR_API quant_tensor_backend_buffer_t      quant_tensor_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    QUANT_TENSOR_API quant_tensor_backend_buffer_type_t quant_tensor_backend_cpu_buffer_type(void);

#ifdef  __cplusplus
}
#endif
