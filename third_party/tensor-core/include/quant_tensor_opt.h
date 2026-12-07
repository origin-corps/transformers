// Fusion change (upstream include/quant_tensor_opt.h @ 4b326040f9303c302abf1ab9703261be2286b167): necessity-filtered training surface (below) + explicit backend TRAINING opt-step status.
// Necessity filter: retained are only the families used by the taken CPU training path (dataset init/shuffle/get_batch/get_batch_host, opt context init/alloc/eval/reset + tensor accessors, result accumulation, epoch/progress callback, fit) and the graph-level quant_tensor_opt_step_* builders in quant_tensor.h. No other upstream training helpers are taken.
// Backend TRAINING optimizations (OPT_STEP_ADAMW/SGD): the CPU implementation is host-verified; the CUDA/SYCL/Vulkan/Metal ports present in-tree are unverified stubs on hosts without their toolchains (no nvcc/icpx/Metal here) and must not be claimed; every other backend reports OPT_STEP unsupported, so the scheduler executes it on CPU instead (link-safe fallback, no undefined symbols). Why: training kernels follow hardware/backend presence, per the inference-full/training-gated rule.
// This file contains functionality for training models using QUANT_TENSOR.
// It is not strictly needed vs. just vanilla QUANT_TENSOR but it provides a more high-level interface for common needs such as datasets.
// At the bottom of this file especially there are relatively high-level functions that are suitable use or adaptation in user code.
//
// Module maintainer: Johannes Gäßler (@JohannesGaessler, johannesg@5d6.de)

#pragma once

#include "quant_tensor.h"
#include "quant_tensor_backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

    struct quant_tensor_opt_dataset;
    struct quant_tensor_opt_context;
    struct quant_tensor_opt_result;

    typedef struct quant_tensor_opt_dataset * quant_tensor_opt_dataset_t;
    typedef struct quant_tensor_opt_context * quant_tensor_opt_context_t;
    typedef struct quant_tensor_opt_result  * quant_tensor_opt_result_t;

    // ====== Loss ======

    // built-in loss types, i.e. the built-in quantities minimized by the optimizer
    // custom loss types can be defined via mean or sum which simply reduce the outputs for all datapoints to a single value
    enum quant_tensor_opt_loss_type {
        QUANT_TENSOR_OPT_LOSS_TYPE_MEAN,
        QUANT_TENSOR_OPT_LOSS_TYPE_SUM,
        QUANT_TENSOR_OPT_LOSS_TYPE_CROSS_ENTROPY,
        QUANT_TENSOR_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR,
    };

    // ====== Dataset ======

    QUANT_TENSOR_API quant_tensor_opt_dataset_t quant_tensor_opt_dataset_init(
            enum quant_tensor_type type_data,    // the type for the internal data tensor
            enum quant_tensor_type type_label,   // the type for the internal labels tensor
            int64_t        ne_datapoint, // number of elements per datapoint
            int64_t        ne_label,     // number of elements per label
            int64_t        ndata,        // total number of datapoints/labels
            int64_t        ndata_shard); // number of datapoints/labels per shard (unit at which the dataset is shuffled/copied)
    QUANT_TENSOR_API void quant_tensor_opt_dataset_free(quant_tensor_opt_dataset_t dataset);

    // get underlying tensors that store the data
    QUANT_TENSOR_API int64_t              quant_tensor_opt_dataset_ndata (quant_tensor_opt_dataset_t dataset);
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_dataset_data  (quant_tensor_opt_dataset_t dataset); // shape = [ne_datapoint, ndata]
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_dataset_labels(quant_tensor_opt_dataset_t dataset); // shape = [nd_label,     ndata]

    // shuffle idata first datapoints from dataset with RNG from opt_ctx, shuffle all datapoints if idata is negative
    QUANT_TENSOR_API void quant_tensor_opt_dataset_shuffle(quant_tensor_opt_context_t opt_ctx, quant_tensor_opt_dataset_t dataset, int64_t idata);

    // get batch at position ibatch from dataset and copy the data to data_batch and labels_batch
    QUANT_TENSOR_API void quant_tensor_opt_dataset_get_batch(
            quant_tensor_opt_dataset_t   dataset,
            struct quant_tensor_tensor * data_batch,   // shape = [ne_datapoint, ndata_batch]
            struct quant_tensor_tensor * labels_batch, // shape = [ne_label,     ndata_batch]
            int64_t              ibatch);
    QUANT_TENSOR_API void quant_tensor_opt_dataset_get_batch_host(
            quant_tensor_opt_dataset_t   dataset,
            void               * data_batch,
            size_t               nb_data_batch,
            void               * labels_batch,
            int64_t              ibatch);

    // ====== Model / Context ======

    enum quant_tensor_opt_build_type {
        QUANT_TENSOR_OPT_BUILD_TYPE_FORWARD = 10,
        QUANT_TENSOR_OPT_BUILD_TYPE_GRAD    = 20,
        QUANT_TENSOR_OPT_BUILD_TYPE_OPT     = 30,
    };

    enum quant_tensor_opt_optimizer_type {
        QUANT_TENSOR_OPT_OPTIMIZER_TYPE_ADAMW,
        QUANT_TENSOR_OPT_OPTIMIZER_TYPE_SGD,

        QUANT_TENSOR_OPT_OPTIMIZER_TYPE_COUNT
    };

    // parameters that control which optimizer is used and how said optimizer tries to find the minimal loss
    struct quant_tensor_opt_optimizer_params {
        struct {
            float alpha; // learning rate
            float beta1; // first AdamW momentum
            float beta2; // second AdamW momentum
            float eps;   // epsilon for numerical stability
            float wd;    // weight decay - 0.0f to disable
        } adamw;
        struct {
            float alpha; // learning rate
            float wd;    // weight decay
        } sgd;
    };

    // callback to calculate optimizer parameters prior to a backward pass
    // userdata can be used to pass arbitrary data
    typedef struct quant_tensor_opt_optimizer_params (*quant_tensor_opt_get_optimizer_params)(void * userdata);

    // returns the default optimizer params (constant, hard-coded values)
    // userdata is not used
    QUANT_TENSOR_API struct quant_tensor_opt_optimizer_params quant_tensor_opt_get_default_optimizer_params(void * userdata);

    // casts userdata to quant_tensor_opt_optimizer_params and returns it
    QUANT_TENSOR_API struct quant_tensor_opt_optimizer_params quant_tensor_opt_get_constant_optimizer_params(void * userdata);

    // parameters for initializing a new optimization context
    struct quant_tensor_opt_params {
        quant_tensor_backend_sched_t backend_sched; // defines which backends are used to construct the compute graphs

        // by default the forward graph needs to be reconstructed for each eval
        // if ctx_compute, inputs, and outputs are set the graphs are instead allocated statically
        struct quant_tensor_context * ctx_compute;
        struct quant_tensor_tensor  * inputs;
        struct quant_tensor_tensor  * outputs;

        enum quant_tensor_opt_loss_type  loss_type;
        enum quant_tensor_opt_build_type build_type;

        int32_t opt_period; // after how many gradient accumulation steps an optimizer step should be done

        quant_tensor_opt_get_optimizer_params get_opt_pars;    // callback for calculating optimizer parameters
        void *                        get_opt_pars_ud; // userdata for calculating optimizer parameters

        // only QUANT_TENSOR_OPT_OPTIMIZER_TYPE_ADAMW needs m, v momenta per parameter tensor
        enum quant_tensor_opt_optimizer_type optimizer;
    };

    // get parameters for an optimization context with defaults set where possible
    // parameters for which no sensible defaults exist are supplied as arguments to this function
    QUANT_TENSOR_API struct quant_tensor_opt_params quant_tensor_opt_default_params(
            quant_tensor_backend_sched_t    backend_sched,
            enum quant_tensor_opt_loss_type loss_type);

    QUANT_TENSOR_API quant_tensor_opt_context_t quant_tensor_opt_init(struct quant_tensor_opt_params params);
    QUANT_TENSOR_API void quant_tensor_opt_free(quant_tensor_opt_context_t opt_ctx);

    // set gradients to zero, initialize loss, and optionally reset the optimizer
    QUANT_TENSOR_API void quant_tensor_opt_reset(quant_tensor_opt_context_t opt_ctx, bool optimizer);

    QUANT_TENSOR_API bool quant_tensor_opt_static_graphs(quant_tensor_opt_context_t opt_ctx); // whether the graphs are allocated_statically

    // get underlying tensors that store data
    // if not using static graphs these pointers become invalid with the next call to quant_tensor_opt_alloc
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_inputs(  quant_tensor_opt_context_t opt_ctx); // forward graph input tensor
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_outputs( quant_tensor_opt_context_t opt_ctx); // forward graph output tensor
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_labels(  quant_tensor_opt_context_t opt_ctx); // labels to compare outputs against
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_loss(    quant_tensor_opt_context_t opt_ctx); // scalar tensor that contains the loss
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_pred(    quant_tensor_opt_context_t opt_ctx); // predictions made by outputs
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_ncorrect(quant_tensor_opt_context_t opt_ctx); // number of matching predictions between outputs and labels

    // get the gradient accumulator for a node from the forward graph
    QUANT_TENSOR_API struct quant_tensor_tensor * quant_tensor_opt_grad_acc(quant_tensor_opt_context_t opt_ctx, struct quant_tensor_tensor * node);

    QUANT_TENSOR_API enum quant_tensor_opt_optimizer_type quant_tensor_opt_context_optimizer_type(quant_tensor_opt_context_t); //QT-PERF-UNVERIFIED consistent naming scheme

    QUANT_TENSOR_API const char * quant_tensor_opt_optimizer_name(enum quant_tensor_opt_optimizer_type);

    // ====== Optimization Result ======

    QUANT_TENSOR_API quant_tensor_opt_result_t quant_tensor_opt_result_init(void);
    QUANT_TENSOR_API void quant_tensor_opt_result_free(quant_tensor_opt_result_t result);
    QUANT_TENSOR_API void quant_tensor_opt_result_reset(quant_tensor_opt_result_t result);

    // get data from result, uncertainties are optional and can be ignored by passing NULL
    QUANT_TENSOR_API void quant_tensor_opt_result_ndata(   quant_tensor_opt_result_t result, int64_t * ndata);                  // writes 1 value, number of datapoints
    QUANT_TENSOR_API void quant_tensor_opt_result_loss(    quant_tensor_opt_result_t result, double  * loss,     double * unc); // writes 1 value
    QUANT_TENSOR_API void quant_tensor_opt_result_pred(    quant_tensor_opt_result_t result, int32_t * pred);                   // writes ndata values
    QUANT_TENSOR_API void quant_tensor_opt_result_accuracy(quant_tensor_opt_result_t result, double  * accuracy, double * unc); // writes 1 value

    // ====== Computation ======

    // if not using static graphs, this function must be called prior to quant_tensor_opt_alloc
    QUANT_TENSOR_API void quant_tensor_opt_prepare_alloc(
        quant_tensor_opt_context_t    opt_ctx,
        struct quant_tensor_context * ctx_compute,
        struct quant_tensor_cgraph  * gf,
        struct quant_tensor_tensor  * inputs,
        struct quant_tensor_tensor  * outputs);

    // allocate the next graph for evaluation, either forward or forward + backward
    // must be called exactly once prior to calling quant_tensor_opt_eval
    QUANT_TENSOR_API void quant_tensor_opt_alloc(quant_tensor_opt_context_t opt_ctx, bool backward);

    // do forward pass, increment result if not NULL, do backward pass if allocated
    QUANT_TENSOR_API void quant_tensor_opt_eval(quant_tensor_opt_context_t opt_ctx, quant_tensor_opt_result_t result);

    // ############################################################################
    // ## The high-level functions start here. They do not depend on any private ##
    // ## functions or structs and can be copied to and adapted for user code.   ##
    // ############################################################################

    // ====== Intended Usage ======
    //
    // 1. Select the appropriate loss for your problem.
    // 2. Create a dataset and set the data for the "data" tensor. Also set the "labels" tensor if your loss needs them.
    //    Setting the shard size to 1 will be fine, it's the granularity with which data is shuffled/loaded (bigger values are faster).
    // 3. Create a QUANT_TENSOR graph for your model with no_alloc == true. Use two separate contexts for the tensors.
    //    The first context should contain the model parameters and inputs and be allocated statically in user code.
    //    The second context should contain all other tensors and will be (re)allocated automatically.
    //    Due to this automated allocation the data of the second context is not defined when accessed in user code.
    //    Note that the second dimension of the inputs/outputs are interpreted as the number of datapoints in those tensors.
    // 4. Call quant_tensor_opt_fit. If you need more control you can use quant_tensor_opt_epoch instead.

    // signature for a callback while evaluating opt_ctx on dataset, called after an evaluation
    typedef void (*quant_tensor_opt_epoch_callback)(
            bool               train,       // true after training evaluation, false after validation evaluation
            quant_tensor_opt_context_t opt_ctx,
            quant_tensor_opt_dataset_t dataset,
            quant_tensor_opt_result_t  result,      // result associated with the dataset subsection
            int64_t            ibatch,      // number of batches that have been evaluated so far
            int64_t            ibatch_max,  // total number of batches in this dataset subsection
            int64_t            t_start_us); // time at which the evaluation on the dataset subsection was started

    // do training on front of dataset, do evaluation only on back of dataset
    QUANT_TENSOR_API void quant_tensor_opt_epoch(
            quant_tensor_opt_context_t      opt_ctx,
            quant_tensor_opt_dataset_t      dataset,
            quant_tensor_opt_result_t       result_train,   // result to increment during training, ignored if NULL
            quant_tensor_opt_result_t       result_eval,    // result to increment during evaluation, ignored if NULL
            int64_t                 idata_split,    // data index at which to split training and evaluation
            quant_tensor_opt_epoch_callback callback_train,
            quant_tensor_opt_epoch_callback callback_eval);

    // callback that prints a progress bar on stderr
    QUANT_TENSOR_API void quant_tensor_opt_epoch_callback_progress_bar(
            bool               train,
            quant_tensor_opt_context_t opt_ctx,
            quant_tensor_opt_dataset_t dataset,
            quant_tensor_opt_result_t  result,
            int64_t            ibatch,
            int64_t            ibatch_max,
            int64_t            t_start_us);

    // fit model defined by inputs and outputs to dataset
    QUANT_TENSOR_API void quant_tensor_opt_fit(
            quant_tensor_backend_sched_t            backend_sched,  // backend scheduler for constructing the compute graphs
            struct quant_tensor_context           * ctx_compute,    // context with temporarily allocated tensors to calculate the outputs
            struct quant_tensor_tensor            * inputs,         // input tensor with shape [ne_datapoint, ndata_batch]
            struct quant_tensor_tensor            * outputs,        // output tensor, must have shape [ne_label, ndata_batch] if labels are used
            quant_tensor_opt_dataset_t              dataset,        // dataset with data and optionally also labels
            enum quant_tensor_opt_loss_type         loss_type,      // loss to minimize
            enum quant_tensor_opt_optimizer_type    optimizer,      // sgd or adamw
            quant_tensor_opt_get_optimizer_params   get_opt_pars,   // callback to get optimizer params, userdata is pointer to epoch (of type int64_t)
            int64_t                         nepoch,         // how many times the dataset should be iterated over
            int64_t                         nbatch_logical, // datapoints optimizer step, must be a multiple of ndata_batch in inputs/outputs
            float                           val_split,      // fraction of the dataset to use for validation, must be in [0.0f, 1.0f)
            bool                            silent);        // whether or not info prints to stderr should be suppressed


#ifdef  __cplusplus
}
#endif
