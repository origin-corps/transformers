#include "quant_tensor.h"
#include "mmf.hpp"
#include "utils.hpp"

void quant_tensor_zdnn_mul_mat_f(
          quant_tensor_backend_zdnn_context * ctx,
    const               quant_tensor_tensor * src0,
    const               quant_tensor_tensor * src1,
                        quant_tensor_tensor * dst) {
    QUANT_TENSOR_TENSOR_BINARY_OP_LOCALS;

    const enum quant_tensor_type type = src0->type;

    QUANT_TENSOR_ASSERT(ne0 == ne01);
    QUANT_TENSOR_ASSERT(ne1 == ne11);
    QUANT_TENSOR_ASSERT(ne2 == ne12);
    QUANT_TENSOR_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    QUANT_TENSOR_ASSERT(nb00 == quant_tensor_type_size(type));
    QUANT_TENSOR_ASSERT(nb10 == quant_tensor_type_size(src1->type));

    // dst cannot be transposed or permuted
    QUANT_TENSOR_ASSERT(nb0 == sizeof(float));
    QUANT_TENSOR_ASSERT(nb0 <= nb1);
    QUANT_TENSOR_ASSERT(nb1 <= nb2);
    QUANT_TENSOR_ASSERT(nb2 <= nb3);

    const quant_tensor_tensor * weights = src0;
    const quant_tensor_tensor * inputs  = src1;
          quant_tensor_tensor * output  = dst;

    quant_tensor_backend_zdnn_buffer * weights_extra = (quant_tensor_backend_zdnn_buffer *)weights->extra;
    quant_tensor_backend_zdnn_buffer * output_extra  = (quant_tensor_backend_zdnn_buffer *)output->extra;
    quant_tensor_backend_zdnn_buffer * bias_extra    = (quant_tensor_backend_zdnn_buffer *)output_extra->extra;

    zdnn_tensor_desc              inputs_pre_tfm_desc;
    zdnn_tensor_desc              inputs_tfm_desc;
    zdnn_ztensor                  inputs_ztensor;
    quant_tensor_zdnn_pool_alloc<uint8_t> inputs_ztensor_alloc;

    const int64_t weights_rows = ne01;
    const int64_t weights_cols = ne00;
    const int64_t inputs_rows  = ne11;
    const int64_t inputs_cols  = ne10;

    assert(inputs_cols == weights_cols);

    const int64_t output_rows = ne1;
    const int64_t output_cols = ne0;

    // QUANT_TENSOR_LOG_INFO("%s: tensor '%s' tensor dimensions: [%ld, %ld, %ld, %ld] pre_tfm_desc dimensions: [%ld, %ld, %ld, %ld]\n",
    //               __func__, weights_extra->name,
    //               weights->ne[3], weights->ne[2], weights->ne[1], weights->ne[0],
    //               weights_extra->pre_tfm_desc.dim1,
    //               weights_extra->pre_tfm_desc.dim2,
    //               weights_extra->pre_tfm_desc.dim3,
    //               weights_extra->pre_tfm_desc.dim4);

    QUANT_TENSOR_ASSERT(weights_extra->pre_tfm_desc.dim1 == weights->ne[0] && "weights_extra->pre_tfm_desc.dim1 must match weights->ne[0]");
    QUANT_TENSOR_ASSERT(weights_extra->pre_tfm_desc.dim2 == weights->ne[1] && "weights_extra->pre_tfm_desc.dim2 must match weights->ne[1]");

    // weights read straight into a host buffer skip set_tensor, so transform them on first use
    quant_tensor_zdnn_load_weights(weights_extra, weights);

    // the inputs can be in any host buffer or be a view, so transform them from their data on every call
    {
        zdnn_init_pre_transformed_desc(ZDNN_2D, quant_tensor_zdnn_type_mapping(inputs->type), &inputs_pre_tfm_desc, inputs_rows, inputs_cols);
        ZDNN_CHECK(zdnn_generate_transformed_desc(&inputs_pre_tfm_desc, &inputs_tfm_desc));
        quant_tensor_zdnn_init_scratch_ztensor_dlf16(ctx, &inputs_pre_tfm_desc, &inputs_tfm_desc, &inputs_ztensor, inputs_ztensor_alloc);
        quant_tensor_zdnn_load_tensor(inputs_ztensor, inputs->data);
    }

    ZDNN_CHECK(zdnn_matmul_transpose_op(&inputs_ztensor, &weights_extra->ztensor, &bias_extra->ztensor,
                                        false, true, MATMUL_OP_ADDITION, &output_extra->ztensor));
    // QT-UNVERIFIED-GPU: Remove in the future as we are currently DLF16 -> FP32 then in the next op, FP32 -> DLF16 again. Inefficient.
    ZDNN_CHECK(zdnn_transform_origtensor(&output_extra->ztensor, output->data));

    QUANT_TENSOR_UNUSED(weights_rows);
    QUANT_TENSOR_UNUSED(weights_cols);
    QUANT_TENSOR_UNUSED(output_rows);
    QUANT_TENSOR_UNUSED(output_cols);
}
