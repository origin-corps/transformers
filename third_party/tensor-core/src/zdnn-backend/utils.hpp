#ifndef QUANT_TENSOR_ZDNN_UTILITIES_HPP
#define QUANT_TENSOR_ZDNN_UTILITIES_HPP

#include "common.hpp"

zdnn_data_types quant_tensor_zdnn_type_mapping(quant_tensor_type type);

void quant_tensor_zdnn_create_tensor(zdnn_tensor_desc & pre_tfm_desc,
                             zdnn_tensor_desc & tfm_desc,
                             zdnn_ztensor     & ztensor,
                      const quant_tensor_tensor       * src,
                      const int64_t           * ne,
                      const zdnn_data_layouts   layout);

void quant_tensor_zdnn_load_tensor(zdnn_ztensor & ztensor, void * buffer);

int64_t quant_tensor_zdnn_q_group_size(const quant_tensor_tensor * tensor);

void quant_tensor_zdnn_load_tensor_q(quant_tensor_backend_zdnn_buffer * buffer, const quant_tensor_tensor * tensor);

void quant_tensor_zdnn_load_weights(quant_tensor_backend_zdnn_buffer * buffer, const quant_tensor_tensor * tensor);

bool quant_tensor_zdnn_ztensor_in_alloc(const quant_tensor_tensor * tensor);

void quant_tensor_zdnn_init_tensor_desc(zdnn_tensor_desc & pre_tfm_desc,
                                zdnn_tensor_desc & tfm_desc,
                          const quant_tensor_tensor      * tensor);

void quant_tensor_zdnn_init_tensor(quant_tensor_backend_zdnn_buffer * buffer, const quant_tensor_tensor * tensor);

#endif  // QUANT_TENSOR_ZDNN_UTILITIES_HPP
