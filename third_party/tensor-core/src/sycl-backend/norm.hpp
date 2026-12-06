//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef QUANT_TENSOR_SYCL_NORM_HPP
#define QUANT_TENSOR_SYCL_NORM_HPP

#include "common.hpp"

void quant_tensor_sycl_op_norm(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst);

void quant_tensor_sycl_op_rms_norm(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst);

void quant_tensor_sycl_op_rms_norm_fused(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst, quant_tensor_tensor* mul);

void quant_tensor_sycl_op_rms_norm_scale_fused(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst, quant_tensor_tensor* scale_tensor);

void quant_tensor_sycl_op_rms_norm_fused_add(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst, quant_tensor_tensor* mul_tensor, quant_tensor_tensor* add_tensor);

bool quant_tensor_sycl_op_add_rms_norm_fused(quant_tensor_backend_sycl_context & ctx,
                                     quant_tensor_tensor *               add,
                                     quant_tensor_tensor *               rms,
                                     quant_tensor_tensor *               mul);

void quant_tensor_sycl_op_rms_norm_back(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst);

void quant_tensor_sycl_op_group_norm(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst);

void quant_tensor_sycl_op_l2_norm(quant_tensor_backend_sycl_context& ctx, quant_tensor_tensor* dst);

#define QUANT_TENSOR_SYCL_L2_BATCH_MAX 8
void quant_tensor_sycl_l2_norm_batch(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor ** nodes, int count);

#endif // QUANT_TENSOR_SYCL_NORM_HPP
