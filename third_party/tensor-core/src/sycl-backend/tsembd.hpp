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

#ifndef QUANT_TENSOR_SYCL_TSEMBD_HPP
#define QUANT_TENSOR_SYCL_TSEMBD_HPP

#include "common.hpp"

void quant_tensor_sycl_op_timestep_embedding(quant_tensor_backend_sycl_context & ctx, quant_tensor_tensor * dst);

#endif // QUANT_TENSOR_SYCL_TSEMBD_HPP
