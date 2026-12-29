// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../../../aten/copy_ops.h"
#include "precision_runtime.h"

namespace at::native {
void direct_copy_kernel_cuda(at::TensorIteratorBase&);
}

namespace at::native::flagos::vendor {

inline void CopyFp64(const at::Tensor& source, const at::Tensor& destination) {
  VendorScope scope(destination);
  auto iterator = at::TensorIteratorConfig()
      .add_output(destination)
      .add_const_input(source)
      .check_all_same_dtype(false)
      .resize_outputs(false)
      .build();
  DescribeCudaMemory(iterator);
  at::native::direct_copy_kernel_cuda(iterator);
}

inline void RegisterFp64Copy() {
  RegisterHygonFp64CopyKernel(&CopyFp64);
}

}  // namespace at::native::flagos::vendor
