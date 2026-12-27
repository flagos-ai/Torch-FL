// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/ops/any.h>
#include <ATen/ops/zeros.h>
#include <c10/util/accumulate.h>

namespace at::native::flagos {

inline at::Tensor TheadAnyDims(
    const at::Tensor& self, at::OptionalIntArrayRef dims, bool keepdim) {
  const auto mask = at::native::make_dim_mask(dims, self.dim(), /*allow_empty_dims=*/true);
  const auto dtype = self.scalar_type() == at::kByte ? at::kByte : at::kBool;
  if (self.dim() == 0 || mask.none()) {
    return self.ne(0).to(dtype);
  }

  const auto output_shape = at::native::shape_from_dim_mask(self, mask, keepdim);
  if (self.numel() == 0) {
    return at::zeros(output_shape, self.options().dtype(dtype));
  }

  // Reduce the selected dimensions as one axis through the published any.dim host.
  at::DimVector order;
  for (int64_t axis = 0; axis < self.dim(); ++axis) {
    if (!mask[axis]) order.push_back(axis);
  }
  for (int64_t axis = 0; axis < self.dim(); ++axis) {
    if (mask[axis]) order.push_back(axis);
  }
  auto shape = at::native::shape_from_dim_mask(self, mask, /*keepdim=*/false);
  const auto rows = c10::multiply_integers(shape);
  shape.push_back(self.numel() / rows);
  return at::any(self.permute(order).reshape(shape), /*dim=*/-1)
      .reshape(output_shape)
      .to(dtype);
}

}  // namespace at::native::flagos
