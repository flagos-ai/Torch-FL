// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/MemoryOverlap.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/Resize.h>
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

inline at::Tensor& TheadAnyDimsOut(
    const at::Tensor& self, at::OptionalIntArrayRef dims, bool keepdim, at::Tensor& out) {
  // ATen accepts either logical output type, even Byte input with Bool output.
  TORCH_CHECK(out.scalar_type() == at::kBool || out.scalar_type() == at::kByte,
              "any only supports bool tensor for result, got: ", out.scalar_type());
  TORCH_CHECK(out.device() == self.device(), "any(): out must be on the input device");
  at::assert_no_internal_overlap(out);
  // ATen's non-CUDA iterator converts to the output type before reducing.
  // A single element instead goes through Bool, even for a Byte result.
  const bool cast_to_byte = out.scalar_type() == at::kByte && self.numel() > 1 &&
      self.scalar_type() != at::kBool && self.scalar_type() != at::kByte;
  const auto result = TheadAnyDims(cast_to_byte ? self.to(at::kByte) : self, dims, keepdim);
  at::native::resize_output(out, result.sizes());
  if (result.numel() != 0) out.copy_(result);
  return out;
}

}  // namespace at::native::flagos
