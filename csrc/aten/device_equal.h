// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <ATen/NamedTensorUtils.h>
#include <ATen/ops/eq.h>
#include <ATen/core/Tensor.h>

namespace at::native::flagos {

inline bool DeviceTensorEqual(const at::Tensor& self, const at::Tensor& other) {
  if (!at::namedinference::are_names_equal(self.unsafeGetTensorImpl(),
                                         other.unsafeGetTensorImpl())) {
    return false;
  }
  TORCH_CHECK(self.device() == other.device(),
              "Cannot compare tensors on different devices: ", self.device(),
              " and ", other.device());
  if (!self.sizes().equals(other.sizes())) return false;
  if (self.numel() == 0) return true;
  at::NoNamesGuard guard;
#if defined(USE_ASCEND)
  // ACLNN comparison limits tensor rank. Equality depends on logical element order.
  if (self.dim() > 8) {
    return at::eq(self.reshape({-1}), other.reshape({-1})).all().item<bool>();
  }
#endif
  return at::eq(self, other).all().item<bool>();
}

}  // namespace at::native::flagos
