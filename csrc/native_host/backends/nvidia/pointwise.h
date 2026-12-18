// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace at { class Tensor; }
namespace c10 { class Scalar; }

namespace flagos::nvidia {

enum class PointwiseOp { PowScalar, Reciprocal, Rsqrt, Silu, Sqrt, Scale, Log };

at::Tensor TryPointwise(PointwiseOp op, const at::Tensor& input,
                       float scalar = 0);
at::Tensor TryDivide(const at::Tensor& left, const at::Tensor& right);
at::Tensor TryMultiply(const at::Tensor& left, const at::Tensor& right);
at::Tensor TryOrderedGelu(const at::Tensor& input, const at::Tensor& gradient);
bool TryOrderedAddProduct(at::Tensor& input, const at::Tensor& left, const at::Tensor& right,
                          const c10::Scalar& value, bool divide);
at::Tensor TryOrderedNeg(const at::Tensor& input);
struct PointwiseLayout {
  static constexpr int max_dimensions = 8;
  int dimensions;
  int64_t sizes[max_dimensions];
  int64_t strides[3][max_dimensions];
};

}  // namespace flagos::nvidia
