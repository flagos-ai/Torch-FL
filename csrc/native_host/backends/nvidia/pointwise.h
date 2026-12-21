// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace at { class Tensor; }
namespace c10 { class Scalar; }

namespace flagos::nvidia {

enum class PointwiseOp { PowScalar, Reciprocal, Rsqrt, Silu, Sqrt, Scale, Log, Offset, ReverseSubtract };

at::Tensor TryPointwise(PointwiseOp op, const at::Tensor& input,
                       float scalar = 0);
at::Tensor TryDivide(const at::Tensor& left, const at::Tensor& right);
enum class BinaryOp { Add, Multiply, Divide, Subtract };
bool HighRankBFloat16(const at::Tensor& left, const at::Tensor& right);
at::Tensor TryBinary(BinaryOp op, const at::Tensor& left, const at::Tensor& right);
bool TryAddInplace(at::Tensor& self, const at::Tensor& other);
bool TryZeroDense(at::Tensor& output);
bool TryFillScalar(at::Tensor& output, const c10::Scalar& value);
at::Tensor TryFloatEq(const at::Tensor& input, const c10::Scalar& scalar);
at::Tensor TryWhere(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other);
at::Tensor TryOrderedGelu(const at::Tensor& input, const at::Tensor& gradient);
bool TryOrderedAddProduct(at::Tensor& input, const at::Tensor& left, const at::Tensor& right,
                          const c10::Scalar& value, bool divide);
at::Tensor TryOrderedNeg(const at::Tensor& input);
// BF16 negation canonicalizes every NaN encoding to 0x7fff and otherwise
// flips the sign bit, matching ATen's CUDA kernel bit for bit.
at::Tensor TryBFloat16Neg(const at::Tensor& input);
// BF16 silu_backward in ATen's opmath order: s = 1/(1+exp(-x));
// dy * s * (1 + x * (1 - s)), with the device's default FMA contraction.
at::Tensor TrySiluBackward(const at::Tensor& grad_output, const at::Tensor& self);
struct PointwiseLayout {
  static constexpr int max_dimensions = 8;
  int dimensions;
  int64_t sizes[max_dimensions];
  int64_t strides[3][max_dimensions];
};

struct WhereLayout {
  int dimensions;
  int sizes[PointwiseLayout::max_dimensions];
  int strides[4][PointwiseLayout::max_dimensions];
};

// The BF16 negation and SiLU-backward routes must serve every shape ATen can
// express -- a slice or a transpose of a rank-9+ tensor is still a legal
// operand -- so they carry ATen's own dimension ceiling instead of the smaller
// budget the published tiled kernels were sized for.
struct WidePointwiseLayout {
  static constexpr int max_dimensions = 25;
  int dimensions;
  int64_t sizes[max_dimensions];
  int64_t strides[3][max_dimensions];
};

}  // namespace flagos::nvidia
