// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <tuple>

namespace at { class Tensor; }
namespace c10 {
template <typename T> class ArrayRef;
class Scalar;
enum class ScalarType : int8_t;
}

namespace flagos::nvidia {

enum class PointwiseOp { PowScalar, Reciprocal, Rsqrt, Silu, Sqrt };

at::Tensor TryPointwise(PointwiseOp op, const at::Tensor& input,
                       float scalar = 0);
at::Tensor TryDivide(const at::Tensor& left, const at::Tensor& right);
at::Tensor TryMultiply(const at::Tensor& left, const at::Tensor& right);
at::Tensor TryMeanLastDim(const at::Tensor& input, bool keepdim);
at::Tensor TryChannelNorm(const at::Tensor& input, bool keepdim);
at::Tensor TryOrderedSoftmax(const at::Tensor& input, int64_t dim, bool half_to_float, bool log);
at::Tensor TryOrderedSoftmaxBackward(const at::Tensor& gradient, const at::Tensor& output,
                                     int64_t dim, c10::ScalarType input_dtype, bool log);
at::Tensor TryOrderedGelu(const at::Tensor& input, const at::Tensor& gradient);
bool TryOrderedAddProduct(at::Tensor& input, const at::Tensor& left, const at::Tensor& right,
                          const c10::Scalar& value, bool divide);
at::Tensor TryOrderedNeg(const at::Tensor& input);
at::Tensor TryAllLast(const at::Tensor& input, int64_t dim, bool keepdim);
std::tuple<at::Tensor, at::Tensor, at::Tensor> TryLayerNorm(
    const at::Tensor& input, c10::ArrayRef<int64_t> normalized_shape,
    const at::Tensor& weight, const at::Tensor& bias, double epsilon);
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> TryOrderedLayerNormBackward(
    const at::Tensor& gradient, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const at::Tensor& weight, const at::Tensor& bias,
    std::array<bool, 3> output_mask, int64_t rows, int64_t width);

struct PointwiseLayout {
  static constexpr int max_dimensions = 8;
  int dimensions;
  int64_t sizes[max_dimensions];
  int64_t strides[3][max_dimensions];
};

}  // namespace flagos::nvidia
