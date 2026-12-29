// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/ATen_fwd.h>
#include <ATen/core/Tensor.h>

#include <array>
#include <cstdint>
#include <optional>
#include <tuple>

namespace flagos::nvidia {

at::Tensor TryOrderedSoftmax(const at::Tensor& input, int64_t dim, bool half_to_float, bool log);
at::Tensor TryOrderedSoftmaxBackward(const at::Tensor& gradient, const at::Tensor& output,
                                     int64_t dim, c10::ScalarType input_dtype, bool log);
std::tuple<at::Tensor, at::Tensor, at::Tensor> TryLayerNorm(
    const at::Tensor& input, c10::ArrayRef<int64_t> normalized_shape,
    const at::Tensor& weight, const at::Tensor& bias, double epsilon);
std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> TryOrderedLayerNormBackward(
    const at::Tensor& gradient, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const at::Tensor& weight, const at::Tensor& bias,
    std::array<bool, 3> output_mask, int64_t rows, int64_t width);

}  // namespace flagos::nvidia
