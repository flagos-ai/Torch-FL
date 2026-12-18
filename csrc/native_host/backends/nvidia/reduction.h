// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/core/ATen_fwd.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace flagos::nvidia {

enum class Fp32Reduction { Sum, Mean, L2Norm };

at::Tensor TryAllLast(const at::Tensor& input, int64_t dim, bool keepdim);
at::Tensor TryMeanLastDim(const at::Tensor& input, bool keepdim);
at::Tensor TryChannelNorm(const at::Tensor& input, bool keepdim);
at::Tensor TryIntegralSum(const at::Tensor& input, at::OptionalIntArrayRef dims,
                          bool keepdim, std::optional<at::ScalarType> dtype);
at::Tensor TryOrderedReduction(const at::Tensor& input, at::OptionalIntArrayRef dims,
                               bool keepdim, Fp32Reduction op);
std::tuple<at::Tensor, at::Tensor> MaxDim(const at::Tensor& input, int64_t dim, bool keepdim);
std::tuple<at::Tensor, at::Tensor> MinDim(const at::Tensor& input, int64_t dim, bool keepdim);
at::Tensor ArgMin(const at::Tensor& input, std::optional<int64_t> dim, bool keepdim);
at::Tensor TryFp32VectorNorm(const at::Tensor& input, bool keepdim);

void OrderedNllLossForward(const at::Tensor& input, const at::Tensor& target, bool mean,
                           int64_t ignore_index, at::Tensor& output, at::Tensor& total_weight);
at::Tensor OrderedNllLossBackward(const at::Tensor& grad_output, const at::Tensor& input,
                                  const at::Tensor& target, bool mean, int64_t ignore_index,
                                  const at::Tensor& total_weight);

}  // namespace flagos::nvidia
