// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/hip/HIPGeneratorImpl.h>
#include <ATen/native/DistributionTemplates.h>

#include "../../../aten/backends/flagos/python_op_caller.h"
#include "../../../runtime/generator.h"
#include "precision_runtime.h"

namespace at::native {
void random_from_to_kernel(
    TensorIteratorBase&, uint64_t, int64_t, std::optional<at::Generator>);
void random_full_64_bits_range_kernel(
    TensorIteratorBase&, std::optional<at::Generator>);
}  // namespace at::native

namespace at::native::flagos::vendor {

inline at::Generator RandomRangeGenerator(
    at::TensorIteratorBase& iterator,
    const std::optional<at::Generator>& generator) {
  const auto device = iterator.tensor(0).device().index();
  DescribeCudaMemory(iterator);
  // Use the same Philox stream as Hygon's public RNG state and FlagGems.
  if (!generator || !generator->defined()) {
    return GetFlagosDefaultCudaGenerator(device);
  }
  // Explicit FlagOS generators keep their own state across DTK launches.
  const auto seed = c10::flagos::ReserveSeed(generator, device);
  auto engine = at::cuda::detail::createCUDAGenerator(device);
  engine.set_current_seed(seed);
  return engine;
}

template <typename Generator>
struct RandomFromToKernel {
  void operator()(at::TensorIteratorBase& iterator, uint64_t range, int64_t from,
                  const std::optional<Generator>& generator) const {
    if (iterator.numel() == 0) return;
    at::native::random_from_to_kernel(
        iterator, range, from, RandomRangeGenerator(iterator, generator));
  }

  void operator()(at::TensorIteratorBase& iterator,
                  const std::optional<Generator>& generator) const {
    if (iterator.numel() == 0) return;
    at::native::random_full_64_bits_range_kernel(
        iterator, RandomRangeGenerator(iterator, generator));
  }
};

inline at::Tensor& RandomFrom(at::Tensor& output, int64_t from,
                              std::optional<int64_t> to,
                              std::optional<at::Generator> generator) {
  return at::native::templates::random_from_to_impl<RandomFromToKernel, at::Generator>(
      output, from, to, std::move(generator));
}

}  // namespace at::native::flagos::vendor
