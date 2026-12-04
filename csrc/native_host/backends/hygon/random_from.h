// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/hip/HIPGeneratorImpl.h>
#include <ATen/native/DistributionTemplates.h>
#include <ATen/ops/empty.h>
#include <torch/library.h>

#include "../../../aten/backends/flagos/python_op_caller.h"
#include "../../../runtime/generator.h"
#include "precision_runtime.h"

namespace at::native {
void random_from_to_kernel(
    TensorIteratorBase&, uint64_t, int64_t, std::optional<at::Generator>);
void random_full_64_bits_range_kernel(
    TensorIteratorBase&, std::optional<at::Generator>);
void cauchy_kernel(TensorIteratorBase&, double, double, std::optional<at::Generator>);
void log_normal_kernel(TensorIteratorBase&, double, double, std::optional<at::Generator>);
void geometric_kernel(TensorIteratorBase&, double, std::optional<at::Generator>);
void launch_binomial_cuda_kernel(TensorIteratorBase&, at::CUDAGeneratorImpl*);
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

template <auto Kernel, typename Generator, typename... Parameters>
void DrawDistribution(at::TensorIteratorBase& iterator,
                      const std::optional<Generator>& generator,
                      Parameters... parameters) {
  VendorScope scope(iterator.tensor(0));
  Kernel(iterator, parameters..., RandomRangeGenerator(iterator, generator));
}

template <typename Generator>
struct CauchyKernel {
  void operator()(at::TensorIteratorBase& iterator, double median, double sigma,
                  const std::optional<Generator>& generator) const {
    DrawDistribution<at::native::cauchy_kernel>(iterator, generator, median, sigma);
  }
};

template <typename Generator>
struct LogNormalKernel {
  void operator()(at::TensorIteratorBase& iterator, double mean, double stddev,
                  const std::optional<Generator>& generator) const {
    DrawDistribution<at::native::log_normal_kernel>(iterator, generator, mean, stddev);
  }
};

template <typename Generator>
struct GeometricKernel {
  void operator()(at::TensorIteratorBase& iterator, double probability,
                  const std::optional<Generator>& generator) const {
    DrawDistribution<at::native::geometric_kernel>(iterator, generator, probability);
  }
};

inline at::Tensor& Cauchy(at::Tensor& output, double median, double sigma,
                          std::optional<at::Generator> generator) {
  return at::native::templates::cauchy_impl_<CauchyKernel, at::Generator>(
      output, median, sigma, std::move(generator));
}

inline at::Tensor& LogNormal(at::Tensor& output, double mean, double stddev,
                             std::optional<at::Generator> generator) {
  return at::native::templates::log_normal_impl_<LogNormalKernel, at::Generator>(
      output, mean, stddev, std::move(generator));
}

inline at::Tensor& Geometric(at::Tensor& output, double probability,
                             std::optional<at::Generator> generator) {
  return at::native::templates::geometric_impl_<GeometricKernel, at::Generator>(
      output, probability, std::move(generator));
}

inline at::Tensor Binomial(const at::Tensor& count, const at::Tensor& probability,
                           std::optional<at::Generator> generator) {
  TORCH_CHECK_VALUE(at::isFloatingType(count.scalar_type()),
      "binomial only supports floating-point dtypes for count, got: ", count.scalar_type());
  TORCH_CHECK_VALUE(at::isFloatingType(probability.scalar_type()),
      "binomial only supports floating-point dtypes for prob, got: ", probability.scalar_type());
  auto result = at::empty(count.sizes(), count.options());
  auto iterator = at::TensorIteratorConfig()
      .add_output(result)
      .add_const_input(count)
      .add_const_input(probability)
      .build();
  if (iterator.numel() != 0) {
    VendorScope scope(iterator.tensor(0));
    auto engine = RandomRangeGenerator(iterator, generator);
    at::native::launch_binomial_cuda_kernel(iterator, engine.get<at::CUDAGeneratorImpl>());
  }
  return result;
}

}  // namespace at::native::flagos::vendor

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("cauchy_", &at::native::flagos::vendor::Cauchy);
  m.impl("log_normal_", &at::native::flagos::vendor::LogNormal);
  m.impl("geometric_", &at::native::flagos::vendor::Geometric);
  m.impl("binomial", &at::native::flagos::vendor::Binomial);
}
