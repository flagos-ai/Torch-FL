// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/Dispatch_v2.h>
#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/core/PhiloxRNGEngine.h>
#include <ATen/core/TransformationHelper.h>
#include <ATen/native/DistributionTemplates.h>
#include <ATen/native/TensorFactories.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/random_native.h>
#include <ATen/ops/randperm_native.h>
#include <c10/core/DeviceGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <type_traits>

#include "aten/generated/ops.h"
#include "runtime/generator.h"

namespace at::native::flagos {
namespace {

enum class RandomRange { Default, Bounded, Full };

constexpr int kThreads = 256;

int BlocksFor(int64_t count) {
  return std::min<int64_t>(4096, 1 + (count - 1) / kThreads);
}

__device__ uint64_t NextUint64(at::Philox4_32& engine) {
  const uint64_t high = engine();
  return (high << 32) | engine();
}

void CheckCuda(cudaError_t status, const char* operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

template <typename Scalar, typename Probability>
__global__ void SampleBernoulli(Scalar* output, const Probability* probabilities,
                                int64_t count, uint64_t seed) {
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  at::Philox4_32 engine(seed, lane);
  for (int64_t i = lane; i < count; i += stride) {
    const auto p = probabilities[i];
    CUDA_KERNEL_ASSERT(p >= 0 && p <= 1);
    const double uniform = static_cast<double>(NextUint64(engine) >> 11) * 0x1.0p-53;
    output[i] = static_cast<Scalar>(uniform < p);
  }
}

template <typename Scalar>
__global__ void SampleIntegers(Scalar* output, int64_t count, uint64_t seed,
                               RandomRange mode, uint64_t span, int64_t lower) {
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  at::Philox4_32 engine(seed, lane);
  for (int64_t i = lane; i < count; i += stride) {
    const uint64_t sample = NextUint64(engine);
    if (mode == RandomRange::Bounded) {
      output[i] = at::transformation::uniform_int_from_to<Scalar>(sample, span, lower);
    } else if (mode == RandomRange::Full) {
      output[i] = at::transformation::uniform_int_full_range<Scalar>(sample);
    } else if constexpr (std::is_same_v<Scalar, uint64_t>) {
      output[i] = sample;
    } else {
      output[i] = at::transformation::uniform_int<Scalar>(sample);
    }
  }
}

__global__ void MakePermutationKeys(uint64_t* keys, int64_t* indices, int64_t count,
                                    uint64_t seed) {
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  at::Philox4_32 engine(seed, lane);
  for (int64_t i = lane; i < count; i += stride) {
    keys[i] = NextUint64(engine);
    indices[i] = i;
  }
}

template <typename Scalar>
__global__ void WritePermutation(const uint64_t* keys, int64_t* indices, Scalar* out,
                                 int64_t count, int64_t output_stride, uint64_t seed) {
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t start = lane; start < count; start += stride) {
    if (start != 0 && keys[start] == keys[start - 1]) continue;
    auto end = start + 1;
    while (end < count && keys[end] == keys[start]) ++end;
    // Radix sort is stable. Shuffle equal-key runs with independent Philox
    // subsequences so an index's initial position cannot break a random tie.
    if (end - start > 1) {
      at::Philox4_32 engine(seed, static_cast<uint64_t>(count) + start);
      for (auto i = end - 1; i > start; --i) {
        const uint64_t choices = i - start + 1;
        const uint64_t limit = (uint64_t{0} - choices) % choices;
        auto sample = NextUint64(engine);
        while (sample < limit) sample = NextUint64(engine);
        auto& selected = indices[start + sample % choices];
        const auto value = selected;
        selected = indices[i];
        indices[i] = value;
      }
    }
    for (auto i = start; i < end; ++i) {
      out[i * output_stride] = static_cast<Scalar>(indices[i]);
    }
  }
}

void FillRandom(TensorIteratorBase& iter, const std::optional<at::Generator>& generator,
                RandomRange mode, uint64_t span = 0, int64_t lower = 0) {
  const auto& output = iter.tensor(0);
  const auto dtype = output.scalar_type();
  TORCH_CHECK(mode != RandomRange::Full || dtype == at::kLong ||
                  dtype == at::kDouble || dtype == at::kFloat || dtype == at::kBFloat16,
              "the full int64 random_ range requires int64, float64, float32 or bfloat16");
  const c10::DeviceGuard guard(output.device());
  const auto device = output.device().index();
  const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
  // Dense layouts occupy one contiguous range of storage, even when transposed.
  auto storage = output.is_non_overlapping_and_dense()
      ? output : at::empty(output.sizes(), output.options());
  const auto count = storage.numel();
  AT_DISPATCH_V2(dtype, "flagos_nvidia_random", AT_WRAP([&] {
    const auto seed = c10::flagos::ReserveSeed(generator, device);
    SampleIntegers<<<BlocksFor(count), kThreads, 0, stream>>>(
        storage.mutable_data_ptr<scalar_t>(), count, seed, mode, span, lower);
  }), AT_EXPAND(AT_INTEGRAL_TYPES_V2), at::kBool, at::kFloat, at::kDouble,
      at::kHalf, at::kBFloat16);
  CheckCuda(cudaGetLastError(), "NVIDIA random_");
  if (!storage.is_same(output)) output.copy_(storage);
}

template <typename>
struct RandomKernel {
  void operator()(TensorIteratorBase& iter, const std::optional<at::Generator>& generator) {
    FillRandom(iter, generator, RandomRange::Default);
  }
};

template <typename>
struct RandomFromToKernel {
  void operator()(TensorIteratorBase& iter, uint64_t span, int64_t lower,
                  const std::optional<at::Generator>& generator) {
    FillRandom(iter, generator, RandomRange::Bounded, span, lower);
  }

  void operator()(TensorIteratorBase& iter, const std::optional<at::Generator>& generator) {
    FillRandom(iter, generator, RandomRange::Full);
  }
};

template <typename>
struct BernoulliTensorKernel {
  void operator()(at::Tensor& self, const at::Tensor& probabilities,
                  const std::optional<at::Generator>& generator) {
    TORCH_CHECK(at::isFloatingType(probabilities.scalar_type()),
                "expected probabilities tensor to have floating type, got ",
                probabilities.scalar_type());
    const c10::DeviceGuard guard(self.device());
    const auto device = self.device().index();
    const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
    const auto probability_type = self.scalar_type() == at::kDouble ? at::kDouble : at::kFloat;
    const auto device_probabilities = probabilities.to(at::TensorOptions()
        .device(self.device()).dtype(probability_type));
    const auto input = at::expand_inplace(self, device_probabilities)->contiguous();
    auto output = self.is_contiguous() ? self : at::empty(self.sizes(), self.options());
    at::assert_no_partial_overlap(output, input);
    AT_DISPATCH_ALL_TYPES_AND3(at::kHalf, at::kBFloat16, at::kBool, self.scalar_type(),
                              "flagos_nvidia_bernoulli_tensor", [&] {
      using probability_t = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
      const auto seed = c10::flagos::ReserveSeed(generator, device);
      const auto count = output.numel();
      SampleBernoulli<<<BlocksFor(count), kThreads, 0, stream>>>(
          output.mutable_data_ptr<scalar_t>(), input.const_data_ptr<probability_t>(), count, seed);
    });
    CheckCuda(cudaGetLastError(), "NVIDIA bernoulli_");
    if (!output.is_same(self)) self.copy_(output);
  }
};

// The existing NVIDIA normal_ route binds the published FlagGems generator.
// Reuse ATen's tensor-parameter checks and broadcasting around that sampler.
template <typename>
struct NormalInplaceKernel {
  void operator()(at::Tensor& self, double mean, double std,
                  const std::optional<at::Generator>& generator) {
    self.normal_(mean, std, generator);
  }
};

at::Tensor& BernoulliTensorNvidia(at::Tensor& self, const at::Tensor& probabilities,
                                  std::optional<at::Generator> generator) {
  TORCH_CHECK(self.device().is_privateuseone(), "expected a FlagOS output for bernoulli_");
  return templates::bernoulli_impl_<BernoulliTensorKernel, void>(self, probabilities, generator);
}

at::Tensor NormalTensorFloatNvidia(const at::Tensor& mean, double std,
                                   std::optional<at::Generator> generator) {
  return templates::normal_impl<NormalInplaceKernel, void>(mean, std, generator);
}

at::Tensor NormalFloatTensorNvidia(double mean, const at::Tensor& std,
                                   std::optional<at::Generator> generator) {
  return templates::normal_impl<NormalInplaceKernel, void>(mean, std, generator);
}

at::Tensor NormalTensorTensorNvidia(const at::Tensor& mean, const at::Tensor& std,
                                    std::optional<at::Generator> generator) {
  return templates::normal_impl<NormalInplaceKernel, void>(mean, std, generator);
}

at::Tensor& NormalTensorFloatOutNvidia(const at::Tensor& mean, double std,
                                       std::optional<at::Generator> generator, at::Tensor& out) {
  return templates::normal_out_impl<NormalInplaceKernel, void>(out, mean, std, generator);
}

at::Tensor& NormalFloatTensorOutNvidia(double mean, const at::Tensor& std,
                                       std::optional<at::Generator> generator, at::Tensor& out) {
  return templates::normal_out_impl<NormalInplaceKernel, void>(out, mean, std, generator);
}

at::Tensor& NormalTensorTensorOutNvidia(const at::Tensor& mean, const at::Tensor& std,
                                        std::optional<at::Generator> generator, at::Tensor& out) {
  return templates::normal_out_impl<NormalInplaceKernel, void>(out, mean, std, generator);
}

at::Tensor& RandomNvidia(at::Tensor& self, std::optional<at::Generator> generator) {
  if (!self.device().is_privateuseone()) return at::native::random_(self, generator);
  return templates::random_impl<RandomKernel, void>(self, generator);
}

at::Tensor& RandomFromNvidia(at::Tensor& self, int64_t from, std::optional<int64_t> to,
                             std::optional<at::Generator> generator) {
  if (!self.device().is_privateuseone()) return at::native::random_(self, from, to, generator);
  return templates::random_from_to_impl<RandomFromToKernel, void>(self, from, to, generator);
}

at::Tensor& RandomToNvidia(at::Tensor& self, int64_t to,
                           std::optional<at::Generator> generator) {
  if (!self.device().is_privateuseone()) return at::native::random_(self, to, generator);
  return RandomFromNvidia(self, 0, to, generator);
}

at::Tensor& RandpermOutNvidia(int64_t n, std::optional<at::Generator> generator,
                             at::Tensor& out) {
  if (!out.device().is_privateuseone()) return at::native::randperm_out_cpu(n, generator, out);
  TORCH_CHECK(n >= 0, "n must be non-negative, got ", n);
  const c10::DeviceGuard guard(out.device());
  at::native::check_supported_max_int_with_precision(n, out);
  out.resize_({n});
  if (n == 0) return out;
  at::assert_no_internal_overlap(out);
  const auto device = out.device().index();
  const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
  const auto options = out.options().dtype(at::kLong);
  auto keys = at::empty({n}, options);
  auto indices = at::empty({n}, options);
  auto sorted_keys = at::empty({n}, options);
  auto sorted_indices = at::empty({n}, options);
  auto* key_data = reinterpret_cast<uint64_t*>(keys.mutable_data_ptr<int64_t>());
  auto* sorted_key_data = reinterpret_cast<uint64_t*>(sorted_keys.mutable_data_ptr<int64_t>());
  auto* index_data = indices.mutable_data_ptr<int64_t>();
  auto* sorted_index_data = sorted_indices.mutable_data_ptr<int64_t>();
  size_t scratch_bytes = 0;
  CheckCuda(cub::DeviceRadixSort::SortPairs(nullptr, scratch_bytes, key_data, sorted_key_data,
      index_data, sorted_index_data, n, 0, 64, stream), "NVIDIA randperm sort sizing");
  auto scratch = at::empty({static_cast<int64_t>(std::max(size_t{1}, scratch_bytes))},
                           options.dtype(at::kByte));
  AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, out.scalar_type(), "flagos_nvidia_randperm", [&] {
    const auto seed = c10::flagos::ReserveSeed(generator, device);
    const auto blocks = BlocksFor(n);
    MakePermutationKeys<<<blocks, kThreads, 0, stream>>>(key_data, index_data, n, seed);
    CheckCuda(cudaGetLastError(), "NVIDIA randperm keys");
    CheckCuda(cub::DeviceRadixSort::SortPairs(scratch.data_ptr(), scratch_bytes, key_data,
        sorted_key_data, index_data, sorted_index_data, n, 0, 64, stream), "NVIDIA randperm sort");
    WritePermutation<<<blocks, kThreads, 0, stream>>>(
        sorted_key_data, sorted_index_data, out.mutable_data_ptr<scalar_t>(), n, out.stride(0), seed);
    CheckCuda(cudaGetLastError(), "NVIDIA randperm output");
  });
  return out;
}

}  // namespace

REGISTER_IMPL_TO_DISPATCHER(RandomInplaceFn, random_inplace_dispatcher,
                            Backend::kNvidia, RandomNvidia)
REGISTER_IMPL_TO_DISPATCHER(RandomInplaceFromFn, random_inplace_from_dispatcher,
                            Backend::kNvidia, RandomFromNvidia)
REGISTER_IMPL_TO_DISPATCHER(RandomInplaceToFn, random_inplace_to_dispatcher,
                            Backend::kNvidia, RandomToNvidia)
REGISTER_IMPL_TO_DISPATCHER(RandpermGeneratorOutFn, randperm_generator_out_dispatcher,
                            Backend::kNvidia, RandpermOutNvidia)
REGISTER_IMPL_TO_DISPATCHER(BernoulliInplaceTensorFn, bernoulli_inplace_tensor_dispatcher,
                            Backend::kNvidia, BernoulliTensorNvidia)
REGISTER_IMPL_TO_DISPATCHER(NormalTensorFloatFn, normal_tensor_float_dispatcher,
                            Backend::kNvidia, NormalTensorFloatNvidia)
REGISTER_IMPL_TO_DISPATCHER(NormalFloatTensorFn, normal_float_tensor_dispatcher,
                            Backend::kNvidia, NormalFloatTensorNvidia)
REGISTER_IMPL_TO_DISPATCHER(NormalTensorTensorFn, normal_tensor_tensor_dispatcher,
                            Backend::kNvidia, NormalTensorTensorNvidia)
REGISTER_IMPL_TO_DISPATCHER(NormalTensorFloatOutFn, normal_tensor_float_out_dispatcher,
                            Backend::kNvidia, NormalTensorFloatOutNvidia)
REGISTER_IMPL_TO_DISPATCHER(NormalFloatTensorOutFn, normal_float_tensor_out_dispatcher,
                            Backend::kNvidia, NormalFloatTensorOutNvidia)
REGISTER_IMPL_TO_DISPATCHER(NormalTensorTensorOutFn, normal_tensor_tensor_out_dispatcher,
                            Backend::kNvidia, NormalTensorTensorOutNvidia)

}  // namespace at::native::flagos
