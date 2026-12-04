// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/Dispatch_v2.h>
#include <ATen/core/PhiloxRNGEngine.h>
#include <ATen/core/TransformationHelper.h>
#include <ATen/native/DistributionTemplates.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/random_native.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <type_traits>

#include "aten/generated/ops.h"
#include "runtime/generator.h"

namespace at::native::flagos {
namespace {

enum class RandomRange { Default, Bounded, Full };

template <typename Scalar>
__global__ void SampleIntegers(Scalar* output, int64_t count, uint64_t seed,
                               RandomRange mode, uint64_t span, int64_t lower) {
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  at::Philox4_32 engine(seed, lane);
  for (int64_t i = lane; i < count; i += stride) {
    const uint64_t high = engine();
    const uint64_t sample = (high << 32) | engine();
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
  constexpr int threads = 256;
  const auto blocks = std::min<int64_t>(4096, 1 + (count - 1) / threads);
  AT_DISPATCH_V2(dtype, "flagos_nvidia_random", AT_WRAP([&] {
    const auto seed = c10::flagos::ReserveSeed(generator, device);
    SampleIntegers<<<blocks, threads, 0, stream>>>(
        storage.mutable_data_ptr<scalar_t>(), count, seed, mode, span, lower);
  }), AT_EXPAND(AT_INTEGRAL_TYPES_V2), at::kBool, at::kFloat, at::kDouble,
      at::kHalf, at::kBFloat16);
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, "NVIDIA random_: ", cudaGetErrorString(status));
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

}  // namespace

REGISTER_IMPL_TO_DISPATCHER(RandomInplaceFn, random_inplace_dispatcher,
                            Backend::kNvidia, RandomNvidia)
REGISTER_IMPL_TO_DISPATCHER(RandomInplaceFromFn, random_inplace_from_dispatcher,
                            Backend::kNvidia, RandomFromNvidia)
REGISTER_IMPL_TO_DISPATCHER(RandomInplaceToFn, random_inplace_to_dispatcher,
                            Backend::kNvidia, RandomToNvidia)

}  // namespace at::native::flagos
