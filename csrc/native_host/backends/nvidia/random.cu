// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/AccumulateType.h>
#include <ATen/Dispatch_v2.h>
#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/core/PhiloxRNGEngine.h>
#include <ATen/core/TransformationHelper.h>
#include <ATen/native/DistributionTemplates.h>
#include <ATen/native/Distributions.h>
#include <ATen/native/TensorFactories.h>
#include <ATen/ops/_sample_dirichlet_native.h>
#include <ATen/ops/_standard_gamma_grad_native.h>
#include <ATen/ops/_standard_gamma_native.h>
#include <ATen/ops/binomial_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/poisson_native.h>
#include <ATen/ops/random_native.h>
#include <ATen/ops/randperm_native.h>
#include <c10/core/DeviceGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstring>
#include <torch/library.h>
#include <flagos.h>

#include <algorithm>
#include <limits>
#include <type_traits>

#include "aten/generated/ops.h"
#include "runtime/generator.h"
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
#include "native_host/cuda_graph.h"
#endif

namespace at::native::flagos {
namespace {

// Explicit CUDA aliases use a per-generator Philox counter. Keep unrelated
// PrivateUse1 generators and the default RNG on their existing paths.
class ExplicitPhilox final : public c10::flagos::GeneratorImpl {
 public:
  explicit ExplicitPhilox(c10::DeviceIndex index) : c10::flagos::GeneratorImpl(index) {}
  void set_current_seed(uint64_t seed) override {
    at::CPUGeneratorImpl::set_current_seed(seed);
    offset_ = 0;
  }
  void set_offset(uint64_t value) override {
    TORCH_CHECK(value % 4 == 0, "Philox offset must be a multiple of four");
    offset_ = value;
  }
  uint64_t get_offset() const override { return offset_; }
  c10::intrusive_ptr<c10::TensorImpl> get_state() const override {
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
    c10::flagos::check_cuda_graph_rng();
#endif
    auto state = at::empty({16}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    uint64_t words[] = {current_seed(), offset_};
    std::memcpy(state.mutable_data_ptr(), words, sizeof(words));
    return state.getIntrusivePtr();
  }
  void set_state(const c10::TensorImpl& state) override {
    TORCH_CHECK(state.device().is_cpu() && state.dtype() == caffe2::TypeMeta::Make<uint8_t>() &&
                state.is_contiguous() && state.numel() == 16, "Expected 16 Philox state bytes");
    uint64_t words[2];
    std::memcpy(words, state.data(), sizeof(words));
    set_current_seed(words[0]);
    set_offset(words[1]);
  }
 private:
  ExplicitPhilox* clone_impl() const override {
    auto* copy = new ExplicitPhilox(device_.index());
    copy->set_current_seed(current_seed());
    copy->set_offset(offset_);
    return copy;
  }
  uint64_t offset_ = 0;
};

at::Generator MakeExplicitPhilox(int64_t device) {
  TORCH_CHECK(device >= 0 && device < c10::flagos::DeviceCount(), "Invalid generator device");
  return at::make_generator<ExplicitPhilox>(device);
}

__global__ void PhiloxNormal4(float* out, int64_t count, uint64_t seed, uint64_t offset,
                              float mean, float stddev) {
  const auto lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto lanes = int64_t(blockDim.x) * gridDim.x;
  curandStatePhilox4_32_10_t rng;
  curand_init(seed, lane, offset, &rng);
  for (auto i = lane; i < count; i += lanes * 4) {
    auto samples = curand_normal4(&rng);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (i + lanes * j < count) out[i + lanes * j] = (&samples.x)[j] * stddev + mean;
    }
  }
}

bool FillExplicitPhilox(at::Tensor out, at::Generator generator, double mean, double stddev) {
  auto* rng = dynamic_cast<ExplicitPhilox*>(generator.unsafeGetGeneratorImpl());
  if (!rng) return false;
  TORCH_CHECK(out.device() == generator.device(), "Generator and tensor devices differ");
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous(), "Expected contiguous FP32 noise");
  if (!out.numel()) return true;
  const c10::DeviceGuard guard(out.device());
  const int device = out.device().index();
  int sms, threads;
  TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
              cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) == cudaSuccess,
              "Could not query Philox launch limits");
  const int blocks = std::min<int64_t>(sms * (threads / 256), (out.numel() - 1) / 256 + 1);
  const uint64_t span = ((out.numel() - 1) / (blocks * 1024LL) + 1) * 4;
  uint64_t seed, offset;
  {
    std::lock_guard<std::mutex> lock(generator.mutex());
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
    c10::flagos::check_cuda_graph_rng();
#endif
    seed = rng->current_seed();
    offset = rng->get_offset();
    rng->set_offset(offset + span);
  }
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device));
  PhiloxNormal4<<<blocks, 256, 0, stream>>>(out.mutable_data_ptr<float>(), out.numel(),
                                           seed, offset, mean, stddev);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "CUDA Philox normal launch failed");
  return true;
}

TORCH_LIBRARY_FRAGMENT(torch_fl_rng, m) {
  m.def("make(int device) -> Generator?", MakeExplicitPhilox);
  m.def("normal_(Tensor(a!) out, Generator? generator, float mean, float stddev) -> bool",
        FillExplicitPhilox);
}

enum class RandomRange { Default, Bounded, Full };
enum class ScalarDistribution { Cauchy, Geometric, LogNormal };
enum class BinaryDistribution { Binomial, GammaGradient };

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

template <typename Math>
__device__ Math UniformInterior(curandStatePhilox4_32_10_t& state) {
  Math sample;
  if constexpr (std::is_same_v<Math, double>) {
    sample = curand_uniform_double(&state);
  } else {
    sample = curand_uniform(&state);
  }
  return sample == Math{1} ? Math{1} - std::numeric_limits<Math>::epsilon() / 2 : sample;
}

template <typename Math>
__device__ Math StandardNormal(curandStatePhilox4_32_10_t& state) {
  if constexpr (std::is_same_v<Math, double>) {
    return curand_normal_double(&state);
  } else {
    return curand_normal(&state);
  }
}

template <typename Math, bool Normal = false>
struct DrawDistributionValue {
  curandStatePhilox4_32_10_t& state;

  __device__ Math operator()() const {
    if constexpr (Normal) {
      return StandardNormal<Math>(state);
    } else {
      return UniformInterior<Math>(state);
    }
  }
};

template <typename Scalar, ScalarDistribution Distribution>
__global__ void SampleScalarDistribution(Scalar* output, int64_t count,
                                          uint64_t seed, double first, double second) {
  using Math = std::conditional_t<std::is_same_v<Scalar, double>, double, float>;
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  const auto parameter = static_cast<Math>(first);
  const auto scale = static_cast<Math>(second);
  curandStatePhilox4_32_10_t state;
  curand_init(seed, lane, 0, &state);
  for (int64_t i = lane; i < count; i += stride) {
    Math sample;
    if constexpr (Distribution == ScalarDistribution::LogNormal) {
      sample = at::transformation::log_normal(
          at::transformation::normal(StandardNormal<Math>(state), parameter, scale));
    } else if constexpr (Distribution == ScalarDistribution::Cauchy) {
      sample = at::transformation::cauchy(UniformInterior<Math>(state), parameter, scale);
    } else {
      sample = at::transformation::geometric(UniformInterior<Math>(state), parameter);
    }
    output[i] = static_cast<Scalar>(sample);
  }
}

template <typename Scalar>
__global__ void SamplePoisson(Scalar* output, const Scalar* rates,
                               int64_t count, uint64_t seed) {
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, lane, 0, &state);
  for (int64_t i = lane; i < count; i += stride) {
    const auto rate = static_cast<double>(rates[i]);
    CUDA_KERNEL_ASSERT(rate >= 0 && "Poisson rate must be non-negative");
    output[i] = static_cast<Scalar>(curand_poisson(&state, rate));
  }
}

template <typename Scalar>
__global__ void SampleGamma(Scalar* output, const Scalar* concentration,
                             int64_t count, uint64_t seed) {
  using Math = at::acc_type<Scalar, true>;
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, lane, 0, &state);
  using Uniform = DrawDistributionValue<Math>;
  using Normal = DrawDistributionValue<Math, true>;
  BaseSampler<Math, Uniform> uniform(Uniform{state});
  BaseSampler<Math, Normal> normal(Normal{state});
  const auto minimum = std::numeric_limits<Scalar>::min();
  for (int64_t i = lane; i < count; i += stride) {
    const auto sample = sample_gamma<Scalar, Math, Uniform, Normal>(
        concentration[i], uniform, normal);
    output[i] = sample < minimum ? minimum : sample;
  }
}

template <typename Scalar>
__global__ void NormalizeDirichlet(Scalar* output, const Scalar* totals,
                                    int64_t count, int64_t width) {
  using Math = at::acc_type<Scalar, true>;
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  const auto minimum = std::numeric_limits<Scalar>::min();
  const auto maximum = static_cast<Scalar>(
      Math{1} - static_cast<Math>(std::numeric_limits<Scalar>::epsilon()));
  for (int64_t i = lane; i < count; i += stride) {
    const auto ratio = static_cast<Scalar>(
        static_cast<Math>(output[i]) / static_cast<Math>(totals[i / width]));
    const auto lower_bounded = ratio < minimum ? minimum : ratio;
    output[i] = lower_bounded > maximum ? maximum : lower_bounded;
  }
}

template <typename Scalar, BinaryDistribution Distribution>
__global__ void EvaluateBinaryDistribution(Scalar* output, const Scalar* first,
                                            const Scalar* second, int64_t count,
                                            uint64_t seed) {
  using Math = at::acc_type<Scalar, true>;
  const int64_t lane = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  if constexpr (Distribution == BinaryDistribution::Binomial) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, lane, 0, &state);
    using Uniform = DrawDistributionValue<Math>;
    BaseSampler<Math, Uniform> uniform(Uniform{state});
    for (int64_t i = lane; i < count; i += stride) {
      const auto sampled = sample_binomial<Math, Math, Uniform>(
          static_cast<Math>(first[i]), static_cast<Math>(second[i]), uniform);
      output[i] = static_cast<Scalar>(sampled);
    }
  } else {
    for (int64_t i = lane; i < count; i += stride) {
      output[i] = standard_gamma_grad_one<Scalar, Math>(first[i], second[i]);
    }
  }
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

template <ScalarDistribution Distribution>
void FillScalarDistribution(TensorIteratorBase& iter,
                            const std::optional<at::Generator>& generator,
                            double first, double second) {
  const auto& output = iter.tensor(0);
  const c10::DeviceGuard guard(output.device());
  const auto device = output.device().index();
  const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
  auto storage = output.is_non_overlapping_and_dense()
      ? output : at::empty(output.sizes(), output.options());
  const auto count = storage.numel();
  const auto launch = [&](auto* data) {
    using Scalar = std::remove_pointer_t<decltype(data)>;
    const auto seed = c10::flagos::ReserveSeed(generator, device);
    SampleScalarDistribution<Scalar, Distribution><<<BlocksFor(count), kThreads, 0, stream>>>(
        data, count, seed, first, second);
  };
  if constexpr (Distribution == ScalarDistribution::Geometric) {
    AT_DISPATCH_ALL_TYPES_AND2(at::kHalf, at::kBFloat16, output.scalar_type(),
        "flagos_nvidia_geometric", [&] { launch(storage.mutable_data_ptr<scalar_t>()); });
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, output.scalar_type(),
        "flagos_nvidia_continuous_distribution",
        [&] { launch(storage.mutable_data_ptr<scalar_t>()); });
  }
  CheckCuda(cudaGetLastError(), "NVIDIA scalar distribution");
  if (!storage.is_same(output)) output.copy_(storage);
}

template <typename>
struct CauchyKernel {
  void operator()(TensorIteratorBase& iter, double median, double sigma,
                  const std::optional<at::Generator>& generator) {
    FillScalarDistribution<ScalarDistribution::Cauchy>(iter, generator, median, sigma);
  }
};

template <typename>
struct GeometricKernel {
  void operator()(TensorIteratorBase& iter, double probability,
                  const std::optional<at::Generator>& generator) {
    FillScalarDistribution<ScalarDistribution::Geometric>(iter, generator, probability, 0);
  }
};

template <typename>
struct LogNormalKernel {
  void operator()(TensorIteratorBase& iter, double mean, double std,
                  const std::optional<at::Generator>& generator) {
    FillScalarDistribution<ScalarDistribution::LogNormal>(iter, generator, mean, std);
  }
};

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

at::Tensor& CauchyNvidia(at::Tensor& self, double median, double sigma,
                         std::optional<at::Generator> generator) {
  return templates::cauchy_impl_<CauchyKernel, void>(self, median, sigma, generator);
}

at::Tensor& GeometricNvidia(at::Tensor& self, double probability,
                            std::optional<at::Generator> generator) {
  return templates::geometric_impl_<GeometricKernel, void>(self, probability, generator);
}

at::Tensor& LogNormalNvidia(at::Tensor& self, double mean, double std,
                            std::optional<at::Generator> generator) {
  return templates::log_normal_impl_<LogNormalKernel, void>(self, mean, std, generator);
}

at::Tensor PoissonNvidia(const at::Tensor& rates, std::optional<at::Generator> generator) {
  const c10::DeviceGuard guard(rates.device());
  auto output = at::empty(rates.sizes(), rates.options());
  const auto count = output.numel();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, rates.scalar_type(),
      "flagos_nvidia_poisson", [&] {
        if (count == 0) return;
        const auto input = rates.contiguous();
        const auto device = rates.device().index();
        const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
        const auto seed = c10::flagos::ReserveSeed(generator, device);
        SamplePoisson<<<BlocksFor(count), kThreads, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), input.const_data_ptr<scalar_t>(), count, seed);
        CheckCuda(cudaGetLastError(), "NVIDIA Poisson");
      });
  return output;
}

at::Tensor StandardGammaNvidia(const at::Tensor& concentration,
                                std::optional<at::Generator> generator) {
  const c10::DeviceGuard guard(concentration.device());
  auto output = at::empty(concentration.sizes(), concentration.options());
  const auto count = output.numel();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, concentration.scalar_type(),
      "flagos_nvidia_standard_gamma", [&] {
        if (count == 0) return;
        const auto input = concentration.contiguous();
        const auto device = concentration.device().index();
        const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
        const auto seed = c10::flagos::ReserveSeed(generator, device);
        SampleGamma<<<BlocksFor(count), kThreads, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), input.const_data_ptr<scalar_t>(), count, seed);
        CheckCuda(cudaGetLastError(), "NVIDIA standard gamma");
      });
  return output;
}

at::Tensor SampleDirichletNvidia(const at::Tensor& concentration,
                                  std::optional<at::Generator> generator) {
  const c10::DeviceGuard guard(concentration.device());
  auto output = StandardGammaNvidia(concentration, generator);
  const auto count = output.numel();
  if (count == 0) return output;
  const auto totals = output.sum(-1, true).contiguous();
  const auto width = output.dim() == 0 ? int64_t{1} : output.size(-1);
  const auto stream = reinterpret_cast<cudaStream_t>(
      ::GetCurrentStreamForDevice(output.device().index()));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, output.scalar_type(),
      "flagos_nvidia_sample_dirichlet", [&] {
        NormalizeDirichlet<<<BlocksFor(count), kThreads, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), totals.const_data_ptr<scalar_t>(), count, width);
      });
  CheckCuda(cudaGetLastError(), "NVIDIA Dirichlet normalization");
  return output;
}

template <BinaryDistribution Distribution>
at::Tensor BinaryDistributionNvidia(const at::Tensor& first, const at::Tensor& second,
                                     const std::optional<at::Generator>& generator) {
  const c10::DeviceGuard guard(first.device());
  auto output = at::empty(at::infer_size_dimvector(first.sizes(), second.sizes()),
                          first.options());
  auto iter = TensorIteratorConfig()
      .add_output(output)
      .add_const_input(first)
      .add_const_input(second)
      .build();
  const auto count = iter.numel();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, iter.input_dtype(),
      "flagos_nvidia_binary_distribution", [&] {
        if (count == 0) return;
        const at::NoNamesGuard names_guard;
        const auto a = first.expand(output.sizes()).contiguous();
        const auto b = second.expand(output.sizes()).contiguous();
        const auto device = output.device().index();
        const auto stream = reinterpret_cast<cudaStream_t>(::GetCurrentStreamForDevice(device));
        uint64_t seed = 0;
        if constexpr (Distribution == BinaryDistribution::Binomial) {
          seed = c10::flagos::ReserveSeed(generator, device);
        }
        EvaluateBinaryDistribution<scalar_t, Distribution><<<BlocksFor(count), kThreads, 0, stream>>>(
            output.mutable_data_ptr<scalar_t>(), a.const_data_ptr<scalar_t>(),
            b.const_data_ptr<scalar_t>(), count, seed);
        CheckCuda(cudaGetLastError(), "NVIDIA binary distribution");
      });
  return output;
}

at::Tensor BinomialNvidia(const at::Tensor& count, const at::Tensor& probability,
                          std::optional<at::Generator> generator) {
  return BinaryDistributionNvidia<BinaryDistribution::Binomial>(count, probability, generator);
}

at::Tensor StandardGammaGradNvidia(const at::Tensor& concentration,
                                    const at::Tensor& samples) {
  return BinaryDistributionNvidia<BinaryDistribution::GammaGradient>(
      concentration, samples, std::nullopt);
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

REGISTER_IMPL_TO_DISPATCHER(BinomialFn, binomial_dispatcher, Backend::kNvidia, BinomialNvidia)
REGISTER_IMPL_TO_DISPATCHER(BinomialOutFn, binomial_out_dispatcher,
                            Backend::kNvidia, at::native::binomial_out)
REGISTER_IMPL_TO_DISPATCHER(PrivStandardGammaFn, priv_standard_gamma_dispatcher,
                            Backend::kNvidia, StandardGammaNvidia)
REGISTER_IMPL_TO_DISPATCHER(PrivStandardGammaOutFn, priv_standard_gamma_out_dispatcher,
                            Backend::kNvidia, at::native::_standard_gamma_out)
REGISTER_IMPL_TO_DISPATCHER(PrivStandardGammaGradFn, priv_standard_gamma_grad_dispatcher,
                            Backend::kNvidia, StandardGammaGradNvidia)
REGISTER_IMPL_TO_DISPATCHER(PrivStandardGammaGradOutFn, priv_standard_gamma_grad_out_dispatcher,
                            Backend::kNvidia, at::native::_standard_gamma_grad_out)
REGISTER_IMPL_TO_DISPATCHER(PrivSampleDirichletFn, priv_sample_dirichlet_dispatcher,
                            Backend::kNvidia, SampleDirichletNvidia)
REGISTER_IMPL_TO_DISPATCHER(PrivSampleDirichletOutFn, priv_sample_dirichlet_out_dispatcher,
                            Backend::kNvidia, at::native::_sample_dirichlet_out)
REGISTER_IMPL_TO_DISPATCHER(CauchyInplaceFn, cauchy_inplace_dispatcher,
                            Backend::kNvidia, CauchyNvidia)
REGISTER_IMPL_TO_DISPATCHER(GeometricInplaceFn, geometric_inplace_dispatcher,
                            Backend::kNvidia, GeometricNvidia)
REGISTER_IMPL_TO_DISPATCHER(LogNormalInplaceFn, log_normal_inplace_dispatcher,
                            Backend::kNvidia, LogNormalNvidia)
REGISTER_IMPL_TO_DISPATCHER(PoissonFn, poisson_dispatcher, Backend::kNvidia, PoissonNvidia)
REGISTER_IMPL_TO_DISPATCHER(PoissonOutFn, poisson_out_dispatcher,
                            Backend::kNvidia, at::native::poisson_out)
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
