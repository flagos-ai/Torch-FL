// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/SharedReduceOps.h>
#include <c10/core/Allocator.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <flagos.h>

namespace at::cuda {
static inline void check(cudaError_t status) {
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}
static inline int warp_size() { return 32; }
static inline cudaStream_t getCurrentCUDAStream() {
  int device = -1;
  check(cudaGetDevice(&device));
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device));
}
static inline const cudaDeviceProp* getCurrentDeviceProperties() {
  thread_local cudaDeviceProp props{};
  thread_local int cached = -1;
  int device = -1;
  check(cudaGetDevice(&device));
  if (device != cached) {
    check(cudaGetDeviceProperties(&props, device));
    cached = device;
  }
  return &props;
}
}

namespace at::native::memory {
template <typename T, int Size>
struct alignas(sizeof(T) * Size) aligned_vector { T val[Size]; };

template <int Size, typename T>
__device__ aligned_vector<T, Size> load_vector(const T* base, uint32_t index) {
  return reinterpret_cast<const aligned_vector<T, Size>*>(base)[index];
}
}

#define C10_CUDA_KERNEL_LAUNCH_CHECK() ::at::cuda::check(cudaGetLastError())
#define AT_CUDA_CHECK(EXPR) ::at::cuda::check(EXPR)
#include "FlagOSReduce.cuh"

namespace {
using at::Tensor;
using at::native::gpu_reduce_kernel;

Tensor sum_dim(const Tensor& input, at::OptionalIntArrayRef dims, bool keepdim,
               std::optional<at::ScalarType> dtype) {
  const c10::DeviceGuard guard(input.device());
  if (input.scalar_type() == at::kLong && dtype.value_or(at::kLong) == at::kLong) {
    auto result = at::native::create_reduction_result(input, dims, keepdim, at::kLong);
    auto iter = at::meta::make_reduction(input, result, dims, keepdim, at::kLong);
    if (!iter.numel()) return result.zero_();
    gpu_reduce_kernel<int64_t, int64_t>(
        iter, at::native::func_wrapper<int64_t>(
                  [] GPU_LAMBDA(int64_t a, int64_t b) { return a + b; }));
    return result;
  }
  if (input.scalar_type() != at::kFloat || dtype.value_or(at::kFloat) != at::kFloat) {
    TORCH_CHECK(false, "NVIDIA precision route does not support this sum dtype or mode");
  }
  auto result = at::native::create_reduction_result(input, dims, keepdim, at::kFloat);
  auto iter = at::meta::make_reduction(input, result, dims, keepdim, at::kFloat);
  if (!iter.numel()) return result.zero_();
  gpu_reduce_kernel<float, float>(
      iter, at::native::func_wrapper<float>([] GPU_LAMBDA(float a, float b) { return a + b; }));
  return result;
}

Tensor sum_all(const Tensor& input, std::optional<at::ScalarType> dtype) {
  return sum_dim(input, std::nullopt, false, dtype);
}

Tensor mean_dim(const Tensor& input, at::OptionalIntArrayRef dims, bool keepdim,
                std::optional<at::ScalarType> dtype) {
  const c10::DeviceGuard guard(input.device());
  if (input.scalar_type() != at::kFloat || dtype.value_or(at::kFloat) != at::kFloat) {
    TORCH_CHECK(false, "NVIDIA precision route does not support this mean dtype or mode");
  }
  auto result = at::native::create_reduction_result(input, dims, keepdim, at::kFloat);
  auto iter = at::meta::make_reduction(input, result, dims, keepdim, at::kFloat);
  if (!iter.numel()) return result.fill_(std::numeric_limits<float>::quiet_NaN());
  const auto factor = static_cast<float>(iter.num_output_elements()) / iter.numel();
  gpu_reduce_kernel<float, float>(iter, at::native::MeanOps<float,float,float,float>{factor});
  return result;
}

Tensor mean_all(const Tensor& input, std::optional<at::ScalarType> dtype) {
  return mean_dim(input, std::nullopt, false, dtype);
}

Tensor vector_norm(const Tensor& input, const at::Scalar& ord, at::OptionalIntArrayRef dims,
                   bool keepdim, std::optional<at::ScalarType> dtype) {
  const c10::DeviceGuard guard(input.device());
  if (ord.toDouble() != 2 || input.scalar_type() != at::kFloat || dtype.value_or(at::kFloat) != at::kFloat) {
    TORCH_CHECK(false, "NVIDIA precision route does not support this linalg_vector_norm dtype or mode");
  }
  auto result = at::native::create_reduction_result(input, dims, keepdim, at::kFloat);
  auto iter = at::meta::make_reduction(input, result, dims, keepdim, at::kFloat);
  if (!iter.numel()) return result.zero_();
  gpu_reduce_kernel<float, float>(iter, at::native::NormTwoOps<float,float,float>{}, 0);
  return result;
}
// ColBERT and the original Sparse head require the CUDA value and first index.
std::tuple<Tensor, Tensor> max_dim(const Tensor& input, int64_t dim, bool keepdim) {
  TORCH_CHECK(input.scalar_type() == at::kFloat, "NVIDIA max.dim expects FP32 input");
  const c10::DeviceGuard guard(input.device());
  dim = at::maybe_wrap_dim(dim, input.dim());
  TORCH_CHECK(input.dim() == 0 || input.size(dim) != 0, "max(): empty reduction dimension");
  const at::IntArrayRef dims(&dim, 1);
  auto values = at::native::create_reduction_result(input, dims, keepdim, at::kFloat);
  auto indices = at::native::create_reduction_result(input, dims, keepdim, at::kLong);
  auto iter = at::meta::make_reduction(input, values, indices, dims, keepdim, at::kFloat, at::kLong);
  if (iter.numel()) {
    using Ops = at::native::MaxOps<float>;
    gpu_reduce_kernel<float, float>(
        iter, Ops{}, Ops::arg_t{-std::numeric_limits<float>::infinity(), 0});
  }
  return {values, indices};
}
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("max.dim", TORCH_FN(max_dim));
  m.impl("sum.dim_IntList", TORCH_FN(sum_dim));
  m.impl("sum", TORCH_FN(sum_all));
  m.impl("mean.dim", TORCH_FN(mean_dim));
  m.impl("mean", TORCH_FN(mean_all));
  m.impl("linalg_vector_norm", TORCH_FN(vector_norm));
}
