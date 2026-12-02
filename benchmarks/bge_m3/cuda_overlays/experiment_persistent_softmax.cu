// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <flagos.h>

namespace at::cuda {
static inline int warp_size() { return 32; }
static inline cudaStream_t getCurrentCUDAStream() {
  int device = -1;
  const auto status = cudaGetDevice(&device);
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device));
}
}

#define C10_CUDA_KERNEL_LAUNCH_CHECK() \
  do { const auto status = cudaGetLastError(); \
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status)); \
  } while (false)
#include <ATen/native/cuda/PersistentSoftmax.cuh>

namespace {
using at::Tensor;

template <bool log_softmax>
Tensor softmax(const Tensor& input, int64_t dim, bool half_to_float) {
  const c10::DeviceGuard guard(input.device());
  const auto last_dim = at::maybe_wrap_dim(dim, input.dim());
  TORCH_CHECK(input.scalar_type() == at::kFloat && !half_to_float && input.dim() > 0 &&
              last_dim == input.dim() - 1 && input.size(last_dim) <= 2048,
              "experiment requires last-dimension FP32 softmax with at most 2048 elements");
  const auto contiguous = input.contiguous();
  auto result = at::empty_like(contiguous);
  if (!result.numel()) return result;
  const auto cols = input.size(last_dim);
  dispatch_softmax_forward<float, float, float, log_softmax, false>(
      result.data_ptr<float>(), contiguous.const_data_ptr<float>(), cols, cols,
      input.numel() / cols);
  return result;
}

template <bool log_softmax>
Tensor softmax_backward(const Tensor& grad, const Tensor& output, int64_t dim,
                        at::ScalarType input_dtype) {
  const c10::DeviceGuard guard(grad.device());
  const auto last_dim = at::maybe_wrap_dim(dim, grad.dim());
  TORCH_CHECK(grad.scalar_type() == at::kFloat && input_dtype == at::kFloat && grad.dim() > 0 &&
              last_dim == grad.dim() - 1 && grad.size(last_dim) <= 1024,
              "experiment requires last-dimension FP32 softmax gradient with at most 1024 elements");
  const auto contiguous = output.contiguous();
  const auto upstream = (log_softmax ? grad : grad * output).contiguous();
  auto result = at::empty_like(contiguous);
  if (!result.numel()) return result;
  const auto cols = grad.size(last_dim);
  dispatch_softmax_backward<float, float, float, log_softmax, false>(
      result.data_ptr<float>(), upstream.const_data_ptr<float>(), contiguous.const_data_ptr<float>(),
      cols, cols, grad.numel() / cols);
  return result;
}
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("_softmax", TORCH_FN(softmax<false>));
  m.impl("_log_softmax", TORCH_FN(softmax<true>));
  m.impl("_softmax_backward_data", TORCH_FN(softmax_backward<false>));
  m.impl("_log_softmax_backward_data", TORCH_FN(softmax_backward<true>));
}
