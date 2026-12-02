// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <flagos.h>

namespace {
using at::Tensor;

__global__ void gelu_kernel(const float* input, const float* grad, float* output, int64_t count) {
  constexpr float alpha = M_SQRT1_2;
  constexpr float beta = M_2_SQRTPI * M_SQRT1_2 * 0.5f;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto x = input[i];
  if (grad) {
    const auto cdf = 0.5f * (1.f + ::erf(x * alpha));
    const auto pdf = ::expf(-0.5f * x * x) * beta;
    output[i] = grad[i] * (cdf + x * pdf);
  } else {
    output[i] = x * 0.5f * (1.f + ::erf(x * alpha));
  }
}

Tensor apply_gelu(const Tensor& input, const Tensor& grad, std::string_view approximate) {
  const c10::DeviceGuard guard(input.device());
  TORCH_CHECK(input.scalar_type() == at::kFloat && approximate == "none",
              "experiment requires exact FP32 GELU");
  const auto x = input.contiguous();
  const auto upstream = grad.defined() ? grad.contiguous() : grad;
  auto output = at::empty_like(x);
  if (!output.numel()) return output;
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  constexpr int threads = 256;
  gelu_kernel<<<(x.numel() + threads - 1) / threads, threads, 0, stream>>>(
      x.const_data_ptr<float>(), upstream.defined() ? upstream.const_data_ptr<float>() : nullptr,
      output.data_ptr<float>(), x.numel());
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
  return output;
}

Tensor gelu(const Tensor& input, std::string_view approximate) {
  return apply_gelu(input, Tensor{}, approximate);
}

Tensor gelu_backward(const Tensor& grad, const Tensor& input, std::string_view approximate) {
  return apply_gelu(input, grad, approximate);
}
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("gelu", TORCH_FN(gelu));
  m.impl("gelu_backward", TORCH_FN(gelu_backward));
}
