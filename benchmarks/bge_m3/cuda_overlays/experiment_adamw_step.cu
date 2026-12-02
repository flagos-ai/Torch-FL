// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <flagos.h>

namespace {

using at::Tensor;

template <bool Divide>
__global__ void pointwise_update(
    float* out, const float* first, const float* second, int64_t size, float alpha) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const float term = Divide ? first[i] / second[i] : first[i] * second[i];
  out[i] = __fmaf_rn(alpha, term, out[i]);
}

template <bool Divide>
Tensor& update(
    Tensor& out, const Tensor& first, const Tensor& second, const at::Scalar& alpha) {
  TORCH_CHECK(out.device() == first.device() && out.device() == second.device(),
              "AdamW tensors must be on the same device");
  TORCH_CHECK(out.scalar_type() == at::kFloat && first.scalar_type() == at::kFloat &&
                  second.scalar_type() == at::kFloat,
              "The H100 AdamW comparison requires FP32 operands");
  TORCH_CHECK(out.sizes() == first.sizes() && out.sizes() == second.sizes(),
              "The H100 AdamW comparison requires matching operand shapes");
  if (!out.numel()) return out;

  const c10::DeviceGuard guard(out.device());
  auto contiguous = out.contiguous();
  const auto left = first.contiguous();
  const auto right = second.contiguous();
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(out.device().index()));
  constexpr int threads = 256;
  pointwise_update<Divide><<<(out.numel() + threads - 1) / threads, threads, 0, stream>>>(
      contiguous.data_ptr<float>(),
      left.const_data_ptr<float>(),
      right.const_data_ptr<float>(),
      out.numel(),
      alpha.toFloat());
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
  if (!contiguous.is_same(out)) out.copy_(contiguous);
  return out;
}

__global__ void sqrt_kernel(float* output, const float* input, int64_t size) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) output[i] = sqrtf(input[i]);
}

Tensor sqrt_fp32(const Tensor& input) {
  TORCH_CHECK(input.scalar_type() == at::kFloat, "The H100 comparison requires FP32 sqrt");
  const c10::DeviceGuard guard(input.device());
  auto output = at::empty_like(input);
  if (!input.numel()) return output;
  const auto contiguous = input.contiguous();
  auto result = output.is_contiguous() ? output : at::empty(output.sizes(), output.options());
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  constexpr int threads = 256;
  sqrt_kernel<<<(input.numel() + threads - 1) / threads, threads, 0, stream>>>(
      result.data_ptr<float>(), contiguous.const_data_ptr<float>(), input.numel());
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
  if (!result.is_same(output)) output.copy_(result);
  return output;
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("sqrt", TORCH_FN(sqrt_fp32));
  m.impl("addcmul_", TORCH_FN(update<false>));
  m.impl("addcdiv_", TORCH_FN(update<true>));
}
