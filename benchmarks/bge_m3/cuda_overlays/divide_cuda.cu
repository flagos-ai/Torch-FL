// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

namespace {

using at::Tensor;
constexpr int kMaxDimensions = 64;
constexpr int kThreads = 256;

struct Layout {
  int dimensions;
  int64_t shape[kMaxDimensions];
  int64_t strides[3][kMaxDimensions];
};

template <bool TensorDivisor, bool Contiguous>
__global__ void divide_kernel(float* output, const float* input, const float* divisor,
                              float reciprocal, int64_t count, Layout layout) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (auto position = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       position < count; position += step) {
    auto out_offset = position;
    auto in_offset = position;
    auto divisor_offset = position;
    if constexpr (!Contiguous) {
      out_offset = in_offset = divisor_offset = 0;
      auto index = position;
      // TensorIterator stores the fastest-varying dimension first.
      for (int dim = 0; dim < layout.dimensions; ++dim) {
        const auto coordinate = index % layout.shape[dim];
        index /= layout.shape[dim];
        out_offset += coordinate * layout.strides[0][dim];
        in_offset += coordinate * layout.strides[1][dim];
        if constexpr (TensorDivisor) {
          divisor_offset += coordinate * layout.strides[2][dim];
        }
      }
    }
    if constexpr (TensorDivisor) {
      output[out_offset] = __fdiv_rn(input[in_offset], divisor[divisor_offset]);
    } else {
      output[out_offset] = __fmul_rn(input[in_offset], reciprocal);
    }
  }
}

template <bool TensorDivisor>
Tensor launch(at::TensorIterator& iter, float reciprocal, c10::Device device) {
  const auto count = iter.numel();
  if (!count) return iter.output();
  auto* output = static_cast<float*>(iter.data_ptr(0));
  const auto* input = static_cast<const float*>(iter.data_ptr(1));
  const float* divisor = nullptr;
  if constexpr (TensorDivisor) {
    divisor = static_cast<const float*>(iter.data_ptr(2));
  }
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto blocks = std::min<int64_t>(65535, (count - 1) / kThreads + 1);
  Layout layout{};
  const bool contiguous = iter.is_contiguous();
  if (contiguous) {
    divide_kernel<TensorDivisor, true><<<blocks, kThreads, 0, stream>>>(
        output, input, divisor, reciprocal, count, layout);
  } else {
    TORCH_CHECK(iter.ndim() <= kMaxDimensions, "BGE training divide has too many dimensions");
    layout.dimensions = iter.ndim();
    for (int dim = 0; dim < layout.dimensions; ++dim) {
      layout.shape[dim] = iter.shape()[dim];
      for (int op = 0; op < iter.ntensors(); ++op) {
        layout.strides[op][dim] = iter.strides(op)[dim] / static_cast<int64_t>(sizeof(float));
      }
    }
    divide_kernel<TensorDivisor, false><<<blocks, kThreads, 0, stream>>>(
        output, input, divisor, reciprocal, count, layout);
  }
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
  return iter.output();
}

void check_input(const Tensor& input) {
  TORCH_CHECK(input.is_privateuseone() && input.scalar_type() == at::kFloat &&
                  input.layout() == at::kStrided && !input.is_neg(),
              "BGE training divide requires a strided FP32 FlagOS numerator");
}

Tensor reciprocal_multiply(const Tensor& input, double divisor) {
  const c10::DeviceGuard guard(input.device());
  Tensor output;
  auto iter = at::TensorIterator::unary_op(output, input);
  // ATen CUDA true division forms the reciprocal of a CPU scalar in double.
  const auto reciprocal = static_cast<float>(1.0 / divisor);
  return launch<false>(iter, reciprocal, input.device());
}

Tensor divide_scalar(const Tensor& input, const at::Scalar& divisor) {
  check_input(input);
  TORCH_CHECK(!divisor.isComplex(), "BGE training divide requires a real divisor");
  return reciprocal_multiply(input, divisor.toDouble());
}

Tensor divide_tensor(const Tensor& input, const Tensor& divisor) {
  check_input(input);
  const bool integral = c10::isIntegralType(divisor.scalar_type(), true);
  if (divisor.device().is_cpu() && divisor.dim() == 0) {
    TORCH_CHECK(integral || divisor.is_floating_point(),
                "BGE training divide requires a real CPU scalar divisor");
    return reciprocal_multiply(input, divisor.item<double>());
  }
  TORCH_CHECK(divisor.device() == input.device() && divisor.layout() == at::kStrided &&
                  !divisor.is_neg() && (integral || divisor.scalar_type() == at::kFloat),
              "BGE training divide requires a strided FP32 or integral divisor on the same device");
  const c10::DeviceGuard guard(input.device());
  auto denominator = integral ? divisor.to(at::kFloat) : divisor;
  Tensor output;
  auto iter = at::TensorIterator::binary_float_op(output, input, denominator);
  return launch<true>(iter, 0.0f, input.device());
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("div.Tensor", TORCH_FN(divide_tensor));
  m.impl("div.Scalar", TORCH_FN(divide_scalar));
}
