// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "normalization.h"

#include <ATen/Context.h>
#include <ATen/core/grad_mode.h>
#include <ATen/native/layer_norm.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/llvmMathExtras.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <flagos.h>
#include <math_constants.h>

#include <algorithm>
#include <limits>

namespace flagos::nvidia {
namespace {

namespace cg = cooperative_groups;

constexpr int kWarp = 32;
constexpr int kRowThreads = 128;
constexpr int kVectorWidth = 4;
constexpr unsigned kWarpMask = 0xffffffffu;

struct alignas(16) Vector {
  float values[kVectorWidth];
};

struct Moments {
  float mean;
  float m2;
};

__device__ Moments MergeMoments(Moments a, Moments b, float count) {
  // The aligned rows have equal counts in every pair of the merge tree.
  const float delta = a.mean - b.mean;
  return {(a.mean * 0.5f) + (b.mean * 0.5f),
          fmaf(delta * delta, count * 0.5f, a.m2 + b.m2)};
}

__global__ void OrderedLayerNorm(const Vector* input, const Vector* weight,
                                 const Vector* bias, Vector* output, float* mean,
                                 float* rstd, int width, float epsilon) {
  const int vectors = width / kVectorWidth;
  const auto base = int64_t(blockIdx.x) * vectors;
  Moments moments{};
  float count = 0;
  for (int v = threadIdx.x; v < vectors; v += kRowThreads) {
    const auto row = input[base + v];
#pragma unroll
    for (const float x : row.values) {
      const float delta = x - moments.mean;
      count += 1.0f;
      moments.mean = fmaf(delta, __frcp_rn(count), moments.mean);
      moments.m2 = fmaf(delta, x - moments.mean, moments.m2);
    }
  }

#pragma unroll
  for (int gap = kWarp / 2; gap; gap /= 2) {
    const Moments partner{__shfl_down_sync(kWarpMask, moments.mean, gap),
                          __shfl_down_sync(kWarpMask, moments.m2, gap)};
    moments = MergeMoments(moments, partner, count);
    count *= 2.0f;
  }
  __shared__ Moments warps[kRowThreads / kWarp];
  if (threadIdx.x % kWarp == 0) warps[threadIdx.x / kWarp] = moments;
  __syncthreads();
  if (threadIdx.x == 0) {
    const auto first = MergeMoments(warps[0], warps[2], count);
    const auto second = MergeMoments(warps[1], warps[3], count);
    const auto row = MergeMoments(first, second, count * 2.0f);
    const auto inverse = rsqrtf(__fadd_rn(row.m2 / float(width), epsilon));
    warps[0] = {row.mean, inverse};
    mean[blockIdx.x] = row.mean;
    rstd[blockIdx.x] = inverse;
  }
  __syncthreads();
  const auto row = warps[0];
  for (int v = threadIdx.x; v < vectors; v += kRowThreads) {
    const auto x = input[base + v];
    const auto gamma = weight[v];
    const auto beta = bias[v];
    Vector result;
#pragma unroll
    for (int j = 0; j < kVectorWidth; ++j) {
      const float scaled = (x.values[j] - row.mean) * row.m2;
      result.values[j] = fmaf(gamma.values[j], scaled, beta.values[j]);
    }
    output[base + v] = result;
  }
}

struct RowGradient {
  float sum;
  float scaled_sum;
};

__device__ RowGradient WarpSum(RowGradient x) {
#pragma unroll
  for (int gap = kWarp / 2; gap; gap /= 2) {
    x.sum += __shfl_down_sync(kWarpMask, x.sum, gap);
    x.scaled_sum += __shfl_down_sync(kWarpMask, x.scaled_sum, gap);
  }
  return x;
}

__global__ void OrderedLayerNormInputGrad(
    const Vector* gradient, const Vector* input, const float* mean, const float* rstd,
    const Vector* weight, Vector* grad_input, int width) {
  const int vectors = width / kVectorWidth;
  const auto base = int64_t(blockIdx.x) * vectors;
  const float row_mean = mean[blockIdx.x];
  const float inverse = rstd[blockIdx.x];
  RowGradient sums{};
  for (int v = threadIdx.x; v < vectors; v += kRowThreads) {
    const auto dy = gradient[base + v];
    const auto x = input[base + v];
    const auto gamma = weight[v];
#pragma unroll
    for (int j = 0; j < kVectorWidth; ++j) {
      const float weighted = __fmul_rn(dy.values[j], gamma.values[j]);
      sums.sum = __fadd_rn(sums.sum, weighted);
      sums.scaled_sum = fmaf(weighted * (x.values[j] - row_mean),
                             inverse, sums.scaled_sum);
    }
  }
  sums = WarpSum(sums);
  __shared__ RowGradient partial[kRowThreads / kWarp];
  if (threadIdx.x % kWarp == 0) partial[threadIdx.x / kWarp] = sums;
  __syncthreads();
  if (threadIdx.x < kWarp) {
    sums = WarpSum(threadIdx.x < kRowThreads / kWarp ? partial[threadIdx.x] : RowGradient{});
    if (threadIdx.x == 0) partial[0] = sums;
  }
  __syncthreads();
  sums = partial[0];
  const float factor = inverse / float(width);
  for (int v = threadIdx.x; v < vectors; v += kRowThreads) {
    const auto dy = gradient[base + v];
    const auto x = input[base + v];
    const auto gamma = weight[v];
    Vector result;
#pragma unroll
    for (int j = 0; j < kVectorWidth; ++j) {
      const float normalized = (x.values[j] - row_mean) * inverse;
      const float correction = normalized * sums.scaled_sum;
      const float value = fmaf(float(width) * gamma.values[j], dy.values[j], -correction);
      result.values[j] = (value - sums.sum) * factor;
    }
    grad_input[base + v] = result;
  }
}

template <int Groups>
__global__ void OrderedLayerNormAffineGrad(const float* gradient, const float* input,
                                           const float* mean, const float* rstd,
                                           float* grad_weight, float* grad_bias,
                                           int rows, int width) {
  constexpr int rows_per_group = 8;
  const int channel = blockIdx.x * kWarp + threadIdx.x;
  float dg = 0;
  float db = 0;
  for (int base = threadIdx.y * rows_per_group; base < rows; base += Groups * rows_per_group) {
#pragma unroll
    for (int offset = 0; offset < rows_per_group; ++offset) {
      const int row = base + offset;
      const auto index = int64_t(row) * width + channel;
      const float dy = gradient[index];
      if (grad_weight) dg = fmaf(dy * (input[index] - mean[row]), rstd[row], dg);
      if (grad_bias) db += dy;
    }
  }
  if constexpr (Groups > 1) {
    // Transpose the partials so each warp reduces one channel, in row-group order.
    __shared__ float weight_parts[Groups][kWarp + 1];
    __shared__ float bias_parts[Groups][kWarp + 1];
    weight_parts[threadIdx.y][threadIdx.x] = dg;
    bias_parts[threadIdx.y][threadIdx.x] = db;
    __syncthreads();
    for (int col = threadIdx.y; col < kWarp; col += Groups) {
      RowGradient part{};
      if (threadIdx.x < Groups) {
        part.sum = weight_parts[threadIdx.x][col];
        part.scaled_sum = bias_parts[threadIdx.x][col];
      }
#pragma unroll
      for (int gap = Groups / 2; gap; gap /= 2) {
        part.sum += __shfl_xor_sync(kWarpMask, part.sum, gap);
        part.scaled_sum += __shfl_xor_sync(kWarpMask, part.scaled_sum, gap);
      }
      if (threadIdx.x == 0) {
        const int feature = blockIdx.x * kWarp + col;
        if (grad_weight) grad_weight[feature] = part.sum;
        if (grad_bias) grad_bias[feature] = part.scaled_sum;
      }
    }
  } else {
    if (grad_weight) grad_weight[channel] = dg;
    if (grad_bias) grad_bias[channel] = db;
  }
}

template <int Lanes, int Items, bool Log, bool Backward>
__global__ void OrderedSoftmax(const float* input, const float* gradient, float* output,
                               int rows, int width) {
  const int row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
  const int lane = threadIdx.x % Lanes;
  const int64_t base = int64_t(row) * width;
  float values[Items];
  float grads[Items];
  float maximum = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = lane + i * Lanes;
    const bool present = row < rows && col < width;
    values[i] = present ? input[base + col] : (Backward ? 0.0f : -CUDART_INF_F);
    if constexpr (Backward) {
      const auto dy = present ? gradient[base + col] : 0.0f;
      grads[i] = Log ? dy : __fmul_rn(dy, values[i]);
    } else {
      maximum = maximum > values[i] ? maximum : values[i];
    }
  }
  if constexpr (!Backward) {
#pragma unroll
    for (int gap = Lanes / 2; gap; gap /= 2) {
      const float other = __shfl_xor_sync(kWarpMask, maximum, gap, Lanes);
      maximum = maximum < other ? other : maximum;
    }
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    if constexpr (Backward) {
      sum += grads[i];
    } else {
      values[i] -= maximum;
      const float exponential = expf(values[i]);
      sum += exponential;
      if constexpr (!Log) values[i] = exponential;
    }
  }
#pragma unroll
  for (int gap = Lanes / 2; gap; gap /= 2) {
    sum += __shfl_xor_sync(kWarpMask, sum, gap, Lanes);
  }
  if constexpr (Log && !Backward) sum = logf(sum);
  if (row >= rows) return;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = lane + i * Lanes;
    if (col >= width) continue;
    float result;
    if constexpr (Backward) {
      const float denominator = Log ? expf(values[i]) : values[i];
      result = fmaf(-sum, denominator, grads[i]);
    } else if constexpr (Log) {
      result = values[i] - sum;
    } else {
      result = __fdiv_rn(values[i], sum);
    }
    output[base + col] = result;
  }
}

template <int Padded, bool Log, bool Backward>
void SoftmaxOnStream(const float* input, const float* gradient, float* output,
                     int rows, int width, cudaStream_t stream) {
  constexpr int lanes = std::min(Padded, kWarp);
  constexpr int rows_per_block = kRowThreads / lanes;
  OrderedSoftmax<lanes, Padded / lanes, Log, Backward>
      <<<(rows - 1) / rows_per_block + 1, kRowThreads, 0, stream>>>(
          input, gradient, output, rows, width);
}

template <bool Log, bool Backward>
cudaError_t LaunchSoftmax(const float* input, const float* gradient, float* output,
                          int rows, int width, cudaStream_t stream) {
  int padded = 1;
  while (padded < width) padded *= 2;
  switch (padded) {
#define FLAGOS_SOFTMAX_CASE(Padded)                                                  \
    case Padded:                                                                    \
      SoftmaxOnStream<Padded, Log, Backward>(input, gradient, output, rows, width, stream); \
      break
    FLAGOS_SOFTMAX_CASE(1);
    FLAGOS_SOFTMAX_CASE(2);
    FLAGOS_SOFTMAX_CASE(4);
    FLAGOS_SOFTMAX_CASE(8);
    FLAGOS_SOFTMAX_CASE(16);
    FLAGOS_SOFTMAX_CASE(32);
    FLAGOS_SOFTMAX_CASE(64);
    FLAGOS_SOFTMAX_CASE(128);
    FLAGOS_SOFTMAX_CASE(256);
    FLAGOS_SOFTMAX_CASE(512);
    FLAGOS_SOFTMAX_CASE(1024);
#undef FLAGOS_SOFTMAX_CASE
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

constexpr int kNormThreads = 128;
constexpr int kNormVectorWidth = 4;
struct alignas(8) NormVector { __nv_bfloat16 values[kNormVectorWidth]; };
struct NormMoments { float mean, squared_delta, samples; };

__device__ NormMoments CombineMoments(NormMoments current, NormMoments incoming) {
  const float count = current.samples + incoming.samples;
  if (!count) return {};
  const float inverse = 1.0f / count;
  const float incoming_weight = incoming.samples * inverse;
  const float current_weight = current.samples * inverse;
  const float delta = current.mean - incoming.mean;
  return {incoming_weight * incoming.mean + current_weight * current.mean,
          incoming.squared_delta + current.squared_delta +
              delta * delta * incoming.samples * current_weight,
          count};
}

__global__ void LayerNorm(const NormVector* input, const NormVector* weight,
                          const NormVector* bias, NormVector* output, float* mean,
                          float* rstd, int width, float epsilon) {
  const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  const int vectors = width / kNormVectorWidth;
  const auto base = int64_t(blockIdx.x) * vectors;
  NormMoments moments{};
  for (int index = threadIdx.x; index < vectors; index += kNormThreads) {
    const auto items = input[base + index];
    #pragma unroll
    for (const auto item : items.values) {
      const float value = __bfloat162float(item);
      const float delta = value - moments.mean;
      moments.samples += 1.0f;
      moments.mean += delta * (1.0f / moments.samples);
      moments.squared_delta += delta * (value - moments.mean);
    }
  }
  for (int offset = 16; offset; offset /= 2) {
    moments = CombineMoments(moments,
        {warp.shfl_down(moments.mean, offset), warp.shfl_down(moments.squared_delta, offset),
         warp.shfl_down(moments.samples, offset)});
  }
  __shared__ NormMoments partials[kNormThreads / 32];
  if (!warp.thread_rank()) partials[threadIdx.x / 32] = moments;
  __syncthreads();
  if (threadIdx.x == 0) {
    // Preserve the two-stage warp reduction used for aligned CUDA rows.
    const auto row = CombineMoments(CombineMoments(partials[0], partials[2]),
                                    CombineMoments(partials[1], partials[3]));
    partials[0].mean = row.mean;
    partials[0].squared_delta = rsqrtf(row.squared_delta / float(width) + epsilon);
    mean[blockIdx.x] = partials[0].mean;
    rstd[blockIdx.x] = partials[0].squared_delta;
  }
  __syncthreads();
  const auto stats = partials[0];
  for (int index = threadIdx.x; index < vectors; index += kNormThreads) {
    const auto values = input[base + index];
    const auto weights = weight[index];
    const auto offsets = bias[index];
    NormVector result;
    #pragma unroll
    for (int element = 0; element < kNormVectorWidth; ++element) {
      const float value = __bfloat162float(values.values[element]);
      const float normalized = stats.squared_delta * (value - stats.mean);
      result.values[element] = __float2bfloat16_rn(fmaf(
          __bfloat162float(weights.values[element]), normalized,
          __bfloat162float(offsets.values[element])));
    }
    output[base + index] = result;
  }
}

cudaError_t LaunchOrderedLayerNorm(const float* input, const float* weight, const float* bias,
                                   float* output, float* mean, float* rstd,
                                   int rows, int width, float epsilon, cudaStream_t stream) {
  OrderedLayerNorm<<<rows, kRowThreads, 0, stream>>>(
      reinterpret_cast<const Vector*>(input), reinterpret_cast<const Vector*>(weight),
      reinterpret_cast<const Vector*>(bias), reinterpret_cast<Vector*>(output),
      mean, rstd, width, epsilon);
  return cudaGetLastError();
}

cudaError_t LaunchOrderedLayerNormBackward(
    const float* gradient, const float* input, const float* mean, const float* rstd,
    const float* weight, float* grad_input, float* grad_weight, float* grad_bias,
    int rows, int width, cudaStream_t stream) {
  if (grad_input) {
    OrderedLayerNormInputGrad<<<rows, kRowThreads, 0, stream>>>(
        reinterpret_cast<const Vector*>(gradient), reinterpret_cast<const Vector*>(input),
        mean, rstd, reinterpret_cast<const Vector*>(weight),
        reinterpret_cast<Vector*>(grad_input), width);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (!(grad_weight || grad_bias)) return cudaSuccess;
  const int blocks = width / kWarp;
  if (rows < 64) {
    OrderedLayerNormAffineGrad<1><<<blocks, kWarp, 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  } else if (rows < 128) {
    OrderedLayerNormAffineGrad<8><<<blocks, dim3(kWarp, 8), 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  } else if (rows < 256) {
    OrderedLayerNormAffineGrad<16><<<blocks, dim3(kWarp, 16), 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  } else {
    OrderedLayerNormAffineGrad<32><<<blocks, dim3(kWarp, 32), 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  }
  return cudaGetLastError();
}

cudaError_t LaunchOrderedSoftmax(const float* input, const float* gradient, float* output,
                                  int rows, int width, bool log, cudaStream_t stream) {
  if (log) {
    if (gradient) return LaunchSoftmax<true, true>(input, gradient, output, rows, width, stream);
    return LaunchSoftmax<true, false>(input, nullptr, output, rows, width, stream);
  }
  if (gradient) return LaunchSoftmax<false, true>(input, gradient, output, rows, width, stream);
  return LaunchSoftmax<false, false>(input, nullptr, output, rows, width, stream);
}

cudaError_t LaunchLayerNorm(const void* input, const void* weight, const void* bias,
                            void* output, float* mean, float* rstd, int rows,
                            int width, float epsilon, cudaStream_t stream) {
  LayerNorm<<<rows, kNormThreads, 0, stream>>>(
      static_cast<const NormVector*>(input), static_cast<const NormVector*>(weight),
      static_cast<const NormVector*>(bias), static_cast<NormVector*>(output),
      mean, rstd, width, epsilon);
  return cudaGetLastError();
}

bool OrderedLayerNormShape(int64_t rows, int64_t width) {
  return at::globalContext().deterministicAlgorithms() &&
      rows > 0 && rows <= 65536 && width >= 512 &&
      width <= (1 << std::numeric_limits<float>::digits) &&
      c10::llvm::isPowerOf2_64(width);
}

bool AlignedFp32(const at::Tensor& tensor) {
  return tensor.is_contiguous() && reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 16 == 0;
}

bool OrderedFp32(const at::Tensor& tensor, c10::Device device) {
  return tensor.defined() && tensor.device() == device && device.is_privateuseone() &&
      tensor.scalar_type() == at::kFloat && tensor.layout() == at::kStrided &&
      !tensor.is_neg() && !tensor.has_names();
}

cudaStream_t CurrentStream(c10::Device device) {
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
}

at::Tensor TryLastDimSoftmax(const at::Tensor& input, const at::Tensor& gradient, int64_t dim, bool log) {
  const auto device = input.device();
  if (!at::globalContext().deterministicAlgorithms() || !OrderedFp32(input, device) ||
      input.dim() == 0 || (dim != -1 && dim != input.dim() - 1) ||
      input.size(-1) > 1024 ||
      (input.size(-1) && input.numel() / input.size(-1) > std::numeric_limits<int>::max())) return {};
  const bool backward = gradient.defined();
  if (backward && (!OrderedFp32(gradient, device) || !gradient.sizes().equals(input.sizes()))) return {};
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(input.sizes(), input.options());
  if (!output.numel()) return output;
  const auto data = input.contiguous();
  const auto dy = backward ? gradient.contiguous() : at::Tensor();
  const auto width = input.size(-1);
  const auto status = LaunchOrderedSoftmax(
      data.const_data_ptr<float>(), backward ? dy.const_data_ptr<float>() : nullptr,
      output.mutable_data_ptr<float>(), input.numel() / width, width, log, CurrentStream(device));
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ordered softmax failed: ", cudaGetErrorString(status));
  return output;
}

}  // namespace

at::Tensor TryOrderedSoftmax(const at::Tensor& input, int64_t dim, bool half_to_float, bool log) {
  return half_to_float ? at::Tensor() : TryLastDimSoftmax(input, {}, dim, log);
}

at::Tensor TryOrderedSoftmaxBackward(const at::Tensor& gradient, const at::Tensor& output,
                                     int64_t dim, c10::ScalarType input_dtype, bool log) {
  return input_dtype == at::kFloat ? TryLastDimSoftmax(output, gradient, dim, log) : at::Tensor();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> TryLayerNorm(
    const at::Tensor& input, at::IntArrayRef normalized_shape,
    const at::Tensor& weight, const at::Tensor& bias, double epsilon) {
  const auto device = input.device();
  if (!device.is_privateuseone()) return {};
  const auto dtype = input.scalar_type();
  if (dtype != at::kBFloat16 && dtype != at::kFloat) return {};
  for (const auto* tensor : {&input, &weight, &bias}) {
    if (!tensor->defined() || tensor->device() != device ||
        tensor->scalar_type() != dtype || tensor->layout() != at::kStrided ||
        !tensor->is_contiguous() ||
        !tensor->numel() || tensor->is_neg() || tensor->has_names() ||
        reinterpret_cast<uintptr_t>(tensor->const_data_ptr()) % (4 * tensor->element_size())) {
      return {};
    }
  }
  if (dtype == at::kBFloat16 && at::GradMode::is_enabled() &&
      (input.requires_grad() || weight.requires_grad() || bias.requires_grad())) {
    return {};
  }
  const auto [rows, width] =
      at::native::_check_layer_norm_inputs(input, normalized_shape, weight, bias);
  if (width % 4 || width > (1 << std::numeric_limits<float>::digits) ||
      rows > std::numeric_limits<int>::max()) {
    return {};
  }
  if (dtype == at::kFloat && !OrderedLayerNormShape(rows, width)) return {};
  auto stats_shape = input.sizes().vec();
  std::fill(stats_shape.end() - normalized_shape.size(), stats_shape.end(), 1);
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(input.sizes(), input.options());
  auto mean = at::empty(stats_shape, input.options().dtype(at::kFloat));
  auto rstd = at::empty(stats_shape, input.options().dtype(at::kFloat));
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto status = dtype == at::kFloat
      ? LaunchOrderedLayerNorm(
          input.const_data_ptr<float>(), weight.const_data_ptr<float>(), bias.const_data_ptr<float>(),
          output.mutable_data_ptr<float>(), mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          rows, width, epsilon, queue)
      : LaunchLayerNorm(input.const_data_ptr(), weight.const_data_ptr(), bias.const_data_ptr(),
          output.mutable_data_ptr(), mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
          rows, width, epsilon, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA layer norm failed: ",
              cudaGetErrorString(status));
  return {output, mean, rstd};
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> TryOrderedLayerNormBackward(
    const at::Tensor& gradient, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const at::Tensor& weight, const at::Tensor& bias,
    std::array<bool, 3> output_mask, int64_t rows, int64_t width) {
  const auto device = input.device();
  if (!device.is_privateuseone() || !OrderedLayerNormShape(rows, width)) return std::nullopt;
  for (const auto* tensor : {&input, &gradient, &mean, &rstd, &weight, &bias}) {
    if (!tensor->defined() || tensor->device() != device || tensor->scalar_type() != at::kFloat ||
        tensor->layout() != at::kStrided || tensor->is_neg() || tensor->has_names()) {
      return std::nullopt;
    }
  }
  const int groups = rows < 64 ? 1 : rows < 128 ? 8 : rows < 256 ? 16 : 32;
  if ((output_mask[1] || output_mask[2]) && rows % (8 * groups) != 0) return std::nullopt;
  const c10::OptionalDeviceGuard guard(device);
  const auto x = input.contiguous();
  const auto dy = gradient.contiguous();
  const auto gamma = weight.contiguous();
  if (!AlignedFp32(x) || !AlignedFp32(dy) || !AlignedFp32(gamma)) return std::nullopt;
  const auto mu = mean.contiguous();
  const auto inv = rstd.contiguous();
  auto dx = output_mask[0] ? at::empty(input.sizes(), input.options()) : at::Tensor();
  auto dg = output_mask[1] ? at::empty(weight.sizes(), weight.options()) : at::Tensor();
  auto db = output_mask[2] ? at::empty(bias.sizes(), bias.options()) : at::Tensor();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto status = LaunchOrderedLayerNormBackward(
      dy.const_data_ptr<float>(), x.const_data_ptr<float>(), mu.const_data_ptr<float>(),
      inv.const_data_ptr<float>(), gamma.const_data_ptr<float>(),
      dx.defined() ? dx.mutable_data_ptr<float>() : nullptr,
      dg.defined() ? dg.mutable_data_ptr<float>() : nullptr,
      db.defined() ? db.mutable_data_ptr<float>() : nullptr,
      rows, width, stream);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA layer norm backward failed: ", cudaGetErrorString(status));
  return std::make_tuple(std::move(dx), std::move(dg), std::move(db));
}

}  // namespace flagos::nvidia
