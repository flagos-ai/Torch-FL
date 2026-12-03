// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "normalization_and_pointwise.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace flagos::nvidia {
namespace {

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

enum class TrainingOp { Gelu, GeluBackward, Addcmul, Addcdiv, Neg };

__global__ void AllLast(const bool* input, bool* output, int64_t rows, int width) {
  const int lane = threadIdx.x % kWarp;
  const auto stride = int64_t(gridDim.x) * (blockDim.x / kWarp);
  for (auto row = int64_t(blockIdx.x) * (blockDim.x / kWarp) + threadIdx.x / kWarp;
       row < rows; row += stride) {
    bool value = true;
    for (int col = lane; col < width; col += kWarp) {
      value &= input[row * width + col];
    }
    const bool reduced = __all_sync(kWarpMask, value);
    if (lane == 0) output[row] = reduced;
  }
}

template <TrainingOp Op>
__global__ void TrainingPointwise(const float* input, const float* left, const float* right,
                                  float* output, int64_t count, float value) {
  const auto step = int64_t(blockDim.x) * gridDim.x;
  for (auto i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x; i < count; i += step) {
    const float x = input[i];
    if constexpr (Op == TrainingOp::Gelu) {
      output[i] = (x * 0.5f) * (1.0f + erff(x * 0.70710678118654752440f));
    } else if constexpr (Op == TrainingOp::GeluBackward) {
      const float cdf = 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
      const float pdf = expf((-0.5f * x) * x) * 0.39894228040143267794f;
      output[i] = left[i] * __fadd_rn(cdf, __fmul_rn(x, pdf));
    } else if constexpr (Op == TrainingOp::Addcmul) {
      output[i] = fmaf(value, __fmul_rn(left[i], right[i]), x);
    } else if constexpr (Op == TrainingOp::Addcdiv) {
      output[i] = fmaf(value, __fdiv_rn(left[i], right[i]), x);
    } else {
      output[i] = -x;
    }
  }
}

template <TrainingOp Op>
cudaError_t LaunchTrainingPointwise(const float* input, const float* left, const float* right,
                                     float* output, int64_t count, float value, cudaStream_t stream) {
  constexpr int threads = 256;
  const int blocks = std::min<int64_t>((count - 1) / threads + 1, 65535);
  TrainingPointwise<Op><<<blocks, threads, 0, stream>>>(input, left, right, output, count, value);
  return cudaGetLastError();
}

}  // namespace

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

cudaError_t LaunchOrderedGelu(const float* input, const float* gradient, float* output,
                               int64_t count, cudaStream_t stream) {
  if (gradient) {
    return LaunchTrainingPointwise<TrainingOp::GeluBackward>(
        input, gradient, nullptr, output, count, 0, stream);
  }
  return LaunchTrainingPointwise<TrainingOp::Gelu>(input, nullptr, nullptr, output, count, 0, stream);
}

cudaError_t LaunchOrderedAddProduct(float* input, const float* left, const float* right,
                                     int64_t count, float value, bool divide, cudaStream_t stream) {
  if (divide) {
    return LaunchTrainingPointwise<TrainingOp::Addcdiv>(input, left, right, input, count, value, stream);
  }
  return LaunchTrainingPointwise<TrainingOp::Addcmul>(input, left, right, input, count, value, stream);
}

cudaError_t LaunchOrderedNeg(const float* input, float* output, int64_t count, cudaStream_t stream) {
  return LaunchTrainingPointwise<TrainingOp::Neg>(input, nullptr, nullptr, output, count, 0, stream);
}

cudaError_t LaunchAllLast(const bool* input, bool* output, int64_t rows, int width, cudaStream_t stream) {
  const int blocks = std::min<int64_t>((rows - 1) / (kRowThreads / kWarp) + 1, 65535);
  AllLast<<<blocks, kRowThreads, 0, stream>>>(input, output, rows, width);
  return cudaGetLastError();
}

}  // namespace flagos::nvidia
