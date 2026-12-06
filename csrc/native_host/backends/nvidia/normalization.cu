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
#include <cfloat>
#include <limits>
#include <type_traits>

namespace flagos::nvidia {
namespace {

namespace cg = cooperative_groups;

constexpr int kWarp = 32;
constexpr int kRowThreads = 128;
constexpr int kVectorWidth = 4;
constexpr unsigned kWarpMask = 0xffffffffu;

template <typename T>
struct alignas(sizeof(T) * kVectorWidth) LayerNormVector {
  T values[kVectorWidth];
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

template <typename T>
__global__ void OrderedLayerNorm(const LayerNormVector<T>* input, const LayerNormVector<T>* weight,
                                 const LayerNormVector<T>* bias, LayerNormVector<T>* output,
                                 float* mean, float* rstd, int width, float epsilon) {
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
    LayerNormVector<T> result;
#pragma unroll
    for (int j = 0; j < kVectorWidth; ++j) {
      const float scaled = (float(x.values[j]) - row.mean) * row.m2;
      result.values[j] = static_cast<T>(fmaf(float(gamma.values[j]), scaled, float(beta.values[j])));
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

template <typename T>
__global__ void OrderedLayerNormInputGrad(
    const LayerNormVector<T>* gradient, const LayerNormVector<T>* input, const float* mean,
    const float* rstd, const LayerNormVector<T>* weight, LayerNormVector<T>* grad_input,
    int width) {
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
      const float weighted = __fmul_rn(float(dy.values[j]), float(gamma.values[j]));
      sums.sum = __fadd_rn(sums.sum, weighted);
      sums.scaled_sum = fmaf(weighted * (float(x.values[j]) - row_mean),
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
    LayerNormVector<T> result;
#pragma unroll
    for (int j = 0; j < kVectorWidth; ++j) {
      const float normalized = (float(x.values[j]) - row_mean) * inverse;
      const float correction = normalized * sums.scaled_sum;
      const float value = fmaf(float(width) * float(gamma.values[j]), float(dy.values[j]), -correction);
      result.values[j] = static_cast<T>((value - sums.sum) * factor);
    }
    grad_input[base + v] = result;
  }
}

template <typename T, int Groups>
__global__ void OrderedLayerNormAffineGrad(const T* gradient, const T* input,
                                           const float* mean, const float* rstd,
                                           T* grad_weight, T* grad_bias, int rows, int width) {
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
      if (grad_weight) dg = fmaf(dy * (float(input[index]) - mean[row]), rstd[row], dg);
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
        if (grad_weight) grad_weight[feature] = static_cast<T>(part.sum);
        if (grad_bias) grad_bias[feature] = static_cast<T>(part.scaled_sum);
      }
    }
  } else {
    if (grad_weight) grad_weight[channel] = static_cast<T>(dg);
    if (grad_bias) grad_bias[channel] = static_cast<T>(db);
  }
}

template <typename T, int Lanes, int Items, bool Log, bool Backward>
__global__ void OrderedSoftmax(const T* input, const T* gradient, T* output,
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
    values[i] = present ? static_cast<float>(input[base + col])
                        : (Backward ? 0.0f : -CUDART_INF_F);
    if constexpr (Backward) {
      const float dy = present ? static_cast<float>(gradient[base + col]) : 0.0f;
      // CUDA softmax backward reduces grad_output * output in the input dtype.
      grads[i] = Log ? dy : static_cast<float>(static_cast<T>(__fmul_rn(dy, values[i])));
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
    output[base + col] = static_cast<T>(result);
  }
}

template <typename T, int Padded, bool Log, bool Backward>
void SoftmaxOnStream(const T* input, const T* gradient, T* output,
                     int rows, int width, cudaStream_t stream) {
  constexpr int lanes = std::min(Padded, kWarp);
  constexpr int rows_per_block = kRowThreads / lanes;
  OrderedSoftmax<T, lanes, Padded / lanes, Log, Backward>
      <<<(rows - 1) / rows_per_block + 1, kRowThreads, 0, stream>>>(
          input, gradient, output, rows, width);
}

template <bool Log, bool Backward, typename T>
cudaError_t LaunchSoftmax(const T* input, const T* gradient, T* output,
                          int rows, int width, cudaStream_t stream) {
  int padded = 1;
  while (padded < width) padded *= 2;
  switch (padded) {
#define FLAGOS_SOFTMAX_CASE(Padded)                                                  \
    case Padded:                                                                    \
      SoftmaxOnStream<T, Padded, Log, Backward>(input, gradient, output, rows, width, stream); \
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
    case 2048:
      if constexpr (!Backward) {
        SoftmaxOnStream<T, 2048, Log, Backward>(input, gradient, output, rows, width, stream);
        break;
      }
      return cudaErrorInvalidValue;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <bool Maximum>
__device__ float ReduceSoftmaxWarp(float value) {
#pragma unroll
  for (int gap = kWarp / 2; gap; gap /= 2) {
    const float other = __shfl_down_sync(kWarpMask, value, gap);
    if constexpr (Maximum) value = value < other ? other : value;
    else value += other;
  }
  return value;
}

template <bool Maximum>
__device__ float ReduceSoftmaxBlock(float value, float* partials) {
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
  value = ReduceSoftmaxWarp<Maximum>(value);
  __syncthreads();
  if (lane == 0) partials[warp] = value;
  __syncthreads();
  if (warp == 0) {
    const float partial = lane < blockDim.x / kWarp ? partials[lane] : (Maximum ? -FLT_MAX : 0.0f);
    const float result = ReduceSoftmaxWarp<Maximum>(partial);
    if (lane == 0) partials[0] = result;
  }
  __syncthreads();
  return partials[0];
}

template <typename T, bool Log>
__global__ void OrderedWideSoftmax(const T* input, T* output, int width) {
  __shared__ float partials[kWarp];
  const int64_t row = int64_t(blockIdx.x) * width;
  float offset_max = -FLT_MAX;
  for (int col = threadIdx.x; col < width; col += blockDim.x)
    offset_max = fmaxf(offset_max, float(input[row + col]));
  const float maximum = ReduceSoftmaxBlock<true>(offset_max, partials);
  float offset_sum = 0;
  for (int col = threadIdx.x; col < width; col += blockDim.x)
    offset_sum += expf(float(input[row + col]) - maximum);
  float sum = ReduceSoftmaxBlock<false>(offset_sum, partials);
  if constexpr (Log) sum = logf(sum);
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    const float shifted = float(input[row + col]) - maximum;
    output[row + col] = static_cast<T>(Log ? shifted - sum : __fdiv_rn(expf(shifted), sum));
  }
}

constexpr int kSoftmaxVectorBytes = 16;

template <typename T, bool Log>
__device__ float SoftmaxGradient(const T* input, const T* gradient, int64_t index) {
  const float dy = float(gradient[index]);
  if constexpr (Log) return dy;
  return static_cast<float>(static_cast<T>(__fmul_rn(dy, float(input[index]))));
}

template <typename T, bool Log>
__global__ void OrderedWideSoftmaxBackward(const T* input, const T* gradient, T* output, int width) {
  __shared__ float partials[kWarp];
  constexpr int vector = kSoftmaxVectorBytes / sizeof(T);
  const int64_t row = int64_t(blockIdx.x) * width;
  float offset_sum = 0;
  for (int col = threadIdx.x * vector; col < width; col += blockDim.x * vector) {
#pragma unroll
    for (int i = 0; i < vector; ++i)
      offset_sum += SoftmaxGradient<T, Log>(input, gradient, row + col + i);
  }
  const float sum = ReduceSoftmaxBlock<false>(offset_sum, partials);
  for (int col = threadIdx.x; col < width; col += blockDim.x) {
    const auto index = row + col;
    const float value = float(input[index]);
    const float term = Log ? expf(value) : value;
    output[index] = static_cast<T>(fmaf(-sum, term, SoftmaxGradient<T, Log>(input, gradient, index)));
  }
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

template <typename T>
cudaError_t LaunchOrderedLayerNorm(const T* input, const T* weight, const T* bias,
                                   T* output, float* mean, float* rstd,
                                   int rows, int width, float epsilon, cudaStream_t stream) {
  OrderedLayerNorm<<<rows, kRowThreads, 0, stream>>>(
      reinterpret_cast<const LayerNormVector<T>*>(input), reinterpret_cast<const LayerNormVector<T>*>(weight),
      reinterpret_cast<const LayerNormVector<T>*>(bias), reinterpret_cast<LayerNormVector<T>*>(output),
      mean, rstd, width, epsilon);
  return cudaGetLastError();
}

template <typename T>
cudaError_t LaunchOrderedLayerNormBackward(
    const T* gradient, const T* input, const float* mean, const float* rstd,
    const T* weight, T* grad_input, T* grad_weight, T* grad_bias,
    int rows, int width, cudaStream_t stream) {
  if (grad_input) {
    OrderedLayerNormInputGrad<<<rows, kRowThreads, 0, stream>>>(
        reinterpret_cast<const LayerNormVector<T>*>(gradient), reinterpret_cast<const LayerNormVector<T>*>(input),
        mean, rstd, reinterpret_cast<const LayerNormVector<T>*>(weight),
        reinterpret_cast<LayerNormVector<T>*>(grad_input), width);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (!(grad_weight || grad_bias)) return cudaSuccess;
  const int blocks = width / kWarp;
  if (rows < 64) {
    OrderedLayerNormAffineGrad<T, 1><<<blocks, kWarp, 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  } else if (rows < 128) {
    OrderedLayerNormAffineGrad<T, 8><<<blocks, dim3(kWarp, 8), 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  } else if (rows < 256) {
    OrderedLayerNormAffineGrad<T, 16><<<blocks, dim3(kWarp, 16), 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  } else {
    OrderedLayerNormAffineGrad<T, 32><<<blocks, dim3(kWarp, 32), 0, stream>>>(
        gradient, input, mean, rstd, grad_weight, grad_bias, rows, width);
  }
  return cudaGetLastError();
}

template <typename T>
cudaError_t LaunchOrderedSoftmax(const T* input, const T* gradient, T* output,
                                  int rows, int width, bool log, cudaStream_t stream) {
  // CUDA ATen maps the wide forward rows across 1024 threads and
  // reduces 16-byte groups per thread in backward.
  if (gradient && width > 1024) {
    constexpr int vector = kSoftmaxVectorBytes / sizeof(T);
    const int groups = std::min(width / vector, 1024) / 2;
    const int threads = std::max(kWarp, static_cast<int>(c10::llvm::PowerOf2Ceil(groups)));
    if (log) {
      OrderedWideSoftmaxBackward<T, true><<<rows, threads, 0, stream>>>(input, gradient, output, width);
    } else {
      OrderedWideSoftmaxBackward<T, false><<<rows, threads, 0, stream>>>(input, gradient, output, width);
    }
    return cudaGetLastError();
  }
  if (width > 2048) {
    if (log) {
      OrderedWideSoftmax<T, true><<<rows, 1024, 0, stream>>>(input, output, width);
    } else {
      OrderedWideSoftmax<T, false><<<rows, 1024, 0, stream>>>(input, output, width);
    }
    return cudaGetLastError();
  }
  if (log) {
    if (gradient) return LaunchSoftmax<true, true, T>(input, gradient, output, rows, width, stream);
    return LaunchSoftmax<true, false, T>(input, nullptr, output, rows, width, stream);
  }
  if (gradient) return LaunchSoftmax<false, true, T>(input, gradient, output, rows, width, stream);
  return LaunchSoftmax<false, false, T>(input, nullptr, output, rows, width, stream);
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

bool AlignedLayerNormVector(const at::Tensor& tensor) {
  return tensor.is_contiguous() &&
      reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) %
          (kVectorWidth * tensor.element_size()) == 0;
}

bool OrderedSoftmaxTensor(const at::Tensor& tensor, c10::Device device, at::ScalarType dtype) {
  return tensor.defined() && tensor.device() == device && device.is_privateuseone() &&
      tensor.scalar_type() == dtype && tensor.layout() == at::kStrided &&
      !tensor.is_neg() && !tensor.has_names();
}

cudaStream_t CurrentStream(c10::Device device) {
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
}

at::Tensor TryLastDimSoftmax(const at::Tensor& input, const at::Tensor& gradient, int64_t dim, bool log) {
  const auto device = input.device();
  const auto dtype = input.scalar_type();
  if (!at::globalContext().deterministicAlgorithms() ||
      (dtype != at::kFloat && dtype != at::kHalf) || !OrderedSoftmaxTensor(input, device, dtype) ||
      input.dim() == 0 || (dim != -1 && dim != input.dim() - 1)) return {};
  const auto width = input.size(-1);
  const bool backward = gradient.defined();
  const bool wide_backward = backward && width > 1024;
  constexpr int max_width = 9 * 1024;
  const auto vector_width = kSoftmaxVectorBytes / input.element_size();
  if (width > max_width || (width && input.numel() / width > std::numeric_limits<int>::max()) ||
      (wide_backward && width % vector_width != 0) ||
      (backward && (!OrderedSoftmaxTensor(gradient, device, dtype) ||
                    !gradient.sizes().equals(input.sizes())))) return {};
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(input.sizes(), input.options());
  if (!output.numel()) return output;
  const auto data = input.contiguous();
  const auto dy = backward ? gradient.contiguous() : at::Tensor();
  if (wide_backward &&
      (reinterpret_cast<uintptr_t>(data.const_data_ptr()) % kSoftmaxVectorBytes ||
       reinterpret_cast<uintptr_t>(dy.const_data_ptr()) % kSoftmaxVectorBytes)) return {};
  const int rows = input.numel() / width;
  const auto stream = CurrentStream(device);
  const auto status = dtype == at::kFloat
      ? LaunchOrderedSoftmax(data.const_data_ptr<float>(), backward ? dy.const_data_ptr<float>() : nullptr,
                            output.mutable_data_ptr<float>(), rows, width, log, stream)
      : LaunchOrderedSoftmax(data.const_data_ptr<c10::Half>(), backward ? dy.const_data_ptr<c10::Half>() : nullptr,
                            output.mutable_data_ptr<c10::Half>(), rows, width, log, stream);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ordered softmax failed: ", cudaGetErrorString(status));
  return output;
}

}  // namespace

at::Tensor TryOrderedSoftmax(const at::Tensor& input, int64_t dim, bool half_to_float, bool log) {
  return half_to_float ? at::Tensor() : TryLastDimSoftmax(input, {}, dim, log);
}

at::Tensor TryOrderedSoftmaxBackward(const at::Tensor& gradient, const at::Tensor& output,
                                     int64_t dim, c10::ScalarType input_dtype, bool log) {
  return input_dtype == output.scalar_type() ? TryLastDimSoftmax(output, gradient, dim, log) : at::Tensor();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> TryLayerNorm(
    const at::Tensor& input, at::IntArrayRef normalized_shape,
    const at::Tensor& weight, const at::Tensor& bias, double epsilon) {
  const auto device = input.device();
  if (!device.is_privateuseone()) return {};
  const auto dtype = input.scalar_type();
  if (dtype != at::kBFloat16 && dtype != at::kFloat && dtype != at::kHalf) return {};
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
  const auto shape = at::native::_check_layer_norm_inputs(input, normalized_shape, weight, bias);
  const auto rows = std::get<0>(shape);
  const auto width = std::get<1>(shape);
  if (width % 4 || width > (1 << std::numeric_limits<float>::digits) ||
      rows > std::numeric_limits<int>::max()) {
    return {};
  }
  if (dtype != at::kBFloat16 && !OrderedLayerNormShape(rows, width)) return {};
  auto stats_shape = input.sizes().vec();
  std::fill(stats_shape.end() - normalized_shape.size(), stats_shape.end(), 1);
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(input.sizes(), input.options());
  auto mean = at::empty(stats_shape, input.options().dtype(at::kFloat));
  auto rstd = at::empty(stats_shape, input.options().dtype(at::kFloat));
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  auto launch_ordered = [&](auto scalar) {
    using T = decltype(scalar);
    return LaunchOrderedLayerNorm(
        input.const_data_ptr<T>(), weight.const_data_ptr<T>(), bias.const_data_ptr<T>(),
        output.mutable_data_ptr<T>(), mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(),
        rows, width, epsilon, queue);
  };
  cudaError_t status;
  if (dtype == at::kBFloat16) {
    status = LaunchLayerNorm(input.const_data_ptr(), weight.const_data_ptr(), bias.const_data_ptr(),
                             output.mutable_data_ptr(), mean.mutable_data_ptr<float>(),
                             rstd.mutable_data_ptr<float>(), rows, width, epsilon, queue);
  } else if (dtype == at::kHalf) {
    status = launch_ordered(c10::Half{});
  } else {
    status = launch_ordered(float{});
  }
  TORCH_CHECK(status == cudaSuccess, "NVIDIA layer norm failed: ",
              cudaGetErrorString(status));
  return {output, mean, rstd};
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> TryOrderedLayerNormBackward(
    const at::Tensor& gradient, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const at::Tensor& weight, const at::Tensor& bias,
    std::array<bool, 3> output_mask, int64_t rows, int64_t width) {
  const auto device = input.device();
  const auto dtype = input.scalar_type();
  if (!device.is_privateuseone() || (dtype != at::kFloat && dtype != at::kHalf) ||
      !OrderedLayerNormShape(rows, width)) return std::nullopt;
  auto valid = [&](const at::Tensor& tensor, at::ScalarType expected) {
    return tensor.defined() && tensor.device() == device && tensor.scalar_type() == expected &&
        tensor.layout() == at::kStrided && !tensor.is_neg() && !tensor.has_names();
  };
  if (!valid(input, dtype) || !valid(gradient, dtype) || !valid(weight, dtype) ||
      !valid(bias, dtype) || !valid(mean, at::kFloat) || !valid(rstd, at::kFloat)) {
    return std::nullopt;
  }
  const int groups = rows < 64 ? 1 : rows < 128 ? 8 : rows < 256 ? 16 : 32;
  if ((output_mask[1] || output_mask[2]) && rows % (8 * groups) != 0) return std::nullopt;
  const c10::OptionalDeviceGuard guard(device);
  const auto x = input.contiguous();
  const auto dy = gradient.contiguous();
  const auto gamma = weight.contiguous();
  if (!AlignedLayerNormVector(x) || !AlignedLayerNormVector(dy) ||
      !AlignedLayerNormVector(gamma)) return std::nullopt;
  const auto mu = mean.contiguous();
  const auto inv = rstd.contiguous();
  auto dx = output_mask[0] ? at::empty(input.sizes(), input.options()) : at::Tensor();
  auto dg = output_mask[1] ? at::empty(weight.sizes(), weight.options()) : at::Tensor();
  auto db = output_mask[2] ? at::empty(bias.sizes(), bias.options()) : at::Tensor();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    return LaunchOrderedLayerNormBackward(
        dy.const_data_ptr<T>(), x.const_data_ptr<T>(), mu.const_data_ptr<float>(),
        inv.const_data_ptr<float>(), gamma.const_data_ptr<T>(),
        dx.defined() ? dx.mutable_data_ptr<T>() : nullptr,
        dg.defined() ? dg.mutable_data_ptr<T>() : nullptr,
        db.defined() ? db.mutable_data_ptr<T>() : nullptr,
        rows, width, stream);
  };
  const auto status = dtype == at::kHalf ? launch(c10::Half{}) : launch(float{});
  TORCH_CHECK(status == cudaSuccess, "NVIDIA layer norm backward failed: ", cudaGetErrorString(status));
  return std::make_tuple(std::move(dx), std::move(dg), std::move(db));
}

}  // namespace flagos::nvidia
