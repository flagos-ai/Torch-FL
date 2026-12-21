// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "reduction.h"

#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/NamedTensorUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/cuda/detail/OffsetCalculator.cuh>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/sqrt.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/llvmMathExtras.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cub/device/device_reduce.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/version.cuh>
#if CUB_VERSION < 300000
#include <cub/iterator/discard_output_iterator.cuh>
#endif
#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda_runtime.h>
#include <flagos.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#if __has_include(<nppi_data_exchange_and_initialization.h>)
#include <dlfcn.h>
#include <nppi_data_exchange_and_initialization.h>
#define FLAGOS_HAVE_NPP_TRANSPOSE 1
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace flagos::nvidia {
namespace {

struct ReductionLayout {
  static constexpr int kMaxRank = 64;
  int rank;
  int64_t sizes[kMaxRank];
  int64_t strides[kMaxRank];
  int64_t length;
  int64_t reduction_stride;
  bool contiguous_rows;

  __host__ __device__ int64_t Offset(int64_t row) const {
    int64_t offset = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      offset += (row % sizes[axis]) * strides[axis];
      row /= sizes[axis];
    }
    return offset;
  }
};

constexpr auto kNoIndex = std::numeric_limits<int64_t>::max();

template <typename Scalar>
using Candidate = thrust::tuple<Scalar, int64_t>;

template <typename Scalar, bool Minimum = false>
struct SelectExtreme {
  __host__ __device__ Candidate<Scalar> operator()(Candidate<Scalar> left,
                                                   Candidate<Scalar> right) const {
    const auto left_index = thrust::get<1>(left);
    const auto right_index = thrust::get<1>(right);
    if (right_index == kNoIndex) return left;
    if (left_index == kNoIndex) return right;
    using Math = at::opmath_type<Scalar>;
    const auto a = static_cast<Math>(thrust::get<0>(left));
    const auto b = static_cast<Math>(thrust::get<0>(right));
    // Compare using opmath, but return the winning input's original bits.
    const bool a_nan = a != a;
    const bool b_nan = b != b;
    if (a_nan != b_nan) return b_nan ? right : left;
    if (!a_nan && a != b) {
      const bool right_wins = Minimum ? b < a : b > a;
      return right_wins ? right : left;
    }
    return left_index < right_index ? left : right;
  }
};

template <typename Scalar>
struct ReadCandidate {
  const Scalar* input;
  ReductionLayout layout;

  __host__ __device__ Candidate<Scalar> operator()(int64_t offset) const {
    if (layout.contiguous_rows) {
      const auto mask = layout.length - 1;
      const auto column = (layout.length & mask) == 0 ? offset & mask : offset % layout.length;
      return {input[offset], column};
    }
    const auto row = offset / layout.length;
    const auto column = offset % layout.length;
    return {input[layout.Offset(row) + column * layout.reduction_stride], column};
  }
};

struct SegmentOffset {
  int64_t length;

  __host__ __device__ int64_t operator()(int64_t row) const {
    return row * length;
  }
};

struct PackedKey {
  int length;
  int power_of_two_shift;

  __host__ __device__ int operator()(int offset) const {
    return power_of_two_shift >= 0 ? offset >> power_of_two_shift : offset / length;
  }

  __host__ __device__ int Column(int offset) const {
    return power_of_two_shift >= 0 ? offset & (length - 1) : offset % length;
  }
};

template <typename Scalar>
struct ReadPackedCandidate {
  const Scalar* input;
  PackedKey key;

  __host__ __device__ Candidate<Scalar> operator()(int offset) const {
    return {input[offset], key.Column(offset)};
  }
};

struct PackedScoreKey {
  PackedKey key;

  __host__ __device__ uint16_t operator()(int offset) const {
    // ReduceByKey groups adjacent equal keys. Consecutive rows stay distinct
    // when the key wraps, and the keys themselves are discarded.
    return static_cast<uint16_t>(key(offset));
  }
};

struct ReadPackedScore {
  const float* input;
  PackedKey key;

  __host__ __device__ uint64_t operator()(int offset) const {
    constexpr uint32_t sign = 0x80000000u;
    constexpr uint32_t infinity = 0x7f800000u;
    const auto bits = cuda::std::bit_cast<uint32_t>(input[offset]);
    const auto magnitude = bits & ~sign;
    // Order negative and positive floats, make both zeros equal, and rank
    // both signs of NaN above infinity. The low word selects the first tie.
    const auto order = magnitude > infinity ? ~uint32_t{0}
        : magnitude == 0 ? sign : bits ^ ((bits & sign) ? ~uint32_t{0} : sign);
    const auto position = static_cast<uint32_t>(key.Column(offset));
    return (uint64_t{order} << 32) | ~position;
  }
};

struct ReadPackedWinner {
  const float* input;
  const uint64_t* scores;
  int64_t length;

  __host__ __device__ Candidate<float> operator()(int row) const {
    const auto column = ~static_cast<uint32_t>(scores[row]);
    // Recover the source word so the ordering normalization never changes
    // the returned NaN payload or zero sign.
    return {input[static_cast<int64_t>(row) * length + column], column};
  }
};

#if CUB_VERSION >= 300000
using ScoreMax = cuda::maximum<>;
using DiscardedKeys = thrust::discard_iterator<>;
#else
using ScoreMax = cub::Max;
// CCCL 2.x derives its internal key type from the output iterator.
using DiscardedKeys = cub::DiscardOutputIterator<>;
#endif

void CheckCuda(cudaError_t status, const char* op = "max.dim") {
  TORCH_CHECK(status == cudaSuccess, "NVIDIA ", op, " failed: ", cudaGetErrorString(status));
}

namespace cg = cooperative_groups;

constexpr int kWarp = 32;
constexpr int kRowThreads = 128;
constexpr unsigned kWarpMask = 0xffffffffu;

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

cudaError_t LaunchAllLast(const bool* input, bool* output, int64_t rows, int width, cudaStream_t stream) {
  const int blocks = std::min<int64_t>((rows - 1) / (kRowThreads / kWarp) + 1, 65535);
  AllLast<<<blocks, kRowThreads, 0, stream>>>(input, output, rows, width);
  return cudaGetLastError();
}

__global__ void MeanLastDim(const float4* input, float* output, int rows, int vectors,
                            float scale) {
  const auto block = cg::this_thread_block();
  const auto group = cg::tiled_partition<32>(block);
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  float a = 0, b = 0, c = 0, d = 0;
  if (row < rows) {
    const auto* data = input + int64_t(row) * vectors;
    for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
      const auto item = data[i];
      a += item.x;
      b += item.y;
      c += item.z;
      d += item.w;
    }
  }
  // Keep the per-component accumulation order before the vendor warp sum.
  float value = ((a + b) + c) + d;
  if (blockDim.x > group.size()) {
    __shared__ float partial[512];
    const int lane = block.thread_rank();
    partial[lane] = value;
    for (unsigned offset = blockDim.x / 2; offset >= group.size(); offset /= 2) {
      block.sync();
      if (threadIdx.x < offset) {
        value += partial[lane + offset];
        partial[lane] = value;
      }
    }
  }
  if (threadIdx.x < group.size()) {
    const auto sum = cg::reduce(group, value, cg::plus<float>());
    if (threadIdx.x == 0 && row < rows) output[row] = sum * scale;
  }
}

template <bool KeepPartials>
__global__ void ChannelNorm(const __nv_bfloat16* input, __nv_bfloat16* output,
                             float* partials, int channels, int cells) {
  const auto group = cg::tiled_partition<4>(cg::this_thread_block());
  const int cell = blockIdx.x * (blockDim.x / 4) + threadIdx.x / 4;
  if (cell >= cells) return;
  const auto index = int64_t(blockIdx.y) * cells + cell;
  const auto* data = input + int64_t(blockIdx.y) * channels * cells + cell;
  const int step = group.size() * gridDim.z;
  float squares[4]{};
  for (int c = blockIdx.z * group.size() + group.thread_rank(); c < channels; c += 4 * step) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int channel = c + step * j;
      if (channel < channels) {
        const float value = __bfloat162float(data[int64_t(channel) * cells]);
        squares[j] = fmaf(value, value, squares[j]);
      }
    }
  }
  const auto sum = cg::reduce(
      group, ((squares[0] + squares[1]) + squares[2]) + squares[3], cg::plus<float>());
  if (group.thread_rank() == 0) {
    if constexpr (KeepPartials) {
      partials[int64_t(blockIdx.z) * gridDim.y * cells + index] = sum;
    } else {
      output[index] = __float2bfloat16_rn(sqrtf(sum));
    }
  }
}

__global__ void FinishChannelNorm(const float* partials, __nv_bfloat16* output,
                                  int partitions, int cells) {
  const auto group = cg::tiled_partition<4>(cg::this_thread_block());
  const int cell = blockIdx.x * (blockDim.x / 4) + threadIdx.x / 4;
  if (cell >= cells) return;
  const auto index = int64_t(blockIdx.y) * cells + cell;
  const auto stride = int64_t(gridDim.y) * cells;
  float value = 0;
  for (int part = group.thread_rank(); part < partitions; part += group.size()) {
    value += partials[part * stride + index];
  }
  const auto sum = cg::reduce(group, value, cg::plus<float>());
  if (group.thread_rank() == 0) output[index] = __float2bfloat16_rn(sqrtf(sum));
}

cudaError_t LaunchMeanLastDim(const float* input, float* output, int rows, int width,
                              int lanes, int rows_per_block, float scale, cudaStream_t stream) {
  MeanLastDim<<<(rows + rows_per_block - 1) / rows_per_block, dim3(lanes, rows_per_block), 0, stream>>>(
      reinterpret_cast<const float4*>(input), output, rows, width / 4, scale);
  return cudaGetLastError();
}

cudaError_t LaunchChannelNorm(const void* input, void* output, int groups,
                              int channels, int cells, float* partials, int partitions,
                              cudaStream_t stream) {
  constexpr int cells_per_block = 32;
  const dim3 grid((cells + cells_per_block - 1) / cells_per_block, groups);
  const auto* source = static_cast<const __nv_bfloat16*>(input);
  auto* result = static_cast<__nv_bfloat16*>(output);
  if (partitions == 1) {
    ChannelNorm<false><<<grid, cells_per_block * 4, 0, stream>>>(
        source, result, nullptr, channels, cells);
  } else {
    const dim3 partial_grid(grid.x, grid.y, partitions);
    ChannelNorm<true><<<partial_grid, cells_per_block * 4, 0, stream>>>(
        source, nullptr, partials, channels, cells);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    FinishChannelNorm<<<grid, cells_per_block * 4, 0, stream>>>(
        partials, result, partitions, cells);
  }
  return cudaGetLastError();
}

struct SquareFloat {
  __host__ __device__ float operator()(float value) const {
    return value * value;
  }
};

// Keep the FP32 CUDA reduction tree used by ATen 2.10. CUB may use a different
// tree on the same GPU, so CUB's output need not match CUDA PyTorch bitwise.
struct OrderedReductionPlan {
  int outputs;
  int inputs;
  int blocks_per_output = 1;
  int input_step;
  int output_step;
  int cta_step;
  int vector_width = 1;
  bool vectorize_input;
  bool reduce_x;
  bool reduce_y;
  Fp32Reduction op;
  float scale;
};

int DivideUp(int size, int divisor) {
  return (size - 1) / divisor + 1;
}

int ReductionOccupancy(c10::DeviceIndex device, int block_threads) {
  struct DeviceLimits {
    c10::DeviceIndex device = -1;
    int threads_per_sm = 0;
    int multiprocessors = 0;
  };
  thread_local DeviceLimits limits;
  if (limits.device != device) {
    CheckCuda(cudaDeviceGetAttribute(&limits.threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device),
              "get max threads per multiprocessor");
    CheckCuda(cudaDeviceGetAttribute(&limits.multiprocessors, cudaDevAttrMultiProcessorCount, device),
              "get multiprocessor count");
    limits.device = device;
  }
  return limits.multiprocessors * (limits.threads_per_sm / block_threads);
}

OrderedReductionPlan MakeOrderedReductionPlan(const at::TensorIterator& iter, Fp32Reduction op,
                                              dim3& block) {
  const int outputs = iter.num_output_elements();
  const int inputs = iter.numel() / outputs;
  const auto strides = iter.strides(1);
  const auto element_size = static_cast<int64_t>(iter.element_size(1));
  const int reduced_dims = iter.num_reduce_dims();
  const bool reduce_x = iter.ndim() == reduced_dims || strides[0] < strides[reduced_dims];
  int lanes = reduce_x ? inputs : outputs;
  const int warps = reduce_x ? outputs : inputs;
  const bool vectorize_input = iter.ndim() && reduce_x && reduced_dims == 1 &&
      strides[0] == element_size && lanes >= 128;
  int vector_width = 1;
  if (vectorize_input) {
    lanes /= element_size == 2 && op == Fp32Reduction::Sum ? 8 : 4;
  } else if (!reduce_x && strides[reduced_dims] == element_size) {
    vector_width = 4;
    auto apply_alignment = [&](uint64_t alignment) {
      while (alignment % vector_width) vector_width /= 2;
    };
    apply_alignment(reinterpret_cast<uintptr_t>(iter.data_ptr(1)) / element_size);
    apply_alignment(iter.shape()[reduced_dims]);
    for (int axis = 0; axis < iter.ndim(); ++axis) {
      if (axis != reduced_dims) apply_alignment(strides[axis] / element_size);
    }
    lanes /= vector_width;
  }
  const auto pow2 = [](int length) {
    return static_cast<int>(c10::llvm::PowerOf2Floor(length));
  };
  const int max_threads = 512 / vector_width;
  const int height = std::min(pow2(warps), max_threads / std::min(pow2(lanes), 32));
  const int width = std::min(pow2(lanes), max_threads / height);
  block = dim3(width, height);
  int input_step = reduce_x ? width : 1;
  int output_step = reduce_x ? 1 : width;
  const bool reduce_y = DivideUp(inputs, input_step) >= std::min(height * 16, 256);
  if (reduce_y) input_step *= height;
  else output_step *= height;
  const int grid = DivideUp(outputs / vector_width, output_step);
  const int values_per_thread = DivideUp(inputs, input_step);
  int partitions = 1;
  if (reduce_y && values_per_thread >= 256) {
    const int target = ReductionOccupancy(iter.device().index(), width * height);
    if (grid <= target) {
      partitions = std::max(std::min(DivideUp(target, grid), DivideUp(values_per_thread, 16)),
                            DivideUp(values_per_thread, 256));
    }
  }
  const float scale = static_cast<float>(outputs) / static_cast<float>(iter.numel());
  return {outputs, inputs, partitions, input_step * partitions, output_step, input_step,
          vector_width, vectorize_input, reduce_x, reduce_y, op, scale};
}

template <int Width>
struct alignas(Width * sizeof(float)) ReductionPack {
  float values[Width];

  __device__ void Add(ReductionPack other) {
#pragma unroll
    for (int lane = 0; lane < Width; ++lane) values[lane] += other.values[lane];
  }
};

template <typename T, int Width>
struct alignas(Width * sizeof(T)) ReductionInput {
  T values[Width];
};

struct MaxLocation {
  float value;
  int index;
};

__device__ MaxLocation FirstMaximum(MaxLocation a, MaxLocation b) {
  const bool a_nan = isnan(a.value);
  const bool b_nan = isnan(b.value);
  if (a_nan != b_nan) return b_nan ? b : a;
  if (!a_nan && a.value != b.value) return a.value < b.value ? b : a;
  return a.index < b.index ? a : b;
}

template <typename T, int Width>
__global__ void TiledStridedMax(const T* input, T* values, int64_t* indices,
                               int length, int columns) {
  using Vector = ReductionInput<T, Width>;
  constexpr int lanes = 32;
  constexpr int row_groups = 8;
  const int column = (blockIdx.x * lanes + threadIdx.x) * Width;
  const auto plane = static_cast<int64_t>(blockIdx.y) * columns;
  MaxLocation best[Width];
  if (column < columns) {
    const auto* row = input + plane * length + column;
    const int first = threadIdx.y;
    const auto initial = *reinterpret_cast<const Vector*>(row + int64_t(first) * columns);
#pragma unroll
    for (int i = 0; i < Width; ++i) best[i] = {static_cast<float>(initial.values[i]), first};
    for (int r = first + row_groups; r < length; r += row_groups) {
      const auto samples = *reinterpret_cast<const Vector*>(row + int64_t(r) * columns);
#pragma unroll
      for (int i = 0; i < Width; ++i) {
        const auto value = static_cast<float>(samples.values[i]);
        // Rows are visited in increasing order within each group.
        if (!isnan(best[i].value) && (value > best[i].value || isnan(value))) best[i] = {value, r};
      }
    }
  }
  // Keep the winning float word in registers and shared memory to preserve NaN
  // payloads and signed zeros across ties in different row groups.
  __shared__ MaxLocation partials[row_groups][Width][lanes];
  if (column < columns) {
#pragma unroll
    for (int i = 0; i < Width; ++i) partials[threadIdx.y][i][threadIdx.x] = best[i];
  }
  __syncthreads();
  if (threadIdx.y == 0 && column < columns) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
#pragma unroll
      for (int r = 1; r < row_groups; ++r)
        best[i] = FirstMaximum(best[i], partials[r][i][threadIdx.x]);
      if constexpr (std::is_same_v<T, float>) {
        values[plane + column + i] = best[i].value;
      } else {
        // Reload the original word so promotion cannot alter a NaN payload.
        const auto offset = plane * length + int64_t(best[i].index) * columns + column + i;
        values[plane + column + i] = input[offset];
      }
      indices[plane + column + i] = best[i].index;
    }
  }
}

template <typename T, int Width>
void LaunchTiledMax(const at::Tensor& data, at::Tensor& values, at::Tensor& indices,
                    int length, int columns, cudaStream_t stream) {
  const auto planes = values.numel() / columns;
  const dim3 block(32, 8);
  const dim3 grid(DivideUp(columns, Width * 32), planes);
  TiledStridedMax<T, Width><<<grid, block, 0, stream>>>(
      data.const_data_ptr<T>(), values.mutable_data_ptr<T>(),
      indices.mutable_data_ptr<int64_t>(), length, columns);
  CheckCuda(cudaGetLastError(), "tiled strided max");
}

template <typename T>
void LaunchTiledMax(const at::Tensor& data, at::Tensor& values, at::Tensor& indices,
                    int length, int columns, cudaStream_t stream) {
  const auto alignment = reinterpret_cast<uintptr_t>(data.const_data_ptr());
  if constexpr (sizeof(T) == 2) {
    if (columns % 8 == 0 && alignment % 16 == 0) {
      LaunchTiledMax<T, 8>(data, values, indices, length, columns, stream);
      return;
    }
  }
  if (columns % 4 == 0 && alignment % (4 * sizeof(T)) == 0) {
    LaunchTiledMax<T, 4>(data, values, indices, length, columns, stream);
  } else if (columns % 2 == 0 && alignment % (2 * sizeof(T)) == 0) {
    LaunchTiledMax<T, 2>(data, values, indices, length, columns, stream);
  } else {
    LaunchTiledMax<T, 1>(data, values, indices, length, columns, stream);
  }
}

template <bool Squared>
__device__ float ReduceValue(float accumulator, float input) {
  if constexpr (Squared) return fmaf(input, input, accumulator);
  return accumulator + input;
}

template <bool Squared, typename T>
__device__ float ReduceAlignedRow(const T* row, int index, const OrderedReductionPlan& plan) {
  constexpr int vector_width = sizeof(T) == 2 && !Squared ? 8 : 4;
  using Vector = ReductionInput<T, vector_width>;
  const auto misalignment = (reinterpret_cast<uintptr_t>(row) % alignof(Vector)) / sizeof(T);
  const bool boundary = (!plan.reduce_y || threadIdx.y == 0) && blockIdx.y == 0;
  float v[vector_width]{};
  int end = plan.inputs;
  if (misalignment) {
    if (boundary && threadIdx.x >= misalignment && threadIdx.x < vector_width)
      v[0] = ReduceValue<Squared>(v[0], row[threadIdx.x - misalignment]);
    const int head = vector_width - misalignment;
    row += head;
    end -= head;
  }
  const auto* vectors = reinterpret_cast<const Vector*>(row);
  for (; index < end / vector_width; index += plan.input_step) {
    const auto sample = vectors[index];
#pragma unroll
    for (int i = 0; i < vector_width; ++i) v[i] = ReduceValue<Squared>(v[i], sample.values[i]);
  }
  const int tail = end - end % vector_width;
  if (boundary && tail + threadIdx.x < end)
    v[0] = ReduceValue<Squared>(v[0], row[tail + threadIdx.x]);
#pragma unroll
  for (int i = 1; i < vector_width; ++i) v[0] += v[i];
  return v[0];
}

template <int Width, bool Squared, typename T>
__device__ ReductionPack<Width> ReduceStridedRow(const T* row, int index,
                                                const OrderedReductionPlan& plan,
                                                const OffsetCalculator<1>& input) {
  ReductionPack<Width> sums[4]{};
  for (; index < plan.inputs; index += 4 * plan.input_step) {
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const auto i = index + item * plan.input_step;
      if (i < plan.inputs) {
        const auto offset = input.dims == 1 ? i * input.strides_[0][0] : input.get(i)[0];
        const auto pack = *reinterpret_cast<const ReductionInput<T, Width>*>(row + offset);
#pragma unroll
        for (int col = 0; col < Width; ++col)
          sums[item].values[col] = ReduceValue<Squared>(sums[item].values[col], pack.values[col]);
      }
    }
  }
  sums[0].Add(sums[1]);
  sums[0].Add(sums[2]);
  sums[0].Add(sums[3]);
  return sums[0];
}

template <int Width>
__device__ ReductionPack<Width> ReduceBlockX(ReductionPack<Width> sum, ReductionPack<Width>* shared,
                                           int thread) {
  if (blockDim.x > 32) {
    shared[thread] = sum;
    for (int distance = blockDim.x / 2; distance >= 32; distance /= 2) {
      __syncthreads();
      if (threadIdx.x < distance) {
        sum.Add(shared[thread + distance]);
        shared[thread] = sum;
      }
    }
  }
  const int threads = blockDim.x * blockDim.y;
  const auto mask = threads < 32 ? (1u << threads) - 1u : 0xffffffffu;
  for (int distance = min(32u, blockDim.x) / 2; distance; distance /= 2) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      const auto peer = __shfl_down_sync(mask, sum.values[i], distance);
      sum.values[i] += peer;
    }
  }
  return sum;
}

template <int Width>
__device__ ReductionPack<Width> ReduceBlockY(ReductionPack<Width> sum, ReductionPack<Width>* shared,
                                           int thread) {
  shared[thread] = sum;
  for (int distance = blockDim.y / 2; distance; distance /= 2) {
    __syncthreads();
    if (threadIdx.y < distance) {
      sum.Add(shared[thread + distance * blockDim.x]);
      shared[thread] = sum;
    }
  }
  return sum;
}

template <int Width, bool Squared, bool Finish, typename T>
__global__ void OrderedReduceKernel(OrderedReductionPlan plan, OffsetCalculator<1> input_layout,
                                    OffsetCalculator<2> output_layout, const T* input, T* output,
                                    ReductionPack<Width>* partials) {
  __shared__ ReductionPack<Width> shared[512 / Width];
  const int linear_thread = threadIdx.y * blockDim.x + threadIdx.x;
  const int local_output = (plan.reduce_x ? 0 : threadIdx.x) +
      (plan.reduce_y ? 0 : threadIdx.y * (plan.reduce_x ? 1 : blockDim.x));
  const int output_index = (blockIdx.x * plan.output_step + local_output) * Width;
  const bool store = output_index < plan.outputs &&
      (!plan.reduce_x || threadIdx.x == 0) && (!plan.reduce_y || threadIdx.y == 0);
  const int partial_columns = plan.reduce_x ? 1 : blockDim.x;
  const int partial_base = blockIdx.x * plan.blocks_per_output * partial_columns +
      (plan.reduce_x ? 0 : threadIdx.x);
  ReductionPack<Width> sum{};
  if constexpr (Finish) {
    const int initial = plan.reduce_x ? linear_thread : threadIdx.y;
    const int step = plan.reduce_x ? blockDim.x * blockDim.y : blockDim.y;
    if (output_index < plan.outputs) {
      for (int part = initial; part < plan.blocks_per_output; part += step)
        sum.Add(partials[partial_base + part * partial_columns]);
    }
    sum = ReduceBlockY(sum, shared, linear_thread);
    if (plan.reduce_x) {
      __syncthreads();
      sum = ReduceBlockX(sum, shared, linear_thread);
    }
  } else {
    const int index = (plan.reduce_x ? threadIdx.x : 0) +
        (plan.reduce_y ? threadIdx.y * (plan.reduce_x ? blockDim.x : 1) : 0) +
        blockIdx.y * plan.cta_step;
    if (output_index < plan.outputs) {
      const auto* row = input + output_layout.get(output_index)[1];
      if (plan.vectorize_input) sum.values[0] = ReduceAlignedRow<Squared>(row, index, plan);
      else sum = ReduceStridedRow<Width, Squared>(row, index, plan, input_layout);
    }
    if (plan.reduce_x) sum = ReduceBlockX(sum, shared, linear_thread);
    if (plan.reduce_y) {
      __syncthreads();
      sum = ReduceBlockY(sum, shared, linear_thread);
    }
    if (plan.blocks_per_output > 1) {
      if (store) partials[partial_base + blockIdx.y * partial_columns] = sum;
      return;
    }
  }
  if (store) {
#pragma unroll
    for (int i = 0; i < Width; ++i) {
      float value = sum.values[i];
      if constexpr (Squared) value = sqrtf(value);
      else if (plan.op == Fp32Reduction::Mean) value *= plan.scale;
      output[output_layout.get(output_index + i)[0]] = static_cast<T>(value);
    }
  }
}

template <int Width, bool Squared = false, typename T = float>
void LaunchOrderedReduction(const at::TensorIterator& iter, OrderedReductionPlan plan, dim3 block,
                            cudaStream_t stream) {
  const int reduced_dims = iter.num_reduce_dims();
  const auto shape = iter.shape();
  const auto output_strides = iter.strides(0);
  const auto input_strides = iter.strides(1);
  const auto* input_stride = input_strides.data();
  const int64_t* out_stride[] = {output_strides.data() + reduced_dims, input_stride + reduced_dims};
  constexpr int64_t element_sizes[] = {sizeof(T), sizeof(T)};
  const OffsetCalculator<1> input_layout(reduced_dims, shape.data(), &input_stride, element_sizes);
  const OffsetCalculator<2> output_layout(iter.ndim() - reduced_dims, shape.data() + reduced_dims,
                                          out_stride, element_sizes);
  const auto* input = static_cast<const T*>(iter.data_ptr(1));
  auto* output = static_cast<T*>(iter.data_ptr(0));
  const int grid = DivideUp(plan.outputs / Width, plan.output_step);
  at::Tensor storage;
  ReductionPack<Width>* partials = nullptr;
  if (plan.blocks_per_output > 1) {
    const int64_t columns = plan.reduce_x ? 1 : block.x;
    storage = at::empty({grid * columns * plan.blocks_per_output * Width}, iter.output().options().dtype(at::kFloat));
    partials = reinterpret_cast<ReductionPack<Width>*>(storage.mutable_data_ptr<float>());
  }
  OrderedReduceKernel<Width, Squared, false><<<dim3(grid, plan.blocks_per_output), block, 0, stream>>>(
      plan, input_layout, output_layout, input, output, partials);
  CheckCuda(cudaGetLastError(), "ordered NVIDIA reduction");
  if (partials) {
    OrderedReduceKernel<Width, Squared, true, T><<<grid, block, 0, stream>>>(
        plan, input_layout, output_layout, nullptr, output, partials);
    CheckCuda(cudaGetLastError(), "ordered NVIDIA reduction finalization");
  }
}

template <typename T, bool Squared>
void LaunchOrderedReductionByWidth(const at::TensorIterator& iter, OrderedReductionPlan plan,
                                   dim3 block, cudaStream_t stream) {
  switch (plan.vector_width) {
    case 4: LaunchOrderedReduction<4, Squared, T>(iter, plan, block, stream); break;
    case 2: LaunchOrderedReduction<2, Squared, T>(iter, plan, block, stream); break;
    default: LaunchOrderedReduction<1, Squared, T>(iter, plan, block, stream);
  }
}

#if defined(FLAGOS_HAVE_NPP_TRANSPOSE)
struct NppTransposeFunctions {
  decltype(&nppiTranspose_16u_C1R_Ctx) words16 = nullptr;
  decltype(&nppiTranspose_32s_C1R_Ctx) words32 = nullptr;

  NppTransposeFunctions() {
#if CUDART_VERSION >= 13000
    constexpr auto soname = "libnppidei.so.13";
#else
    constexpr auto soname = "libnppidei.so.12";
#endif
    // Keep the optional library loaded for the lifetime of its function pointers.
    auto* library = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
    if (!library) library = dlopen("libnppidei.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) return;
    words16 = reinterpret_cast<decltype(words16)>(dlsym(library, "nppiTranspose_16u_C1R_Ctx"));
    words32 = reinterpret_cast<decltype(words32)>(dlsym(library, "nppiTranspose_32s_C1R_Ctx"));
  }
};

const NppTransposeFunctions& NppTranspose() {
  static const NppTransposeFunctions functions;
  return functions;
}

class NppPacking {
 public:
  NppPacking(const at::Tensor& input, cudaStream_t stream) {
    const auto& transpose = NppTranspose();
    if (input.element_size() == 2 ? !transpose.words16 : !transpose.words32) return;
    cudaDeviceProp properties{};
    context_.hStream = stream;
    context_.nCudaDeviceId = input.device().index();
    if (cudaGetDeviceProperties(&properties, context_.nCudaDeviceId) != cudaSuccess ||
        (stream && cudaStreamGetFlags(stream, &context_.nStreamFlags) != cudaSuccess)) return;
    context_.nMultiProcessorCount = properties.multiProcessorCount;
    context_.nMaxThreadsPerMultiProcessor = properties.maxThreadsPerMultiProcessor;
    context_.nMaxThreadsPerBlock = properties.maxThreadsPerBlock;
    context_.nSharedMemPerBlock = properties.sharedMemPerBlock;
    context_.nCudaDevAttrComputeCapabilityMajor = properties.major;
    context_.nCudaDevAttrComputeCapabilityMinor = properties.minor;
    available_ = true;
  }

  bool Copy(const at::Tensor& source, const at::Tensor& destination) const {
    if (!available_) return false;
    const auto word_bytes = source.element_size();
    const auto columns = source.size(1);
    const auto length = source.size(2);
    constexpr auto limit = std::numeric_limits<int>::max();
    if (columns > limit || length > limit / word_bytes || source.stride(2) > limit / word_bytes) {
      return false;
    }
    const auto src_pitch = static_cast<int>(source.stride(2) * word_bytes);
    const auto dst_pitch = static_cast<int>(length * word_bytes);
    const NppiSize roi{static_cast<int>(columns), static_cast<int>(length)};
    const auto& transpose = NppTranspose();
    // Use integer pixels to preserve the original floating storage word.
    if (word_bytes == 2) {
      return CopyPlanes<Npp16u>(source, destination, src_pitch, dst_pitch, roi, transpose.words16);
    }
    return CopyPlanes<Npp32s>(source, destination, src_pitch, dst_pitch, roi, transpose.words32);
  }

 private:
  template <typename Word, typename Transpose>
  bool CopyPlanes(const at::Tensor& source, const at::Tensor& destination, int src_pitch,
                  int dst_pitch, NppiSize roi, Transpose transpose) const {
    const auto* src = static_cast<const Word*>(source.const_data_ptr());
    auto* dst = static_cast<Word*>(destination.data_ptr());
    for (int64_t batch = 0; batch < source.size(0); ++batch) {
      if (transpose(src + batch * source.stride(0), src_pitch,
                    dst + batch * destination.stride(0), dst_pitch, roi, context_) != NPP_SUCCESS) {
        return false;
      }
    }
    return true;
  }

  NppStreamContext context_{};
  bool available_ = false;
};
#endif

template <typename Scalar, bool Minimum>
void SegmentedExtreme(const at::Tensor& input, const at::Tensor& values,
                      const at::Tensor& indices, const ReductionLayout& layout,
                      int64_t rows, cudaStream_t stream) {
  const auto candidates = thrust::make_transform_iterator(
      thrust::counting_iterator<int64_t>(0), ReadCandidate<Scalar>{input.const_data_ptr<Scalar>(), layout});
  const auto outputs = thrust::make_zip_iterator(
      thrust::make_tuple(values.data_ptr<Scalar>(), indices.data_ptr<int64_t>()));
  const auto offsets = thrust::make_transform_iterator(
      thrust::counting_iterator<int64_t>(0), SegmentOffset{layout.length});
  const Candidate<Scalar> initial{Scalar{}, kNoIndex};
  // CUB's segment count is int on older toolkits. Logical offsets stay 64-bit.
  for (int64_t row = 0; row < rows;) {
    const auto count = static_cast<int>(
        std::min<int64_t>(rows - row, std::numeric_limits<int>::max()));
    size_t scratch_bytes = 0;
    CheckCuda(cub::DeviceSegmentedReduce::Reduce(
        nullptr, scratch_bytes, candidates, outputs + row, count, offsets + row,
        offsets + row + 1, SelectExtreme<Scalar, Minimum>{}, initial, stream));
    auto scratch = at::empty({static_cast<int64_t>(std::max(size_t{1}, scratch_bytes))},
                             input.options().dtype(at::kByte));
    CheckCuda(cub::DeviceSegmentedReduce::Reduce(
        scratch.data_ptr(), scratch_bytes, candidates, outputs + row, count, offsets + row,
        offsets + row + 1, SelectExtreme<Scalar, Minimum>{}, initial, stream));
    row += count;
  }
}

template <typename Scalar>
void ReducePackedByKey(const at::Tensor& packed, const at::Tensor& values,
                       const at::Tensor& indices, const at::Tensor& num_runs,
                       int64_t output_begin, int64_t length, cudaStream_t stream) {
  // The packing buffer is capped below INT_MAX elements, so both iterator
  // arithmetic and CUB's item count can stay 32-bit on every toolkit.
  const auto size = static_cast<int>(packed.numel());
  const auto shift = (length & (length - 1)) == 0 ? static_cast<int>(c10::llvm::Log2_64(length)) : -1;
  const PackedKey key{static_cast<int>(length), shift};
  const auto offsets = thrust::counting_iterator<int>(0);
  const auto keys = thrust::make_transform_iterator(offsets, key);
  const auto candidates = thrust::make_transform_iterator(
      offsets, ReadPackedCandidate<Scalar>{packed.const_data_ptr<Scalar>(), key});
  const auto outputs = thrust::make_zip_iterator(
      thrust::make_tuple(values.data_ptr<Scalar>() + output_begin,
                         indices.data_ptr<int64_t>() + output_begin));
  size_t scratch_bytes = 0;
  auto* count = num_runs.data_ptr<int>();
  CheckCuda(cub::DeviceReduce::ReduceByKey(
      nullptr, scratch_bytes, keys, DiscardedKeys{}, candidates,
      outputs, count, SelectExtreme<Scalar>{}, size, stream));
  auto scratch = at::empty({static_cast<int64_t>(std::max(size_t{1}, scratch_bytes))},
                           packed.options().dtype(at::kByte));
  CheckCuda(cub::DeviceReduce::ReduceByKey(
      scratch.data_ptr(), scratch_bytes, keys, DiscardedKeys{}, candidates,
      outputs, count, SelectExtreme<Scalar>{}, size, stream));
}

void ReducePackedByScore(const at::Tensor& packed, const at::Tensor& values,
                         const at::Tensor& indices, const at::Tensor& num_runs,
                         const at::Tensor& winners, int64_t output_begin,
                         int64_t length, cudaStream_t stream) {
  const auto size = static_cast<int>(packed.numel());
  const auto rows = static_cast<int>(size / length);
  const auto shift = (length & (length - 1)) == 0 ? static_cast<int>(c10::llvm::Log2_64(length)) : -1;
  const PackedKey key{static_cast<int>(length), shift};
  const auto offsets = thrust::counting_iterator<int>(0);
  const auto keys = thrust::make_transform_iterator(offsets, PackedScoreKey{key});
  const auto* input = packed.const_data_ptr<float>();
  const auto scores = thrust::make_transform_iterator(offsets, ReadPackedScore{input, key});
  auto* scores_out = static_cast<uint64_t*>(winners.data_ptr());
  auto* count = num_runs.data_ptr<int>();
  size_t scratch_bytes = 0;
  CheckCuda(cub::DeviceReduce::ReduceByKey(
      nullptr, scratch_bytes, keys, DiscardedKeys{}, scores,
      scores_out, count, ScoreMax{}, size, stream));
  auto scratch = at::empty({static_cast<int64_t>(std::max(size_t{1}, scratch_bytes))},
                           packed.options().dtype(at::kByte));
  CheckCuda(cub::DeviceReduce::ReduceByKey(
      scratch.data_ptr(), scratch_bytes, keys, DiscardedKeys{}, scores,
      scores_out, count, ScoreMax{}, size, stream));
  const auto outputs = thrust::make_zip_iterator(
      thrust::make_tuple(values.data_ptr<float>() + output_begin,
                         indices.data_ptr<int64_t>() + output_begin));
  thrust::transform(thrust::cuda::par_nosync.on(stream), offsets, offsets + rows,
                    outputs, ReadPackedWinner{input, scores_out, length});
}

template <typename Scalar>
void PackedSegmentedMax(const at::Tensor& input, const at::Tensor& values,
                        const at::Tensor& indices, const ReductionLayout& layout,
                        int64_t max_rows, cudaStream_t stream) {
  const auto length = layout.length;
  const auto inner = layout.reduction_stride;
  const auto outer = values.numel() / inner;
  const auto columns = std::min(inner, max_rows);
  const auto batches = std::min(outer, max_rows / columns);
  const auto source = input.view({outer, length, inner});
  // Keep the scratch allocation bounded even for a sparse head whose full
  // transposed input would take several GiB. Reuse it on the current stream.
  const auto scratch = at::empty({batches * columns * length}, input.options());
  const auto num_runs = at::empty({}, input.options().dtype(at::kInt));
#if defined(FLAGOS_HAVE_NPP_TRANSPOSE)
  const NppPacking npp(input, stream);
#endif
  at::Tensor winners;
  if constexpr (std::is_same_v<Scalar, float>) {
    winners = at::empty({batches * columns}, input.options().dtype(at::kLong));
  }
  for (int64_t batch = 0; batch < outer; batch += batches) {
    const auto batch_count = std::min(batches, outer - batch);
    for (int64_t column = 0; column < inner; column += columns) {
      const auto count = std::min(columns, inner - column);
      const auto tile = source.narrow(0, batch, batch_count).narrow(2, column, count).transpose(1, 2);
      auto packed = scratch.narrow(0, 0, batch_count * count * length).view({batch_count, count, length});
#if defined(FLAGOS_HAVE_NPP_TRANSPOSE)
      if (!npp.Copy(tile, packed)) packed.copy_(tile);
#else
      packed.copy_(tile);
#endif
      // When there are several batches in a tile, it spans the full inner axis.
      if constexpr (std::is_same_v<Scalar, float>) {
        ReducePackedByScore(packed, values, indices, num_runs, winners, batch * inner + column,
                            length, stream);
      } else {
        ReducePackedByKey<Scalar>(packed, values, indices, num_runs, batch * inner + column,
                                  length, stream);
      }
    }
  }
}

template <bool Minimum>
std::tuple<at::Tensor, at::Tensor> IndexedExtremeDim(
    const at::Tensor& input, int64_t dim, bool keepdim, const char* operation) {
  TORCH_CHECK(input.device().is_privateuseone() && input.layout() == at::kStrided,
              operation, ": expected a strided FlagOS input");
  TORCH_CHECK(!input.is_complex(), operation, ": does not support complex input");
  dim = at::maybe_wrap_dim(dim, input.dim());
  const auto length = input.dim() == 0 ? 1 : input.size(dim);
  at::native::zero_numel_check_dims(input, dim, operation);
  TORCH_CHECK(input.dim() <= ReductionLayout::kMaxRank, operation,
              ": too many dimensions");
  const c10::DeviceGuard guard(input.device());
  const auto data = input.resolve_neg();
  ReductionLayout layout{};
  layout.length = length;
  layout.reduction_stride = data.dim() == 0 ? 0 : data.stride(dim);
  const bool dense = data.is_contiguous();
  layout.contiguous_rows = dense && (length == 1 || layout.reduction_stride <= 1);
  at::DimVector shape;
  for (int axis = 0; axis < data.dim(); ++axis) {
    if (axis == dim) {
      if (keepdim) shape.push_back(1);
      continue;
    }
    shape.push_back(data.size(axis));
    layout.sizes[layout.rank] = data.size(axis);
    layout.strides[layout.rank++] = data.stride(axis);
  }

  auto values = at::empty(shape, data.options());
  auto indices = at::empty(shape, data.options().dtype(at::kLong));
  if (values.numel() != 0) {
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(data.device().index()));
    constexpr int64_t kMaxPackingBytes = 256 * 1024 * 1024;
    constexpr size_t kMinPackingBytes = 8 * 1024 * 1024;
    const auto max_packed_rows = kMaxPackingBytes / data.element_size() / length;
    const auto dtype = data.scalar_type();
    const bool pack = !Minimum && dense && !data.has_names() && length >= 8 &&
        layout.reduction_stride >= 32 && max_packed_rows >= 32 &&
        data.nbytes() >= kMinPackingBytes &&
        (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16);
    const auto columns = layout.reduction_stride;
    if (pack && (dtype == at::kFloat || dtype == at::kHalf) &&
        length <= std::numeric_limits<int>::max() - 8 &&
        columns <= std::numeric_limits<int>::max() - 256 && values.numel() / columns <= 65535) {
      if (dtype == at::kHalf) {
        LaunchTiledMax<c10::Half>(data, values, indices, length, columns, stream);
      } else {
        LaunchTiledMax<float>(data, values, indices, length, columns, stream);
      }
    } else {
      constexpr auto dispatch_name = Minimum ? "flagos_nvidia_min_dim" : "flagos_nvidia_max_dim";
      AT_DISPATCH_ALL_TYPES_AND3(at::kBool, at::kHalf, at::kBFloat16,
                                 data.scalar_type(), dispatch_name, [&] {
        if (pack) {
          PackedSegmentedMax<scalar_t>(data, values, indices, layout, max_packed_rows, stream);
        } else {
          SegmentedExtreme<scalar_t, Minimum>(data, values, indices, layout, values.numel(), stream);
        }
      });
    }
  }
  if (input.has_names()) {
    at::namedinference::propagate_names_for_reduction(values, input, {dim}, keepdim);
    at::namedinference::propagate_names_for_reduction(indices, input, {dim}, keepdim);
  }
  return {values, indices};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> MaxDim(const at::Tensor& input, int64_t dim, bool keepdim) {
  return IndexedExtremeDim<false>(input, dim, keepdim, "max()");
}

std::tuple<at::Tensor, at::Tensor> MinDim(const at::Tensor& input, int64_t dim, bool keepdim) {
  return IndexedExtremeDim<true>(input, dim, keepdim, "min()");
}

at::Tensor ArgMin(const at::Tensor& input, std::optional<int64_t> dim, bool keepdim) {
  TORCH_CHECK(input.scalar_type() != at::kBool, "argmin(): does not support bool input");
  if (dim.has_value()) {
    return std::get<1>(IndexedExtremeDim<true>(input, *dim, keepdim, "argmin()"));
  }
  TORCH_CHECK(!input.is_complex(), "argmin(): does not support complex input");
  TORCH_CHECK_INDEX(input.numel() != 0,
                    "argmin(): Expected reduction dim to be specified for input.numel() == 0.");
  const at::NoNamesGuard guard;
  auto indices = std::get<1>(IndexedExtremeDim<true>(
      input.reshape({input.numel()}), 0, false, "argmin()"));
  return keepdim ? indices.reshape(at::DimVector(input.dim(), 1)) : indices;
}

at::Tensor TryAllLast(const at::Tensor& input, int64_t dim, bool keepdim) {
  const auto device = input.device();
  if (!device.is_privateuseone() || input.scalar_type() != at::kBool ||
      input.layout() != at::kStrided || input.has_names() || !input.is_contiguous() ||
      input.dim() == 0 || (dim != -1 && dim != input.dim() - 1) ||
      input.size(-1) == 0 || input.size(-1) > std::numeric_limits<int>::max()) return {};
  auto shape = input.sizes().vec();
  if (keepdim) shape.back() = 1;
  else shape.pop_back();
  const c10::OptionalDeviceGuard guard(device);
  auto output = at::empty(shape, input.options());
  if (!output.numel()) return output;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  const auto status = LaunchAllLast(input.const_data_ptr<bool>(), output.mutable_data_ptr<bool>(),
                                    output.numel(), input.size(-1), stream);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA boolean row reduction failed: ", cudaGetErrorString(status));
  return output;
}

at::Tensor TryMeanLastDim(const at::Tensor& input, bool keepdim) {
  if (input.scalar_type() != at::kFloat || !input.device().is_privateuseone() ||
      input.dim() < 2 || !input.is_contiguous() || input.is_neg() || input.has_names())
    return {};
  const auto width = input.size(-1);
  if (width < 128 || width > 8160 || width % 4 ||
      reinterpret_cast<uintptr_t>(input.const_data_ptr()) % 16)
    return {};
  const auto rows = input.numel() / width;
  if (rows < 1 || rows > std::numeric_limits<int>::max() - 15) return {};
  const auto rows_per_block = c10::llvm::PowerOf2Floor(std::min<int64_t>(rows, 16));
  const auto lanes = c10::llvm::PowerOf2Floor(std::min<int64_t>(width / 4, 512 / rows_per_block));
  if (rows_per_block > 1 && (width + lanes - 1) / lanes >= rows_per_block * 16) return {};
  auto shape = input.sizes().vec();
  if (keepdim)
    shape.back() = 1;
  else
    shape.pop_back();
  const c10::OptionalDeviceGuard guard(input.device());
  auto result = at::empty(shape, input.options());
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto scale = static_cast<float>(rows) / static_cast<float>(input.numel());
  const auto status = LaunchMeanLastDim(input.const_data_ptr<float>(), result.mutable_data_ptr<float>(),
                                       rows, width, lanes, rows_per_block, scale, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK mean launch failed: ",
              cudaGetErrorString(status));
  return result;
}

at::Tensor TryChannelNorm(const at::Tensor& input, bool keepdim) {
  if (input.scalar_type() != at::kBFloat16 || !input.device().is_privateuseone() ||
      (input.dim() != 4 && input.dim() != 5) || !input.is_non_overlapping_and_dense() ||
      input.is_neg() || input.has_names()) return {};
  const auto channels = input.size(1), cells = input.stride(1);
  if (cells < 128 || cells > std::numeric_limits<int>::max() - 31 || cells % 4 ||
      channels < 64 || input.numel() > std::numeric_limits<int>::max() / 2 ||
      reinterpret_cast<uintptr_t>(input.const_data_ptr()) % 8) return {};
  const auto groups = input.numel() / (channels * cells);
  if (groups < 1 || groups > 65535) return {};
  // Removing the channel axis must leave the result physically contiguous.
  for (int64_t dim = input.dim() - 1, expected = 1; dim >= 0; --dim) {
    if (dim == 1 || input.size(dim) <= 1) continue;
    const auto stride = input.stride(dim);
    if ((stride > cells ? stride / channels : stride) != expected) return {};
    expected *= input.size(dim);
  }
  auto shape = input.sizes().vec();
  if (keepdim)
    shape[1] = 1;
  else
    shape.erase(shape.begin() + 1);
  const c10::OptionalDeviceGuard guard(input.device());
  int64_t partitions = 1;
  const auto values_per_lane = (channels + 3) / 4;
  if (values_per_lane >= 256) {
    // The CUDA reduction splits wide channel planes across blocks when
    // their output tiles alone would leave multiprocessors underoccupied.
    const auto output_tiles = (groups * cells + 127) / 128;
    const auto device = input.device().index();
    int multiprocessors = 0, threads_per_mp = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads_per_mp, cudaDevAttrMaxThreadsPerMultiProcessor, device) != cudaSuccess)
      return {};
    const int64_t target_tiles = int64_t(multiprocessors) * (threads_per_mp / 128);
    if (output_tiles <= target_tiles) {
      partitions = std::max(std::min((target_tiles + output_tiles - 1) / output_tiles,
                                     (values_per_lane + 15) / 16),
                            (values_per_lane + 255) / 256);
      if (partitions > 65535) return {};
    }
  }
  auto result = at::empty(shape, input.options());
  at::Tensor storage;
  float* partials = nullptr;
  if (partitions > 1) {
    storage = at::empty({partitions, result.numel()}, input.options().dtype(at::kFloat));
    partials = storage.mutable_data_ptr<float>();
  }
  const auto queue = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto status = LaunchChannelNorm(input.const_data_ptr(), result.mutable_data_ptr(),
                                        groups, channels, cells, partials, partitions, queue);
  TORCH_CHECK(status == cudaSuccess, "NVIDIA SDK channel norm launch failed: ",
              cudaGetErrorString(status));
  return result;
}

namespace {
template <typename T>
__global__ void SumRows(const T* input, int64_t rows, int64_t columns, int64_t* out) {
  using Block = cub::BlockReduce<uint64_t, 256>;
  __shared__ typename Block::TempStorage storage;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    uint64_t value = 0;
    for (int64_t i = threadIdx.x; i < columns; i += blockDim.x)
      value += static_cast<uint64_t>(input[row * columns + i]);
    auto total = Block(storage).Sum(value);
    if (threadIdx.x == 0) out[row] = static_cast<int64_t>(total);
    __syncthreads();
  }
}
}  // namespace

at::Tensor TryIntegralSum(const at::Tensor& input, at::OptionalIntArrayRef dims,
                          bool keepdim, std::optional<at::ScalarType> dtype) {
  if (!input.is_privateuseone() || !at::isIntegralType(input.scalar_type(), true) ||
      input.layout() != at::kStrided || input.is_neg() || input.has_names() ||
      (dtype && *dtype != at::kLong)) return {};
  const c10::DeviceGuard guard(input.device());
  auto out = at::native::create_reduction_result(input, dims, keepdim, at::kLong);
  if (!out.numel()) return out;
  if (!input.numel()) return out.zero_();
  at::DimVector order;
  std::vector<bool> reduced(input.dim(), !dims || dims->empty());
  if (dims && input.dim())
    for (auto axis : *dims) reduced[at::maybe_wrap_dim(axis, input.dim())] = true;
  for (bool selected : {false, true})
    for (int64_t d = 0; d < input.dim(); ++d)
      if (reduced[d] == selected) order.push_back(d);
  auto data = input.permute(order).contiguous();
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  AT_DISPATCH_INTEGRAL_TYPES_AND(at::kBool, input.scalar_type(), "native_integral_sum", [&] {
    SumRows<<<std::min<int64_t>(65535, out.numel()), 256, 0, stream>>>(
        data.const_data_ptr<scalar_t>(), out.numel(), input.numel() / out.numel(),
        out.mutable_data_ptr<int64_t>());
  });
  CheckCuda(cudaGetLastError(), "integral sum");
  return out;
}

at::Tensor TryOrderedReduction(const at::Tensor& input, at::OptionalIntArrayRef dims,
                               bool keepdim, Fp32Reduction op) {
  const auto dtype = input.scalar_type();
  const bool mean = op == Fp32Reduction::Mean;
  // Full and singleton last-axis means use the same tree in both modes.
  if (mean && dims && !dims->empty() && !at::globalContext().deterministicAlgorithms()) {
    if (dims->size() != 1 || !input.dim() || input.is_nested() ||
        (dims->front() != -1 && dims->front() != input.dim() - 1) ||
        input.size(-1) != 1) return {};
  }
  if (!input.is_privateuseone() ||
      (dtype != at::kFloat && (mean || (dtype != at::kHalf && dtype != at::kBFloat16))) ||
      input.layout() != at::kStrided ||
      input.is_neg() || input.has_names() || (mean && !input.numel()) ||
      input.numel() > std::numeric_limits<int>::max() / 4) return {};
  const c10::DeviceGuard guard(input.device());
  auto output = at::native::create_reduction_result(input, dims, keepdim, dtype);
  if (!input.numel()) return output.zero_();
  const auto iter = at::meta::make_reduction(input, output, dims, keepdim, dtype);
  if (iter.ndim() > MAX_DIMS || !iter.can_use_32bit_indexing()) return {};
  dim3 block;
  const auto plan = MakeOrderedReductionPlan(iter, op, block);
  if (plan.blocks_per_output > 65535) return {};
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    if (op == Fp32Reduction::L2Norm)
      LaunchOrderedReductionByWidth<T, true>(iter, plan, block, stream);
    else
      LaunchOrderedReductionByWidth<T, false>(iter, plan, block, stream);
  };
  if (dtype == at::kHalf) launch(c10::Half{});
  else if (dtype == at::kBFloat16) launch(c10::BFloat16{});
  else launch(float{});
  return output;
}

at::Tensor TryFp32VectorNorm(const at::Tensor& input, bool keepdim) {
  if (!input.is_privateuseone() || input.scalar_type() != at::kFloat ||
      input.layout() != at::kStrided ||
      !input.is_contiguous() || input.is_neg() || input.has_names() ||
      input.numel() == 0 || input.numel() > std::numeric_limits<int>::max()) {
    return {};
  }
  const c10::DeviceGuard guard(input.device());
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  at::DimVector shape(keepdim ? static_cast<size_t>(input.dim()) : 0, 1);
  auto output = at::empty(shape, input.options());
  const auto inputs = thrust::make_transform_iterator(input.const_data_ptr<float>(),
                                                      SquareFloat{});
  auto* sum = output.data_ptr<float>();
  const auto count = static_cast<int>(input.numel());
  size_t workspace_size = 0;
  CheckCuda(cub::DeviceReduce::Sum(nullptr, workspace_size, inputs, sum, count, stream),
            "linalg_vector_norm");
  auto workspace = at::empty({static_cast<int64_t>(std::max(size_t{1}, workspace_size))},
                              input.options().dtype(at::kByte));
  CheckCuda(cub::DeviceReduce::Sum(workspace.data_ptr(), workspace_size, inputs, sum, count, stream),
            "linalg_vector_norm");
  return at::sqrt(output);
}

namespace {

int NllLossThreads(int64_t rows) {
  // CUDA ATen uses this single-block reduction width for rank-two NLL loss.
  const auto work = std::max<int64_t>(1, rows / 16);
  const auto exponent = static_cast<int>(std::round(std::log2(static_cast<double>(work))));
  return 1 << std::clamp(exponent, 5, 10);
}

template <typename T>
__global__ void NllLossMean(const T* input, const int64_t* target,
                                T* output, T* total_weight, int rows,
                                int classes, int64_t ignore_index) {
  extern __shared__ float partials[];
  float* sums = partials;
  float* weights = partials + blockDim.x;
  const int lane = threadIdx.x;
  float sum = 0.0f;
  float count = 0.0f;
  for (int row = lane; row < rows; row += blockDim.x) {
    const auto label = target[row];
    if (label != ignore_index) {
      sum -= static_cast<float>(input[int64_t(row) * classes + label]);
      count += 1.0f;
    }
  }
  sums[lane] = sum;
  weights[lane] = count;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset /= 2) {
    if (lane < offset) {
      sums[lane] += sums[lane + offset];
      weights[lane] += weights[lane + offset];
    }
    __syncthreads();
  }
  if (lane == 0) {
    *output = static_cast<T>(sums[0] / weights[0]);
    *total_weight = static_cast<T>(weights[0]);
  }
}

template <typename T>
__global__ void NllLossMeanGrad(T* grad_input, const T* grad_output,
                                    const int64_t* target, const T* total_weight,
                                    int rows, int classes, int64_t ignore_index) {
  const T grad = -(*grad_output / *total_weight);
  for (int row = threadIdx.x; row < rows; row += blockDim.x) {
    const auto label = target[row];
    if (label != ignore_index) grad_input[int64_t(row) * classes + label] = grad;
  }
}

template <typename T, bool Backward>
__global__ void NllLossRows(const T* input, const int64_t* target, T* output, int rows,
                            int classes, int64_t stride, int64_t ignore_index) {
  for (int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
       row += int64_t(gridDim.x) * blockDim.x) {
    const auto label = target[row];
    if constexpr (Backward) {
      if (label != ignore_index) output[row * classes + label] = -input[row * stride];
    } else {
      output[row * stride] = label == ignore_index ? static_cast<T>(0.0f)
                                                    : -input[row * classes + label];
    }
  }
}

}  // namespace

void OrderedNllLossForward(const at::Tensor& input, const at::Tensor& target, bool mean,
                           int64_t ignore_index, at::Tensor& output, at::Tensor& total_weight) {
  const c10::DeviceGuard guard(input.device());
  const auto labels = target.contiguous();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  constexpr int row_threads = 256;
  const int rows = input.size(0);
  const int classes = input.size(1);
  if (!mean) {
    CheckCuda(cudaMemsetAsync(total_weight.mutable_data_ptr(), 0, total_weight.nbytes(), stream),
              "initialize NVIDIA NLL total weight");
  }
  const auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    if (mean) {
      const auto threads = NllLossThreads(rows);
      NllLossMean<<<1, threads, 2 * threads * sizeof(float), stream>>>(
          input.const_data_ptr<T>(), labels.const_data_ptr<int64_t>(), output.mutable_data_ptr<T>(),
          total_weight.mutable_data_ptr<T>(), rows, classes, ignore_index);
    } else {
      NllLossRows<T, false><<<DivideUp(rows, row_threads), row_threads, 0, stream>>>(
          input.const_data_ptr<T>(), labels.const_data_ptr<int64_t>(), output.mutable_data_ptr<T>(),
          rows, classes, output.stride(0), ignore_index);
    }
  };
  if (input.scalar_type() == at::kHalf) launch(c10::Half{});
  else launch(float{});
  CheckCuda(cudaGetLastError(), "NVIDIA ordered NLL loss forward");
}

at::Tensor OrderedNllLossBackward(const at::Tensor& grad_output, const at::Tensor& input,
                                  const at::Tensor& target, bool mean, int64_t ignore_index,
                                  const at::Tensor& total_weight) {
  const c10::DeviceGuard guard(input.device());
  const auto labels = target.contiguous();
  auto grad_input = at::empty(input.sizes(), input.options());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  CheckCuda(cudaMemsetAsync(grad_input.mutable_data_ptr(), 0, grad_input.nbytes(), stream),
            "initialize NVIDIA ordered NLL gradient");
  constexpr int row_threads = 256;
  const int rows = input.size(0);
  const int classes = input.size(1);
  const auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    if (mean) {
      NllLossMeanGrad<<<1, NllLossThreads(rows), 0, stream>>>(
          grad_input.mutable_data_ptr<T>(), grad_output.const_data_ptr<T>(),
          labels.const_data_ptr<int64_t>(), total_weight.const_data_ptr<T>(),
          rows, classes, ignore_index);
    } else {
      NllLossRows<T, true><<<DivideUp(rows, row_threads), row_threads, 0, stream>>>(
          grad_output.const_data_ptr<T>(), labels.const_data_ptr<int64_t>(),
          grad_input.mutable_data_ptr<T>(), rows, classes, grad_output.stride(0), ignore_index);
    }
  };
  if (input.scalar_type() == at::kHalf) launch(c10::Half{});
  else launch(float{});
  CheckCuda(cudaGetLastError(), "NVIDIA ordered NLL loss backward");
  return grad_input;
}

}  // namespace flagos::nvidia
