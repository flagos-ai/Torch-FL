// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <rocprim/block/block_reduce.hpp>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/device/device_reduce.hpp>
#include <rocprim/device/device_transform.hpp>
#include <rocprim/iterator/constant_iterator.hpp>
#include <rocprim/device/device_scan.hpp>
#include <rocprim/device/device_select.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
#include <rocprim/iterator/transform_iterator.hpp>

#include "hygon_primitives.h"

namespace at::native::flagos::hygon {

namespace {
struct CheckedGather {
  const int64_t* src;
  const int64_t* index;
  int64_t extent, stride, step;
  bool wrap;
  int* error;

  __device__ int64_t operator()(int i) const {
    auto key = index[i * step];
    if (wrap && key < 0) key += extent;
    if (key < 0 || key >= extent) {
      atomicMax(error, i + 1);
      return 0;
    }
    return src[key * stride];
  }
};
}  // namespace

int GatherVector(const int64_t* src, int64_t extent, int64_t stride, const int64_t* index,
                 int64_t step, int size, bool wrap, int64_t* output, int* error,
                 int* position, void* raw_stream) {
  const auto stream = static_cast<hipStream_t>(raw_stream);
  auto err = hipMemsetAsync(error, 0, sizeof(*error), stream);
  if (err != hipSuccess) return err;
  err = rocprim::transform(rocprim::counting_iterator<int>(0), output, size,
                           CheckedGather{src, index, extent, stride, step, wrap, error}, stream);
  if (err != hipSuccess) return err;
  err = hipMemcpyAsync(position, error, sizeof(*position), hipMemcpyDeviceToHost, stream);
  if (err != hipSuccess) return err;
  return hipStreamSynchronize(stream);
}

int LongSequence(int64_t* output, int size, bool ones, void* raw_stream) {
  const auto stream = static_cast<hipStream_t>(raw_stream);
  if (ones) return rocprim::transform(rocprim::constant_iterator<int64_t>(1), output,
                                      size, rocprim::identity<int64_t>{}, stream);
  return rocprim::transform(rocprim::counting_iterator<int64_t>(0), output, size,
                            rocprim::identity<int64_t>{}, stream);
}

int ClearLong(int64_t* output, int size, void* stream) {
  return hipMemsetAsync(output, 0, size * sizeof(int64_t), static_cast<hipStream_t>(stream));
}

int CompareLong(const int64_t* lhs, const int64_t* rhs, bool* output, int size, void* stream) {
  return rocprim::transform(lhs, rhs, output, size, rocprim::not_equal_to<int64_t>{},
                            static_cast<hipStream_t>(stream));
}

int ReduceLong(void* scratch, size_t& bytes, const int64_t* input, int64_t* output,
               int size, bool minimum, void* raw_stream) {
  const auto stream = static_cast<hipStream_t>(raw_stream);
  if (minimum) return rocprim::reduce(scratch, bytes, input, output, size,
                                      rocprim::minimum<int64_t>{}, stream);
  return rocprim::reduce(scratch, bytes, input, output, size, rocprim::maximum<int64_t>{}, stream);
}

int ReduceAny(void* scratch, size_t& bytes, const bool* input, bool* output,
              int size, void* stream) {
  return rocprim::reduce(scratch, bytes, input, output, size, rocprim::maximum<bool>{},
                         static_cast<hipStream_t>(stream));
}

int PrefixSum(void* scratch, size_t& bytes, const int64_t* input, int64_t* output,
              int size, void* stream) {
  // Use unsigned addition for ATen's wrapping int64 arithmetic.
  return rocprim::inclusive_scan(scratch, bytes, reinterpret_cast<const uint64_t*>(input),
                                 reinterpret_cast<uint64_t*>(output), size,
                                 rocprim::plus<uint64_t>{}, static_cast<hipStream_t>(stream));
}

int SelectVector(void* scratch, size_t& bytes, const bool* mask, const int64_t* source, int64_t* output,
                  int64_t* count, int size, int64_t* length, void* raw_stream) {
  const auto stream = static_cast<hipStream_t>(raw_stream);
  auto err = source
      ? rocprim::select(scratch, bytes, source, mask, output, count, size, stream)
      : rocprim::select(scratch, bytes, rocprim::counting_iterator<int64_t>(0),
                        mask, output, count, size, stream);
  if (!scratch || err != hipSuccess) return err;
  err = hipMemcpyAsync(length, count, sizeof(*length), hipMemcpyDeviceToHost, stream);
  if (err != hipSuccess) return err;
  return hipStreamSynchronize(stream);
}

namespace {
// Normalize negative inputs before scanning. The absorbing states make addition
// associative even if multiple tiles overflow or a later count is negative.
struct RepeatCount {
  __host__ __device__ int64_t operator()(int64_t n) const { return n < 0 ? -1 : n; }
};

struct CheckedSum {
  __host__ __device__ int64_t operator()(int64_t a, int64_t b) const {
    if (a == -1 || b == -1) return -1;
    if (a == -2 || b == -2 || a > INT64_MAX - b) return -2;
    return a + b;
  }
};

__global__ void CheckSize(int64_t* status, const int64_t* last, int64_t expected) {
  const auto n = *last;
  *status = n < 0 ? n : (n == expected ? 0 : -3);
  return;
}

__global__ void ExpandRows(const int64_t* prefix, int64_t* output, int size) {
  // One wave per row. Use unsigned offsets for the final partial wave.
  const int row = blockIdx.x * 4 + threadIdx.x / 64;
  if (row >= size) return;
  const uint64_t begin = row ? prefix[row - 1] : 0;
  const uint64_t end = prefix[row];
  for (uint64_t i = begin + threadIdx.x % 64; i < end; i += 64) output[i] = row;
  return;
}
}  // namespace

int ScanRepeats(void* scratch, size_t& bytes, const int64_t* counts, int64_t* prefix,
                int size, bool known, int64_t expected, int64_t* status, void* raw_stream) {
  const auto stream = static_cast<hipStream_t>(raw_stream);
  const auto input = rocprim::make_transform_iterator(counts, RepeatCount{});
  auto err = rocprim::inclusive_scan(scratch, bytes, input, prefix, size, CheckedSum{}, stream);
  if (!scratch || err != hipSuccess) return err;
  auto* last = prefix + size - 1;
  if (known) {
    CheckSize<<<1, 1, 0, stream>>>(last + 1, last, expected);
    err = hipGetLastError();
    if (err != hipSuccess) return err;
    ++last;
  }
  // Preserve immediate eager errors before allocating or launching the writer.
  err = hipMemcpyAsync(status, last, sizeof(*status), hipMemcpyDeviceToHost, stream);
  if (err != hipSuccess) return err;
  return hipStreamSynchronize(stream);
}

int ExpandRepeats(const int64_t* prefix, int64_t* output, int size, void* stream) {
  ExpandRows<<<(size - 1) / 4 + 1, 256, 0, static_cast<hipStream_t>(stream)>>>(
      prefix, output, size);
  return hipGetLastError();
}

int SortPairs(void* scratch, size_t& bytes, const int64_t* src, int64_t* values,
              int64_t* indices, int count, bool descending, void* raw_stream) {
  const auto stream = static_cast<hipStream_t>(raw_stream);
  const auto input = rocprim::counting_iterator<int64_t>(0);
  if (descending) {
    return rocprim::radix_sort_pairs_desc(scratch, bytes, src, values, input,
                                          indices, count, 0, 64, stream);
  }
  return rocprim::radix_sort_pairs(scratch, bytes, src, values, input,
                                   indices, count, 0, 64, stream);
}

namespace {
constexpr int kThreads = 256;

// One block per slice. Only thread zero owns the result of a block reduction.
__global__ void SoftmaxRows(const double* src, double* out, int64_t width, int64_t inner) {
  using Reduce = rocprim::block_reduce<double, kThreads>;
  __shared__ double shared;
  const int64_t offset = blockIdx.x / inner * width * inner + blockIdx.x % inner;
  double peak = -INFINITY;
  for (int64_t i = threadIdx.x; i < width; i += kThreads) {
    peak = fmax(peak, src[offset + i * inner]);
  }
  double result;
  Reduce().reduce(peak, result, rocprim::maximum<double>{});
  if (threadIdx.x == 0) shared = result;
  __syncthreads();
  peak = shared;

  double sum = 0;
  for (int64_t i = threadIdx.x; i < width; i += kThreads) {
    const auto pos = offset + i * inner;
    out[pos] = exp(src[pos] - peak);
    sum += out[pos];
  }
  __syncthreads();
  Reduce().reduce(sum, result);
  if (threadIdx.x == 0) shared = result;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < width; i += kThreads) {
    out[offset + i * inner] /= shared;
  }
  return;
}

struct Bin {
  double value;
  bool present;
};

struct Combine {
  Reduction op;

  __device__ Bin operator()(Bin a, Bin b) const {
    if (!a.present) return b;
    if (!b.present || isnan(a.value)) return a;
    if (isnan(b.value)) return b;
    if (op == Reduction::Sum) return {a.value + b.value, true};
    if (op == Reduction::Max) return a.value > b.value ? a : b;
    return a.value < b.value ? a : b;
  }
};

// One block per destination avoids FP64 atomics. Bound the number of bins
// in the adapter because every block reads the full index vector.
__global__ void ReduceBins(const double* initial, const int64_t* index, const double* src,
                           double* out, int64_t size, Reduction op, bool include_self) {
  using Reduce = rocprim::block_reduce<Bin, kThreads>;
  const auto bin = blockIdx.x;
  const Combine combine{op};
  Bin partial{0, false};
  for (int64_t i = threadIdx.x; i < size; i += kThreads) {
    if (index[i] == bin) partial = combine(partial, {src[i], true});
  }
  Bin result;
  Reduce().reduce(partial, result, combine);
  if (threadIdx.x == 0) {
    const Bin base{initial[bin], include_self || !result.present};
    out[bin] = combine(base, result).value;
  }
  return;
}
}  // namespace

int Softmax(const double* src, double* out, int rows, int64_t width,
            int64_t inner, void* stream) {
  SoftmaxRows<<<rows, kThreads, 0, static_cast<hipStream_t>(stream)>>>(src, out, width, inner);
  return hipGetLastError();
}

int Scatter(const double* initial, const int64_t* index, const double* src, double* out,
            int bins, int64_t size, Reduction op, bool include_self, void* stream) {
  ReduceBins<<<bins, kThreads, 0, static_cast<hipStream_t>(stream)>>>(
      initial, index, src, out, size, op, include_self);
  return hipGetLastError();
}

}  // namespace at::native::flagos::hygon
