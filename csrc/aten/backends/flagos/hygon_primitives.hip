// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <rocprim/block/block_reduce.hpp>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/iterator/counting_iterator.hpp>

#include "hygon_primitives.h"

namespace at::native::flagos::hygon {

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
