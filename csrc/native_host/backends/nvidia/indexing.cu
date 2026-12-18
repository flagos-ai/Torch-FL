// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "indexing.h"

#include <ATen/Context.h>
#include <ATen/Dispatch.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/ScatterGatherChecks.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/full.h>
#include <c10/core/DeviceGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <flagos.h>
#include <thrust/gather.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>
#include <torch/library.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

namespace flagos::nvidia {
namespace {

constexpr int kMaxRank = 64;
constexpr int64_t kScatterChunkSize = 1 << 20;

// Copy storage words without converting the tensor's dtype or losing payload bits.
struct Word16 { uint64_t first, second; };

struct IndexLayout {
  int rank;
  int axis;
  int64_t axis_size;
  int64_t shape[kMaxRank];
  int64_t input_stride[kMaxRank];
  int64_t index_stride[kMaxRank];
};

template <typename Index>
struct IndexedOffset {
  const Index* index;
  IndexLayout layout;

  __host__ __device__ int64_t operator()(int64_t linear) const {
    int64_t input_offset = 0;
    int64_t index_offset = 0;
    for (int dim = layout.rank - 1; dim >= 0; --dim) {
      if (layout.shape[dim] == 1) continue;
      const auto coordinate = linear % layout.shape[dim];
      linear /= layout.shape[dim];
      if (dim != layout.axis) input_offset += coordinate * layout.input_stride[dim];
      index_offset += coordinate * layout.index_stride[dim];
    }
    const auto selected = int64_t(index[index_offset]);
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    return input_offset + selected * layout.input_stride[layout.axis];
  }
};

template <typename Word>
struct SourceAt {
  const Word* data;
  const int64_t* sorted_positions;
  int rank;
  int64_t shape[kMaxRank]{};
  int64_t stride[kMaxRank]{};

  __host__ __device__ Word operator()(int64_t position) const {
    auto linear = sorted_positions ? sorted_positions[position] : position;
    int64_t offset = 0;
    for (int dim = rank - 1; dim >= 0; --dim) {
      if (shape[dim] == 1) continue;
      offset += (linear % shape[dim]) * stride[dim];
      linear /= shape[dim];
    }
    return data[offset];
  }
};

struct LastScatterWrite {
  const int64_t* offsets;
  int64_t count;

  __host__ __device__ bool operator()(int64_t i) const {
    return i == count - 1 || offsets[i] != offsets[i + 1];
  }
};

void CheckCuda(cudaError_t status, const char* operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

void CheckTensor(const at::Tensor& tensor, c10::Device device, const char* op) {
  TORCH_CHECK(device.is_privateuseone() && tensor.device() == device &&
                  tensor.layout() == at::kStrided && !tensor.is_quantized(),
              op, "(): expected non-quantized strided tensors on the same FlagOS device");
}

IndexLayout MakeLayout(const at::Tensor& input, int64_t axis, const at::Tensor& index) {
  const auto rank = std::max<int64_t>(1, input.dim());
  TORCH_CHECK(rank <= kMaxRank, "NVIDIA indexing supports up to ", kMaxRank, " dimensions");
  IndexLayout layout{};
  layout.rank = static_cast<int>(rank);
  layout.axis = static_cast<int>(axis);
  layout.axis_size = input.dim() ? input.size(axis) : 1;
  TORCH_CHECK_INDEX(layout.axis_size > 0, "NVIDIA indexing cannot select from an empty dimension");
  for (int dim = 0; dim < layout.rank; ++dim) {
    layout.shape[dim] = index.dim() ? index.size(dim) : 1;
    layout.input_stride[dim] = input.dim() ? input.stride(dim) : 0;
    layout.index_stride[dim] = index.dim() ? index.stride(dim) : 0;
  }
  return layout;
}

template <typename Function>
void DispatchCopy(const at::Tensor& input, const at::Tensor& index, Function launch) {
  const auto dispatch_index = [&](auto word) {
    if (index.scalar_type() == at::kInt) {
      launch(word, index.const_data_ptr<int32_t>());
    } else {
      launch(word, index.const_data_ptr<int64_t>());
    }
  };
  switch (input.element_size()) {
    case 1: dispatch_index(static_cast<uint8_t*>(nullptr)); break;
    case 2: dispatch_index(static_cast<uint16_t*>(nullptr)); break;
    case 4: dispatch_index(static_cast<uint32_t*>(nullptr)); break;
    case 8: dispatch_index(static_cast<uint64_t*>(nullptr)); break;
    case 16: dispatch_index(static_cast<Word16*>(nullptr)); break;
    default: TORCH_CHECK(false, "Unsupported NVIDIA indexing element size");
  }
  CheckCuda(cudaGetLastError(), "NVIDIA indexing");
}

struct SortedOffsets {
  at::Tensor offsets;
  at::Tensor positions;
};

constexpr int kEmbeddingTile = 32;
constexpr int kEmbeddingPartSize = 10;

template <typename Index>
__global__ void PrepareEmbeddingSort(const Index* indices, int* keys, int* positions,
                                     int count, int num_weights, bool wrap_negative) {
  const int position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position >= count) return;
  auto token = indices[position];
  if (wrap_negative && token < 0) token += num_weights;
  CUDA_KERNEL_ASSERT(token >= 0 && token < num_weights);
  keys[position] = static_cast<int>(token);
  positions[position] = position;
}

__device__ int EmbeddingBoundary(const int* tokens, int begin, int end, int target) {
  while (begin < end) {
    const int mid = begin + (end - begin) / 2;
    if (tokens[mid] < target) begin = mid + 1;
    else end = mid;
  }
  return begin;
}

template <typename T>
__global__ void EmbeddingPartials(const T* gradient, const int* tokens, const int* positions,
                                  float* partials, int count, int width, int64_t padding_idx) {
  const int start = blockIdx.x;
  const int token = tokens[start];
  if (token == padding_idx) return;
  __shared__ int length;
  if (threadIdx.x == 0) {
    const int first = EmbeddingBoundary(tokens, 0, start, token);
    length = (start - first) % kEmbeddingPartSize == 0
        ? EmbeddingBoundary(tokens, start + 1, min(start + kEmbeddingPartSize, count), token + 1) - start
        : 0;
  }
  __syncthreads();
  if (!length) return;
  for (int feature = threadIdx.x; feature < width; feature += blockDim.x) {
    float partial = 0;
    for (int row = start; row < start + length; ++row)
      partial += static_cast<float>(gradient[int64_t(positions[row]) * width + feature]);
    partials[int64_t(start) * width + feature] = partial;
  }
}

template <typename T, bool Small>
__global__ void FinishEmbedding(const T* gradient, const int* tokens, const int* positions,
                                 const float* partials, T* output, int count, int width,
                                 int64_t padding_idx) {
  const int first = blockIdx.x;
  const int token = tokens[first];
  if (token == padding_idx || (first && tokens[first - 1] == token)) return;
  const int feature = blockIdx.y * blockDim.x + threadIdx.x;
  if (feature >= width) return;
  const int end = EmbeddingBoundary(tokens, first + 1, count, token + 1);
  T result = static_cast<T>(0.0f);
  if constexpr (Small) {
    // CUDA rounds each 32-row tile's partial to the output dtype before
    // adding it to the embedding row, whose accumulator has that same dtype.
    for (int row = first; row < end;) {
      const int tile = positions[row] / kEmbeddingTile;
      float partial = static_cast<float>(gradient[int64_t(positions[row]) * width + feature]);
      ++row;
      for (; row < end && positions[row] / kEmbeddingTile == tile; ++row)
        partial += static_cast<float>(gradient[int64_t(positions[row]) * width + feature]);
      result = result + static_cast<T>(partial);
    }
  } else {
    float sum = 0;
    for (int row = first; row < end; row += kEmbeddingPartSize)
      sum += partials[int64_t(row) * width + feature];
    result = static_cast<T>(sum);
  }
  output[int64_t(token) * width + feature] = result;
}

SortedOffsets SortEmbeddingIndices(const at::Tensor& indices, int num_weights, cudaStream_t stream,
                                   bool wrap_negative = false) {
  const int count = indices.numel();
  const auto options = indices.options().dtype(at::kInt);
  auto keys = at::empty({count}, options);
  auto positions = at::empty({count}, options);
  SortedOffsets sorted{at::empty({count}, options), at::empty({count}, options)};
  constexpr int threads = 128;
  const int blocks = (count - 1) / threads + 1;
  const auto prepare = [&](const auto* data) {
    PrepareEmbeddingSort<<<blocks, threads, 0, stream>>>(
        data, keys.mutable_data_ptr<int>(), positions.mutable_data_ptr<int>(), count, num_weights, wrap_negative);
  };
  if (indices.scalar_type() == at::kLong) prepare(indices.const_data_ptr<int64_t>());
  else prepare(indices.const_data_ptr<int>());
  CheckCuda(cudaGetLastError(), "prepare embedding gradient sort");
  int end_bit = 1;
  for (int highest = num_weights - 1; highest > 1; highest >>= 1) ++end_bit;
  size_t workspace_bytes = 0;
  const auto sort = [&](void* workspace) {
    CheckCuda(cub::DeviceRadixSort::SortPairs(
                  workspace, workspace_bytes, keys.const_data_ptr<int>(), sorted.offsets.mutable_data_ptr<int>(),
                  positions.const_data_ptr<int>(), sorted.positions.mutable_data_ptr<int>(),
                  count, 0, end_bit, stream), "sort embedding gradient indices");
  };
  sort(nullptr);
  auto workspace = at::empty({static_cast<int64_t>(std::max(size_t{1}, workspace_bytes))},
                             options.dtype(at::kByte));
  sort(workspace.mutable_data_ptr());
  return sorted;
}

template <typename Index>
SortedOffsets SortScatterOffsets(int64_t begin, int count, const at::TensorOptions& options,
                                 IndexedOffset<Index> offset, cudaStream_t stream) {
  auto keys = at::empty({count}, options.dtype(at::kLong));
  auto positions = at::empty_like(keys);
  SortedOffsets sorted{at::empty_like(keys), at::empty_like(positions)};
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(begin);
  thrust::transform(policy, first, first + count, keys.data_ptr<int64_t>(), offset);
  thrust::sequence(policy, positions.data_ptr<int64_t>(), positions.data_ptr<int64_t>() + count, begin);

  size_t workspace_bytes = 0;
  const auto sort = [&](void* workspace) {
    CheckCuda(cub::DeviceRadixSort::SortPairs(
                  workspace, workspace_bytes, keys.const_data_ptr<int64_t>(),
                  sorted.offsets.data_ptr<int64_t>(), positions.const_data_ptr<int64_t>(),
                  sorted.positions.data_ptr<int64_t>(), count, 0, 64, stream),
              "CUB scatter offset sort");
  };
  sort(nullptr);
  auto workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, options.dtype(at::kByte));
  sort(workspace.mutable_data_ptr());
  return sorted;
}

int64_t CheckScatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                     const at::Tensor& source) {
  CheckTensor(input, input.device(), "scatter");
  CheckTensor(index, input.device(), "scatter");
  CheckTensor(source, input.device(), "scatter");
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  at::native::scatter_gather_dtype_check("scatter", input, index, source);
  at::native::scatter_shape_check(input, axis, index, source);
  return axis;
}

void ScatterChecked(at::Tensor& input, int64_t axis, const at::Tensor& index,
                    const at::Tensor& source) {
  if (!index.numel()) return;
  const auto layout = MakeLayout(input, axis, index);
  const auto count = index.numel();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    auto* out = static_cast<Word*>(input.mutable_data_ptr());
    SourceAt<Word> read{static_cast<const Word*>(source.const_data_ptr()), nullptr, layout.rank};
    for (int dim = 0; dim < layout.rank; ++dim) {
      read.shape[dim] = layout.shape[dim];
      read.stride[dim] = source.dim() ? source.stride(dim) : 0;
    }
    const IndexedOffset<Index> offset{indices, layout};
    if (layout.shape[axis] == 1) {
      // Separate slices address distinct destinations without sorting.
      const auto src = thrust::make_transform_iterator(first, read);
      const auto dst = thrust::make_transform_iterator(first, offset);
      thrust::scatter(policy, src, src + count, dst, out);
    } else {
      // Bound the workspace by sorting chunks. The stable sort preserves the
      // order within each chunk, and the stream preserves it across chunks.
      for (int64_t begin = 0; begin < count;) {
        const auto size = static_cast<int>(std::min(count - begin, kScatterChunkSize));
        const SortedOffsets sorted = SortScatterOffsets(begin, size, input.options(), offset, stream);
        const auto* dst = sorted.offsets.const_data_ptr<int64_t>();
        read.sorted_positions = sorted.positions.const_data_ptr<int64_t>();
        const auto src = thrust::make_transform_iterator(first, read);
        thrust::scatter_if(policy, src, src + size, dst, first, out, LastScatterWrite{dst, size});
        begin += size;
      }
    }
  });
}

// Stable sort preserves the order in which CUDA index_put_ rounds each
// duplicate contribution to BF16. Only the first block in a run writes.
template <typename T>
__global__ void AccumulateRows(const int* sorted, const int* positions, int count,
                               const T* values, T* output,
                               int64_t rows, int64_t width) {
  const int i = blockIdx.x;
  const int row = sorted[i];
  if (row < 0 || row >= rows || (i && sorted[i - 1] == row)) return;
  for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
    auto value = output[row * width + j];
    for (int k = i; k < count && sorted[k] == row; ++k) {
      const auto delta = values[positions[k] * width + j];
      if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        using U = std::make_unsigned_t<T>;
        value = static_cast<T>(static_cast<U>(value) + static_cast<U>(delta));
      } else {
        value += delta;
      }
    }
    output[row * width + j] = value;
  }
}

__global__ void IndexedRows(const int64_t* indices, const at::BFloat16* input,
                            at::BFloat16* output, int64_t rows, int64_t width) {
  const int64_t i = blockIdx.x;
  auto row = indices[i];
  if (row < 0) row += rows;
  CUDA_KERNEL_ASSERT(row >= 0 && row < rows);
  if (row < 0 || row >= rows) return;
  for (int64_t j = threadIdx.x; j < width; j += blockDim.x) {
    output[i * width + j] = input[row * width + j];
  }
}

}  // namespace

at::Tensor TryOrderedEmbeddingBackward(const at::Tensor& gradient, const at::Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx, bool scale_by_freq) {
  const auto device = gradient.device();
  const auto dtype = gradient.scalar_type();
  if (!at::globalContext().deterministicAlgorithms() || scale_by_freq ||
      !device.is_privateuseone() || device != indices.device() ||
      (dtype != at::kFloat && dtype != at::kHalf) || gradient.layout() != at::kStrided ||
      (indices.scalar_type() != at::kInt && indices.scalar_type() != at::kLong) ||
      indices.layout() != at::kStrided || gradient.is_neg() || indices.is_neg() ||
      gradient.has_names() || indices.has_names() || gradient.dim() != indices.dim() + 1 ||
      !gradient.sizes().slice(0, indices.dim()).equals(indices.sizes()) ||
      num_weights <= 0 || num_weights > std::numeric_limits<int>::max() ||
      indices.numel() > 65536 || gradient.size(-1) > 65536) return {};
  const c10::DeviceGuard guard(device);
  const auto width = gradient.size(-1);
  const auto count = indices.numel();
  auto output = at::empty({num_weights, width}, gradient.options());
  if (!output.numel()) return output;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  CheckCuda(cudaMemsetAsync(output.mutable_data_ptr(), 0, output.nbytes(), stream),
            "initialize embedding gradient");
  if (!count) return output;
  const auto data = gradient.contiguous();
  const auto sorted = SortEmbeddingIndices(indices.contiguous(), num_weights, stream);
  const auto* tables = sorted.offsets.const_data_ptr<int>();
  const auto* positions = sorted.positions.const_data_ptr<int>();
  constexpr int threads = 128;
  const dim3 grid(count, (width - 1) / threads + 1);
  auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    const auto* values = data.const_data_ptr<T>();
    auto* out = output.mutable_data_ptr<T>();
    if (count <= 3072) {
      FinishEmbedding<T, true><<<grid, threads, 0, stream>>>(
          values, tables, positions, nullptr, out, count, width, padding_idx);
    } else {
      auto storage = at::empty({count, width}, data.options().dtype(at::kFloat));
      auto* partials = storage.mutable_data_ptr<float>();
      EmbeddingPartials<<<count, 256, 0, stream>>>(
          values, tables, positions, partials, count, width, padding_idx);
      CheckCuda(cudaGetLastError(), "ordered embedding gradient partial sums");
      FinishEmbedding<T, false><<<grid, threads, 0, stream>>>(
          values, tables, positions, partials, out, count, width, padding_idx);
    }
    CheckCuda(cudaGetLastError(), "ordered embedding gradient");
  };
  if (dtype == at::kHalf) launch(c10::Half{});
  else launch(float{});
  return output;
}

namespace {
template <typename T>
struct IsNonzero {
  __host__ __device__ bool operator()(T x) const { return static_cast<double>(x) != 0.0; }
};

__global__ void Unravel(const int64_t* positions, int64_t* output, int64_t count,
                        IndexLayout layout) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    auto value = positions[i];
    for (int d = layout.rank - 1; d >= 0; --d) {
      output[int64_t(d) * count + i] = value % layout.shape[d];
      value /= layout.shape[d];
    }
  }
}

__global__ void Contains(const int64_t* input, int64_t count, const int64_t* tests,
                         int64_t size, bool invert, bool* output) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += int64_t(gridDim.x) * blockDim.x) {
    int64_t lo = 0, hi = size;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (tests[mid] < input[i]) lo = mid + 1;
      else hi = mid;
    }
    output[i] = invert != (lo < size && tests[lo] == input[i]);
  }
}
}  // namespace

at::Tensor TryNonzero(const at::Tensor& input) {
  if (!input.is_privateuseone() || input.layout() != at::kStrided ||
      input.dim() > kMaxRank || input.is_complex() || input.is_quantized() ||
      !(at::isIntegralType(input.scalar_type(), true) || input.scalar_type() == at::kFloat ||
        input.scalar_type() == at::kDouble || input.scalar_type() == at::kHalf ||
        input.scalar_type() == at::kBFloat16)) return {};
  const c10::DeviceGuard guard(input.device());
  auto options = input.options().dtype(at::kLong);
  if (!input.numel()) return at::empty({0, input.dim()}, options);
  auto data = input.contiguous();
  auto indices = at::empty({input.numel()}, options);
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  auto first = thrust::make_counting_iterator(int64_t{0});
  auto* positions = indices.mutable_data_ptr<int64_t>();
  // Stable device compaction. Only the output extent is needed by the host.
  int64_t count = 0;
  AT_DISPATCH_ALL_TYPES_AND3(at::kBool, at::kHalf, at::kBFloat16, data.scalar_type(),
      "native_nonzero", [&] {
        count = thrust::copy_if(thrust::cuda::par.on(stream), first, first + input.numel(),
                                data.const_data_ptr<scalar_t>(), positions,
                                IsNonzero<scalar_t>{}) - positions;
      });
  auto result = at::empty({input.dim(), count}, options);
  if (count && input.dim()) {
    IndexLayout layout{};
    layout.rank = input.dim();
    std::copy(input.sizes().begin(), input.sizes().end(), layout.shape);
    Unravel<<<std::min<int64_t>(65535, (count + 255) / 256), 256, 0, stream>>>(
        positions, result.mutable_data_ptr<int64_t>(), count, layout);
    CheckCuda(cudaGetLastError(), "nonzero coordinates");
  }
  return result.transpose(0, 1);
}

at::Tensor TryIsinScalar(const at::Tensor& elements, const at::Scalar& test, bool invert) {
  if (!test.isIntegral(false) || !at::isIntegralType(elements.scalar_type(), false)) return {};
  return TryIsin(elements, at::full({}, test, elements.options().dtype(at::kLong)), invert);
}

at::Tensor TryScalarIsin(const at::Scalar& element, const at::Tensor& tests, bool invert) {
  if (!element.isIntegral(false) || !at::isIntegralType(tests.scalar_type(), false)) return {};
  return TryIsin(at::full({}, element, tests.options().dtype(at::kLong)), tests, invert);
}

at::Tensor TryIsin(const at::Tensor& elements, const at::Tensor& tests, bool invert) {
  if (!elements.is_privateuseone() || elements.device() != tests.device() ||
      elements.layout() != at::kStrided || tests.layout() != at::kStrided ||
      !at::isIntegralType(elements.scalar_type(), false) ||
      !at::isIntegralType(tests.scalar_type(), false)) return {};
  const c10::DeviceGuard guard(elements.device());
  auto result = at::empty(elements.sizes(), elements.options().dtype(at::kBool));
  if (!elements.numel()) return result;
  auto data = elements.to(at::kLong).contiguous();
  auto sorted = tests.to(at::kLong).clone(at::MemoryFormat::Contiguous);
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(elements.device().index()));
  auto* keys = sorted.mutable_data_ptr<int64_t>();
  if (tests.numel() > 1)
    thrust::sort(thrust::cuda::par_nosync.on(stream), keys, keys + tests.numel());
  Contains<<<std::min<int64_t>(65535, (elements.numel() + 255) / 256), 256, 0, stream>>>(
      data.const_data_ptr<int64_t>(), elements.numel(), keys, tests.numel(), invert,
      result.mutable_data_ptr<bool>());
  CheckCuda(cudaGetLastError(), "isin");
  return result;
}

void GatherRows(const at::Tensor& input, const at::Tensor& index, at::Tensor& out) {
  const c10::DeviceGuard guard(input.device());
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  IndexedRows<<<index.numel(), 256, 0, stream>>>(index.const_data_ptr<int64_t>(),
      input.const_data_ptr<at::BFloat16>(), out.mutable_data_ptr<at::BFloat16>(),
      input.size(0), input.numel() / input.size(0));
  CheckCuda(cudaGetLastError(), "gather indexed rows");
}

at::Tensor TryAddPositions(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& values) {
  // Transpose the updated axis to the front so equal keys can be processed
  // in their original order without atomics, including for broadcast updates.
  const auto rows = input.size(dim);
  const auto count = index.numel();
  if (!rows || !count || rows > INT_MAX || count > INT_MAX || input.is_complex() ||
      input.is_quantized() || !values.numel()) return {};
  const c10::DeviceGuard guard(input.device());
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  auto output = input.transpose(0, dim).clone(at::MemoryFormat::Contiguous);
  auto source = values.transpose(0, dim).contiguous();
  auto order = SortEmbeddingIndices(index.contiguous(), rows, stream);
  AT_DISPATCH_ALL_TYPES_AND3(at::kBool, at::kHalf, at::kBFloat16, input.scalar_type(),
      "native_index_put_add", [&] {
        AccumulateRows<<<count, 256, 0, stream>>>(
            order.offsets.const_data_ptr<int>(), order.positions.const_data_ptr<int>(), count,
            source.const_data_ptr<scalar_t>(), output.mutable_data_ptr<scalar_t>(),
            rows, output.numel() / rows);
      });
  CheckCuda(cudaGetLastError(), "accumulate indexed positions");
  return output.transpose(0, dim);
}

bool TryAddRows(at::Tensor& output, const at::Tensor& indices, const at::Tensor& values) {
  const auto rows = output.size(0);
  const auto count = indices.numel();
  if (rows > INT_MAX || output.numel() / rows <= 32 || !values.is_contiguous() ||
      values.is_neg() || values.dim() != 3 || values.size(0) != count ||
      values.size(1) != output.size(1) || values.size(2) != output.size(2)) return false;
  const c10::DeviceGuard guard(output.device());
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(output.device().index()));
  auto order = SortEmbeddingIndices(indices, rows, stream, /*wrap_negative=*/true);
  AccumulateRows<<<count, 256, 0, stream>>>(
      order.offsets.const_data_ptr<int>(), order.positions.const_data_ptr<int>(), count,
      values.const_data_ptr<at::BFloat16>(), output.mutable_data_ptr<at::BFloat16>(),
      rows, output.numel() / rows);
  CheckCuda(cudaGetLastError(), "accumulate indexed rows");
  return true;
}

at::Tensor Gather(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                  bool /*sparse_grad*/) {
  CheckTensor(input, input.device(), "gather");
  CheckTensor(index, input.device(), "gather");
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  const c10::DeviceGuard guard(input.device());
  if (!index.numel()) return at::empty(index.sizes(), input.options());
  at::native::scatter_gather_dtype_check("gather", input, index);
  at::native::gather_shape_check(input, axis, index);
  const auto layout = MakeLayout(input, axis, index);
  auto output = at::empty(index.sizes(), input.options());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    const auto gather_indices = thrust::make_transform_iterator(first, IndexedOffset<Index>{indices, layout});
    thrust::gather(policy, gather_indices, gather_indices + index.numel(),
                   static_cast<const Word*>(input.const_data_ptr()),
                   static_cast<Word*>(output.mutable_data_ptr()));
  });
  return output;
}

at::Tensor Scatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                   const at::Tensor& source) {
  const auto axis = CheckScatter(input, dim, index, source);
  const c10::DeviceGuard guard(input.device());
  auto output = input.clone(at::MemoryFormat::Preserve);
  ScatterChecked(output, axis, index, source);
  return output;
}

at::Tensor& ScatterInplace(at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& source) {
  const auto axis = CheckScatter(input, dim, index, source);
  at::assert_no_internal_overlap(input);
  at::assert_no_overlap(input, index);
  at::assert_no_overlap(input, source);
  const c10::DeviceGuard guard(input.device());
  // Overlap analysis can be inconclusive for non-dense views of the same storage.
  const auto stable_index = index.is_alias_of(input) ? index.clone() : index;
  const auto stable_source = source.is_alias_of(input) ? source.clone() : source;
  ScatterChecked(input, axis, stable_index, stable_source);
  return input;
}

namespace {

struct AssertMessage {
  char text[256]{};
};

__global__ void CheckCondition(const bool* condition, AssertMessage message) {
  CUDA_KERNEL_ASSERT_MSG(*condition, message.text);
}

void AssertAsyncMessage(const at::Tensor& input, c10::string_view message) {
  TORCH_CHECK(input.numel() == 1, "Boolean value of Tensor with ",
              input.numel(), " elements is ambiguous");
  TORCH_CHECK(input.layout() == at::kStrided, "_assert_async requires a strided tensor");
  AssertMessage buffer;
  TORCH_CHECK(message.size() < sizeof(buffer.text), "_assert_async message is too long");
  if (!message.empty()) std::memcpy(buffer.text, message.data(), message.size());
  const c10::DeviceGuard guard(input.device());
  const auto condition = input.to(at::kBool);
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  CheckCondition<<<1, 1, 0, stream>>>(condition.const_data_ptr<bool>(), buffer);
  CheckCuda(cudaGetLastError(), "async assertion");
}

at::Tensor ScatterValue(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                        const at::Scalar& value) {
  const auto source = at::full({}, value, input.options()).expand(index.sizes());
  return Scatter(input, dim, index, source);
}

at::Tensor& ScatterValueOut(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                            const at::Scalar& value, at::Tensor& output) {
  CheckTensor(output, input.device(), "scatter");
  TORCH_CHECK(output.scalar_type() == input.scalar_type(), "scatter: out dtype must match self");
  at::assert_no_internal_overlap(output);
  at::assert_no_partial_overlap(output, input);
  at::assert_no_overlap(output, index);
  const c10::DeviceGuard guard(input.device());
  const auto source = at::full({}, value, input.options()).expand(index.sizes());
  const auto axis = CheckScatter(input, dim, index, source);
  at::native::resize_output(output, input.sizes());
  if (!output.is_same(input)) output.copy_(input);
  ScatterChecked(output, axis, index, source);
  return output;
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("_assert_async.msg", AssertAsyncMessage);
  m.impl("scatter.value", ScatterValue);
  m.impl("scatter.value_out", ScatterValueOut);
}

}  // namespace flagos::nvidia
