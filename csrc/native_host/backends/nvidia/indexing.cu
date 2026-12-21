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
constexpr int kSmallRank = 6;
constexpr int kSmallThreads = 256;
constexpr int64_t kScatterChunkSize = 1 << 20;
constexpr int64_t kScatterSmallMaxNumel = int64_t{64} << 20;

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

// Unsigned 32-bit division without hardware div. Valid for dividends and
// divisors up to INT_MAX and divisors greater than one.
struct FastDivmod {
  uint32_t divisor = 1;
  uint32_t magic = 0;

  FastDivmod() = default;
  __host__ explicit FastDivmod(uint32_t d)
      : divisor(d), magic(static_cast<uint32_t>(((uint64_t{1} << 32) + d - 1) / d)) {}

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
#if defined(__CUDA_ARCH__)
    uint32_t approx = __umulhi(n, magic);
#else
    uint32_t approx = static_cast<uint32_t>((static_cast<uint64_t>(n) * magic) >> 32);
#endif
    uint32_t product = approx * divisor;
    if (product > n) {
      --approx;
      product -= divisor;
    }
    q = approx;
    r = n - product;
  }
};

struct SmallLayout {
  int rank = 0;
  int axis = 0;
  int64_t axis_size = 0;
  uint32_t shape[kSmallRank]{};
  int64_t input_stride[kSmallRank]{};
  int64_t index_stride[kSmallRank]{};
  int64_t source_stride[kSmallRank]{};
  FastDivmod div[kSmallRank];
};

bool CanUseSmallLayout(const IndexLayout& layout, int64_t count) {
  if (layout.rank > kSmallRank || count <= 0 ||
      count > std::numeric_limits<int>::max()) return false;
  for (int dim = 0; dim < layout.rank; ++dim) {
    if (layout.shape[dim] <= 0 ||
        layout.shape[dim] > std::numeric_limits<int>::max()) return false;
  }
  return true;
}

SmallLayout MakeSmallLayout(const IndexLayout& layout) {
  SmallLayout small;
  small.rank = layout.rank;
  small.axis = layout.axis;
  small.axis_size = layout.axis_size;
  for (int dim = 0; dim < layout.rank; ++dim) {
    small.shape[dim] = static_cast<uint32_t>(layout.shape[dim]);
    small.input_stride[dim] = layout.input_stride[dim];
    small.index_stride[dim] = layout.index_stride[dim];
    if (small.shape[dim] > 1) small.div[dim] = FastDivmod(small.shape[dim]);
  }
  return small;
}

int SmallGridBlocks(int64_t count) {
  return static_cast<int>(std::min<int64_t>(65535, (count + kSmallThreads - 1) / kSmallThreads));
}

template <typename Word, typename Index>
__global__ void GatherSmallKernel(const Index* indices, const Word* input, Word* output,
                                  SmallLayout layout, uint32_t count) {
  const uint32_t step = gridDim.x * blockDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
    uint32_t linear = i;
    int64_t input_offset = 0;
    int64_t index_offset = 0;
    for (int dim = layout.rank - 1; dim >= 0; --dim) {
      if (layout.shape[dim] == 1) continue;
      uint32_t next, coordinate;
      layout.div[dim].divmod(linear, next, coordinate);
      linear = next;
      if (dim != layout.axis)
        input_offset += static_cast<int64_t>(coordinate) * layout.input_stride[dim];
      index_offset += static_cast<int64_t>(coordinate) * layout.index_stride[dim];
    }
    const int64_t selected = static_cast<int64_t>(indices[index_offset]);
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    output[i] = input[input_offset + selected * layout.input_stride[layout.axis]];
  }
}

template <typename Index, bool WithSource>
__device__ __forceinline__ int64_t ScatterSmallOffset(const Index* indices, const SmallLayout& layout,
                                                      uint32_t linear, int64_t& source_offset) {
  int64_t input_offset = 0;
  int64_t index_offset = 0;
  for (int dim = layout.rank - 1; dim >= 0; --dim) {
    if (layout.shape[dim] == 1) continue;
    uint32_t next, coordinate;
    layout.div[dim].divmod(linear, next, coordinate);
    linear = next;
    if constexpr (WithSource)
      source_offset += static_cast<int64_t>(coordinate) * layout.source_stride[dim];
    if (dim != layout.axis)
      input_offset += static_cast<int64_t>(coordinate) * layout.input_stride[dim];
    index_offset += static_cast<int64_t>(coordinate) * layout.index_stride[dim];
  }
  const int64_t selected = static_cast<int64_t>(indices[index_offset]);
  CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
  return input_offset + selected * layout.input_stride[layout.axis];
}

template <typename Word, typename Index>
__global__ void ScatterSmallKernel(const Index* indices, const Word* source, Word* output,
                                   SmallLayout layout, uint32_t count) {
  const uint32_t step = gridDim.x * blockDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
    int64_t source_offset = 0;
    const int64_t output_offset = ScatterSmallOffset<Index, true>(indices, layout, i, source_offset);
    output[output_offset] = source[source_offset];
  }
}

template <typename Index>
__global__ void RecordScatterOwnersKernel(const Index* indices, int* owners, SmallLayout layout,
                                          uint32_t count) {
  const uint32_t step = gridDim.x * blockDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
    int64_t unused_source_offset = 0;
    const int64_t output_offset =
        ScatterSmallOffset<Index, false>(indices, layout, i, unused_source_offset);
    atomicMax(owners + output_offset, static_cast<int>(i + 1));
  }
}

template <typename Word, typename Index>
__global__ void WriteScatterWinnersKernel(const Index* indices, const Word* source, Word* output,
                                          const int* owners, SmallLayout layout, uint32_t count) {
  const uint32_t step = gridDim.x * blockDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
    int64_t source_offset = 0;
    const int64_t output_offset = ScatterSmallOffset<Index, true>(indices, layout, i, source_offset);
    if (owners[output_offset] == static_cast<int>(i + 1))
      output[output_offset] = source[source_offset];
  }
}

// Expanded row indices make every entry of an index row address the same
// destination row, so a single source row owns a whole output row. Recording
// the largest source row per output row reproduces the last-write order of the
// generic path without sorting or a per-element owner table.
constexpr int64_t kScatterRowMinWidth = 32;
constexpr int64_t kScatterRowOwnerMaxRows = int64_t{4} << 20;
constexpr int kScatterRowThreads = 256;
constexpr int kScatterRowMaxBlocks = 65535;

// A fixed number of storage words copied as one aligned unit. The host only
// selects a wide pack when every row start is aligned to it and the row length
// divides evenly, so no tail and no unaligned access is possible. A pack of one
// word keeps the natural alignment of the word itself.
template <typename Word, int kWords>
struct alignas(kWords > 1 ? sizeof(Word) * kWords : alignof(Word)) WordPack {
  Word words[kWords];
};

template <typename Word>
constexpr int RowPackWords() {
  return sizeof(Word) >= 16 ? 1 : static_cast<int>(16 / sizeof(Word));
}

template <typename Index>
__global__ void RecordRowOwnersKernel(const Index* indices, int64_t index_row_stride, int* owners,
                                      int64_t update_rows, int64_t rows) {
  const int64_t step = int64_t{gridDim.x} * blockDim.x;
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < update_rows; i += step) {
    const int64_t row = static_cast<int64_t>(indices[i * index_row_stride]);
    CUDA_KERNEL_ASSERT(row >= 0 && row < rows);
    // Re-checked so an out-of-range index cannot address memory when the
    // assertion is compiled out.
    if (row < 0 || row >= rows) continue;
    atomicMax(owners + row, static_cast<int>(i + 1));
  }
}

template <typename Word, typename Index, int kWords>
__global__ void WriteRowWinnersKernel(const Index* indices, int64_t index_row_stride,
                                      const Word* source, int64_t source_row_stride, Word* output,
                                      int64_t output_row_stride, const int* owners,
                                      int64_t update_rows, int64_t rows, int64_t width) {
  using Pack = WordPack<Word, kWords>;
  const int64_t packs = width / kWords;
  const auto* from_rows = reinterpret_cast<const Pack*>(source);
  auto* to_rows = reinterpret_cast<Pack*>(output);
  for (int64_t i = blockIdx.x; i < update_rows; i += gridDim.x) {
    const int64_t row = static_cast<int64_t>(indices[i * index_row_stride]);
    CUDA_KERNEL_ASSERT(row >= 0 && row < rows);
    if (row < 0 || row >= rows) continue;
    if (owners[row] != static_cast<int>(i + 1)) continue;
    const Pack* from = from_rows + i * (source_row_stride / kWords);
    Pack* to = to_rows + row * (output_row_stride / kWords);
    for (int64_t j = threadIdx.x; j < packs; j += blockDim.x) to[j] = from[j];
  }
}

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

bool CanScatterExpandedRows(const at::Tensor& input, int64_t axis, const at::Tensor& index,
                            const at::Tensor& source) {
  if (axis != 0 || input.dim() != 2 || index.dim() != 2 || source.dim() != 2) return false;
  const auto rows = input.size(0);
  const auto width = input.size(1);
  const auto update_rows = index.size(0);
  if (width < kScatterRowMinWidth || rows <= 0 || rows > kScatterRowOwnerMaxRows) return false;
  if (update_rows <= 0 || update_rows > std::numeric_limits<int>::max()) return false;
  if (!input.is_contiguous() || index.stride(1) != 0 || index.size(1) != width) return false;
  if (source.size(0) != update_rows || source.size(1) != width || source.stride(1) != 1)
    return false;
  return index.scalar_type() == at::kInt || index.scalar_type() == at::kLong;
}

// Returns false without touching any tensor when the shape guard does not hold.
bool ScatterExpandedRows(at::Tensor& input, int64_t axis, const at::Tensor& index,
                         const at::Tensor& source) {
  if (!CanScatterExpandedRows(input, axis, index, source)) return false;
  const auto rows = input.size(0);
  const auto width = input.size(1);
  const auto update_rows = index.size(0);
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  // One owner per destination row, zeroed on the same stream as both kernels.
  auto owners = at::empty({rows}, input.options().dtype(at::kInt));
  CheckCuda(cudaMemsetAsync(owners.mutable_data_ptr(), 0, owners.nbytes(), stream),
            "initialize scatter row owners");
  auto* owner = owners.mutable_data_ptr<int>();
  const auto owner_blocks = static_cast<int>(std::min<int64_t>(
      kScatterRowMaxBlocks, (update_rows + kScatterRowThreads - 1) / kScatterRowThreads));
  const auto row_blocks = static_cast<int>(std::min<int64_t>(kScatterRowMaxBlocks, update_rows));
  const auto element_size = static_cast<uint64_t>(input.element_size());
  const auto aligned_bytes = [&](int64_t words) {
    return (static_cast<uint64_t>(words) * element_size) % 16 == 0;
  };
  const bool packed = reinterpret_cast<uintptr_t>(input.const_data_ptr()) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(source.const_data_ptr()) % 16 == 0 &&
                      aligned_bytes(width) && aligned_bytes(input.stride(0)) &&
                      aligned_bytes(source.stride(0));
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    RecordRowOwnersKernel<Index><<<owner_blocks, kScatterRowThreads, 0, stream>>>(
        indices, index.stride(0), owner, update_rows, rows);
    CheckCuda(cudaGetLastError(), "record scatter row owners");
    auto* out = static_cast<Word*>(input.mutable_data_ptr());
    const auto* src = static_cast<const Word*>(source.const_data_ptr());
    const auto launch = [&](auto pack) {
      constexpr int kWords = decltype(pack)::value;
      const int64_t packs = width / kWords;
      int threads = 32;
      while (threads < kScatterRowThreads && threads * 2 <= packs) threads *= 2;
      WriteRowWinnersKernel<Word, Index, kWords><<<row_blocks, threads, 0, stream>>>(
          indices, index.stride(0), src, source.stride(0), out, input.stride(0), owner,
          update_rows, rows, width);
      CheckCuda(cudaGetLastError(), "write scatter row winners");
    };
    if (packed) launch(std::integral_constant<int, RowPackWords<Word>()>{});
    else launch(std::integral_constant<int, 1>{});
  });
  return true;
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

template <typename T, bool Small>
__global__ void FinishEmbedding(const T* gradient, const int* tokens, const int* positions,
                                 T* output, int count, int64_t width, int64_t padding_idx) {
  const int first = blockIdx.x;
  const int token = tokens[first];
  if (token == padding_idx || (first && tokens[first - 1] == token)) return;
  const int end = EmbeddingBoundary(tokens, first + 1, count, token + 1);
  for (int64_t feature = int64_t(blockIdx.y) * blockDim.x + threadIdx.x; feature < width;
       feature += int64_t(gridDim.y) * blockDim.x) {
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
      // Accumulate each 10-row partial in registers to avoid a count-by-width
      // temporary buffer.
      float sum = 0;
      for (int row = first; row < end;) {
        const int stop = row + min(kEmbeddingPartSize, end - row);
        float partial = 0;
        for (int k = row; k < stop; ++k)
          partial += static_cast<float>(gradient[int64_t(positions[k]) * width + feature]);
        sum += partial;
        row = stop;
      }
      result = static_cast<T>(sum);
    }
    output[int64_t(token) * width + feature] = result;
  }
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
  // Whole-row expanded indices need neither the per-element owner table nor the
  // offset sort, so resolve them before any temporary is allocated.
  if (ScatterExpandedRows(input, axis, index, source)) return;
  const auto layout = MakeLayout(input, axis, index);
  const auto count = index.numel();
  const bool use_small = CanUseSmallLayout(layout, count);
  const bool small_single = layout.shape[axis] == 1 && use_small;
  const bool small_scatter = use_small && layout.shape[axis] > 1 &&
      input.is_contiguous() && input.numel() <= 4 * count &&
      input.numel() <= kScatterSmallMaxNumel;
  SmallLayout small;
  if (small_single || small_scatter) {
    small = MakeSmallLayout(layout);
    for (int dim = 0; dim < small.rank; ++dim)
      small.source_stride[dim] = source.dim() ? source.stride(dim) : 0;
  }
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  at::Tensor owners;
  if (small_scatter) {
    owners = at::empty({input.numel()}, input.options().dtype(at::kInt));
    CheckCuda(cudaMemsetAsync(owners.mutable_data_ptr(), 0, owners.nbytes(), stream),
              "initialize scatter owners");
  }
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    auto* out = static_cast<Word*>(input.mutable_data_ptr());
    if (small_single) {
      // Separate slices address distinct destinations without sorting.
      ScatterSmallKernel<Word, Index><<<SmallGridBlocks(count), kSmallThreads, 0, stream>>>(
          indices, static_cast<const Word*>(source.const_data_ptr()), out, small,
          static_cast<uint32_t>(count));
      CheckCuda(cudaGetLastError(), "indexed copy");
      return;
    }
    if (small_scatter) {
      auto* owner = owners.mutable_data_ptr<int>();
      const auto blocks = SmallGridBlocks(count);
      const auto kernel_count = static_cast<uint32_t>(count);
      RecordScatterOwnersKernel<Index><<<blocks, kSmallThreads, 0, stream>>>(
          indices, owner, small, kernel_count);
      CheckCuda(cudaGetLastError(), "record scatter owners");
      WriteScatterWinnersKernel<Word, Index><<<blocks, kSmallThreads, 0, stream>>>(
          indices, static_cast<const Word*>(source.const_data_ptr()), out, owner, small,
          kernel_count);
      CheckCuda(cudaGetLastError(), "write scatter winners");
      return;
    }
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

template <bool WrapNegative = true, typename Index, typename Word>
__global__ void IndexedRows(const Index* indices, const Word* input,
                            Word* output, int64_t rows, int64_t width) {
  const int64_t i = blockIdx.x;
  int64_t row = indices[i];
  if (WrapNegative && row < 0) row += rows;
  CUDA_KERNEL_ASSERT(row >= 0 && row < rows);
  if (row < 0 || row >= rows) return;
  for (int64_t j = int64_t{blockIdx.y} * blockDim.x + threadIdx.x;
       j < width; j += int64_t{gridDim.y} * blockDim.x) {
    output[i * width + j] = input[row * width + j];
  }
}

// Bounds are enforced on the device so out-of-range positions surface with
// CUDA's assertion semantics. `output` is null when only validation is asked
// for, and an extent of zero simply fails the assertion for every position.
__global__ void NormalizeIndicesKernel(const int64_t* positions, int64_t* output,
                                       int64_t count, int64_t extent, bool allow_negative) {
  const int64_t step = int64_t{gridDim.x} * blockDim.x;
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count; i += step) {
    int64_t value = positions[i];
    if (allow_negative && value < 0) {
      // Checked before the add so an extreme negative value cannot overflow.
      CUDA_KERNEL_ASSERT(value >= -extent);
      value += extent;
    }
    CUDA_KERNEL_ASSERT(value >= 0 && value < extent);
    if (output) output[i] = value;
  }
}

}  // namespace

at::Tensor NormalizeIndices(const at::Tensor& positions, int64_t extent, bool allow_negative) {
  TORCH_CHECK(positions.defined() && positions.device().is_privateuseone() &&
                  positions.layout() == at::kStrided && positions.scalar_type() == at::kLong &&
                  positions.is_contiguous() && positions.numel() > 0 && extent >= 0,
              "NormalizeIndices(): expected a non-empty contiguous int64 FlagOS tensor "
              "and a non-negative extent");
  const c10::DeviceGuard guard(positions.device());
  const auto count = positions.numel();
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(positions.device().index()));
  at::Tensor normalized;
  int64_t* output = nullptr;
  if (allow_negative) {
    normalized = at::empty(positions.sizes(), positions.options());
    output = normalized.mutable_data_ptr<int64_t>();
  }
  constexpr int threads = 256;
  const auto blocks = static_cast<int>(std::min<int64_t>(65535, (count + threads - 1) / threads));
  NormalizeIndicesKernel<<<blocks, threads, 0, stream>>>(
      positions.const_data_ptr<int64_t>(), output, count, extent, allow_negative);
  CheckCuda(cudaGetLastError(), "normalize indices");
  return allow_negative ? normalized : positions;
}

at::Tensor TryOrderedEmbeddingBackward(const at::Tensor& gradient, const at::Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx, bool scale_by_freq) {
  const auto device = gradient.device();
  const auto dtype = gradient.scalar_type();
  if (!at::globalContext().deterministicAlgorithms() || scale_by_freq ||
      !device.is_privateuseone() || device != indices.device() ||
      (dtype != at::kFloat && dtype != at::kHalf && dtype != at::kBFloat16) ||
      gradient.layout() != at::kStrided ||
      (indices.scalar_type() != at::kInt && indices.scalar_type() != at::kLong) ||
      indices.layout() != at::kStrided || gradient.is_neg() || indices.is_neg() ||
      gradient.has_names() || indices.has_names() || gradient.dim() != indices.dim() + 1 ||
      !gradient.sizes().slice(0, indices.dim()).equals(indices.sizes()) ||
      num_weights <= 0 || num_weights > std::numeric_limits<int>::max() ||
      indices.numel() > 65536 ||
      gradient.size(-1) > std::numeric_limits<int>::max()) return {};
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
  const int64_t feature_blocks = (width - 1) / threads + 1;
  const dim3 grid(count, static_cast<int>(std::min<int64_t>(feature_blocks, 65535)));
  auto launch = [&](auto scalar) {
    using T = decltype(scalar);
    const auto* values = data.const_data_ptr<T>();
    auto* out = output.mutable_data_ptr<T>();
    if (count <= 3072) {
      FinishEmbedding<T, true><<<grid, threads, 0, stream>>>(
          values, tables, positions, out, count, width, padding_idx);
    } else {
      FinishEmbedding<T, false><<<grid, threads, 0, stream>>>(
          values, tables, positions, out, count, width, padding_idx);
    }
    CheckCuda(cudaGetLastError(), "ordered embedding gradient");
  };
  if (dtype == at::kHalf) launch(c10::Half{});
  else if (dtype == at::kBFloat16) launch(c10::BFloat16{});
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

namespace {

// For short vectors the scan fits in one warp. Read the counts in parallel
// and let the first lane accumulate them with signed overflow checks.
__global__ void RepeatEnds(const int64_t* counts, int64_t* ends, int n) {
  __shared__ int64_t values[256];
  for (int i = threadIdx.x; i < n; i += blockDim.x) values[i] = counts[i];
  __syncthreads();
  if (threadIdx.x != 0) return;
  int64_t total = 0;
  for (int i = 0; i < n; ++i) {
    const int64_t count = values[i];
    if (count < 0 || count > INT64_MAX - total) {
      ends[n - 1] = -1;
      return;
    }
    total += count;
    ends[i] = total;
  }
}

__global__ void RepeatRanges(const int64_t* ends, int64_t* out, int n, int64_t total) {
  const bool valid = ends[n - 1] == total;
  CUDA_KERNEL_ASSERT(valid);
  if (!valid) return;
  const int i = blockIdx.x;
  const int64_t start = i == 0 ? 0 : ends[i - 1];
  for (int64_t j = start + threadIdx.x; j < ends[i]; j += blockDim.x) out[j] = i;
}

}  // namespace

at::Tensor TryRepeatInterleave(const at::Tensor& repeats, std::optional<int64_t> output_size) {
  if (!repeats.is_privateuseone() || repeats.is_nested() || repeats._is_zerotensor() ||
      repeats.layout() != at::kStrided || repeats.scalar_type() != at::kLong ||
      repeats.dim() != 1 || !repeats.is_contiguous() || repeats.is_neg() ||
      repeats.has_names() || repeats.numel() > 256) return {};
  const c10::DeviceGuard guard(repeats.device());
  const auto n = static_cast<int>(repeats.numel());
  auto ends = at::empty({n}, repeats.options());
  if (n == 0) return ends;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(repeats.device().index()));
  RepeatEnds<<<1, 32, 0, stream>>>(repeats.const_data_ptr<int64_t>(), ends.mutable_data_ptr<int64_t>(), n);
  CheckCuda(cudaGetLastError(), "repeat_interleave prefix sum");
  // Match ATen's dynamic allocation contract. Supplying output_size keeps
  // the entire operation asynchronous, including validation of the total.
  const auto total = output_size ? *output_size : ends.select(0, n - 1).item<int64_t>();
  TORCH_CHECK(total >= 0, "repeat_interleave: negative repeat or invalid output size");
  auto output = at::empty({total}, repeats.options());
  RepeatRanges<<<n, 256, 0, stream>>>(ends.const_data_ptr<int64_t>(),
                                     output.mutable_data_ptr<int64_t>(), n, total);
  CheckCuda(cudaGetLastError(), "repeat_interleave output");
  return output;
}

at::Tensor TryIndexFillRows(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                            const at::Scalar& value) {
  if (!input.is_privateuseone() || input.device() != index.device() ||
      input.layout() != at::kStrided || index.layout() != at::kStrided ||
      input.is_nested() || index.is_nested() || input._is_zerotensor() || index._is_zerotensor() ||
      input.scalar_type() != at::kBFloat16 || index.scalar_type() != at::kLong ||
      input.dim() != 2 || (dim != 0 && dim != -2) || index.dim() != 1 ||
      !input.is_contiguous() || !index.is_contiguous() || input.is_neg() || index.is_neg() ||
      input.has_names() || index.has_names() || value.isComplex() ||
      input.size(1) < kScatterRowMinWidth || input.size(0) <= 0 ||
      input.size(0) > kScatterRowOwnerMaxRows || index.numel() > std::numeric_limits<int>::max()) return {};
  const c10::DeviceGuard guard(input.device());
  if (!index.numel()) return input.clone();
  // Expand one constant row. The existing scatter implementation handles
  // repeated indices with one owner per destination row.
  const auto rows = NormalizeIndices(index, input.size(0), true);
  const auto columns = input.size(1);
  const auto positions = rows.view({-1, 1}).expand({index.numel(), columns});
  const auto source = at::full({columns}, value, input.options()).expand_as(positions);
  return Scatter(input, 0, positions, source);
}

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

at::Tensor TryWideEmbedding(const at::Tensor& weight, const at::Tensor& indices) {
  // A program spanning an entire wide row can spill enough local memory to
  // grow the CUDA context's stack for the rest of the job. Tile the columns
  // instead, using raw storage words to preserve all floating-point bits.
  if (!weight.device().is_privateuseone() || weight.device() != indices.device() ||
      weight.layout() != at::kStrided || indices.layout() != at::kStrided ||
      weight.is_nested() || indices.is_nested() || weight.is_quantized() ||
      weight.is_neg() || weight.is_conj() || indices.is_neg() ||
      weight._is_zerotensor() || indices._is_zerotensor() ||
      weight.has_names() || indices.has_names() || !weight.is_contiguous() ||
      weight.dim() != 2 || weight.size(0) == 0 || weight.size(1) < 16384 ||
      (indices.scalar_type() != at::kInt && indices.scalar_type() != at::kLong) ||
      indices.numel() > INT_MAX) return {};
  const c10::DeviceGuard guard(weight.device());
  const auto width = weight.size(1);
  auto shape = indices.sizes().vec();
  shape.push_back(width);
  auto out = at::empty(shape, weight.options());
  if (!indices.numel()) return out;
  auto positions = indices.contiguous();
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(weight.device().index()));
  DispatchCopy(weight, positions, [&](auto word, const auto* ids) {
    using Word = std::remove_pointer_t<decltype(word)>;
    auto launch = [&](auto* dst, int64_t columns) {
      using Unit = std::remove_pointer_t<decltype(dst)>;
      const auto tiles = std::min<int64_t>(65535, 1 + (columns - 1) / (4 * kSmallThreads));
      const dim3 grid(static_cast<unsigned>(positions.numel()), static_cast<unsigned>(tiles));
      IndexedRows<false><<<grid, kSmallThreads, 0, stream>>>(
          ids, static_cast<const Unit*>(weight.const_data_ptr()), dst, weight.size(0), columns);
    };
    constexpr int pack = RowPackWords<Word>();
    if (width % pack == 0 && reinterpret_cast<uintptr_t>(weight.const_data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(out.mutable_data_ptr()) % 16 == 0) {
      launch(static_cast<uint4*>(out.mutable_data_ptr()), width / pack);
    } else {
      launch(static_cast<Word*>(out.mutable_data_ptr()), width);
    }
  });
  return out;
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
  const auto count = index.numel();
  const bool use_small = CanUseSmallLayout(layout, count);
  const SmallLayout small = use_small ? MakeSmallLayout(layout) : SmallLayout{};
  auto output = at::empty(index.sizes(), input.options());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    if (use_small) {
      GatherSmallKernel<Word, Index><<<SmallGridBlocks(count), kSmallThreads, 0, stream>>>(
          indices, static_cast<const Word*>(input.const_data_ptr()),
          static_cast<Word*>(output.mutable_data_ptr()), small,
          static_cast<uint32_t>(count));
      CheckCuda(cudaGetLastError(), "indexed copy");
      return;
    }
    const auto gather_indices = thrust::make_transform_iterator(first, IndexedOffset<Index>{indices, layout});
    thrust::gather(policy, gather_indices, gather_indices + count,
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
