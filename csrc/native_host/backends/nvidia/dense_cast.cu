// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Matching physical strides let us traverse both tensors as flat arrays.

#include "copy.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace flagos::nvidia {
namespace {

template <typename T, int N>
struct alignas(16) Pack {
  T items[N];
};

constexpr int kThreads = 256;
constexpr int64_t kMaxBlocks = 65535;
// Eight elements are 32 bytes of FP32 and 16 bytes of BF16: 128-bit either way.
constexpr int64_t kVectorElements = 8;
constexpr uintptr_t kVectorBytes = 16;
constexpr int kMaxAxes = 7;

__device__ __forceinline__ int64_t ThreadIndex() {
  return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

template <bool kToBFloat16>
__global__ void DenseCastKernel(const char* __restrict__ input, char* __restrict__ output,
                                int64_t count, int64_t vectors) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = ThreadIndex(); i < vectors; i += step) {
    if (kToBFloat16) {
      const auto* source = reinterpret_cast<const Pack<float, 4>*>(input) + 2 * i;
      const Pack<float, 4> low = source[0];
      const Pack<float, 4> high = source[1];
      Pack<__nv_bfloat16, 8> packed;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        packed.items[k] = __float2bfloat16(low.items[k]);
        packed.items[k + 4] = __float2bfloat16(high.items[k]);
      }
      *reinterpret_cast<Pack<__nv_bfloat16, 8>*>(output + i * 16) = packed;
    } else {
      const Pack<__nv_bfloat16, 8> packed =
          *reinterpret_cast<const Pack<__nv_bfloat16, 8>*>(input + i * 16);
      auto* target = reinterpret_cast<Pack<float, 4>*>(output) + 2 * i;
      Pack<float, 4> low;
      Pack<float, 4> high;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        low.items[k] = __bfloat162float(packed.items[k]);
        high.items[k] = __bfloat162float(packed.items[k + 4]);
      }
      target[0] = low;
      target[1] = high;
    }
  }
  // The tail, or the whole range when the pointers are not 16-byte aligned.
  for (int64_t i = vectors * kVectorElements + ThreadIndex(); i < count; i += step) {
    if (kToBFloat16) {
      *reinterpret_cast<__nv_bfloat16*>(output + i * 2) =
          __float2bfloat16(*reinterpret_cast<const float*>(input + i * 4));
    } else {
      *reinterpret_cast<float*>(output + i * 4) =
          __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(input + i * 2));
    }
  }
}

// Strided copy axes: axis 0 is the fastest, so neighboring threads walk it and
// their loads coalesce. Axes past `dims` are passed as extent 1, stride 0.
struct Axes {
  uint32_t n[kMaxAxes];   // extents, the 32-bit divisors
  int64_t src[kMaxAxes];  // byte strides per axis
  int64_t dst[kMaxAxes];
};

// Same-dtype copy as raw words, so one instantiation per width serves every
// dtype of that width. Byte strides keep broadcasting (stride 0) exact. The
// linear index is 32-bit (count <= INT32_MAX) while byte offsets stay 64-bit,
// so a span past 2GiB still addresses correctly.
template <typename W, CopyCast Cast = CopyCast::None>
__global__ void StridedCopyKernel(const char* src, char* dst, Axes axes, int dims,
                                  int64_t count) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = ThreadIndex(); i < count; i += step) {
    uint32_t rest = static_cast<uint32_t>(i);
    int64_t in = 0;
    int64_t out = 0;
    for (int axis = 0; axis < dims - 1; ++axis) {
      const uint32_t coordinate = rest % axes.n[axis];
      rest /= axes.n[axis];
      in += coordinate * axes.src[axis];
      out += coordinate * axes.dst[axis];
    }
    const char* from = src + in + rest * axes.src[dims - 1];
    char* to = dst + out + rest * axes.dst[dims - 1];
    if constexpr (Cast == CopyCast::BFloat16ToFloat) {
      *reinterpret_cast<float*>(to) =
          __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(from));
    } else if constexpr (Cast == CopyCast::DoubleToBFloat16) {
      // Match ATen's conversion through FP32, including double rounding.
      *reinterpret_cast<__nv_bfloat16*>(to) =
          __float2bfloat16(__double2float_rn(*reinterpret_cast<const double*>(from)));
    } else if constexpr (Cast == CopyCast::FloatToBool) {
      // Both signed zeros are false. Preserve subnormals and NaNs even if
      // the compiler enables flush-to-zero for floating-point comparisons.
      *to = (*reinterpret_cast<const uint32_t*>(from) & 0x7fffffffU) != 0;
    } else if constexpr (Cast == CopyCast::Int64ToInt32) {
      *reinterpret_cast<uint32_t*>(to) = static_cast<uint32_t>(*reinterpret_cast<const uint64_t*>(from));
    } else if constexpr (Cast == CopyCast::Int32ToInt64) {
      *reinterpret_cast<int64_t*>(to) = *reinterpret_cast<const int32_t*>(from);
    } else if ((reinterpret_cast<uintptr_t>(from) | reinterpret_cast<uintptr_t>(to)) % sizeof(W) == 0) {
      *reinterpret_cast<W*>(to) = *reinterpret_cast<const W*>(from);
    } else {
      // A row that does not sit on a word boundary still copies byte by byte.
      for (int b = 0; b < static_cast<int>(sizeof(W)); ++b) to[b] = from[b];
    }
  }
}

// One warp covers up to 256 adjacent 16-bit words. A padded row can
// start unaligned for uint4 even when the previous row was aligned.
constexpr uint32_t kRowTile = 256;

__global__ void CopyWordRows(const char* src, char* dst, Axes axes, int dims,
                             uint32_t tiles_per_row, uint32_t tiles) {
  const uint32_t step = (blockDim.x / 32) * gridDim.x;
  const uint32_t lane = threadIdx.x % 32;
  for (uint32_t tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
       tile < tiles; tile += step) {
    uint32_t row = tile / tiles_per_row;
    const uint32_t col = (tile - row * tiles_per_row) * kRowTile;
    const uint32_t length = min(kRowTile, axes.n[0] - col);
    int64_t in = int64_t(col) * 2;
    int64_t out = in;
    for (int axis = 1; axis < dims - 1; ++axis) {
      const uint32_t coordinate = row % axes.n[axis];
      row /= axes.n[axis];
      in += coordinate * axes.src[axis];
      out += coordinate * axes.dst[axis];
    }
    const auto* from = src + in + row * axes.src[dims - 1];
    auto* to = dst + out + row * axes.dst[dims - 1];
    if (length % 8 == 0 &&
        ((reinterpret_cast<uintptr_t>(from) | reinterpret_cast<uintptr_t>(to)) & 15) == 0) {
      if (lane < length / 8)
        reinterpret_cast<uint4*>(to)[lane] = reinterpret_cast<const uint4*>(from)[lane];
    } else {
      for (uint32_t i = lane; i < length; i += 32)
        reinterpret_cast<uint16_t*>(to)[i] = reinterpret_cast<const uint16_t*>(from)[i];
    }
  }
}

// Each lane transfers one 16-byte word. Adjacent lanes walk adjacent
// addresses even when a warp spans several rows of a padded tensor.
template <bool ThreeAxes>
__global__ void VectorStridedCopyKernel(const char* src, char* dst, Axes axes,
                                        uint32_t vectors_per_row, uint32_t vectors) {
  const uint32_t step = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += step) {
    const uint32_t row = i / vectors_per_row;
    const uint32_t minor = ThreeAxes ? row % axes.n[1] : row;
    const uint32_t major = ThreeAxes ? row / axes.n[1] : 0;
    const uint32_t col = i - row * vectors_per_row;
    const char* in = src + minor * axes.src[1] + major * axes.src[2];
    char* out = dst + minor * axes.dst[1] + major * axes.dst[2];
    reinterpret_cast<uint4*>(out)[col] = reinterpret_cast<const uint4*>(in)[col];
  }
}

}  // namespace

// One launch on `stream`: the vector path when both pointers sit on a 16-byte
// boundary, the scalar path otherwise. Returns the launch status.
cudaError_t LaunchDenseCast(const void* input, void* output, int64_t count, bool to_bfloat16,
                            cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  const bool aligned = reinterpret_cast<uintptr_t>(input) % kVectorBytes == 0 &&
                       reinterpret_cast<uintptr_t>(output) % kVectorBytes == 0;
  const int64_t vectors = aligned ? count / kVectorElements : 0;
  const int64_t work = vectors ? vectors : count;
  int64_t blocks = (work + kThreads - 1) / kThreads;
  if (blocks > kMaxBlocks) blocks = kMaxBlocks;
  const auto* source = static_cast<const char*>(input);
  auto* target = static_cast<char*>(output);
  if (to_bfloat16) {
    DenseCastKernel<true><<<static_cast<int>(blocks), kThreads, 0, stream>>>(
        source, target, count, vectors);
  } else {
    DenseCastKernel<false><<<static_cast<int>(blocks), kThreads, 0, stream>>>(
        source, target, count, vectors);
  }
  return cudaGetLastError();
}

// One launch on `stream` for a strided copy or cast of up to 7 axes. `shape` counts
// elements, `src_bytes`/`dst_bytes` are non-negative byte strides, axis 0
// fastest; all three arrays are read here and handed to the kernel by value.
// The caller only reaches this with 32-bit indexing, so the coordinate math
// stays 32-bit while the byte offsets stay 64-bit. Returns the launch status.
cudaError_t LaunchStridedCopy(const void* src, void* dst, int bytes, int dims, int64_t count,
                              const int64_t* shape, const int64_t* src_bytes,
                              const int64_t* dst_bytes, cudaStream_t stream, CopyCast cast) {
  if (count <= 0) return cudaSuccess;
  if (dims < (cast == CopyCast::None ? 2 : 1) || dims > kMaxAxes ||
      src == nullptr || dst == nullptr || shape == nullptr ||
      src_bytes == nullptr || dst_bytes == nullptr || count > INT32_MAX ||
      (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8)) {
    return cudaErrorInvalidValue;
  }
  int64_t total = 1;
  for (int axis = 0; axis < dims; ++axis) {
    // Bounds the product without overflow, and proves every divisor is positive.
    if (shape[axis] <= 0 || shape[axis] > count / total) return cudaErrorInvalidValue;
    total *= shape[axis];
  }
  if (total != count) return cudaErrorInvalidValue;
  int64_t src_span = 0;
  int64_t dst_span = 0;
  for (int axis = 0; axis < dims; ++axis) {
    // Strides are non-negative, and the farthest element must stay addressable.
    if (src_bytes[axis] < 0 || dst_bytes[axis] < 0) return cudaErrorInvalidValue;
    const int64_t last = shape[axis] - 1;
    if ((src_bytes[axis] != 0 && last > (INT64_MAX - src_span) / src_bytes[axis]) ||
        (dst_bytes[axis] != 0 && last > (INT64_MAX - dst_span) / dst_bytes[axis])) {
      return cudaErrorInvalidValue;
    }
    src_span += last * src_bytes[axis];
    dst_span += last * dst_bytes[axis];
  }
  Axes axes{};
  for (int axis = 0; axis < kMaxAxes; ++axis) {
    const bool live = axis < dims;
    axes.n[axis] = live ? static_cast<uint32_t>(shape[axis]) : 1;
    axes.src[axis] = live ? src_bytes[axis] : 0;
    axes.dst[axis] = live ? dst_bytes[axis] : 0;
  }
  const auto* source = static_cast<const char*>(src);
  auto* target = static_cast<char*>(dst);
  const int64_t vector_bytes = static_cast<int64_t>(kVectorBytes);

  if (cast != CopyCast::None) {
    int read_bytes = 0, write_bytes = 0;
    switch (cast) {
      case CopyCast::FloatToBool: read_bytes = 4; write_bytes = 1; break;
      case CopyCast::Int64ToInt32: read_bytes = 8; write_bytes = 4; break;
      case CopyCast::Int32ToInt64: read_bytes = 4; write_bytes = 8; break;
      case CopyCast::BFloat16ToFloat: read_bytes = 2; write_bytes = 4; break;
      case CopyCast::DoubleToBFloat16: read_bytes = 8; write_bytes = 2; break;
      default: return cudaErrorInvalidValue;
    }
    if (bytes != read_bytes || reinterpret_cast<uintptr_t>(src) % read_bytes != 0 ||
        reinterpret_cast<uintptr_t>(dst) % write_bytes != 0) return cudaErrorInvalidValue;
    for (int axis = 0; axis < dims; ++axis)
      if (src_bytes[axis] % read_bytes != 0 || dst_bytes[axis] % write_bytes != 0)
        return cudaErrorInvalidValue;
    const int64_t blocks = (count + kThreads - 1) / kThreads;
    const int grid = static_cast<int>(blocks > kMaxBlocks ? kMaxBlocks : blocks);
    if (cast == CopyCast::FloatToBool)
      StridedCopyKernel<uint32_t, CopyCast::FloatToBool><<<grid, kThreads, 0, stream>>>(
          source, target, axes, dims, count);
    else if (cast == CopyCast::Int64ToInt32)
      StridedCopyKernel<uint64_t, CopyCast::Int64ToInt32><<<grid, kThreads, 0, stream>>>(
          source, target, axes, dims, count);
    else if (cast == CopyCast::Int32ToInt64)
      StridedCopyKernel<uint32_t, CopyCast::Int32ToInt64><<<grid, kThreads, 0, stream>>>(
          source, target, axes, dims, count);
    else if (cast == CopyCast::DoubleToBFloat16)
      StridedCopyKernel<uint64_t, CopyCast::DoubleToBFloat16><<<grid, kThreads, 0, stream>>>(
          source, target, axes, dims, count);
    else
      StridedCopyKernel<uint16_t, CopyCast::BFloat16ToFloat><<<grid, kThreads, 0, stream>>>(
          source, target, axes, dims, count);
    return cudaGetLastError();
  }

  if (dims >= 4 && bytes == 2 && shape[0] >= 64 && src_bytes[0] == 2 && dst_bytes[0] == 2) {
    bool word_aligned = (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 2 == 0;
    for (int axis = 1; word_aligned && axis < dims; ++axis)
      word_aligned = (src_bytes[axis] | dst_bytes[axis]) % 2 == 0;
    if (word_aligned) {
      const auto per_row = static_cast<uint32_t>((shape[0] + kRowTile - 1) / kRowTile);
      const auto tiles = static_cast<uint32_t>(count / shape[0] * per_row);
      constexpr int warps = kThreads / 32;
      int64_t blocks = (tiles + warps - 1) / warps;
      if (blocks > kMaxBlocks) blocks = kMaxBlocks;
      CopyWordRows<<<static_cast<int>(blocks), kThreads, 0, stream>>>(
          source, target, axes, dims, per_row, tiles);
      return cudaGetLastError();
    }
  }

  // 2- and 3-axis copies whose innermost axis is dense on both sides collapse
  // to 16-byte vectors once every row start is vector aligned.
  const int64_t row_bytes = shape[0] * bytes;
  bool vectorized = dims <= 3 && src_bytes[0] == bytes && dst_bytes[0] == bytes &&
                    row_bytes % vector_bytes == 0 &&
                    reinterpret_cast<uintptr_t>(src) % kVectorBytes == 0 &&
                    reinterpret_cast<uintptr_t>(dst) % kVectorBytes == 0;
  for (int axis = 1; vectorized && axis < dims; ++axis) {
    vectorized = src_bytes[axis] % vector_bytes == 0 && dst_bytes[axis] % vector_bytes == 0;
  }
  if (vectorized) {
    // count * bytes / 16 <= INT32_MAX / 2, so the flat vector index stays 32-bit.
    const int64_t vectors = count * bytes / vector_bytes;
    int64_t blocks = (vectors + kThreads - 1) / kThreads;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    const auto width = static_cast<uint32_t>(row_bytes / vector_bytes);
    if (dims == 2) {
      VectorStridedCopyKernel<false><<<static_cast<int>(blocks), kThreads, 0, stream>>>(
          source, target, axes, width, static_cast<uint32_t>(vectors));
    } else {
      VectorStridedCopyKernel<true><<<static_cast<int>(blocks), kThreads, 0, stream>>>(
          source, target, axes, width, static_cast<uint32_t>(vectors));
    }
    return cudaGetLastError();
  }

  int64_t blocks = (count + kThreads - 1) / kThreads;
  if (blocks > kMaxBlocks) blocks = kMaxBlocks;
  const auto grid = static_cast<int>(blocks);
  switch (bytes) {
    case 1:
      StridedCopyKernel<uint8_t><<<grid, kThreads, 0, stream>>>(source, target, axes, dims, count);
      break;
    case 2:
      StridedCopyKernel<uint16_t><<<grid, kThreads, 0, stream>>>(source, target, axes, dims, count);
      break;
    case 4:
      StridedCopyKernel<uint32_t><<<grid, kThreads, 0, stream>>>(source, target, axes, dims, count);
      break;
    case 8:
      StridedCopyKernel<uint64_t><<<grid, kThreads, 0, stream>>>(source, target, axes, dims, count);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

}  // namespace flagos::nvidia
