// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// BPU copy helpers. S600 device memory is host-mapped; a strided/expanded
// source used to go through copy_strided_via_host (D2H the whole storage,
// CPU gather, H2D the result). For the common GQA repeat_kv pattern
// `[1,8,1,17,128].expand(1,8,2,17,128).clone()` that meant 742 us for a
// 139 KB clone (a contiguous 139 KB clone is ~96 us). The source's unique
// data is dense, only one dim has stride 0, so copy contiguous runs directly
// on the mapped memory and skip the CPU round-trip.

#pragma once

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <flagos.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "s600_stream.h"

#if defined(USE_BPU)

namespace at::native::flagos::bpu {

// Copy between the scalar formats used by attention and normalization, in
// physical order. The hooks in _to_copy preserve dense transposes. Neither
// endpoint is a CPU tensor; the host still accesses the mapped BPU storage.
template <typename From, typename To>
inline at::Tensor CastMapped(const at::Tensor& src, at::ScalarType dtype) {
  auto result = at::empty(src.sizes(), src.options().dtype(dtype));
  if (!src.numel()) return result;
  ::flagos::bpu::s600::StreamSync("cast_copy");
  const auto* input = src.const_data_ptr<From>();
  // Borrowed UCP buffers can be cacheable. Invalidate before reading them.
  unsigned char probe = 0;
  TORCH_CHECK(::Memcpy(&probe, input, 1, MemcpyDeviceToHost) == Success,
              "s600ops: cannot invalidate mapped cast input");
  auto* output = result.data_ptr<To>();
  for (int64_t i = 0; i < src.numel(); ++i) {
    output[i] = static_cast<To>(input[i]);
  }
  return result;
}

inline at::Tensor DtypeCast(const at::Tensor& src, at::ScalarType dtype) {
  if (!src.is_contiguous() || src.is_conj() || src.is_neg()) return {};
  if (dtype == at::kFloat) {
    switch (src.scalar_type()) {
      case at::kHalf: return CastMapped<c10::Half, float>(src, dtype);
      case at::kLong: return CastMapped<int64_t, float>(src, dtype);
      case at::kBool: return CastMapped<bool, float>(src, dtype);
      default: return {};
    }
  }
  if (src.scalar_type() == at::kFloat && dtype == at::kHalf) {
    return CastMapped<float, c10::Half>(src, dtype);
  }
  return {};
}

// Merge the common dense suffix of two equal-shaped views into one run.
// An expanded source can have zero strides. An out= destination can have
// gaps; advance its offsets independently so sibling views stay intact.
inline bool StridedCopy(const at::Tensor& dst, const at::Tensor& src) {
  if (!dst.is_privateuseone() || !src.is_privateuseone()) return false;
  if (dst.device() != src.device()) return false;
  if (dst.scalar_type() != src.scalar_type()) return false;
  if (dst.sizes() != src.sizes()) return false;
  if (dst.numel() == 0) return true;
  if (dst.dim() == 0 || dst.is_alias_of(src) ||
      src.is_neg() || src.is_conj() || dst.is_neg() || dst.is_conj()) return false;
  at::assert_no_internal_overlap(dst);

  // Host memcpy over mapped device memory below: drain the current stream so a
  // queued producer has finished and the cache invalidate/clean pair cannot
  // race it. No-op with FLAGOS_S600_ASYNC=0.
  ::flagos::bpu::s600::StreamSync("strided_copy");

  const int64_t nd = src.dim();
  int64_t inner = nd - 1;
  while (inner >= 0 && src.size(inner) == 1) --inner;

  int64_t run = 1;
  if (inner >= 0 && src.stride(inner) == 1 && dst.stride(inner) == 1) {
    run = src.size(inner);
    --inner;
    while (inner >= 0) {
      if (src.size(inner) == 1) {
        --inner;
        continue;
      }
      if (src.stride(inner) == run && dst.stride(inner) == run) {
        run *= src.size(inner);
        --inner;
      } else {
        break;
      }
    }
  }

  std::vector<int64_t> od_sizes;
  std::vector<int64_t> src_strides, dst_strides;
  int64_t outer_iters = 1;
  for (int64_t d = 0; d <= inner; ++d) {
    if (src.size(d) == 1) continue;
    od_sizes.push_back(src.size(d));
    src_strides.push_back(src.stride(d));
    dst_strides.push_back(dst.stride(d));
    outer_iters *= src.size(d);
  }

  const size_t esize = src.element_size();
  const size_t run_bytes = static_cast<size_t>(run) * esize;
  const char* sp = static_cast<const char*>(src.const_data_ptr());
  char* dp = static_cast<char*>(dst.data_ptr());
  // Invalidate the source once and clean the destination once instead of
  // paying a whole-allocation flush per run:
  // the prefill GQA clone has 16 runs and a 256 KB source storage, where
  // 16 x ::Memcpy was slower than the old host round-trip.
  unsigned char probe = 0;
  if (::Memcpy(&probe, sp, 1, MemcpyDeviceToHost) != Success) return false;
  std::vector<int64_t> coords(od_sizes.size(), 0);
  int64_t src_off = 0;   // in elements, relative to src.const_data_ptr()
  int64_t dst_off = 0;   // in elements, relative to dst.data_ptr()
  for (int64_t it = 0; it < outer_iters; ++it) {
    std::memcpy(dp + static_cast<size_t>(dst_off) * esize,
                sp + static_cast<size_t>(src_off) * esize, run_bytes);
    for (size_t d = od_sizes.size(); d-- > 0;) {
      if (++coords[d] < od_sizes[d]) {
        src_off += src_strides[d];
        dst_off += dst_strides[d];
        break;
      }
      src_off -= (coords[d] - 1) * src_strides[d];
      dst_off -= (coords[d] - 1) * dst_strides[d];
      coords[d] = 0;
    }
  }
  // H2D copy of the first (already written) byte cleans the whole destination
  // allocation, so the VPU sees the new data.
  unsigned char saved = 0;
  std::memcpy(&saved, dp, 1);
  if (::Memcpy(dp, &saved, 1, MemcpyHostToDevice) != Success) return false;
  return true;
}

}  // namespace at::native::flagos::bpu

#else

namespace at::native::flagos::bpu {

inline bool StridedCopy(const at::Tensor&, const at::Tensor&) { return false; }

}  // namespace at::native::flagos::bpu

#endif
