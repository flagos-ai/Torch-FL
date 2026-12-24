// Copyright (c) 2026, BAAI. All rights reserved.

#include "ascend_copy.h"

#include <ATen/core/Tensor.h>
#include <algorithm>
#include <dlfcn.h>
#include <vector>
#include <ATen/ATen.h>
#include <ATen/ops/view_as_real_native.h>
#include "op_api_common.h"
#include "runtime/allocator/acl_graph_allocations.h"

namespace at::native::flagos::ascend {
namespace {

template <typename Enqueue>
bool TryAsyncDeviceCopy(const at::Tensor& dst, const at::Tensor& src,
                        Enqueue enqueue) {
  if (dst.device() != src.device() || src.is_alias_of(dst) ||
      !c10::flagos::CachingDeviceAllocator::is_enabled()) {
    return false;
  }
  auto* allocator = c10::flagos::GetCachingAllocator();
  const auto& src_storage = src.storage().data_ptr();
  const auto& dst_storage = dst.storage().data_ptr();
  if (src_storage.get_deleter() != allocator->raw_deleter() ||
      dst_storage.get_deleter() != allocator->raw_deleter()) {
    return false;
  }
  OpDeviceGuard device_guard(DeviceOf(src));
  auto stream = ::GetCurrentStreamForDevice(src.device().index());
  if (!stream || !enqueue(stream)) {
    return false;
  }
  try {
    allocator->record_stream(src_storage, stream);
    allocator->record_stream(dst_storage, stream);
  } catch (...) {
    // The transfer is already in flight. Keep both storages live on error.
    ::StreamSynchronize(stream);
    throw;
  }
  return true;
}

bool TryAsyncPitchedCopy(const at::Tensor& dst, const at::Tensor& src) {
  if (dst.dim() != 2 || dst.size(0) < 2 || dst.sizes() != src.sizes() ||
      dst.scalar_type() != src.scalar_type() ||
      dst.stride(1) != 1 || src.stride(1) != 1 ||
      dst.stride(0) < dst.size(1) || src.stride(0) < src.size(1) ||
      dst.is_conj() || src.is_conj() || dst.is_neg() || src.is_neg() ||
      c10::flagos::AscendGraphAllocations::capturing()) {
    return false;
  }
  const auto element_bytes = dst.element_size();
  const auto width = static_cast<size_t>(dst.size(1)) * element_bytes;
  // Older CANN runtimes can use the existing strided ACLNN copy.
  static const auto copy = reinterpret_cast<decltype(&aclrtMemcpy2dAsync)>(
      dlsym(RTLD_DEFAULT, "aclrtMemcpy2dAsync"));
  if (copy == nullptr) {
    return false;
  }
  return TryAsyncDeviceCopy(dst, src, [&](auto stream) {
    return copy(dst.data_ptr(), dst.stride(0) * element_bytes,
                src.const_data_ptr(), src.stride(0) * element_bytes,
                width, dst.size(0), ACL_MEMCPY_DEVICE_TO_DEVICE,
                reinterpret_cast<aclrtStream>(stream)) == ACL_SUCCESS;
  });
}

}  // namespace

bool TryAsyncContiguousCopy(const at::Tensor& dst, const at::Tensor& src,
                            size_t nbytes) {
  return TryAsyncDeviceCopy(dst, src, [&](auto stream) {
    return ::MemcpyAsync(dst.data_ptr(), src.data_ptr(), nbytes,
                         MemcpyDeviceToDevice, stream) == Success;
  });
}

bool StridedCopy(const at::Tensor& dst, const at::Tensor& src) {
  if (!dst.defined() || !src.defined()) {
    return false;
  }
  if (!dst.is_privateuseone() || !src.is_privateuseone()) {
    return false;
  }
  if (dst.numel() == 0) {
    return true;  // nothing to copy
  }
  // A complex element is two adjacent real scalars. Reinterpret the storage
  // before ACLNN sees it so strided copies stay on device without requiring
  // a complex ACL dtype. Lazy math bits are resolved by the caller.
  if (dst.scalar_type() != src.scalar_type() &&
      (dst.is_complex() || src.is_complex())) {
    return StridedCopy(dst, DtypeCast(src, dst.scalar_type()));
  }
  if (dst.is_complex() && src.scalar_type() == dst.scalar_type()) {
    return StridedCopy(at::native::view_as_real(dst),
                       at::native::view_as_real(src));
  }
  if (TryAsyncPitchedCopy(dst, src)) {
    return true;
  }

  // Issue #326: `contiguous()` / `copy_` reach this from platform-shared code
  // that carries no device, so the ambient current device is whatever ran last.
  // `EXEC_ASCEND_CMD` submits to that device's stream and allocates any scratch
  // from an index-less `at::kPrivateUse1` TensorOptions, i.e. also on it. Unlike
  // DtypeCast below this one is not cached, so the executor itself is rebuilt
  // from the operands' own descriptors every call -- measured on CANN 9.0.0,
  // that is enough to keep the result correct across every combination of
  // operand and ambient device (including a cross-device `copy_`), which
  // `test_contiguous_matches_same_device_result` pins. The guard is kept for
  // the stream (and any future workspace), the two ambient reads left here.
  OpDeviceGuard device_guard_(DeviceOf(dst));

#if defined(FLAGOS_NATIVE_HOSTS)
  // ACLNN can cast a base-format FP32/BF16 view directly into the
  // destination layout. No intermediate contiguous allocation is needed.
  if (src.device() == dst.device() && src.dim() <= 8 && src.sizes() == dst.sizes() &&
      !src.is_alias_of(dst) &&
      ((src.scalar_type() == at::kBFloat16 && dst.scalar_type() == at::kFloat) ||
       (src.scalar_type() == at::kFloat && dst.scalar_type() == at::kBFloat16))) {
    AclTensorWrapper target(dst), input(src);
    EXEC_ASCEND_CMD(aclnnInplaceCopy, const_cast<aclTensor*>(target.get()), input.get());
    return true;
  }
#endif

  // aclnnInplaceCopy(selfRef, src): writes src into selfRef, honoring the
  // strides/offset recorded on each aclTensor. AclTensorWrapper preserves the
  // tensor's sizes/strides/offset, so a non-contiguous src is copied correctly
  // into the (contiguous) dst without a host round-trip.
  // CANN copy accepts at most eight logical dimensions. Gate application
  // permutes a high-rank qubit view before flattening it; merge dimensions
  // that are contiguous in both operands without changing storage or order.
  auto source = src.sizes() == dst.sizes() ? src : src.expand(dst.sizes());
  std::vector<int64_t> sizes, dst_strides, src_strides;
  for (int64_t axis = 0; axis < dst.dim(); ++axis) {
    const auto size = dst.size(axis);
    if (size == 1) continue;
    if (!sizes.empty() && dst_strides.back() == dst.stride(axis) * size &&
        src_strides.back() == source.stride(axis) * size) {
      sizes.back() *= size;
      dst_strides.back() = dst.stride(axis);
      src_strides.back() = source.stride(axis);
    } else {
      sizes.push_back(size);
      dst_strides.push_back(dst.stride(axis));
      src_strides.push_back(source.stride(axis));
    }
  }
  auto destination_view = dst.as_strided(sizes, dst_strides);
  auto source_view = source.as_strided(sizes, src_strides);
  if (sizes.size() > 8) {
    // Fully interleaved permutations need more than eight independent strides.
    // Tile the smallest axis and reuse this device copy, bounding each CANN
    // descriptor without gathering any tensor data on the host.
    auto axis = std::min_element(sizes.begin(), sizes.end()) - sizes.begin();
    for (int64_t index = 0; index < sizes[axis]; ++index) {
      StridedCopy(destination_view.select(axis, index), source_view.select(axis, index));
    }
    return true;
  }
  AclTensorWrapper dst_wrap(destination_view);
  AclTensorWrapper src_wrap(source_view);
  EXEC_ASCEND_CMD(aclnnInplaceCopy,
                  const_cast<aclTensor*>(dst_wrap.get()),
                  src_wrap.get());
  return true;
}

at::Tensor DtypeCast(const at::Tensor& src, at::ScalarType dtype) {
  if (!src.defined() || !src.is_privateuseone()) {
    return {};
  }
  // Issue #326: `_to_copy` reaches this from platform-shared code that carries
  // no device, so the ambient current device is whatever ran last. That matters
  // more here than in StridedCopy above, because the aclnn call goes through
  // `ExecAscendCached`: the cached executor and its scratch are both *keyed* on
  // `::GetDevice`, so an unguarded call builds them on the other device and
  // reuses them for every later call it is handed. Measured on CANN 9.0.0: a
  // `randperm(50, device="flagos:1")` cast to float32 with flagos:0 current
  // came back holding the *previous* draw -- the allocator had recycled the
  // output block, so the stale read looked like a plausible answer rather than
  // like garbage. That is the failure
  // `test_dtype_cast_matches_same_device_result` reproduces.
  OpDeviceGuard device_guard_(DeviceOf(src));
  if (c10::isComplexType(dtype)) {
    auto out = at::empty(src.sizes(), src.options().dtype(dtype));
    auto parts = at::native::view_as_real(out);
    parts.select(-1, 0).copy_(src.is_complex() ? at::real(src) : src);
    if (src.is_complex()) {
      parts.select(-1, 1).copy_(at::imag(src));
    } else {
      // Fill a dense temporary, then use the stride-aware native copy. Some
      // pointwise routes treat this interleaved destination as dense storage.
      auto imaginary = parts.select(-1, 1);
      imaginary.copy_(at::zeros(imaginary.sizes(), imaginary.options()));
    }
    return out;
  }
  if (src.is_complex()) {
    TORCH_WARN_ONCE("Casting complex values to real discards the imaginary part");
    return at::real(src).to(dtype).contiguous();
  }
  // aclnnCast expects a dense input; make src contiguous first (cheap, and the
  // callers in _to_copy already pass a contiguous tensor).
  at::Tensor src_c = src.is_contiguous() ? src : src.contiguous();
  at::Tensor out = at::empty(src_c.sizes(), src_c.options().dtype(dtype));
  if (src_c.numel() == 0) {
    return out;
  }

  // aclnnCast(self, dtype, out): converts self to the given aclDataType
  // on-device. Route through the repeatable-executor cache: RMSNorm emits two
  // fp16<->fp32 casts per layer (285/step) at fixed decode shapes, so the
  // GetWorkspaceSize + aclCreateTensor build cost is paid once per shape. The
  // target aclDataType is baked into the executor at build time, so it must be
  // part of the cache key (folded in via SigHasher::val below).
  const aclDataType acl_dtype = ToAclDataType(dtype);
  static void* opApiFuncAddr = nullptr;
  static void* getWsFuncAddr = nullptr;
  SigHasher hsh;
  hsh.tensor(src_c);
  hsh.tensor(out);
  hsh.val(static_cast<int32_t>(acl_dtype));
  ExecAscendCached<true>(
      "aclnnCast", "aclnnCastGetWorkspaceSize",
      opApiFuncAddr, getWsFuncAddr, hsh.h,
      {&src_c}, {&out},
      [acl_dtype](GwsFunc gws,
          AclTensorArgs& in,
          AclTensorArgs& out_t,
          uint64_t* pws, aclOpExecutor** pex) {
        return gws(in[0].acl_tensor, acl_dtype, out_t[0].acl_tensor, pws, pex);
      });
  return out;
}

} // namespace at::native::flagos::ascend
