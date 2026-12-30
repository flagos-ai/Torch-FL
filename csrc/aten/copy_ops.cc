// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "copy_ops.h"
#include "contiguous_ops.h"
#include "copy_dispatcher.h"
#include "empty.h"
#include "strided_ops.h"

#include <ATen/native/Resize.h>
#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/TensorIterator.h>
#include <ATen/ops/_conj_native.h>
#include <ATen/ops/_pin_memory.h>
#include <ATen/ops/_to_copy.h>
#include <ATen/ops/_local_scalar_dense_native.h>
#include <ATen/ops/view_as_real_native.h>
#include <ATen/ops/_to_copy_ops.h>
#include <ATen/ops/copy_native.h>
#include <c10/core/DeviceGuard.h>
#include <flagos.h>

#if defined(USE_ASCEND)
#include <runtime/allocator/acl_graph_allocations.h>
#endif

#include <atomic>
#include <cstdint>
#include <optional>
#include "device_boxing.h"
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS) || (defined(FLAGOS_NATIVE_HOSTS) && \
    (defined(USE_KUNLUNXIN) || defined(USE_ILUVATAR)))
#define FLAGOS_ASYNC_CONTIGUOUS_COPY 1
#include "runtime/allocator/caching_device_allocator.h"
#endif
#if defined(FLAGOS_ACCEL_PPU) && defined(FLAGOS_NATIVE_HOSTS)
#include <cuda_runtime_api.h>
#endif
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include "runtime/host_allocator.h"
#endif
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
#include "native_host/cuda_graph.h"
#elif defined(USE_ASCEND)
#include <acl/acl_rt.h>
#endif
// ascend_copy.h and gcu_copy.h are included unconditionally: the #else
// branches below cover TsingMicro, GCU and MUSA-without-mudnn as well as
// Ascend, and these headers supply inline no-op fallbacks for every platform
// they do not implement. kunlunxin_copy.h supplies the same fallbacks but is
// pulled in only for the platform that defines USE_KUNLUNXIN, matching how
// contiguous_ops.cc includes it.
#include "backends/ascend/ascend_copy.h"
#include "backends/cambricon/cambricon_copy.h"
#include "backends/enflame/gcu_copy.h"
#if defined(USE_KUNLUNXIN)
#include "backends/kunlunxin/kunlunxin_copy.h"
#endif
#if defined(USE_ILUVATAR)
#include "backends/iluvatar/dtype_cast.h"
#endif
#if defined(USE_MPS)
#include "backends/apple/mps_copy.h"
#endif
#if defined(USE_BPU)
#include "backends/bpu/bpu_copy.h"
#endif
#if defined(FLAGOS_BIREN_KERNEL)
#include "backends/biren/generated/biren_copy.h"
#endif
#if defined(FLAGOS_CAMBRICON_KERNEL)
#include "backends/cambricon/cambricon_common.h"
#endif

#if defined(FLAGOS_MUSA_KERNEL)
#include "backends/mthreads/mudnn_common.h"
#elif defined(USE_MUSA)
#include "runtime/accelerator/mthreads/musa_stream.h"
#elif defined(USE_GCU)
#include "runtime/accelerator/enflame/tops_stream.h"
#endif

// On the CUDA-family backends (including MetaX boxing) the flagos device shares
// the vendor's CUDA streams, so the current stream is readable from c10::cuda.
//
// USE_DCU is excluded for the same reason runtime/guard.h:22 excludes it: the
// DCU wheel is hipified, so <c10/cuda/CUDAStream.h> resolves through DTK's
// CUDA-compat shim against USE_ROCM-hipified torch headers and expands to hip*
// symbols the shim never declares (`'hipStreamCaptureStatus' was not declared`),
// and c10::cuda::getCurrentCUDAStream would not link there anyway -- DTK exports
// c10::hip with zero c10::cuda symbols. DCU still shares the vendor's streams,
// so it needs *some* barrier; see BlockingCopyGuard below.
// USE_KUNLUNXIN is excluded for the same reason runtime/guard.h does it: the
// de-boxed XPU backend drives libxpurt directly and never enters the CUDA
// dispatch key, so c10::cuda is a hollow shell in that build -- including
// <c10/cuda/CUDAStream.h> there would resolve against headers the runtime does
// not back with symbols. It still needs *some* barrier; see the arm below.
// USE_ILUVATAR is excluded for the same reason as USE_KUNLUNXIN, and the same
// reason as runtime/guard.h: the platform links the CPU torch wheel and owns its
// streams (runtime/accelerator/iluvatar/stream.cc), so <c10/cuda/CUDAStream.h>
// has no symbols behind it in that build. Unlike the CUDA-ABI platforms below it
// does have a stream to name; it just cannot be asked for through c10::cuda. It
// still needs *some* barrier; see the arm below.
//
// CUDA-ABI runtimes use the CUDA synchronization calls below.
#if !defined(USE_ASCEND) && !defined(USE_TSINGMICRO) && !defined(USE_GCU) && \
    !defined(USE_MUSA) && !defined(USE_DCU) && !defined(USE_BPU) && \
    !defined(USE_KUNLUNXIN) && !defined(USE_MPS) && !defined(USE_ILUVATAR) && \
    !defined(USE_CAMBRICON) && !defined(USE_BIREN)
#define FLAGOS_COPY_CUDA_ABI 1
#else
#define FLAGOS_COPY_CUDA_ABI 0
#endif

#if defined(FLAGOS_GEMS_DEVICE_COPY)
#include "generated/flaggems_source_bridges.h"
#endif

#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
#include "native_host/backends/nvidia/linalg.h"
#endif

namespace at::native::flagos {

#if defined(FLAGOS_GEMS_DEVICE_COPY)
#if defined(USE_DCU) && defined(FLAGOS_NATIVE_HOSTS)
static std::atomic<HygonFp64CopyKernel> hygon_fp64_copy_kernel{nullptr};

void RegisterHygonFp64CopyKernel(HygonFp64CopyKernel kernel) {
  HygonFp64CopyKernel current = nullptr;
  TORCH_CHECK(kernel != nullptr, "Hygon FP64 copy kernel is missing");
  TORCH_CHECK(hygon_fp64_copy_kernel.compare_exchange_strong(current, kernel) ||
                  current == kernel,
              "Another Hygon FP64 copy kernel is already registered");
}

static HygonFp64CopyKernel HygonFp64CopyFor(at::ScalarType src, at::ScalarType dst) {
  if (src != at::kDouble && dst != at::kDouble) return nullptr;
  const auto other = src == at::kDouble ? dst : src;
  if (other != at::kFloat && other != at::kHalf && other != at::kBFloat16) {
    return nullptr;
  }
  return hygon_fp64_copy_kernel.load(std::memory_order_acquire);
}
#endif

static bool GemsCopyType(at::ScalarType type) {
  return type == at::kFloat || type == at::kHalf || type == at::kBFloat16 ||
         type == at::kLong || type == at::kInt || type == at::kBool || type == at::kByte;
}

static bool CanCopyTypesOnDevice(at::ScalarType src, at::ScalarType dst) {
#if defined(USE_DCU) && !defined(FLAGOS_NATIVE_HOSTS)
  // COO accumulation widens signed byte and short values to int32.
  if ((src == at::kInt && (dst == at::kChar || dst == at::kShort)) ||
      (dst == at::kInt && (src == at::kChar || src == at::kShort))) {
    return true;
  }
#endif
#if defined(FLAGOS_ACCEL_PPU) && !defined(FLAGOS_NATIVE_HOSTS)
  if (src == at::kDouble || dst == at::kDouble) {
    return (src == at::kFloat || src == at::kDouble) &&
        (dst == at::kFloat || dst == at::kDouble);
  }
#endif
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  if (dst == at::kDouble) {
    // Mixed-dtype extrema need to promote device operands to the ATen result dtype.
    return GemsCopyType(src);
  }
  if (src == at::kDouble) {
    return dst == at::kFloat || dst == at::kHalf || dst == at::kBFloat16;
  }
#elif defined(USE_DCU) && defined(FLAGOS_NATIVE_HOSTS)
  if (src == at::kShort && dst == at::kShort) return true;
  if (HygonFp64CopyFor(src, dst)) return true;
#endif
#if defined(FLAGOS_ACCEL_CUDA)
  // FlagGems radix sort uses unsigned prefix offsets on the GPU.
  if (src == at::kUInt32 || dst == at::kUInt32) {
    const auto other = src == at::kUInt32 ? dst : src;
    return other == at::kUInt32 || other == at::kInt || other == at::kLong;
  }
#endif
  return GemsCopyType(src) && GemsCopyType(dst);
}

static bool MayOverlapForGemsCopy(const at::Tensor& src, const at::Tensor& dst) {
  if (!src.is_alias_of(dst)) return false;
#if defined(FLAGOS_ACCEL_CUDA) || (defined(FLAGOS_ACCEL_METAX) && defined(FLAGOS_NATIVE_HOSTS))
  // Overlapping byte ranges still need a separate copy path. Disjoint views
  // of the same storage can use the GPU kernel even when both are strided.
  const auto src_begin = static_cast<size_t>(src.storage_offset()) * src.element_size();
  const auto dst_begin = static_cast<size_t>(dst.storage_offset()) * dst.element_size();
  const auto src_end = at::detail::computeStorageNbytes(
      src.sizes(), src.strides(), src.element_size(), src.storage_offset());
  const auto dst_end = at::detail::computeStorageNbytes(
      dst.sizes(), dst.strides(), dst.element_size(), dst.storage_offset());
  return src_begin < dst_end && dst_begin < src_end;
#else
  return true;
#endif
}

#if defined(USE_TSINGMICRO)
static bool TsingMicroGemsCast(at::ScalarType source, at::ScalarType target) {
  return source == at::kLong && target == at::kFloat;
}
#endif
#endif

#if defined(USE_DCU) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
static void RetainHygonGraphCopyStorage(const at::Tensor& src, const at::Tensor& dst) {
  if (!c10::flagos::cuda_graph_capture_active()) return;
  const auto device = src.device().index();
  auto stream = ::GetCurrentStreamForDevice(device);
  c10::flagos::GetCachingAllocator()->retain_copy_during_capture(
      device, stream, src.storage(), dst.storage());
}
#endif

bool TryGemsDeviceCopy(const at::Tensor& src, const at::Tensor& dst) {
#if defined(FLAGOS_GEMS_DEVICE_COPY)
  static thread_local bool active = false;
  if (active || !src.device().is_privateuseone() || src.device() != dst.device() ||
      src.is_conj() || src.is_neg() || dst.is_conj() || dst.is_neg() ||
      src.numel() > INT32_MAX || dst.numel() > INT32_MAX ||
      src.numel() == 0 || dst.numel() == 0 ||
      MayOverlapForGemsCopy(src, dst)) return false;
  const auto src_type = src.scalar_type();
  const auto dst_type = dst.scalar_type();
#if defined(FLAGOS_ACCEL_METAX) && !defined(FLAGOS_NATIVE_HOSTS)
  // GradScaler computes the reciprocal of its scalar scale in FP64.
  const bool scale_cast = src.numel() == 1 &&
      ((src_type == at::kFloat && dst_type == at::kDouble) ||
       (src_type == at::kDouble && dst_type == at::kFloat));
  if (!src.sizes().equals(dst.sizes())) return false;
  // Rotary embeddings cast the position vector before device multiplication.
  const bool position_cast = src_type == at::kLong && dst_type == at::kFloat;
  if (!scale_cast && !position_cast &&
      ((src_type != at::kFloat && src_type != at::kHalf && src_type != at::kBFloat16) ||
       (dst_type != at::kFloat && dst_type != at::kHalf && dst_type != at::kBFloat16))) return false;
#endif
  if (src.is_complex() || dst.is_complex()) {
#if defined(FLAGOS_ACCEL_PPU) && !defined(FLAGOS_NATIVE_HOSTS)
    // Cast both interleaved components with the same device copy kernel.
    if (src.is_complex() && dst.is_complex()) {
      return TryGemsDeviceCopy(at::native::view_as_real(src), at::native::view_as_real(dst));
    }
#endif
#if defined(USE_DCU) || (defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS))
    // FFT packing and backward use strided copies of interleaved components.
    if (src_type == dst_type) {
      return TryGemsDeviceCopy(at::native::view_as_real(src), at::native::view_as_real(dst));
    }
#endif
    return false;
  }
#if defined(USE_TSINGMICRO)
  if (!TsingMicroGemsCast(src_type, dst_type) || !src.is_contiguous() ||
      !dst.is_contiguous() || !src.sizes().equals(dst.sizes())) {
    return false;
  }
#endif
#if defined(FLAGOS_ACCEL_ILUVATAR)
  if (src_type != dst_type) return false;
#endif
  auto storage_type = src_type;
  if (src_type == dst_type) {
    // A same-dtype copy can use a supported view of identical-width storage.
    if (src_type == at::kChar) storage_type = at::kByte;
#if defined(USE_DCU) || (defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS))
    if (src_type == at::kDouble) storage_type = at::kLong;
#endif
  }
#if !defined(FLAGOS_ACCEL_METAX) || defined(FLAGOS_NATIVE_HOSTS)
  if (storage_type == src_type && !CanCopyTypesOnDevice(src_type, dst_type)) {
    return false;
  }
#endif
  at::assert_no_internal_overlap(dst);
#if defined(USE_DCU) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  // The generated copy host submits directly, before the runtime copy path.
  RetainHygonGraphCopyStorage(src, dst);
#endif
#if defined(USE_DCU) && defined(FLAGOS_NATIVE_HOSTS)
  if (auto kernel = HygonFp64CopyFor(src_type, dst_type)) {
    kernel(src, dst);
    return true;
  }
#endif
  struct Scope {
    bool& active;
    explicit Scope(bool& value) : active(value) { active = true; }
    ~Scope() { active = false; }
  } scope(active);
  auto source = src;
  auto destination = dst;
  if (storage_type != src_type) {
    source = src.view(storage_type);
    destination = dst.view(storage_type);
  }
  // The published copy can lower Bool stores as i8 conversions. Compute
  // the Boolean value first to preserve nonzero values and canonical bytes.
  if (dst_type == at::kBool && src_type != at::kBool) {
    source = source.ne(0);
  }
  if (source.is_alias_of(destination)) {
    // The published FlagGems copy declines shared storage even for disjoint
    // views. A temporary tensor keeps both launches on the device.
    auto buffer = at::empty(source.sizes(), source.options());
    CopyInplaceSourceHost(buffer, source, /*non_blocking=*/false);
    source = std::move(buffer);
  }
#if defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_ACCEL_METAX)
  // The published MACA compiler lowers Bool -> BF16 to uitofp with an i16
  // result. Two original GPU copies through FP32 preserve both Boolean values.
  if (src_type == at::kBool && dst_type == at::kBFloat16) {
    auto promoted = at::empty(src.sizes(), src.options().dtype(at::kFloat));
    CopyInplaceSourceHost(promoted, src, /*non_blocking=*/false);
    CopyInplaceSourceHost(dst, promoted, /*non_blocking=*/false);
    return true;
  }
#endif
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
  if (::flagos::nvidia::TryCastDense(source, destination)) return true;
  // The copy visits TensorIterator's physical dimensions. Collapsing adjacent
  // strides lets the native FlagGems host launch its lower-rank copy kernel.
  if (destination.dim() > 1 && !source.has_names() && !destination.has_names()) {
    if (source.is_contiguous() && destination.is_contiguous() &&
        source.sizes().equals(destination.sizes())) {
      CopyInplaceSourceHost(destination.as_strided({destination.numel()}, {1}),
                            source.as_strided({source.numel()}, {1}),
                            /*non_blocking=*/false);
      return true;
    }
    const auto iterator = at::TensorIteratorConfig()
        .set_check_mem_overlap(false)
        .resize_outputs(false)
        .check_all_same_dtype(false)
        .add_output(destination)
        .add_const_input(source)
        .build();
    if (iterator.ndim() > 0 && iterator.ndim() < destination.dim()) {
      c10::SmallVector<int64_t, 5> sizes, src_strides, dst_strides;
      for (int dim = iterator.ndim() - 1; dim >= 0; --dim) {
        sizes.push_back(iterator.shape()[dim]);
        src_strides.push_back(iterator.strides(1)[dim] / source.element_size());
        dst_strides.push_back(iterator.strides(0)[dim] / destination.element_size());
      }
      source = source.as_strided(sizes, src_strides);
      destination = destination.as_strided(sizes, dst_strides);
    }
  }
#endif
  CopyInplaceSourceHost(destination, source, /*non_blocking=*/false);
  return true;
#else
  return false;
#endif
}

at::Tensor TryGemsStridedCat(const at::ITensorListRef& tensors, int64_t dim) {
#if defined(FLAGOS_GEMS_DEVICE_COPY) && ( \
    (defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)) || \
    (defined(FLAGOS_ACCEL_METAX) && !defined(FLAGOS_NATIVE_HOSTS)))
  if (tensors.size() != 2) return {};
  auto input = tensors.begin();
  const auto& first = *input++;
  const auto& second = *input;
  const auto rank = first.dim();
  if (rank == 0 || rank != second.dim() || dim < -rank || dim >= rank ||
      !first.is_privateuseone() || first.device() != second.device() ||
      first.scalar_type() != second.scalar_type() ||
      !GemsCopyType(first.scalar_type())) {
    return {};
  }
#if defined(FLAGOS_ACCEL_METAX)
  if (first.scalar_type() != at::kFloat && first.scalar_type() != at::kHalf &&
      first.scalar_type() != at::kBFloat16) {
#else
  if (first.is_contiguous() && second.is_contiguous()) {
#endif
    return {};
  }
  for (const auto* tensor : {&first, &second}) {
    if (tensor->layout() != at::kStrided || tensor->has_names() ||
        tensor->is_conj() || tensor->is_neg() || tensor->_is_zerotensor() ||
        tensor->numel() == 0 || tensor->numel() > INT32_MAX ||
        tensor->suggest_memory_format() != at::MemoryFormat::Contiguous) {
      return {};
    }
  }
  if (first.numel() + second.numel() > INT32_MAX) return {};

  if (dim < 0) dim += rank;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (axis != dim && first.size(axis) != second.size(axis)) return {};
  }
  auto shape = first.sizes().vec();
  shape[dim] += second.size(dim);
  auto output = at::empty(shape, first.options());
  // Write the strided inputs straight into the final tensor using the
  // published FlagGems copy, avoiding intermediate contiguous tensors.
  if (TryGemsDeviceCopy(first, output.narrow(dim, 0, first.size(dim))) &&
      TryGemsDeviceCopy(second, output.narrow(dim, first.size(dim), second.size(dim)))) {
    return output;
  }
#endif
  return {};
}

namespace {

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
bool TryAsyncPinnedCopy(
    const at::Tensor& dst, const at::Tensor& src, size_t bytes, MemcpyKind direction) {
  const auto& host = direction == MemcpyDeviceToHost ? dst : src;
  if (!at::detail::getPrivateUse1Hooks().isPinnedPtr(host.data_ptr())) return false;
  const auto device = (direction == MemcpyDeviceToHost ? src : dst).device();
  c10::impl::VirtualGuardImpl impl(c10::kPrivateUse1);
  c10::OptionalDeviceGuard guard;
  if (impl.getDevice() != device) guard.reset_device(device);
  const auto stream = impl.getStream(device);
  auto raw = reinterpret_cast<Stream_t>(static_cast<uintptr_t>(stream.id()));
#if defined(USE_ASCEND)
  if (!raw) return false;
  aclmdlRICaptureStatus status;
  aclmdlRI graph = nullptr;
  TORCH_CHECK(aclmdlRICaptureGetInfo(reinterpret_cast<aclrtStream>(raw), &status, &graph) ==
                  ACL_SUCCESS && status == ACL_MODEL_RI_CAPTURE_STATUS_NONE,
              "flagos: pinned host copies require a stream outside ACLGraph capture");
#else
  TORCH_CHECK(!c10::flagos::cuda_stream_capture_id(raw),
              "flagos: pinned host copies require a stream outside CUDA Graph capture");
#endif
  c10::flagos::CopyPinnedAsync(dst, src, bytes, direction, stream);
  return true;
}
#endif

#if defined(FLAGOS_ASYNC_CONTIGUOUS_COPY)
template <typename Enqueue>
bool TryAsyncDeviceCopy(
    const at::Tensor& dst, const at::Tensor& src, Enqueue enqueue) {
  if (dst.device() != src.device() || dst.is_alias_of(src) ||
      !c10::flagos::CachingDeviceAllocator::is_enabled()) {
    return false;
  }
  auto* allocator = c10::flagos::GetCachingAllocator();
  const auto& input = src.storage().data_ptr();
  const auto& output = dst.storage().data_ptr();
  if (!allocator->owns_data_ptr(input) || !allocator->owns_data_ptr(output)) {
    return false;
  }
  c10::impl::VirtualGuardImpl impl(c10::kPrivateUse1);
  c10::OptionalDeviceGuard guard;
  if (impl.getDevice() != src.device()) guard.reset_device(src.device());
  auto stream = ::GetCurrentStreamForDevice(src.device().index());
  if (!stream) return false;
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  const bool captured =
      allocator->retain_copy_during_capture(src.device().index(), stream, src.storage(), dst.storage());
#endif
  enqueue(stream);
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  if (captured) return true;
#endif
  try {
    allocator->record_stream(input, stream);
    allocator->record_stream(output, stream);
  } catch (...) {
    // Keep both buffers alive until the already submitted copy completes.
    ::StreamSynchronize(stream);
    throw;
  }
  return true;
}

bool TryAsyncContiguousCopy(
    const at::Tensor& dst, const at::Tensor& src, size_t nbytes) {
  return TryAsyncDeviceCopy(dst, src, [&](Stream_t stream) {
    TORCH_CHECK(
        ::MemcpyAsync(dst.data_ptr(), src.data_ptr(), nbytes,
                      MemcpyDeviceToDevice, stream) == Success,
        "flagos: asynchronous device-to-device copy failed");
  });
}
#endif

#if defined(FLAGOS_ACCEL_PPU) && defined(FLAGOS_NATIVE_HOSTS)
bool TryAsyncPitchedCopy(const at::Tensor& dst, const at::Tensor& src) {
  if (src.layout() != at::kStrided || dst.layout() != at::kStrided ||
      src.numel() == 0 || !src.sizes().equals(dst.sizes()) ||
      src.scalar_type() != dst.scalar_type() || src.is_quantized() ||
      src.is_conj() || src.is_neg() || dst.is_conj() || dst.is_neg()) {
    return false;
  }

  // Ignore singleton axes. A strided vector also fits as one element per row.
  int64_t outer = -1;
  int64_t inner = -1;
  for (int64_t dim = 0; dim < src.dim(); ++dim) {
    if (src.size(dim) == 1) continue;
    if (outer >= 0) return false;
    outer = inner;
    inner = dim;
  }
  if (inner < 0) return false;
  if (outer >= 0 && (src.stride(inner) != 1 || dst.stride(inner) != 1)) {
    return false;
  }
  const auto row_axis = outer >= 0 ? outer : inner;
  const auto row_elements = outer >= 0 ? src.size(inner) : 1;
  if (src.stride(row_axis) < row_elements ||
      dst.stride(row_axis) < row_elements) {
    return false;
  }

  return TryAsyncDeviceCopy(dst, src, [&](Stream_t stream) {
    const auto element_size = src.element_size();
    const auto status = cudaMemcpy2DAsync(
        dst.data_ptr(), dst.stride(row_axis) * element_size,
        src.const_data_ptr(), src.stride(row_axis) * element_size,
        row_elements * element_size, src.size(row_axis), cudaMemcpyDeviceToDevice,
        reinterpret_cast<cudaStream_t>(stream));
    TORCH_CHECK(status == cudaSuccess,
                "flagos: asynchronous pitched device-to-device copy failed: ",
                cudaGetErrorString(status));
  });
}
#endif

#if defined(USE_MPS)
// An MPS tensor's data_ptr() is not guaranteed to expose host-readable bytes,
// so this runtime cannot copy it with a host memcpy. PyTorch's MPS copy kernel
// can move it to host memory; the flagos H2D copy follows that copy.
at::Tensor mps_source_to_cpu(const at::Tensor& self) {
  at::Tensor src_contig =
      self.is_contiguous() ? self : self.contiguous();
  return src_contig.to(c10::kCPU);
}
#endif

// Every `Memcpy` in this file is the *synchronous* one, and a synchronous
// memcpy is a blocking call with two preconditions, both about which device is
// current when it is issued.
//
// 1. The device the copy touches has to *be* the current one. A blocking
//    memcpy orders against the device selected at issue time, not against the
//    device that owns the buffer. MUSA makes the consequence blunt: reading
//    back a tensor on flagos:1 while flagos:0 was current returned the
//    buffer's *pre-kernel* contents -- 18 of 20 host reads of an addmm output
//    came back as the zeros the output was allocated with, and 18 of 20 became
//    0 of 20 once the read bound flagos:1 first (issue #281). Model-parallel
//    workloads hit this constantly rather than rarely: with
//    device_map="auto" the ambient device is whichever one ran last, which is
//    usually not the one holding the tensor being read back.
//
// 2. That device's queue has to be drained. `Memcpy` only orders against the
//    legacy default stream, and PyTorch creates its side streams with
//    cudaStreamNonBlocking, so work enqueued on one is NOT awaited by a plain
//    cudaMemcpy: the copy can read a buffer before the kernel producing it has
//    run. That is a silent wrong-data bug, not a crash -- FSDP2 CPU offload hit
//    it because its gradient D2H happens inside the reduce-scatter stream, and
//    the gradient reached the CPU as zeros (or as a previous tensor's
//    contents).
//
// Doing 1 first is also what makes 2 target the right queue: the CUDA-family
// stream lookup below resolves against whatever device is current, so draining
// without the guard drains the ambient device rather than the tensor's.
//
// Both are no-ops on the common path -- the inner device guard is only emplaced
// for a tensor that really lives elsewhere, and a drain of the default stream is
// already ordered -- so single-device callers pay a GetDevice and the stream
// probe this file already paid.
class BlockingCopyGuard {
 public:
  // `on_device` is the accelerator-side operand the copy touches: the source
  // for a D2H or D2D copy (the buffer being read), the destination for an H2D
  // one. It must outlive the guard, which is to say the whole copy.
  explicit BlockingCopyGuard(const at::Tensor& on_device) {
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS) && (defined(USE_MACA) || defined(USE_DCU))
    TORCH_CHECK(!c10::flagos::cuda_graph_capture_active(),
                "Blocking copies are unavailable during CUDA Graph capture");
#endif
#if defined(USE_ASCEND)
    TORCH_CHECK(!c10::flagos::AscendGraphAllocations::capturing(),
                "Blocking copies are unavailable during ACLGraph capture");
#elif defined(USE_ILUVATAR) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
    TORCH_CHECK(!c10::flagos::cuda_graph_capture_active(),
                "Blocking copies are unavailable during CoreX graph capture");
#elif defined(USE_MUSA) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
    TORCH_CHECK(!c10::flagos::cuda_graph_capture_active(),
                "Blocking copies are unavailable during MUSA Graph capture");
#endif
    const auto device = on_device.device();
    if (device.is_privateuseone() && device.has_index()) {
      int current = -1;
      if (::GetDevice(&current) == Success && current != device.index()) {
        // Constructing a c10::DeviceGuard unconditionally costs ~2.8us/call,
        // since its ctor and dtor both route through the guard registry
        // (empty.cc measures the same trade-off); skipping it when the device
        // already matches removes that from the single-device path.
        guard_.emplace(device);
      }
    }
    DrainCurrentQueue();
  }

  BlockingCopyGuard(const BlockingCopyGuard&) = delete;
  BlockingCopyGuard& operator=(const BlockingCopyGuard&) = delete;

 private:
  void DrainCurrentQueue() {
#if defined(USE_ASCEND) || (defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS))
    // Blocking ACL copies drain the default queue. CUDA's blocking copies
    // are ordered on the legacy default queue used by the NVIDIA native host.
    // Wait on a selected side stream before transferring its bytes.
    int device = -1;
    if (::GetDevice(&device) == Success) {
      auto stream = ::GetCurrentStreamForDevice(device);
      if (stream && stream != ::GetDefaultStreamForDevice(device)) {
        TORCH_CHECK(::StreamSynchronize(stream) == Success,
                    "flagos: failed to synchronize the copy stream");
      }
    }
#elif defined(USE_DCU)
    // DCU shares the vendor's streams, so it needs this barrier just as much as
    // the other CUDA-family backends -- but it cannot ask which stream is
    // current (no c10::cuda symbols in a hipified wheel; see the guard above).
    // Fall back to a device-wide sync: a superset of the per-stream wait, so
    // still correct, just coarser. Only reached on the blocking-copy paths.
    ::DeviceSynchronize();
#elif defined(USE_MUSA)
    // The guard selected the tensor's device. Drain its current producer queue
    // before the blocking transfer.
    musaStreamSynchronize(at::native::flagos::musa::GetCurrentMusaStream());
#elif defined(USE_GCU)
    // Same shape as the MUSA arm, and added for the same reason: the tops
    // stream is shared by both producers -- topsaten submits to
    // GetCurrentTopsStream() (see EXEC_TOPSATEN_CMD) and FlagGems submits to the
    // handle triton's enflame driver reads back from
    // `torch.gcu.current_stream(idx).gcu_stream`, and on an S60 the two were
    // measured equal, process after process. With no arm here the function
    // compiles to nothing on GCU, so a blocking copy issued after a FlagGems
    // kernel could read the buffer before the kernel producing it had run.
    // Measured with the allocator poisoned and the first host read taken
    // immediately after the op: 19 of 20 rounds of
    // `sq.mean(-1, keepdim=True)` came back holding the poison, and 0 of 20 once
    // this stream was drained first. The result was not merely misreported --
    // `rsqrt(mean + eps)`, the next step of the RMSNorm it feeds, is a topsaten
    // op and was wrong in 40 of 40 rounds without the barrier.
    topsStreamSynchronize(at::native::flagos::gcu::GetCurrentTopsStream());
#elif defined(USE_KUNLUNXIN)
    // Vendor calls can submit to the legacy default queue. Native hosts also
    // submit to the active FlagOS queue, which can finish independently.
    ::DeviceSynchronize();
    int device = 0;
    TORCH_CHECK(::GetDevice(&device) == Success,
                "flagos: could not resolve the device for a blocking copy");
    TORCH_CHECK(::StreamSynchronize(GetCurrentStreamForDevice(device)) == Success,
                "flagos: could not synchronize the current copy stream");
#elif defined(USE_ILUVATAR) || defined(USE_CAMBRICON)
    // These runtimes own the device queues used by native operators. Cambricon
    // creates an explicit CNRT queue even for its default FlagOS stream, so a
    // blocking cnrtMemcpy can read a scalar before that queue has produced it.
    // The guard above selected the tensor's device before the stream lookup.
    int device = 0;
    if (::GetDevice(&device) == Success) {
      Stream_t stream = GetCurrentStreamForDevice(device);
      if (stream != nullptr) {
        ::StreamSynchronize(stream);
      }
    }
#elif defined(USE_BPU)
    // BPU device memory is host-mapped and Memcpy is a host memcpy. With
    // FLAGOS_S600_ASYNC=1 a queued kernel may still be reading/writing the
    // tensor, so wait for the current BPU stream before the blocking transfer.
    // With async=0 this is a no-op.
    ::flagos::bpu::s600::StreamSync("blocking_copy");
#elif FLAGOS_COPY_CUDA_ABI
    // A CUDA-ABI platform with boxing OFF. The vendor runtime still shares its
    // streams with flagos, so a barrier is required -- but this wheel carries
    // no libtorch_cuda.so, so there is no c10::cuda::getCurrentCUDAStream to
    // ask which stream is current (see the guard above). Every stream query in
    // this build answers id 0 (runtime/guard.h's #else arms), so flagos work
    // and this memcpy both land on the legacy default stream and the copy is
    // already ordered; the device-wide sync keeps that guarantee even if a
    // vendor library submits to a side stream of its own. Same superset the
    // DCU/Kunlunxin arms use, and only reached on the blocking-copy paths.
    ::DeviceSynchronize();
#endif
  }

  std::optional<c10::DeviceGuard> guard_;
};

// The guard and the copy it protects always travel together: the guard has to
// be alive while the memcpy is issued, which is one statement's worth of scope.
// `on_device` is the accelerator-side operand the copy touches -- the source for
// a D2H or D2D copy, the destination for an H2D one. Callers that hold the raw
// pointers already, and need the guard to span more than one memcpy, use
// BlockingCopyGuard directly.
//
// Defined outside this anonymous namespace (below) because contiguous_ops.cc
// needs it too, for the same hazard in clone()'s contiguous fast path; see the
// declaration in copy_ops.h.

// A blocking `Memcpy` is blocking only against the device that is current when
// it is issued: the transfer is submitted to that device's queue, and nothing
// orders it against the *peer* device's. A same-device copy never notices --
// BlockingCopyGuard already drained the one queue involved -- but a copy that
// crosses devices can be read by the destination before it lands.
//
// Measured on MTT S5000 / mudnn v3300, on the 13x7 `input_ids != pad` mask cast
// from flagos:0 to int32 on flagos:1 -- modeling_layers.py:167, the expression
// that fails test_model_parallelism under device_map="auto": the result came
// back as uninitialized memory at 1 call in 2000 in one process and 1-2 in
// 20000 in another, and draining the *default stream* of either device first
// changed nothing -- only a device-wide sync did, 0 failures in 20000 in every
// process. So the transfer is not ordered against the destination's default
// stream either, which is what rules out the per-stream wait BlockingCopyGuard
// uses everywhere else. The end-to-end measurement agrees: on two builds that
// differ only in this barrier, Qwen3ModelTest::test_model_parallelism failed 8
// of 9 fresh processes without it -- 10 to 20 of 26 elements wrong, max|d|
// 0.20 to 0.46 -- and 0 of 9 with it. Issue #281.
//
// Device-wide, therefore, and skipped unless the copy really crosses devices, so
// the single-device path pays one device comparison and nothing else.
void SyncPeerCopyVisibility(const at::Tensor& src, const at::Tensor& dst) {
  if (src.device() == dst.device()) {
    return;
  }
#if defined(USE_MUSA)
  // The only platform with a measurement of this hazard. The CUDA-family
  // backends get the same guarantee from cudaMemcpy's own semantics, and a
  // device-wide sync there would be a real cost on every peer copy.
  ::DeviceSynchronize();
#endif
}

// An unsuccessful copy leaves the destination buffer unwritten. The caller
// already holds the appropriate stream/device guard for this copy.
void CheckedMemcpy(void* dst, const void* src, size_t nbytes, MemcpyKind kind) {
  if (nbytes == 0) {
    return;
  }
#if defined(USE_ILUVATAR) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  // CoreX can return from a pageable host copy before the legacy queue
  // finishes writing. Nonblocking graph streams do not wait on that queue.
  if (kind == MemcpyHostToDevice) {
    int device = 0;
    TORCH_CHECK(::GetDevice(&device) == Success, "CoreX copy device lookup failed");
    const auto stream = ::GetCurrentStreamForDevice(device);
    if (stream && stream != ::GetDefaultStreamForDevice(device)) {
      TORCH_CHECK(::MemcpyAsync(dst, src, nbytes, kind, stream) == Success,
                  "CoreX host-to-device copy failed");
      TORCH_CHECK(::StreamSynchronize(stream) == Success,
                  "CoreX host-to-device copy synchronization failed");
      return;
    }
  }
#endif
  TORCH_CHECK(
      Memcpy(dst, src, nbytes, kind) == Success,
      "flagos: device memcpy failed (",
      nbytes,
      " bytes, kind ",
      static_cast<int>(kind),
      "); the destination buffer would have been left unwritten");
}

// The device-to-device copy whose two ends are both known, which is what makes
// the peer-visibility sync above possible. It has to be issued inside the
// guard's scope: BlockingCopyGuard restores the previous device on teardown, so
// a `BlockingMemcpy` followed by a separate device sync would drain whatever
// device happened to be ambient before rather than the one that owns the
// transfer.
void CrossDeviceMemcpy(
    void* dst_ptr,
    const void* src_ptr,
    size_t nbytes,
    const at::Tensor& src,
    const at::Tensor& dst) {
#if defined(USE_KUNLUNXIN)
  // Kunlunxin's `Memcpy` is `xpu_memcpy`, and its DEVICE_TO_DEVICE kind is a
  // same-card copy: handed two pointers that live on different XPUs it returns
  // -801 and writes nothing. Measured on a P800 (torch 2.10.0+cpu) with one
  // float tensor of 2.0:
  //
  //     cpu     -> flagos:1   2.0   correct (host round trip)
  //     flagos:1 -> flagos:0  2.0   correct
  //     flagos:0 -> flagos:1  0.0   -- xpu_memcpy returned -801
  //
  // The direction is not what matters -- binding either device first gave the
  // same -801 -- and `copy_` across that pair left the destination untouched.
  // The SDK has a dedicated primitive, `xpu_memcpy_peer(dst_device, dst,
  // src_device, src, sz)`, which returns 0 and delivers the data.
  //
  // Without this, BertModelTest::test_model_parallelism -- which splits a model
  // across flagos:0 and flagos:1 through device_map="auto" -- fails with every
  // one of its 2912 elements wrong.
  if (src.device() != dst.device()) {
    TORCH_CHECK(
        MemcpyPeer(
            static_cast<int>(dst.device().index()),
            dst_ptr,
            src.device().index(),
            src_ptr,
            nbytes) == Success,
        "kunlunxin: cross-device copy from ",
        src.device(),
        " to ",
        dst.device(),
        " failed");
    return;
  }
#endif
  BlockingCopyGuard barrier(src);
  CheckedMemcpy(dst_ptr, src_ptr, nbytes, MemcpyDeviceToDevice);
  SyncPeerCopyVisibility(src, dst);
}

// The native CUDA copy kernel (reached via DeviceBoxingGuard + at::native::copy_)
// has no UInt16/UInt32/UInt64 case in its dtype dispatch, so any dtype *cast*
// to or from those types raises `"copy_" not implemented for 'UInt32'`. The
// host copy kernel supports the full set, so route those casts through a CPU
// round-trip instead. Same-dtype copies are unaffected: they take the direct
// memcpy path and never reach a dtype dispatch.
//
// Both CUDA arms ask this question: the boxing arm and the FlagGems-primary arm
// differ in whether the boxed kernels were compiled, not in which casts the
// native copy kernel can do, and both reach the same kernel through
// DeviceBoxingGuard.
bool cast_needs_cpu_roundtrip(c10::ScalarType src, c10::ScalarType dst) {
  if (src == dst) {
    return false;
  }
  const auto is_unsigned = [](c10::ScalarType t) {
    return t == c10::kUInt16 || t == c10::kUInt32 || t == c10::kUInt64;
  };
  return is_unsigned(src) || is_unsigned(dst);
}

// Copy `src` (a flagos device tensor) into `dst` (a flagos device tensor),
// casting dtype and honoring both tensors' strides, via a host round-trip.
// This is the fallback for dtype casts the native CUDA copy kernel cannot do
// (see cast_needs_cpu_roundtrip). Each blocking Memcpy binds the device of the
// buffer it touches and drains that device's queue first -- src and dst need not
// live on the same device, so the guard is per-copy rather than per-function.
void strided_copy_cast_via_cpu(const at::Tensor& src, const at::Tensor& dst) {
  if (TryGemsDeviceCopy(src, dst)) return;
  TORCH_CHECK(CpuFallbackAllowed(),
              "native FlagGems hosts do not permit CPU fallback: device copy/cast ",
              src.scalar_type(), " sizes=", src.sizes(), " strides=", src.strides(),
              " to ", dst.scalar_type(), " sizes=", dst.sizes(),
              " strides=", dst.strides());
  at::Tensor src_contig = src.is_contiguous()
      ? src
      : at::native::flagos::contiguous(src, c10::MemoryFormat::Contiguous);
  size_t nbytes = src_contig.numel() * src_contig.element_size();
  at::Tensor cpu_src =
      at::empty(src_contig.sizes(), src_contig.options().device(at::kCPU));
  if (nbytes > 0) {
    BlockingMemcpy(
        cpu_src.data_ptr(),
        src_contig.data_ptr(),
        nbytes,
        MemcpyDeviceToHost,
        src_contig);
  }

  // Map dst's whole storage (not just its view) into CPU byte memory so a
  // strided in-place copy preserves the parts of the storage dst's view does
  // not cover. The CPU copy then writes only dst's logical elements.
  size_t dst_storage_nbytes = dst.storage().nbytes();
  at::Tensor cpu_dst_storage = at::empty(
      {static_cast<int64_t>(dst_storage_nbytes)},
      dst.options().device(at::kCPU).dtype(at::kByte));
  int64_t dst_storage_offset_bytes =
      dst.storage_offset() * static_cast<int64_t>(dst.element_size());
  char* dst_storage_base =
      static_cast<char*>(dst.data_ptr()) - dst_storage_offset_bytes;
  if (dst_storage_nbytes > 0) {
    BlockingMemcpy(
        cpu_dst_storage.data_ptr(),
        dst_storage_base,
        dst_storage_nbytes,
        MemcpyDeviceToHost,
        dst);
  }

  at::Tensor cpu_dst = at::empty({0}, dst.options().device(at::kCPU));
  cpu_dst.set_(
      cpu_dst_storage.storage(),
      dst.storage_offset(),
      dst.sizes(),
      dst.strides());
  at::native::copy_(cpu_dst, cpu_src, false);

  if (dst_storage_nbytes > 0) {
    BlockingMemcpy(
        dst_storage_base,
        cpu_dst_storage.data_ptr(),
        dst_storage_nbytes,
        MemcpyHostToDevice,
        dst);
  }
}

} // namespace

// Defined here, outside the anonymous namespace, because contiguous_ops.cc
// needs it too: clone()'s contiguous fast path issues the same device-to-device
// memcpy this file's copies do, against a tensor that need not live on the
// device that is current (issue #281, MUSA). Declared in copy_ops.h.
void BlockingMemcpy(
    void* dst,
    const void* src,
    size_t nbytes,
    MemcpyKind kind,
    const at::Tensor& on_device) {
  BlockingCopyGuard barrier(on_device);
  CheckedMemcpy(dst, src, nbytes, kind);
}

void CopySameDevice(const at::Tensor& src, const at::Tensor& dst) {
  const size_t nbytes = src.numel() * src.element_size();
  if (nbytes == 0) return;
#if defined(USE_ASCEND)
  if (ascend::TryAsyncContiguousCopy(dst, src, nbytes)) return;
#elif (defined(USE_MACA) || !defined(FLAGOS_NATIVE_HOSTS)) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  if (c10::flagos::cuda_graph_capture_active() &&
      TryAsyncContiguousCopy(dst, src, nbytes)) return;
#elif defined(FLAGOS_ASYNC_CONTIGUOUS_COPY)
  if (TryAsyncContiguousCopy(dst, src, nbytes)) return;
#endif
#if defined(USE_DCU) || defined(USE_MUSA)
  // The synchronous runtime spelling can enqueue D2D work on the legacy queue.
  // Put the copy between its producer and consumer on the tensor's stream.
  const c10::DeviceGuard guard(src.device());
  const auto stream = GetCurrentStreamForDevice(src.device().index());
#if defined(USE_MUSA) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  c10::flagos::GetCachingAllocator()->retain_copy_during_capture(
      src.device().index(), stream, src.storage(), dst.storage());
#elif defined(USE_DCU) && defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  RetainHygonGraphCopyStorage(src, dst);
#endif
  TORCH_CHECK(
      MemcpyAsync(dst.data_ptr(), src.data_ptr(), nbytes,
                  MemcpyDeviceToDevice, stream) == Success,
      "flagos: same-device copy failed");
#else
  BlockingMemcpy(
      dst.data_ptr(), src.data_ptr(), nbytes, MemcpyDeviceToDevice, src);
#endif
}

ADD_IMPL_TO_DISPATCHER(
    LocalScalarDenseFn, local_scalar_dense_dispatcher, "_local_scalar_dense")
ADD_IMPL_TO_DISPATCHER(ToCopyFn, to_copy_dispatcher, "_to_copy")

namespace {

at::Scalar LocalScalarDenseKernel(const at::Tensor& self) {
  return ::at::native::flagos::_local_scalar_dense(self);
}

at::Tensor ToCopyKernel(
    const at::Tensor& self,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory,
    bool non_blocking,
    std::optional<c10::MemoryFormat> memory_format) {
  return ::at::native::flagos::_to_copy(
      self, dtype, layout, device, pin_memory, non_blocking, memory_format);
}

}  // namespace

REGISTER_IMPL_TO_DISPATCHER(
    LocalScalarDenseFn,
    local_scalar_dense_dispatcher,
    Backend::kFlagGemsCpp,
    LocalScalarDenseKernel);
REGISTER_IMPL_TO_DISPATCHER(
    ToCopyFn, to_copy_dispatcher, Backend::kFlagGemsCpp, ToCopyKernel);

at::Tensor _copy_from(
    const at::Tensor& self,
    const at::Tensor& dst,
    bool non_blocking) {
  TORCH_CHECK(self.defined(), "Source tensor (self) is not defined.");
  TORCH_CHECK(dst.defined(), "Destination tensor (dst) is not defined.");

#if defined(USE_DCU) || defined(USE_MPS) || defined(USE_ASCEND) || \
    defined(USE_GCU) || defined(USE_ILUVATAR) || defined(USE_BIREN)
  // A conjugate destination stores the conjugate of the logical source.
  // Convert both views to the equivalent copy into physical storage.
  if (dst.is_privateuseone() && dst.is_conj()) {
    auto physical_dst = at::native::_conj(dst);
    auto physical_src = self.is_complex() ? at::native::_conj(self) : self;
    at::native::flagos::_copy_from(physical_src, physical_dst, non_blocking);
    return dst;
  }
#endif

  // Raw memcpy copies storage bytes and therefore bypasses lazy Conjugate and
  // Negative math bits. Materialize those bits once before entering any of the
  // device-copy fast paths, which otherwise intentionally operate on raw data.
  if (self.is_conj() || self.is_neg()) {
    return at::native::flagos::_copy_from(
        at::native::flagos::materialize_math_bits(
            self, c10::MemoryFormat::Preserve),
        dst,
        non_blocking);
  }

  // Both flagos tensors: copy on-device.
  if (self.is_privateuseone() && dst.is_privateuseone()) {
    if (self.is_same(dst)) return dst;
#if defined(USE_DCU)
    // The published copy host is ordered on the current stream. Same-device
    // copies can submit there directly without draining the whole device.
    if (TryGemsDeviceCopy(self, dst)) return dst;
#endif
    bool same_physical_order = self.is_contiguous() && dst.is_contiguous();
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
    same_physical_order = same_physical_order ||
        (self.device() == dst.device() && self.is_non_overlapping_and_dense() &&
         self.strides() == dst.strides() && !self.is_alias_of(dst) &&
         !dst.is_conj() && !dst.is_neg());
#endif
    if (same_physical_order &&
        self.sizes().equals(dst.sizes()) &&
        self.scalar_type() == dst.scalar_type()) {
      // Matching physical layouts, shape and dtype permit a direct memcpy.
      if (self.device() == dst.device()) {
        CopySameDevice(self, dst);
      } else if (self.numel() > 0) {
        CrossDeviceMemcpy(
            dst.data_ptr(), self.data_ptr(),
            self.numel() * self.element_size(), self, dst);
      }
    } else {
#if defined(FLAGOS_ACCEL_PPU) && defined(FLAGOS_NATIVE_HOSTS)
      if (TryAsyncPitchedCopy(dst, self)) return dst;
#endif
#if defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)
      if (TryGemsDeviceCopy(self, dst)) return dst;
#endif
#if defined(FLAGOS_MUSA_KERNEL)
      // MUSA: mudnn handles strides and dtype casts on device in one pass
      // (IDENTITY or CAST over stride-carrying Tensors). Without this,
      // at::native::copy_ would route to the CUDA DispatchStub and fail with
      // "missing kernel for cuda", since nothing ever fills the CUDA slot on
      // this platform.
      musa_ops::MudnnCopy(self, const_cast<at::Tensor&>(dst));
#elif !defined(USE_ASCEND) && !defined(USE_TSINGMICRO) && !defined(USE_GCU) && \
    !defined(USE_MUSA) && !defined(USE_BPU) && !defined(USE_KUNLUNXIN) && \
    !defined(USE_ILUVATAR) && !defined(USE_MPS) && !defined(USE_CAMBRICON) && \
    !defined(USE_BIREN)
      // CUDA platform without the boxing kernels. `DeviceBoxingGuard` does not
      // need them: it only rewrites a tensor's device metadata to CUDA, and the
      // kernel it makes reachable is ATen's native TensorIterator strided copy
      // -- a CUDA DispatchStub that lives in libtorch_cuda.so. That stub exists
      // only in a torch that ships the library: the default CUDA and PPU wheels
      // link the CPU-only pip torch, so on them a boxed call aborts with
      // "DispatchStub: missing kernel for cuda". The choice is therefore made
      // at link time, the same probe the dtype-cast arm above uses.
      //
      // Where libtorch_cuda *is* linked the on-device copy is worth keeping:
      // this is the arm a dtype cast or a strided copy lands on for every
      // flagos `copy_` -- including the ones `_to_copy` performs internally
      // after its `contiguous()`. Measured on the OCR-RM Qwen3.5-VL 2B value
      // head (8x H100): 2409 Memcpy per forward at 894 ms of a 1926 ms device
      // profile, against 2.48 ms of `copy_` device time on stock CUDA.
      if (cast_needs_cpu_roundtrip(self.scalar_type(), dst.scalar_type())) {
        strided_copy_cast_via_cpu(self, dst);
      } else {
#if defined(FLAGOS_TORCH_LINKS_LIBTORCH_CUDA)
        DeviceBoxingGuard guard(self, dst);
        at::native::copy_(const_cast<at::Tensor&>(dst), self, false);
#else
        // No native CUDA copy kernel in this wheel's torch: one host round-trip
        // handles strides, storage offsets and the dtype change together.
        strided_copy_cast_via_cpu(self, dst);
#endif
      }
#else
      // Ascend copies on-device via aclnnInplaceCopy, GCU via topsatenCopy and
      // Kunlunxin via the XPU op library's own strided copy; all honor the src
      // and dst strides and storage offset. Avoids the CPU round-trip below,
      // which on GCU also D2H's the entire destination storage.
#if defined(USE_MPS)
      const bool copied_on_device = mps::CopyStridedToDense(self, dst);
#elif defined(USE_GCU)
      const bool copied_on_device = gcu::StridedCopy(dst, self);
#elif defined(USE_BPU)
      const bool copied_on_device = bpu::StridedCopy(dst, self);
#elif defined(USE_KUNLUNXIN)
      const bool copied_on_device = kunlunxin::StridedCopy(dst, self);
#elif defined(USE_ILUVATAR)
      const bool copied_on_device = TryGemsDeviceCopy(self, dst);
#elif defined(FLAGOS_BIREN_KERNEL)
      const bool copied_on_device = biren::TryCopy(self, dst);
#elif defined(FLAGOS_CAMBRICON_KERNEL)
      const bool copied_on_device = cambricon::StridedCopy(dst, self) ||
          cambricon::DtypeCast(self, dst.scalar_type(), dst).defined();
#else
      const bool copied_on_device = ascend::StridedCopy(dst, self);
#endif
      if (!copied_on_device) {
        strided_copy_cast_via_cpu(self, dst);
      }
#endif
    }
    return dst;
  }

  if (self.is_privateuseone() && dst.is_cpu()) {
    // Matching dense layouts can transfer directly in physical order. A view
    // with holes or a different destination layout needs a packed source.
    const bool same_shape = self.sizes().equals(dst.sizes());
    const bool same_dense_layout = same_shape &&
        self.is_non_overlapping_and_dense() && self.strides().equals(dst.strides());
    const auto packed = same_dense_layout ? self
        : at::native::flagos::contiguous(self, c10::MemoryFormat::Contiguous);
    const bool direct = same_shape && self.scalar_type() == dst.scalar_type() &&
        (same_dense_layout || dst.is_contiguous()) && !dst.is_conj() && !dst.is_neg();
    auto host = direct ? dst : at::empty_strided(
        packed.sizes(), packed.strides(), packed.options().device(at::kCPU));
    const size_t nbytes = packed.numel() * packed.element_size();
    if (nbytes > 0) {
#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
      if (non_blocking && direct && TryAsyncPinnedCopy(dst, packed, nbytes, MemcpyDeviceToHost)) {
        return dst;
      }
#endif
      BlockingMemcpy(
          host.data_ptr(), packed.data_ptr(), nbytes, MemcpyDeviceToHost, packed);
    }
    if (!direct) {
      at::native::copy_(const_cast<at::Tensor&>(dst), host, false);
    }
    return dst;
  }

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
  if (non_blocking && self.is_cpu() && dst.is_privateuseone() &&
      self.numel() > 0 && self.sizes().equals(dst.sizes()) &&
      self.scalar_type() == dst.scalar_type() &&
      self.is_non_overlapping_and_dense() && self.strides().equals(dst.strides()) &&
      !dst.is_conj() && !dst.is_neg() &&
      TryAsyncPinnedCopy(dst, self, self.numel() * self.element_size(), MemcpyHostToDevice)) {
    return dst;
  }
#endif

  // A raw H2D copy uses the source byte count. Validate the broadcast before
  // touching the destination, then let contiguous() pack the expanded view.
  if (self.is_cpu() && dst.is_privateuseone() && !self.sizes().equals(dst.sizes())) {
    return at::native::flagos::_copy_from(
        self.expand(dst.sizes()), dst, non_blocking);
  }

  // Cross-device copies: ensure contiguous src, then memcpy.
  // For non-contiguous dst, copy into a contiguous temp on dst's device,
  // then use the boxing path to scatter into dst with proper strides.
  at::Tensor self_contig = self.is_contiguous() ? self
      : (self.is_privateuseone()
             ? at::native::flagos::contiguous(self, c10::MemoryFormat::Contiguous)
             : self.contiguous());

  // Every `Memcpy` below moves raw storage bytes and takes its byte count from
  // the *source*, so a cross-device copy between differing dtypes used to hand
  // the driver a count that did not match the destination's element width. A
  // CPU f64 source copied into a device f32 destination wrote twice the
  // destination's length -- a silent device-heap overflow -- and the f32 -> f64
  // direction wrote half of the destination and left the rest holding whatever
  // the allocator last had there. The device<->device pair is unaffected: it
  // takes the strided-copy path below, which casts.
  //
  // Measured on GCU before this conversion, `torch.empty(6, dtype=torch.float64,
  // device="flagos:6").copy_(torch.arange(6) + 0.5)` returned
  // `[0.125, 128.0, 4096.0, ...]` -- two fp32 values reinterpreted as one fp64,
  // max|diff| 4.09e3 -- and `dev_f32.copy_(cpu_f64)` gave max|diff| 4.5e0.
  // Converting the source on the host first keeps both sides the same width, so
  // `nbytes` describes the copy exactly; the host `copy_` reached below does the
  // cast that a raw memcpy cannot.
  if (self.is_cpu() && self.scalar_type() != dst.scalar_type()) {
    self_contig = self_contig.to(dst.scalar_type());
  }

  size_t nbytes = self_contig.numel() * self_contig.element_size();

  // Every branch below issues a blocking `Memcpy`. The source may have been
  // produced by kernels on a non-default stream (and `contiguous()` above may
  // itself have just enqueued one there), which a synchronous cudaMemcpy does
  // not wait for. Drain the current stream first.
  //
  // The guard binds the accelerator-side operand whichever side it is on -- the
  // source when the source is the flagos tensor, the destination otherwise --
  // because exactly one of the four branches below has a flagos source. On a
  // CUDA-platform backend a flagos tensor's index is the CUDA index of the same
  // physical device, so a "CUDA" destination binds correctly too.
  BlockingCopyGuard barrier(self_contig.is_privateuseone() ? self_contig : dst);

  if (self.is_cpu() && dst.is_privateuseone()) {
    if (dst.is_contiguous()) {
      CheckedMemcpy(
          dst.data_ptr(), self_contig.data_ptr(), nbytes, MemcpyHostToDevice);
    } else {
      auto tmp = at::empty(self_contig.sizes(), dst.options());
      CheckedMemcpy(
          tmp.data_ptr(), self_contig.data_ptr(), nbytes, MemcpyHostToDevice);
#if defined(USE_ASCEND) || defined(USE_TSINGMICRO) || defined(USE_GCU) || \
    defined(USE_MUSA) || defined(USE_BPU) || defined(USE_KUNLUNXIN) || \
    defined(USE_ILUVATAR) || defined(USE_MPS) || defined(USE_CAMBRICON) || defined(USE_BIREN)
      at::native::flagos::_copy_from(tmp, dst, false);
#else
      // CUDA platform without the boxing kernels: there is no native CUDA copy
      // kernel to scatter `tmp` into the strided `dst` with, so take the flagos
      // copy path, which gathers through host memory.
      at::native::flagos::_copy_from(tmp, dst, false);
#endif
    }
  } else if (self.is_privateuseone() && dst.is_cuda()) {
    if (dst.is_contiguous()) {
      CheckedMemcpy(
          dst.data_ptr(), self_contig.data_ptr(), nbytes, MemcpyDeviceToDevice);
    } else {
      auto tmp = at::empty(self_contig.sizes(), dst.options());
      CheckedMemcpy(
          tmp.data_ptr(), self_contig.data_ptr(), nbytes, MemcpyDeviceToDevice);
      at::native::copy_(const_cast<at::Tensor&>(dst), tmp, false);
    }
#if defined(USE_MPS)
  } else if (self.is_mps() && dst.is_privateuseone()) {
    at::Tensor cpu_src =
        at::empty(self_contig.sizes(), self_contig.options().device(at::kCPU));
    at::native::copy_(cpu_src, self_contig, false);
    if (dst.is_contiguous()) {
      BlockingCopyGuard barrier(dst);
      CheckedMemcpy(
          dst.data_ptr(), cpu_src.data_ptr(), nbytes, MemcpyHostToDevice);
    } else {
      at::Tensor tmp = at::empty(self_contig.sizes(), dst.options());
      BlockingCopyGuard barrier(dst);
      CheckedMemcpy(
          tmp.data_ptr(), cpu_src.data_ptr(), nbytes, MemcpyHostToDevice);
      at::native::flagos::_copy_from(tmp, dst, false);
    }
#endif
  } else if (self.is_cuda() && dst.is_privateuseone()) {
    if (dst.is_contiguous()) {
      CheckedMemcpy(
          dst.data_ptr(), self_contig.data_ptr(), nbytes, MemcpyDeviceToDevice);
    } else {
      auto tmp = at::empty(self_contig.sizes(), dst.options());
      CheckedMemcpy(
          tmp.data_ptr(), self_contig.data_ptr(), nbytes, MemcpyDeviceToDevice);
#if defined(USE_ASCEND) || defined(USE_TSINGMICRO) || defined(USE_GCU) || \
    defined(USE_MUSA) || defined(USE_BPU) || defined(USE_KUNLUNXIN) || \
    defined(USE_ILUVATAR) || defined(USE_MPS) || defined(USE_CAMBRICON) || defined(USE_BIREN)
      at::native::flagos::_copy_from(tmp, dst, false);
#else
      // CUDA platform without the boxing kernels: as above, scatter through the
      // flagos copy path instead of the absent native CUDA copy kernel.
      at::native::flagos::_copy_from(tmp, dst, false);
#endif
    }
  } else {
    TORCH_CHECK(
        false,
        "Unsupported device combination for copy: ",
        self.device(),
        " -> ",
        dst.device());
  }

  return dst;
}

at::Tensor _copy_from_and_resize(
    const at::Tensor& self,
    const at::Tensor& dst) {
  // CPU fallback writes resized out= results back through this kernel.
  // Growing a nonempty device storage with CPU resize would host-memcpy it.
  if (dst.is_privateuseone()) {
    at::native::flagos::resize_(dst, self.sym_sizes(), std::nullopt);
  } else {
    at::native::resize_(dst, self.sizes(), std::nullopt);
  }
  return at::native::flagos::_copy_from(self, dst, false);
}

at::Scalar _local_scalar_dense(const at::Tensor& self) {
  TORCH_CHECK(
      self.numel() == 1,
      "_local_scalar_dense expects a tensor with 1 element");
  at::Tensor cpu_tensor = at::empty({1}, self.options().device(at::kCPU));
  // `.item()` on a value just computed on a side stream must see that kernel's
  // result, and a blocking cudaMemcpy does not wait for a non-blocking stream.
  // It also has to be issued while *self's* device is current -- `.item()` is the
  // most common host read in a model (loss printing, `if loss > x`, schedulers)
  // and is usually called on a tensor whose device is not the ambient one.
  BlockingMemcpy(
      cpu_tensor.data_ptr(),
      self.data_ptr(),
      self.element_size(),
      MemcpyDeviceToHost,
      self);
  // The public aten::item already dispatched on the device. Read the staged
  // value directly so profiling records only that public call.
  return at::native::_local_scalar_dense_cpu(cpu_tensor);
}

at::Tensor _to_copy(
    const at::Tensor& self,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    bool non_blocking,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  TORCH_CHECK(
      !layout_opt.has_value() || self.layout() == layout_opt.value(),
      "to(options) doesn't support converting to a different layout, "
      "but got self.layout being ",
      self.layout(),
      " and options.layout set as ",
      layout_opt.value());
  TORCH_CHECK(
      self.layout() == c10::kStrided,
      "flagos _to_copy only supports strided tensors, but got ",
      self.layout());
  TORCH_CHECK(
      !self.is_quantized(),
      "flagos _to_copy does not support quantized tensors yet");
  const bool want_pinned = pin_memory_opt.value_or(false);
  auto device = device_opt.value_or(self.device());
  auto dtype = dtype_opt.value_or(self.scalar_type());
  auto memory_format = memory_format_opt.value_or(c10::MemoryFormat::Preserve);

  // pin_memory is a host-memory concept: only a CPU destination can be pinned.
  // (Pinning is applied to the result CPU tensor below via _pin_memory, using
  // the flagos host allocator = cudaMallocHost on MetaX.)
  TORCH_CHECK(
      !want_pinned || device.is_cpu(),
      "flagos _to_copy: pin_memory=True is only valid for a CPU destination, "
      "but got destination device ",
      device);

  if ((device.is_privateuseone() || device.is_cuda()) && device.index() < 0) {
    const auto self_device = self.device();
    const auto device_index = self_device.type() == device.type() &&
            self_device.index() >= 0
        ? self_device.index()
        : 0;
    device = c10::Device(device.type(), device_index);
  }

  if (self.numel() == 0 && self.is_privateuseone() && device.is_privateuseone()) {
    return empty_for_copy(self, self.options().device(device).dtype(dtype), memory_format);
  }

#if defined(FLAGOS_GEMS_DEVICE_COPY) && (defined(USE_DCU) || defined(USE_TSINGMICRO) || \
    (defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_NATIVE_HOSTS)))
#if defined(USE_TSINGMICRO)
  const bool direct_gems_cast = self.is_contiguous() && TsingMicroGemsCast(self.scalar_type(), dtype);
  const bool supported_copy_format = direct_gems_cast &&
      (memory_format == c10::MemoryFormat::Preserve ||
       memory_format == c10::MemoryFormat::Contiguous);
#else
  constexpr bool supported_copy_format = true;
#endif
  if (supported_copy_format &&
      self.is_privateuseone() && device == self.device() && dtype != self.scalar_type() &&
      !self.is_conj() && !self.is_neg() && !self.has_names() &&
      self.numel() > 0 && self.numel() <= INT32_MAX &&
      CanCopyTypesOnDevice(self.scalar_type(), dtype)) {
    // Match empty_like's dense Preserve case directly. Let empty_like infer
    // the strides of gapped views and validate explicit formats.
    auto converted = memory_format == c10::MemoryFormat::Preserve &&
            self.is_non_overlapping_and_dense()
        ? at::native::flagos::empty_strided(
              self.sizes(), self.strides(), dtype, self.layout(), device, false)
        : at::empty_like(self, self.options().dtype(dtype), memory_format);
    if (TryGemsDeviceCopy(self, converted)) return converted;
  }
#endif

#if defined(USE_ASCEND) && defined(FLAGOS_NATIVE_HOSTS)
  if (self.is_privateuseone() && self.device() == device && !self.is_contiguous() &&
      !self.is_neg() && !self.is_conj() && !self.has_names() && self.dim() <= 8 &&
      ((self.scalar_type() == at::kBFloat16 && dtype == at::kFloat) ||
       (self.scalar_type() == at::kFloat && dtype == at::kBFloat16))) {
    auto converted = memory_format == c10::MemoryFormat::Preserve &&
            self.is_non_overlapping_and_dense()
        ? at::native::flagos::empty_strided(self.sizes(), self.strides(), dtype,
              self.layout(), device, false)
        : at::native::flagos::empty_memory_format(self.sizes(), dtype,
              self.layout(), device, false,
              memory_format == c10::MemoryFormat::Preserve
                  ? c10::MemoryFormat::Contiguous : memory_format);
    if (ascend::StridedCopy(converted, self)) return converted;
  }
#endif

  if (device == self.device() && dtype == self.scalar_type()) {
    if (memory_format == c10::MemoryFormat::Preserve) {
      return self.clone();
    }
    return self.clone().contiguous(memory_format);
  }

  bool src_is_flagos = self.is_privateuseone();
  bool dst_is_flagos = device.is_privateuseone();
  bool dst_is_cuda = device.is_cuda();
  bool dst_is_cpu = device.is_cpu();

  at::Tensor result;

  // Branches that end in a blocking `Memcpy` drain the current stream first --
  // after their `contiguous()` call, which may itself enqueue a kernel there.
  // `tensor.to("cpu")` inside `with flagos.stream(s)` returned stale data
  // before this. Branches that redispatch to a native CUDA kernel instead need
  // no drain: those kernels are stream-ordered on their own.

  if (src_is_flagos && dst_is_cuda) {
    int device_index =
        device.index() >= 0 ? device.index()
                            : (self.device().index() >= 0 ? self.device().index() : 0);
#if defined(USE_ASCEND) || defined(USE_TSINGMICRO) || defined(USE_GCU) || \
    defined(USE_MUSA) || defined(USE_MPS)
    // No CUDA runtime on these platforms: keep the explicit contiguous + memcpy
    // path (a "CUDA" destination here is only reachable via shared-memory tricks
    // that don't exist without cudart).
    at::Tensor self_contig = self.contiguous();
    at::Tensor temp = at::empty(
        self_contig.sizes(),
        self_contig.options().device(c10::Device(c10::kCUDA, device_index)));
    size_t nbytes = self_contig.numel() * self_contig.element_size();
    if (nbytes > 0) {
      BlockingMemcpy(
          temp.data_ptr(),
          self_contig.data_ptr(),
          nbytes,
          MemcpyDeviceToDevice,
          self_contig);
    }
    result = (dtype != self.scalar_type()) ? temp.to(dtype) : temp;
#else
    // CUDA platform fast path: flagos (PrivateUse1) and CUDA share the same GPU
    // memory, so box self to CUDA and redispatch straight to the native CUDA
    // _to_copy with an explicit CUDA DispatchKeySet. That skips re-entering the
    // dispatcher from the top (no risk of routing back to PrivateUse1) and lets
    // the native kernel read self's strides + cast dtype in one on-device pass,
    // allocating the result directly on CUDA -- no intermediate contiguous copy
    // or manual Memcpy. self is unboxed back to PrivateUse1 on guard teardown.
    DeviceBoxingGuard guard(self);
    result = at::_ops::_to_copy::redispatch(
        c10::DispatchKeySet(c10::DispatchKey::CUDA),
        self,
        dtype,
        /*layout=*/std::nullopt,
        c10::Device(c10::kCUDA, device_index),
        /*pin_memory=*/std::nullopt,
        non_blocking,
        memory_format);
#endif
  } else if (src_is_flagos && dst_is_flagos) {
    int device_index = device.index() >= 0 ? device.index() : 0;
    // Dense views cover a single storage interval. Cast in physical order
    // when the caller requests Preserve, then restore the original shape.
    const bool preserve_strides = device == self.device() &&
        memory_format == c10::MemoryFormat::Preserve && !self.is_contiguous() &&
        self.is_non_overlapping_and_dense() && !self.is_conj() && !self.is_neg() &&
        !self.has_names();
    at::Tensor self_contig = preserve_strides
        ? self.as_strided({self.numel()}, {1}) : self.contiguous();
    if (dtype != self.scalar_type()) {
#if defined(USE_ASCEND) || defined(USE_TSINGMICRO) || defined(USE_GCU) || \
    defined(USE_MUSA) || defined(USE_BPU) || defined(USE_KUNLUNXIN) || \
    defined(USE_ILUVATAR) || defined(USE_MPS) || defined(USE_CAMBRICON) || defined(USE_BIREN)
      // Backends without the CUDA runtime use their device cast entry points.
#ifdef FLAGOS_BIREN_KERNEL
      if (device_index == self.get_device()) {
        result = biren::DtypeCast(self_contig, dtype);
      }
#endif
#ifdef USE_BPU
      if (device_index == self.get_device()) {
        result = bpu::DtypeCast(self_contig, dtype);
      }
#endif
#ifdef USE_ASCEND
      // Ascend casts on-device via aclnnCast, avoiding the D2H->CPU->H2D
      // round-trip that dominated HF RMSNorm (two fp16<->fp32 casts per layer).
      result = ascend::DtypeCast(self_contig, dtype);
#endif
#ifdef USE_GCU
      // GCU casts on-device via topsatenToCopy, the same D2H->CPU->H2D
      // round-trip being what makes this the single most expensive op in
      // Qwen-Image's forward: 437.9 ms per cast at the (1, 24, 4114, 4114)
      // attention shape, against 5.6 ms for the vendor call.
      result = gcu::DtypeCast(self_contig, dtype);
#endif
#ifdef USE_KUNLUNXIN
      // Kunlunxin casts on-device through the XPU op library's `cast`. That
      // entry point takes no dtype argument -- the destination descriptor's
      // declared type is the target -- so DtypeCast allocates the result at
      // `dtype` and hands it over as the output operand.
      result = kunlunxin::DtypeCast(self_contig, dtype);
#endif
#ifdef USE_ILUVATAR
      // Iluvatar casts on-device through the FlagGems `to_copy` kernel. CoreX
      // links no elementwise library and the vendor torch is old-ABI, so
      // FlagGems is the only device implementation this platform has; the hook
      // declines pairs its kernel was measured wrong for, and those keep the
      // CPU round trip below.
      result = iluvatar::DtypeCast(self_contig, dtype);
#endif
#ifdef USE_MPS
      result = mps::CastFloatTensor(self_contig, dtype);
#endif
#ifdef FLAGOS_CAMBRICON_KERNEL
      result = cambricon::DtypeCast(self_contig, dtype);
#endif
#ifdef FLAGOS_MUSA_KERNEL
      // MUSA casts on-device through mudnn's Unary::CAST. That mode maps a
      // fixed dtype table (MudnnSupportsDtype), so a pair outside it -- float to
      // uint16/uint32/uint64 are the ones ATen still answers on the host -- is
      // declined here and keeps the CPU round trip below, instead of aborting
      // the cast in MudnnCopy's TORCH_CHECK.
      if (musa_ops::MudnnSupportsCast(self_contig.scalar_type(), dtype)) {
        result = at::empty(self_contig.sizes(), self_contig.options()
            .dtype(dtype).device(c10::Device(c10::kPrivateUse1, device_index)));
        musa_ops::MudnnCopy(self_contig, result);
      }
#endif
      if (!result.defined()) {
        TORCH_CHECK(CpuFallbackAllowed(),
                    "native FlagGems hosts do not permit CPU fallback: device dtype cast");
        // Fallback: CPU round-trip when no on-device cast is available
        // (TsingMicro / BPU, a MUSA mudnn CAST dtype pair it does not map, a GCU
        // dtype pair topsatenToCopy declines, an Ascend dtype pair aclnnCast
        // rejects, or a Kunlunxin pair its DtypeCast declines).
        size_t nbytes = self_contig.numel() * self_contig.element_size();
        at::Tensor cpu_tensor =
            at::empty(self_contig.sizes(), self_contig.options().device(at::kCPU));
        if (nbytes > 0) {
          BlockingMemcpy(
              cpu_tensor.data_ptr(),
              self_contig.data_ptr(),
              nbytes,
              MemcpyDeviceToHost,
              self_contig);
        }
        cpu_tensor = cpu_tensor.to(dtype);
        result = at::empty(
            cpu_tensor.sizes(),
            cpu_tensor.options().device(c10::Device(c10::kPrivateUse1, device_index)));
        size_t result_nbytes = cpu_tensor.numel() * cpu_tensor.element_size();
        if (result_nbytes > 0) {
          BlockingMemcpy(
              result.data_ptr(),
              cpu_tensor.data_ptr(),
              result_nbytes,
              MemcpyHostToDevice,
              result);
        }
      }
#else
      result = at::empty(
          self_contig.sizes(),
          self_contig.options()
              .dtype(dtype)
              .device(c10::Device(c10::kPrivateUse1, device_index)));
      // CUDA platform without the boxing kernels. `DeviceBoxingGuard` only
      // rewrites a tensor's device metadata to CUDA, so the on-device cast it
      // enables is ATen's native TensorIterator strided copy -- and that is a
      // DispatchStub kernel. It is only present when the process linked a real
      // libtorch_cuda. The default NVIDIA wheel does not: it builds against the
      // CPU-only pip torch on purpose, so the CUDA stub is empty and the first
      // cast aborts the process. Measured on the CI lane (run 40285867035,
      // `test_compile_dtypes[float16]`): `model.to("flagos").to(torch.float16)`
      // reached `at::native::copy_impl` here and died with
      // "DispatchStub: missing kernel for cuda" at DispatchStub.cpp:275.
      //
      // Where libtorch_cuda *is* linked the on-device cast is worth keeping.
      // Without it every dtype cast is a D2H -> host cast -> H2D round trip:
      // measured on the OCR-RM Qwen3.5-VL 2B value head (8x H100, torch built
      // with CUDA) 4333 `_to_copy` calls and 8826 blocking cudaMemcpy per
      // forward against 574 async ones, 2.0 s of the 4.2 s forward blocked in
      // cudaMemcpy. So the choice is made at link time: `torch_cpu_library`
      // pulls libtorch_cuda in only when the torch it found has one.
      //
      // The native copy kernel has no UInt16/UInt32/UInt64 case either way, so
      // those casts take the host round-trip on both builds.
      if (cast_needs_cpu_roundtrip(self_contig.scalar_type(), dtype)) {
        strided_copy_cast_via_cpu(self_contig, result);
      } else {
#if defined(FLAGOS_TORCH_LINKS_LIBTORCH_CUDA)
        DeviceBoxingGuard guard(self_contig, result);
        at::native::copy_(result, self_contig, false);
#else
        strided_copy_cast_via_cpu(self_contig, result);
#endif
      }
#endif
    } else {
      result = at::empty(
          self_contig.sizes(),
          self_contig.options().device(c10::Device(c10::kPrivateUse1, device_index)));
      size_t nbytes = self_contig.numel() * self_contig.element_size();
      if (nbytes > 0) {
        // `device` may name a different flagos device than self's, which is the
        // cross-device case `device_map="auto"` hits on every forward.
        CrossDeviceMemcpy(
            result.data_ptr(), self_contig.data_ptr(), nbytes, self_contig, result);
      }
    }
    if (preserve_strides) {
      result = result.as_strided(self.sizes(), self.strides());
    }
  } else if (src_is_flagos && dst_is_cpu) {
    result = empty_for_copy(
        self, self.options().device(at::kCPU).dtype(dtype), memory_format);
    at::native::flagos::_copy_from(self, result, non_blocking);
  } else if (!src_is_flagos && dst_is_flagos) {
    int device_index = device.index() >= 0 ? device.index() : 0;
#if defined(USE_MPS)
    const at::Tensor& src = self.is_mps() ? mps_source_to_cpu(self) : self;
#else
    const at::Tensor& src = self;
#endif
    at::Tensor src_contig = src.contiguous();
    if (dtype != src.scalar_type()) {
      src_contig = src_contig.to(dtype);
    }
    result = at::empty(
        src_contig.sizes(),
        src_contig.options().device(c10::Device(c10::kPrivateUse1, device_index)));
    size_t nbytes = src_contig.numel() * src_contig.element_size();
    if (nbytes > 0) {
#if defined(USE_ASCEND)
      if (memory_format == c10::MemoryFormat::Preserve && src_contig.is_cpu() &&
          non_blocking && TryAsyncPinnedCopy(result, src_contig, nbytes, MemcpyHostToDevice)) {
        return result;
      }
#endif
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS) && (defined(USE_MACA) || defined(USE_DCU))
      // Encode a CPU scalar as a kernel argument. A captured H2D memcpy
      // would keep a pointer to a temporary host tensor after it is freed.
      if (src.is_cpu() && src_contig.dim() == 0 &&
          c10::flagos::cuda_graph_capture_active()) {
        return result.fill_(src_contig.item());
      }
#endif
      BlockingCopyGuard barrier(result);
      if (src.is_cpu()) {
        CheckedMemcpy(
            result.data_ptr(), src_contig.data_ptr(), nbytes, MemcpyHostToDevice);
      } else if (src.is_cuda()) {
        CheckedMemcpy(
            result.data_ptr(), src_contig.data_ptr(), nbytes, MemcpyDeviceToDevice);
      } else {
        TORCH_CHECK(false, "_to_copy: unsupported source device ", self.device());
      }
    }
  } else {
    at::Tensor cpu_tensor = self.to(at::kCPU).to(dtype);
    if (dst_is_flagos) {
      int device_index = device.index() >= 0 ? device.index() : 0;
      result = at::empty(
          cpu_tensor.sizes(),
          cpu_tensor.options().device(c10::Device(c10::kPrivateUse1, device_index)));
      size_t nbytes = cpu_tensor.numel() * cpu_tensor.element_size();
      if (nbytes > 0) {
        BlockingMemcpy(
            result.data_ptr(),
            cpu_tensor.data_ptr(),
            nbytes,
            MemcpyHostToDevice,
            result);
      }
    } else {
      result = cpu_tensor.to(device);
    }
  }

  if (memory_format != c10::MemoryFormat::Preserve) {
    result = result.contiguous(memory_format);
  }

  // Copy the result (CPU) into pinned host memory when requested. Guarded above
  // so this only runs for a CPU destination; _pin_memory routes to the flagos
  // host allocator (cudaMallocHost on MetaX) registered via the hooks.
  if (want_pinned) {
    result = at::_pin_memory(result, std::nullopt);
  }

  return result;
}

} // namespace at::native::flagos
