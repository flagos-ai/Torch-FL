// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "empty.h"

#include <ATen/native/Resize.h>
#include <flagos.h>

#if defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_FLAGGEMS_PYTHON)
#include <atomic>
#include <pybind11/pybind11.h>
#include <torch/library.h>
#endif

namespace at::native::flagos {

namespace {
#if defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_ACCEL_CUDA) && defined(FLAGOS_FLAGGEMS_PYTHON)
std::atomic<bool> native_host_pending{false};

TORCH_LIBRARY_FRAGMENT(flagos, m) {
  m.def("_defer_native_host(bool pending) -> ()", [](bool pending) {
    native_host_pending.store(pending, std::memory_order_release);
  });
}

// Direct ATen factories can bypass Python's device_lazy_init. Enter the same
// initializer before acquiring any allocator lock. Once registration has
// succeeded, the warm path no longer needs the GIL.
inline void EnsureFactoryReady() {
  if (C10_UNLIKELY(native_host_pending.load(std::memory_order_acquire))) {
    pybind11::gil_scoped_acquire gil;
    if (native_host_pending.load(std::memory_order_acquire)) {
      pybind11::module_::import("torch_fl").attr("_ensure_accelerator_ready")();
    }
  }
}
#else
inline void EnsureFactoryReady() {}
#endif
}  // namespace

at::Tensor empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_privateuseone());
  TORCH_CHECK(
      c10::layout_or_default(layout_opt) == c10::Layout::Strided,
      "Non strided layout not supported");
  TORCH_CHECK(
      !c10::pinned_memory_or_default(pin_memory_opt),
      "Pin memory can only be on CPU");
  // The caching allocator resolves the current device itself (via
  // aclrtGetDevice) and allocates there, so a DeviceGuard is only needed to
  // switch the ambient device when the requested device differs from the
  // current one. Constructing an unconditional c10::DeviceGuard here costs
  // ~2.8us/call on the decode hot path (measured) because its ctor/dtor route
  // through the guard registry; skipping it when the device already matches
  // removes that cost for the overwhelmingly common single-device case while
  // preserving multi-device correctness.
  EnsureFactoryReady();
  int cur_device = -1;
  ::GetDevice(&cur_device);
  std::optional<c10::DeviceGuard> device_guard;
  if (device.has_index() && device.index() != cur_device) {
    device_guard.emplace(device);
  }
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto allocator = at::GetAllocator(at::kPrivateUse1);
  return at::detail::empty_generic(
      size, allocator, pu1_dks, dtype, memory_format_opt);
}

at::Tensor empty_strided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_privateuseone());
  TORCH_CHECK(
      c10::layout_or_default(layout_opt) == c10::Layout::Strided,
      "Non strided layout not supported");
  TORCH_CHECK(
      !c10::pinned_memory_or_default(pin_memory_opt),
      "Pin memory can only be on CPU");
  // Match empty_memory_format: preserve the current device when it already
  // owns the allocation, including an unindexed current-device request.
  EnsureFactoryReady();
  int current_device = -1;
  ::GetDevice(&current_device);
  std::optional<c10::DeviceGuard> device_guard;
  if (device.has_index() && device.index() != current_device) {
    device_guard.emplace(device);
  }
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  auto allocator = at::GetAllocator(at::kPrivateUse1);
  return at::detail::empty_strided_generic(
      size, stride, allocator, pu1_dks, dtype);
}

} // namespace at::native::flagos
