// Copyright (c) 2026, BAAI. All rights reserved.
//
// Marshalling helpers for the Kunlunxin XPU (xdnn_pytorch) operator backend.
//
// The call shape is one direct library call, like topsaten on GCU and unlike
// Ascend's aclnn: there is no workspace-query / executor-preparation phase. A
// kernel opens a device guard, wraps its aten tensors into
// `xdnn_pytorch::Tensor`, calls the vendor entry point and drains the stream.
//
// Two things about this library are worth knowing before reading on:
//
//   * Its entry points take an `xpukernel::Context*` first and return an `int`
//     status, not a Tensor. The output is an out-parameter, so the caller
//     allocates it and describes its dtype -- which is how `cast` works at all,
//     since it takes no dtype argument (`cast` reads the target type off the
//     output descriptor).
//
//   * `xdnn_pytorch` and `xpytorch::xpu::api` are both top-level namespaces, and
//     this file lives in `at::native::flagos::kunlunxin`, so every name from
//     either library has to be qualified: an unqualified `Tensor` inside this
//     namespace is `at::Tensor`, and an unqualified `ScalarType` is
//     `at::ScalarType`. Getting that wrong compiles to the wrong type rather
//     than failing, so the prefixes below are load-bearing.

#pragma once

#ifdef USE_KUNLUNXIN

#include "runtime/accelerator/kunlunxin/xpu_stream.h"
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
#include "native_host/cuda_graph.h"
#endif

#include <ATen/ATen.h>
#include <c10/core/Scalar.h>

#include <xpu/defs.h>
#include <xpu/refactor/context/xpukernel_newcontext.h>
#include <xpu/runtime.h>
#include <xdnn_pytorch/xdnn_pytorch.h>

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace at::native::flagos::kunlunxin {

// Keep library contexts bound to process-lifetime streams. Explicit user
// streams use the SDK default context with both queues fenced below.
inline int XdnnDeviceIndex(const at::Tensor& tensor) {
  if (!tensor.defined() || !tensor.device().is_privateuseone()) {
    return 0;
  }
  const int device = static_cast<int>(tensor.device().index());
  return device < 0 ? 0 : device;
}

inline XPUStream KunlunxinSubmissionStream(int device) {
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  // An XDNN call on the SDK default queue would run once, outside the graph.
  TORCH_CHECK(!c10::flagos::cuda_graph_capture_active(),
              "kunlunxin: XDNN default-queue dispatch is unavailable during graph capture");
#endif
#ifdef FLAGOS_NATIVE_HOSTS
  auto current = GetCurrentStreamForDevice(device);
  if (current == GetDefaultStreamForDevice(device)) {
    return reinterpret_cast<XPUStream>(current);
  }
#else
  static_cast<void>(device);
#endif
  return nullptr;
}

inline xpytorch::xpu::api::Context* GetKunlunxinContext(const at::Tensor& tensor) {
  const int device = XdnnDeviceIndex(tensor);
  const auto stream = KunlunxinSubmissionStream(device);
  static std::mutex mutex;
  static std::unordered_map<
      int, std::unordered_map<XPUStream, xpytorch::xpu::api::Context*>> contexts;
  std::lock_guard<std::mutex> lock(mutex);
  auto& by_stream = contexts[device];
  const auto it = by_stream.find(stream);
  if (it != by_stream.end()) {
    return it->second;
  }

  int previous = 0;
  const bool switch_back =
      xpu_current_device(&previous) == 0 && previous != device;
  if (switch_back && xpu_set_device(device) != 0) {
    TORCH_CHECK(false, "kunlunxin: cannot select XPU device ", device);
  }
  xpytorch::xpu::api::Context* context = xpytorch::xpu::api::create_context();
  if (switch_back) {
    xpu_set_device(previous);
  }
  TORCH_CHECK(
      context != nullptr,
      "kunlunxin: create_context() returned null on device ",
      device);
  context->set_stream(stream);
  by_stream.emplace(stream, context);
  return context;
}

// The xdnn wrappers report failure as a plain int. The codes are the XPU
// runtime's errno space (`XPU_ERRNO_BASE` is 700) surfaced one layer up, which
// is what `xpu_strerror` names; the wrapper's own codes fall outside that space
// and come back as the runtime's unknown-code string. The numeric code is
// always part of the message so an unnamed one is still reportable.
inline std::string KunlunxinStatusName(int status) {
  std::string name = xpu_strerror(status);
  return name + " (" + std::to_string(status) + ")";
}

// On the default FlagOS stream, Native Host sends XDNN and FlagGems to the
// same queue. On a user stream, a fence orders it with the SDK default queue.
inline void DrainXpuStream() {
  int device = 0;
  TORCH_CHECK(xpu_current_device(&device) == XPU_SUCCESS,
      "kunlunxin: cannot query the current XPU device");
  auto stream = KunlunxinSubmissionStream(device);
#ifdef FLAGOS_NATIVE_HOSTS
  auto current = reinterpret_cast<XPUStream>(GetCurrentStreamForDevice(device));
  if (current != stream) {
    TORCH_CHECK(xpu_wait(current) == XPU_SUCCESS, "kunlunxin: stream wait failed");
  }
#endif
  TORCH_CHECK(xpu_wait(stream) == XPU_SUCCESS, "kunlunxin: stream wait failed");
}

// The base predicate: exactly the aten dtypes `ToXdnnScalarType` below maps.
// It is necessary but not sufficient. Each vendor entry point validates the
// scalar types it is handed and rejects the rest at run time --
// xdnn_pytorch_wrapper/<op>.cpp raises "scalar type of ret : k<dtype> is
// unsupported" -- so what the vendor actually computes is a per-op fact and the
// per-op predicates below narrow this base set. A kernel tests the per-op
// predicate first and takes the CPU round-trip for anything outside it, which
// in practice means complex, the quantised dtypes and the vendor-rejected
// members of the base set: the op stays correct, and -- unlike the CUDA-boxing
// path this backend replaces -- nothing CUDA-backed is left behind to answer
// for it.
inline bool KunlunxinSupportsDtype(at::ScalarType type) {
  switch (type) {
    case at::kFloat:
    case at::kDouble:
    case at::kHalf:
    case at::kBFloat16:
    case at::kInt:
    case at::kLong:
    case at::kShort:
    case at::kChar:
    case at::kByte:
    case at::kBool:
      return true;
    default:
      return false;
  }
}

// Per-op dtype gates. Each names the scalar types the matching vendor entry
// point accepts; a kernel routes everything outside it to the CPU round-trip.
// They are measured against the vendor wrapper rather than inferred from the
// base map, which carries float64 and int8 for every op: `add_tensor` rejects
// both of those, `mul_tensor` rejects int16 as well, and `matmul`/`bmm` accept
// none of them. Every gate still admits the common float32, which is the dtype
// the runtime-conformance dispatch contract exercises.

// `add_tensor` accepts every mapped dtype except float64 and int8.
inline bool KunlunxinSupportsAddDtype(at::ScalarType type) {
  return KunlunxinSupportsDtype(type) && type != at::kDouble &&
      type != at::kChar;
}

// `mul_tensor` additionally rejects int16.
inline bool KunlunxinSupportsMulDtype(at::ScalarType type) {
  return KunlunxinSupportsDtype(type) && type != at::kDouble &&
      type != at::kChar && type != at::kShort;
}

// `matmul`/`bmm` compute on the float types but reject bfloat16, so they
// accept exactly float16 and float32. Wider operands (float64, the integer
// types) take the CPU round-trip, as on Ascend, where aclnn likewise takes
// matmul only up to float32.
inline bool KunlunxinSupportsMatmulDtype(at::ScalarType type) {
  return type == at::kHalf || type == at::kFloat;
}

// `neg` accepts every mapped dtype except float64.
inline bool KunlunxinSupportsUnaryDtype(at::ScalarType type) {
  return KunlunxinSupportsDtype(type) && type != at::kDouble;
}

// `sum_dim_IntList` accumulates on the float types and rejects float64. The
// integral and bool inputs are already routed to the CPU round-trip by the
// accumulating-dtype rule in the kernel, so only the float types are named
// here: float16, bfloat16 and float32.
inline bool KunlunxinSupportsReductionDtype(at::ScalarType type) {
  return type == at::kHalf || type == at::kBFloat16 || type == at::kFloat;
}

// Which aten dtypes have a vendor scalar type. An unmapped dtype raises rather
// than being silently reinterpreted. Complex is the notable absence: the vendor
// enum has kcomplex64/kcomplex128 members, but no op in this backend is
// exercised on them, so they are deliberately not mapped -- a raise is the
// honest answer where an untested reinterpretation would be a silent one.
// `KunlunxinSupportsDtype` above is the same list, as a predicate.
inline xdnn_pytorch::ScalarType ToXdnnScalarType(at::ScalarType type) {
  switch (type) {
    case at::kFloat:    return xdnn_pytorch::ScalarType::kfloat32;
    case at::kDouble:   return xdnn_pytorch::ScalarType::kfloat64;
    case at::kHalf:     return xdnn_pytorch::ScalarType::kfloat16;
    case at::kBFloat16: return xdnn_pytorch::ScalarType::kbfloat16;
    case at::kInt:      return xdnn_pytorch::ScalarType::kint32;
    case at::kLong:     return xdnn_pytorch::ScalarType::kint64;
    case at::kShort:    return xdnn_pytorch::ScalarType::kint16;
    case at::kChar:     return xdnn_pytorch::ScalarType::kint8;
    case at::kByte:     return xdnn_pytorch::ScalarType::kuint8;
    case at::kBool:     return xdnn_pytorch::ScalarType::kbool;
    default:
      TORCH_CHECK(
          false, "kunlunxin: unsupported dtype for the XPU backend: ", type);
  }
}

// The scalar operands (`alpha` on add/sub, the exponent-style scalars on the
// composing ops) are declared float32 and the libraries' kernels compute in
// float32, so the value is narrowed to float here rather than being passed at
// at::Scalar's own precision, which the vendor descriptor has no field for.
// `Scalar` has no converting constructor -- only `Scalar::create<T>(T)` -- so
// this is the only way to build one.
inline xdnn_pytorch::Scalar ToXdnnScalar(const at::Scalar& value) {
  return xdnn_pytorch::Scalar::create<float>(value.to<float>());
}

inline xdnn_pytorch::optional<xdnn_pytorch::ScalarType> ToXdnnOptionalDtype(
    ::std::optional<at::ScalarType> dtype) {
  if (!dtype.has_value()) {
    return xdnn_pytorch::optional<xdnn_pytorch::ScalarType>();
  }
  return xdnn_pytorch::optional<xdnn_pytorch::ScalarType>(
      ToXdnnScalarType(dtype.value()));
}

// A device guard on the same pattern as the GCU backend's TopsDeviceGuard: a
// vendor pointer resolves only against the *current* device, so an op on
// flagos:1 has to run with device 1 selected. Restores the previous device.
class KunlunxinDeviceGuard {
 public:
  explicit KunlunxinDeviceGuard(const at::Tensor& tensor) {
    const int target = XdnnDeviceIndex(tensor);
    int current = -1;
    if (xpu_current_device(&current) != 0 || current == target) {
      return;
    }
    if (xpu_set_device(target) != 0) {
      return;
    }
    previous_ = current;
  }

  ~KunlunxinDeviceGuard() {
    if (previous_ >= 0) {
      xpu_set_device(previous_);
    }
  }

  KunlunxinDeviceGuard(const KunlunxinDeviceGuard&) = delete;
  KunlunxinDeviceGuard& operator=(const KunlunxinDeviceGuard&) = delete;

 private:
  int previous_ = -1;
};

// An `xdnn_pytorch::Tensor` describing an aten tensor.
//
// The vendor descriptor owns copies of the shape and strides (they are
// `fixed_vector`s, not views), so nothing here borrows from the aten tensor and
// the wrapper is safe to move into a `std::vector` -- which is what `cat`
// needs. `data_ptr()` already accounts for the storage offset, so the
// descriptor's own offset field is left at 0.
//
// A rank-0 tensor is described as the equivalent 1-element vector: the vendor
// reshape path rejects a zero-length dims list, which is the same reason the
// GCU wrapper rewrites scalars this way.
class XdnnTensorWrapper {
 public:
  explicit XdnnTensorWrapper(const at::Tensor& tensor)
      : sizes_(tensor.defined() ? tensor.sizes().vec() : std::vector<int64_t>()),
        strides_(tensor.defined() ? tensor.strides().vec()
                                  : std::vector<int64_t>()),
        storage_(
            tensor.defined() ? const_cast<void*>(tensor.const_data_ptr())
                             : nullptr) {
    TORCH_CHECK(tensor.defined(), "kunlunxin: undefined tensor");
    if (sizes_.empty()) {
      sizes_.assign(1, 1);
      strides_.assign(1, 1);
    }
    tensor_ = xdnn_pytorch::Tensor(
        xdnn_pytorch::Shape(sizes_),
        xdnn_pytorch::Stride(strides_),
        ToXdnnScalarType(tensor.scalar_type()),
        storage_,
        xdnn_pytorch::MemoryFormat::Default,
        0,
        /*is_cpu=*/false);
  }

  // Inputs are `const Tensor&` in the vendor signatures, outputs `Tensor&`.
  const xdnn_pytorch::Tensor& get() const { return tensor_; }
  xdnn_pytorch::Tensor& get() { return tensor_; }

  XdnnTensorWrapper(const XdnnTensorWrapper&) = delete;
  XdnnTensorWrapper& operator=(const XdnnTensorWrapper&) = delete;

 private:
  std::vector<int64_t> sizes_;
  std::vector<int64_t> strides_;
  void* storage_;
  xdnn_pytorch::Tensor tensor_;
};

// `sum.dim_IntList` and `cat` take their dims as a `std::vector<int64_t>`,
// which is the type the header declares, so there is nothing to convert; this
// keeps the call sites readable where the source is an `IntArrayRef` or an
// `OptionalIntArrayRef`.
inline std::vector<int64_t> ToXdnnDims(at::IntArrayRef dims) {
  return dims.vec();
}

inline std::vector<int64_t> ToXdnnDims(at::OptionalIntArrayRef dims) {
  return dims.has_value() ? dims->vec() : std::vector<int64_t>();
}

} // namespace at::native::flagos::kunlunxin

// Issues one xdnn call and waits for it: pre-op drain, call, status check,
// post-op drain. See DrainXpuStream for why both drains exist.
//
// The device guard is *not* part of this macro. It has to be opened before the
// output tensor is allocated (at::empty resolves the device from the current
// one, and the allocator would otherwise hand back memory on the wrong card),
// so kernels open it as their first statement and call this only for the call
// itself.
#define KUNLUNXIN_EXEC(op, ...)                                                \
  do {                                                                         \
    at::native::flagos::kunlunxin::DrainXpuStream();                           \
    const int _kunlunxin_rc = (__VA_ARGS__);                                   \
    TORCH_CHECK(                                                               \
        _kunlunxin_rc == 0,                                                    \
        #op,                                                                   \
        " failed on the Kunlunxin XPU backend: ",                              \
        at::native::flagos::kunlunxin::KunlunxinStatusName(_kunlunxin_rc));     \
    at::native::flagos::kunlunxin::DrainXpuStream();                           \
  } while (0)

#endif // USE_KUNLUNXIN
