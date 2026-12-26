// Copyright (c) 2026, BAAI. All rights reserved.
//
// On-device copy primitives for the Kunlunxin XPU backend. kunlunxin_copy.h
// explains why these exist and what each one declines; this is the body.

#include "kunlunxin_copy.h"

#if defined(USE_KUNLUNXIN) && defined(FLAGOS_KUNLUNXIN_KERNEL)

#include <ATen/ATen.h>
#include <xpu/refactor/xpukernel_math.h>

#include "kunlunxin_common.h"

namespace at::native::flagos::kunlunxin {

namespace {

// Dtypes supported by both XPU copy and cast. StridedCopy also accepts int64
// index tensors through the vendor's contiguous entry point.
bool KunlunxinCopyDtype(at::ScalarType type) {
  switch (type) {
    case at::kFloat:
    case at::kHalf:
    case at::kBFloat16:
    case at::kInt:
    case at::kShort:
    case at::kChar:
    case at::kByte:
    case at::kBool:
      return true;
    default:
      return false;
  }
}

// Opens the device guard and drains the stream on both sides of one vendor
// call -- the same bracket KUNLUNXIN_EXEC builds for an operator kernel,
// hoisted into an object because these two functions have to keep the guard
// alive across the destination's allocation. See DrainXpuStream for why both
// drains are there.
class KunlunxinCopyCall {
 public:
  explicit KunlunxinCopyCall(const at::Tensor& device_tensor)
      : guard_(device_tensor) {
    DrainXpuStream();
  }

  int finish(int status) const {
    DrainXpuStream();
    return status;
  }

 private:
  KunlunxinDeviceGuard guard_;
};

// A chunk of an attention output has contiguous rows separated by gaps.
// Verify that each outer step skips the entire inner span and that the
// touched elements fit in the SDK's 32-bit index range.
bool CanUpdateView(const at::Tensor& dst, const at::Tensor& src) {
  if (src.scalar_type() != at::kFloat || !src.is_contiguous() ||
      dst.dim() < 2 || dst.dim() > 4 || dst.stride(-1) != 1 ||
      dst.is_alias_of(src) || dst.is_neg() || src.is_neg()) {
    return false;
  }
  int64_t span = 1;
  for (int64_t i = dst.dim() - 1; i >= 0; --i) {
    const auto stride = dst.stride(i);
    const auto steps = dst.size(i) - 1;
    if (stride <= 0 || stride > INT32_MAX ||
        (steps && (stride < span || steps > (INT32_MAX - span) / stride))) {
      return false;
    }
    span += steps * stride;
  }
  return true;
}

} // namespace

bool StridedCopy(const at::Tensor& dst, const at::Tensor& src) {
  if (!dst.defined() || !src.defined()) {
    return false;
  }
  if (!dst.is_privateuseone() || !src.is_privateuseone()) {
    return false;
  }
  if (dst.device() != src.device()) {
    return false;
  }
  if (dst.scalar_type() != src.scalar_type()) {
    return false;
  }
  if (!KunlunxinCopyDtype(dst.scalar_type()) && dst.scalar_type() != at::kLong) {
    return false;
  }
  if (dst.numel() == 0) {
    return true;
  }

  // Not a general broadcast copy, so a source broadcasting against a
  // differently shaped destination takes the caller's host round-trip
  // instead. A rank-0 pair still compares equal here, because
  // XdnnTensorWrapper rewrites a scalar operand to the equivalent 1-element
  // vector on both sides.
  if (dst.sizes() != src.sizes()) {
    return false;
  }

  // XDNN contiguous honors only the source strides. For a strided destination
  // write through its view instead. The data pointer already includes the
  // storage offset, so the SDK receives a zero relative offset.
  if (!dst.is_contiguous()) {
    if (!CanUpdateView(dst, src)) {
      return false;
    }
    KunlunxinCopyCall call(dst);
    return call.finish(xpytorch::xpu::api::as_strided_view_update(
        GetKunlunxinContext(dst), src.const_data_ptr<float>(),
        dst.mutable_data_ptr<float>(), dst.sizes().vec(), dst.strides().vec(),
        0)) == 0;
  }

  KunlunxinCopyCall call(dst);
  xpytorch::xpu::api::Context* const context = GetKunlunxinContext(dst);
  XdnnTensorWrapper dst_wrapper(dst);
  XdnnTensorWrapper src_wrapper(src);
  const int status = xdnn_pytorch::contiguous(
      context,
      src_wrapper.get(),
      xdnn_pytorch::MemoryFormat::Default,
      dst_wrapper.get());
  return call.finish(status) == 0;
}

at::Tensor DtypeCast(const at::Tensor& src, at::ScalarType dtype) {
  if (!src.defined()) {
    return at::Tensor();
  }
  if (!src.is_privateuseone()) {
    return at::Tensor();
  }
  if (src.scalar_type() == dtype) {
    return at::Tensor();
  }
  const bool index_to_float = src.scalar_type() == at::kLong && dtype == at::kFloat;
  const bool bool_to_index = src.scalar_type() == at::kBool && dtype == at::kLong;
  if (!index_to_float && !bool_to_index &&
      (!KunlunxinCopyDtype(src.scalar_type()) || !KunlunxinCopyDtype(dtype))) {
    return at::Tensor();
  }

  at::Tensor src_contig = src.is_contiguous() ? src : src.contiguous();

  // The device is bound before the destination exists. at::empty resolves the
  // device from the current one, so allocating first would put the result on
  // whichever card happened to be selected.
  KunlunxinCopyCall call(src_contig);
  at::Tensor out =
      at::empty(src_contig.sizes(), src_contig.options().dtype(dtype));
  if (src_contig.numel() == 0) {
    return out;
  }

  xpytorch::xpu::api::Context* const context = GetKunlunxinContext(out);
  XdnnTensorWrapper src_wrapper(src_contig);
  XdnnTensorWrapper out_wrapper(out);
  // `cast` takes no dtype argument: the destination descriptor's declared type
  // *is* the target, which is why `out` was allocated at `dtype` above.
  const int status =
      xdnn_pytorch::cast(context, src_wrapper.get(), out_wrapper.get());
  if (call.finish(status) != 0) {
    return at::Tensor();
  }
  return out;
}

} // namespace at::native::flagos::kunlunxin

#endif // USE_KUNLUNXIN && FLAGOS_KUNLUNXIN_KERNEL
