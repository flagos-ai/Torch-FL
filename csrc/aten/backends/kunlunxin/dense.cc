// Copyright (c) 2026, BAAI. All rights reserved.

#include "../../generated/ops.h"
#include "runtime/accelerator/kunlunxin/xpu_stream.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/tensor.h>
#include <c10/core/DeviceGuard.h>

namespace at::native::flagos {
namespace {

// XPU Clang records the asynchronous launch status in this thread-local.
extern "C" __thread int g_xpu_launch_error;
using SumLauncher = void(const double *, void *, long long, const int64_t *,
                         int, XPUStream);
extern "C" {
SumLauncher klx_sum_double;
SumLauncher klx_sum_float;
SumLauncher klx_sum_half;
SumLauncher klx_sum_bfloat16;
SumLauncher klx_sum_long;
SumLauncher klx_sum_int;
SumLauncher klx_sum_short;
SumLauncher klx_sum_char;
SumLauncher klx_sum_byte;
SumLauncher klx_sum_bool;
}

SumLauncher *sum_launcher(ScalarType dtype) {
  switch (dtype) {
  case kDouble:
    return klx_sum_double;
  case kFloat:
    return klx_sum_float;
  case kHalf:
    return klx_sum_half;
  case kBFloat16:
    return klx_sum_bfloat16;
  case kLong:
    return klx_sum_long;
  case kInt:
    return klx_sum_int;
  case kShort:
    return klx_sum_short;
  case kChar:
    return klx_sum_char;
  case kByte:
    return klx_sum_byte;
  case kBool:
    return klx_sum_bool;
  default:
    TORCH_CHECK(false, "Unsupported Kunlunxin sum output dtype: ", dtype);
  }
}

Tensor XpuSum(const Tensor &self, std::optional<ScalarType> dtype) {
  const c10::DeviceGuard guard(self.device());
  TORCH_CHECK(self.scalar_type() == kDouble, "Native XPU sum expects float64");
  const auto out_dtype = dtype.value_or(kDouble);
  auto result = at::empty({}, self.options().dtype(out_dtype));
  // Dense transposes can reduce in storage order. Slices and expanded views
  // need the original sizes and strides to find each logical element.
  Tensor layout;
  if (self.numel() && !self.is_non_overlapping_and_dense()) {
    auto geometry = self.sizes().vec();
    geometry.insert(geometry.end(), self.strides().begin(),
                    self.strides().end());
    layout = at::tensor(geometry, at::dtype(kLong)).to(self.device());
  }
  sum_launcher(out_dtype)(
      self.const_data_ptr<double>(), result.data_ptr(), self.numel(),
      layout.defined() ? layout.const_data_ptr<int64_t>() : nullptr,
      layout.defined() ? self.dim() : 0, kunlunxin::GetCurrentXpuStream());
  TORCH_CHECK(!g_xpu_launch_error,
              "XPU sum launch failed: ", g_xpu_launch_error);
  return result;
}

extern "C" void klx_ldl(const void *, long long, long long, void *, int *,
                        int *, int, bool, XPUStream);
extern "C" void klx_eig(const void *, long long, long long, void *, double *,
                        int *, int, bool, XPUStream);

// Decode only batch coordinates on the host. The device kernel follows the
// matrix strides directly, including transposed and broadcast inputs.
int64_t batch_offset(const Tensor &a, int64_t batch, int64_t trailing) {
  int64_t offset = 0;
  for (int64_t d = a.dim() - trailing - 1; d >= 0; --d) {
    offset += batch % a.size(d) * a.stride(d);
    batch /= a.size(d);
  }
  return offset;
}

const void *matrix_data(const Tensor &a, int64_t batch) {
  return static_cast<const char *>(a.const_data_ptr()) +
         batch_offset(a, batch, 2) * a.element_size();
}

int matrix_order(const Tensor &a) {
  TORCH_CHECK(a.dim() >= 2 && a.size(-2) == a.size(-1),
              "Expected batches of square matrices, got ", a.sizes());
  TORCH_CHECK(a.scalar_type() == kFloat || a.scalar_type() == kDouble,
              "Kunlunxin dense solvers require real float32 or float64 input");
  TORCH_CHECK(a.size(-1) <= 46340, "Matrix exceeds 32-bit XPU indexing");
  return static_cast<int>(a.size(-1));
}

void check_info(const Tensor &info, const char *op) {
  // Only read the solver status. No input or numerical result leaves the XPU.
  auto status = info.cpu();
  auto codes = status.const_data_ptr<int>();
  for (int64_t i = 0; i < status.numel(); ++i) {
    TORCH_CHECK(codes[i] >= 0, op, ": input contains inf or NaN");
    TORCH_CHECK(!codes[i], op, ": failed for batch ", i, " (info=", codes[i],
                ")");
  }
}

Tensor eigvals(const Tensor &a) {
  const c10::DeviceGuard guard(a.device());
  const int n = matrix_order(a);
  auto output =
      at::empty(a.sizes().slice(0, a.dim() - 1),
                a.options().dtype(c10::toComplexType(a.scalar_type())));
  if (!a.numel())
    return output;
  auto info =
      at::empty(a.sizes().slice(0, a.dim() - 2), a.options().dtype(kInt));
  auto work = at::empty({n <= 32 ? 0 : n * n}, a.options().dtype(kDouble));
  auto stream = kunlunxin::GetCurrentXpuStream();
  for (int64_t i = 0; i < info.numel(); ++i) {
    klx_eig(matrix_data(a, i), a.stride(-2), a.stride(-1),
            static_cast<char *>(output.data_ptr()) +
                i * n * output.element_size(),
            work.data_ptr<double>(), info.data_ptr<int>() + i, n,
            a.scalar_type() == kDouble, stream);
    TORCH_CHECK(!g_xpu_launch_error,
                "XPU eigvals launch failed: ", g_xpu_launch_error);
  }
  check_info(info, "linalg.eigvals");
  return output;
}

std::tuple<Tensor, Tensor, Tensor>
XpuLdlFactorEx(const Tensor &a, bool /*hermitian*/, bool check_errors) {
  const c10::DeviceGuard guard(a.device());
  const int n = matrix_order(a);
  auto factors = at::empty(a.sizes(), a.options());
  auto pivots =
      at::empty(a.sizes().slice(0, a.dim() - 1), a.options().dtype(kInt));
  auto info =
      at::empty(a.sizes().slice(0, a.dim() - 2), a.options().dtype(kInt));
  auto stream = kunlunxin::GetCurrentXpuStream();
  if (n == 0)
    info.zero_();
  for (int64_t i = 0; n && i < info.numel(); ++i) {
    klx_ldl(matrix_data(a, i), a.stride(-2), a.stride(-1),
            static_cast<char *>(factors.data_ptr()) +
                i * n * n * a.element_size(),
            pivots.data_ptr<int>() + i * n, info.data_ptr<int>() + i, n,
            a.scalar_type() == kDouble, stream);
    TORCH_CHECK(!g_xpu_launch_error,
                "XPU LDL launch failed: ", g_xpu_launch_error);
  }
  if (check_errors)
    check_info(info, "linalg.ldl_factor_ex");
  return {factors, pivots, info};
}
extern "C" void klx_erfinv(double *, long long, long long, XPUStream);

Tensor &XpuErfinvInplace(Tensor &self) {
  const c10::DeviceGuard guard(self.device());
  TORCH_CHECK(self.scalar_type() == kDouble,
              "Native XPU erfinv_ expects float64");
  if (!self.numel())
    return self;
  at::assert_no_internal_overlap(self);
  const bool flat = self.is_contiguous();
  const auto count = flat ? self.numel() : self.size(-1);
  const auto stride = flat ? 1 : self.stride(-1);
  auto stream = kunlunxin::GetCurrentXpuStream();
  for (int64_t i = 0; i < self.numel() / count; ++i) {
    klx_erfinv(self.data_ptr<double>() + (flat ? 0 : batch_offset(self, i, 1)),
               stride, count, stream);
    TORCH_CHECK(!g_xpu_launch_error,
                "XPU erfinv_ launch failed: ", g_xpu_launch_error);
  }
  return self;
}
} // namespace

REGISTER_IMPL_TO_DISPATCHER(SumFn, sum_dispatcher, Backend::kKunlunxin, XpuSum)
REGISTER_IMPL_TO_DISPATCHER(ErfinvInplaceFn, erfinv_inplace_dispatcher,
                            Backend::kKunlunxin, XpuErfinvInplace)
REGISTER_IMPL_TO_DISPATCHER(PrivLinalgEigvalsFn, priv_linalg_eigvals_dispatcher,
                            Backend::kKunlunxin, eigvals)
REGISTER_IMPL_TO_DISPATCHER(LinalgLdlFactorExFn,
                            linalg_ldl_factor_ex_dispatcher,
                            Backend::kKunlunxin, XpuLdlFactorEx)
} // namespace at::native::flagos
