// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/MemoryOverlap.h>
#include <ATen/native/LinearAlgebraUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_linalg_check_errors_native.h>
#include <ATen/ops/_linalg_solve_ex_meta.h>
#include <hipsolver/hipsolver.h>
#include <torch/library.h>

#include <dlfcn.h>

#include <array>
#include <limits>
#include <map>
#include <string>
#include <tuple>

#include "precision_runtime.h"

namespace at::native::flagos::vendor {
namespace {

void* SolverLibrary() {
  static void* library = [] {
    auto* handle = dlopen("libhipsolver.so.0", RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(handle, "Hygon linalg.solve requires libhipsolver.so.0: ", dlerror());
    return handle;
  }();
  return library;
}

template <class Function>
Function SolverSymbol(const std::string& name) {
  auto function = reinterpret_cast<Function>(dlsym(SolverLibrary(), name.c_str()));
  TORCH_CHECK(function, "hipSOLVER does not export ", name);
  return function;
}

void CheckSolver(hipsolverStatus_t status, const char* operation) {
  TORCH_CHECK(status == HIPSOLVER_STATUS_SUCCESS,
              "hipSOLVER ", operation, " failed with status ", static_cast<int>(status));
}

struct SolverHandle {
  const decltype(&hipsolverDnDestroy) destroy =
      SolverSymbol<decltype(&hipsolverDnDestroy)>("hipsolverDnDestroy");
  hipsolverHandle_t handle{};

  SolverHandle() {
    static const auto create = SolverSymbol<decltype(&hipsolverDnCreate)>("hipsolverDnCreate");
    CheckSolver(create(&handle), "create");
  }
  ~SolverHandle() { destroy(handle); }
  SolverHandle(const SolverHandle&) = delete;
  SolverHandle& operator=(const SolverHandle&) = delete;
};

struct SolveMetadata : at::meta::structured__linalg_solve_ex {
  std::array<at::Tensor, 4> outputs;

  const at::Tensor& maybe_get_output(int64_t index) override { return outputs[index]; }

  void set_output_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides,
                          at::TensorOptions options, at::DimnameList) override {
    outputs[index] = strides.empty() ? at::empty(sizes, options)
                                    : at::empty_strided(sizes, strides, options);
  }

  void set_output_raw_strided(int64_t index, at::IntArrayRef sizes, at::IntArrayRef strides,
                              at::TensorOptions options, at::DimnameList names) override {
    set_output_strided(index, sizes, strides, options, names);
  }
};

template <class Scalar>
void RunSolve(hipsolverHandle_t handle, char prefix, at::Tensor& lu, at::Tensor& pivots,
              at::Tensor& info, at::Tensor& rhs, bool left, bool check_errors) {
  using BufferSize = hipsolverStatus_t (*)(hipsolverHandle_t, int, int, Scalar*, int, int*);
  using Factor = hipsolverStatus_t (*)(hipsolverHandle_t, int, int, Scalar*, int, Scalar*,
                                       int*, int*);
  using Solve = hipsolverStatus_t (*)(hipsolverHandle_t, hipblasOperation_t, int, int,
                                      const Scalar*, int, const int*, Scalar*, int, int*);
  static const auto base = std::string("hipsolverDn") + prefix;
  static const auto buffer_size = SolverSymbol<BufferSize>(base + "getrf_bufferSize");
  static const auto factor = SolverSymbol<Factor>(base + "getrf");
  static const auto solve = SolverSymbol<Solve>(base + "getrs");
  TORCH_CHECK(lu.size(-1) <= std::numeric_limits<int>::max() &&
                  rhs.size(-1) <= std::numeric_limits<int>::max(),
              "linalg.solve dimensions exceed the hipSOLVER integer range");
  const auto n = static_cast<int>(lu.size(-1));
  const auto nrhs = static_cast<int>(rhs.size(-1));
  const auto matrix_size = static_cast<int64_t>(n) * n;
  if (lu.numel() != 0) {
    auto* factors = reinterpret_cast<Scalar*>(lu.mutable_data_ptr());
    auto* pivot_data = pivots.mutable_data_ptr<int>();
    auto* info_data = info.mutable_data_ptr<int>();
    int work_size = 0;
    CheckSolver(buffer_size(handle, n, n, factors, n, &work_size), "getrf_bufferSize");
    auto work = at::empty({work_size}, lu.options());
    for (int64_t batch = 0; batch < info.numel(); ++batch) {
      CheckSolver(factor(handle, n, n, factors + batch * matrix_size, n,
                         reinterpret_cast<Scalar*>(work.mutable_data_ptr()),
                         pivot_data + batch * n, info_data + batch), "getrf");
    }
  } else {
    info.zero_();
  }
  if (check_errors) at::native::_linalg_check_errors(info, "torch.linalg.solve_ex", lu.dim() == 2);
  if (rhs.numel() == 0) return;

  const auto rhs_size = static_cast<int64_t>(n) * nrhs;
  const auto batch_count = rhs.numel() / rhs_size;
  auto batch_lu = lu;
  auto batch_pivots = pivots;
  if (batch_count != info.numel()) {
    // The factorization and its status use the original coefficient batch.
    // Only the solve needs one copy of the factors for each broadcast RHS.
    auto shape = rhs.sizes().vec();
    shape.back() = n;
    batch_lu = lu.expand(shape).mT().contiguous().mT();
    shape.pop_back();
    batch_pivots = pivots.expand(shape).contiguous();
  }
  auto solve_info = at::empty({}, info.options());
  const auto* factors = reinterpret_cast<const Scalar*>(batch_lu.const_data_ptr());
  const auto* index = batch_pivots.const_data_ptr<int>();
  auto* solutions = reinterpret_cast<Scalar*>(rhs.mutable_data_ptr());
  const auto trans = left ? HIPBLAS_OP_N : HIPBLAS_OP_T;
  for (int64_t batch = 0; batch < batch_count; ++batch) {
    CheckSolver(solve(handle, trans, n, nrhs, factors + batch * matrix_size, n,
                      index + batch * n, solutions + batch * rhs_size, n,
                      solve_info.mutable_data_ptr<int>()), "getrs");
  }
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&> HygonSolveOut(
    const at::Tensor& a, const at::Tensor& b, bool left, bool check_errors,
    at::Tensor& result, at::Tensor& lu, at::Tensor& pivots, at::Tensor& info) {
  TORCH_CHECK(a.device() == b.device(), "linalg.solve inputs must share a device");
  SolveMetadata metadata;
  metadata.meta(a, b, left, check_errors);
  auto& [x, factors, indices, status] = metadata.outputs;
  std::array<at::Tensor*, 4> outputs{&result, &lu, &pivots, &info};
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& expected = metadata.outputs[i];
    const auto& out = *outputs[i];
    TORCH_CHECK(out.device() == expected.device() && out.scalar_type() == expected.scalar_type(),
                "linalg.solve output must match the expected dtype and device");
    at::assert_no_internal_overlap(out);
  }

  const auto vector = at::native::linalg_solve_is_vector_rhs(a, b);
  auto result_view = vector ? x.unsqueeze(-1) : (left ? x : x.mT());
  // hipSOLVER reads a separate column-major matrix for every batch item.
  auto rhs = result_view.mT().is_contiguous() ? result_view : at::empty_strided(
      result_view.sizes(), at::native::batched_matrix_contiguous_strides(result_view.sizes(), true),
      result_view.options());
  rhs.copy_(vector ? b.unsqueeze(-1) : (left ? b : b.mT()));
  factors.copy_(a);

  const auto device = VendorDevice(a);
  const VendorScope scope(device);
  static thread_local std::map<c10::DeviceIndex, SolverHandle> handles;
  const auto handle = handles.try_emplace(device).first->second.handle;
  static const auto set_stream =
      SolverSymbol<decltype(&hipsolverDnSetStream)>("hipsolverDnSetStream");
  CheckSolver(set_stream(handle, VendorStream(device).stream()), "set stream");
  switch (a.scalar_type()) {
    case at::kFloat: RunSolve<float>(handle, 'S', factors, indices, status, rhs, left, check_errors); break;
    case at::kDouble: RunSolve<double>(handle, 'D', factors, indices, status, rhs, left, check_errors); break;
    case at::kComplexFloat: RunSolve<hipFloatComplex>(handle, 'C', factors, indices, status, rhs, left, check_errors); break;
    case at::kComplexDouble: RunSolve<hipDoubleComplex>(handle, 'Z', factors, indices, status, rhs, left, check_errors); break;
    default: TORCH_CHECK(false, "linalg.solve does not support ", a.scalar_type());
  }
  if (!rhs.is_same(result_view)) result_view.copy_(rhs);
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto& out = *outputs[i];
    const auto& value = metadata.outputs[i];
    at::native::resize_output(out, value.sizes());
    out.copy_(value);
  }
  return std::tie(result, lu, pivots, info);
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("_linalg_solve_ex.result", HygonSolveOut);
}

}  // namespace at::native::flagos::vendor
