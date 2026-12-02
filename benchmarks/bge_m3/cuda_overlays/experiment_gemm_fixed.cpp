// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <memory>
#include <ATen/ATen.h>
#include <ATen/BlasBackend.h>
#include <ATen/native/cuda/cuBlasCommonArgs.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <flagos.h>

namespace {
using at::Tensor;

void check(cublasStatus_t status) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS failed: ", static_cast<int>(status));
}

template <typename Handle, typename Create, typename Destroy, typename... Args>
auto descriptor(Create create, Destroy destroy, Args... args) {
  Handle result = nullptr;
  check(create(&result, args...));
  return std::unique_ptr<std::remove_pointer_t<Handle>, Destroy>(result, destroy);
}

struct Blas {
  Blas(const Tensor& example, cudaStream_t stream)
      : workspace(at::empty({4096 * 8 * 1024}, example.options().dtype(at::kByte))),
        lt_workspace(at::empty({1024 * 1024}, example.options().dtype(at::kByte))) {
    check(cublasCreate(&classic));
    check(cublasLtCreate(&lt));
    check(cublasSetStream(classic, stream));
    check(cublasSetWorkspace(classic, workspace.data_ptr(), workspace.numel()));
  }

  ~Blas() {
    cublasDestroy(classic);
    cublasLtDestroy(lt);
  }

  Tensor workspace;
  Tensor lt_workspace;
  cublasHandle_t classic = nullptr;
  cublasLtHandle_t lt = nullptr;
};

uint32_t alignment(const void* ptr) {
  uint32_t result = 256;
  while (reinterpret_cast<uintptr_t>(ptr) % result != 0) result /= 2;
  return result;
}

bool fused_bias(const at::native::cublasCommonArgs& args, const Tensor& bias, float alpha,
                Blas& handle, cudaStream_t stream) {
  const auto layout = [](bool trans, int64_t rows, int64_t cols, int64_t leading) {
    return descriptor<cublasLtMatrixLayout_t>(
        cublasLtMatrixLayoutCreate, cublasLtMatrixLayoutDestroy, CUDA_R_32F,
        trans ? cols : rows, trans ? rows : cols, leading);
  };
  auto op = descriptor<cublasLtMatmulDesc_t>(
      cublasLtMatmulDescCreate, cublasLtMatmulDescDestroy, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  auto pref = descriptor<cublasLtMatmulPreference_t>(
      cublasLtMatmulPreferenceCreate, cublasLtMatmulPreferenceDestroy);
  const auto set = [&](cublasLtMatmulDescAttributes_t attr, const auto& v) {
    check(cublasLtMatmulDescSetAttribute(op.get(), attr, &v, sizeof(v)));
  };
  const auto prefer = [&](cublasLtMatmulPreferenceAttributes_t attr, const auto& v) {
    check(cublasLtMatmulPreferenceSetAttribute(pref.get(), attr, &v, sizeof(v)));
  };

  const auto tr_a = args.transa == 't' ? CUBLAS_OP_T : CUBLAS_OP_N;
  const auto tr_b = args.transb == 't' ? CUBLAS_OP_T : CUBLAS_OP_N;
  const auto* a = args.mata->const_data_ptr<float>();
  const auto* b = args.matb->const_data_ptr<float>();
  const auto* bias_data = bias.const_data_ptr<float>();
  auto* c = args.result->data_ptr<float>();
  const auto a_layout = layout(tr_a == CUBLAS_OP_T, args.m, args.k, args.lda);
  const auto b_layout = layout(tr_b == CUBLAS_OP_T, args.k, args.n, args.ldb);
  const auto c_layout = layout(false, args.m, args.n, args.result_ld);
  set(CUBLASLT_MATMUL_DESC_TRANSA, tr_a);
  set(CUBLASLT_MATMUL_DESC_TRANSB, tr_b);
  set(CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_EPILOGUE_BIAS);
  set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias_data);
  const size_t bytes = handle.lt_workspace.numel();
  prefer(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, bytes);
  prefer(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, alignment(a));
  prefer(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, alignment(b));
  prefer(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, alignment(c));
  prefer(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, alignment(bias_data));
  cublasLtMatmulHeuristicResult_t heuristic{};
  int count = 0;
  check(cublasLtMatmulAlgoGetHeuristic(handle.lt, op.get(), a_layout.get(), b_layout.get(),
                                     c_layout.get(), c_layout.get(), pref.get(), 1, &heuristic, &count));
  if (!count) return false;
  constexpr float beta = 0;
  return cublasLtMatmul(handle.lt, op.get(), &alpha, a, a_layout.get(), b, b_layout.get(),
                        &beta, c, c_layout.get(), c, c_layout.get(), &heuristic.algo,
                        handle.lt_workspace.data_ptr(), bytes, stream) == CUBLAS_STATUS_SUCCESS;
}


Blas& get_blas(const Tensor& example, cudaStream_t stream) {
  thread_local std::map<std::pair<int, uintptr_t>, Blas> handles;
  return handles.try_emplace(
      std::make_pair(example.device().index(), reinterpret_cast<uintptr_t>(stream)),
      example, stream).first->second;
}

struct BatchOperand {
  Tensor tensor;
  cublasOperation_t transpose;
  int64_t leading;
};

BatchOperand batch_operand(const Tensor& tensor, int64_t rows, int64_t cols,
                           bool transpose_result) {
  const int fast = transpose_result ? 2 : 1;
  const int slow = transpose_result ? 1 : 2;
  if (tensor.stride(fast) == 1 && tensor.stride(slow) >= std::max<int64_t>(1, rows)) {
    return {tensor, CUBLAS_OP_N, tensor.stride(slow)};
  }
  if (tensor.stride(slow) == 1 && tensor.stride(fast) >= std::max<int64_t>(1, cols)) {
    return {tensor, CUBLAS_OP_T, tensor.stride(fast)};
  }
  auto packed = tensor.is_contiguous() && tensor.stride(1) && tensor.stride(2)
      ? tensor : tensor.clone(at::MemoryFormat::Contiguous);
  return {packed, transpose_result ? CUBLAS_OP_N : CUBLAS_OP_T, packed.stride(1)};
}


int64_t leading_a(cublasOperation_t trans, int64_t m, int64_t k, int64_t ld) {
  return trans == CUBLAS_OP_T ? (m <= 1 ? std::max<int64_t>(k,1) : ld)
                              : (k <= 1 ? std::max<int64_t>(m,1) : ld);
}

int64_t leading_b(cublasOperation_t trans, int64_t n, int64_t k, int64_t ld) {
  return trans == CUBLAS_OP_T ? (k <= 1 ? std::max<int64_t>(n,1) : ld)
                              : (n <= 1 ? std::max<int64_t>(k,1) : ld);
}

Tensor batched_gemm(const Tensor& bias, const Tensor& left, const Tensor& right,
                    float beta, float alpha) {
  const c10::DeviceGuard guard(left.device());
  TORCH_CHECK(left.scalar_type() == at::kFloat && right.scalar_type() == at::kFloat,
              "experimental batched GEMM requires FP32");
  const auto m = right.size(2);
  const auto n = left.size(1);
  const auto k = left.size(2);
  const auto batches = left.size(0);
  auto result = at::empty({batches, n, m}, left.options());
  if (!result.numel()) return result;
  if (beta != 0) result.copy_(bias.expand_as(result));
  if (!k) return beta == 0 ? result.zero_() : result.mul_(beta);

  const bool transpose = m != 1;
  const auto gemm_m = transpose ? m : n;
  const auto gemm_n = transpose ? n : m;
  const auto a = transpose ? batch_operand(right, m, k, true)
                           : batch_operand(left, n, k, false);
  const auto b = transpose ? batch_operand(left, k, n, true)
                           : batch_operand(right, k, m, false);
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  auto& handle = get_blas(left, stream);
  if (batches == 1) {
    check(cublasSgemm(handle.classic, a.transpose, b.transpose, gemm_m, gemm_n, k,
                      &alpha, a.tensor.const_data_ptr<float>(), leading_a(a.transpose, gemm_m, k, a.leading),
                      b.tensor.const_data_ptr<float>(), leading_b(b.transpose, gemm_n, k, b.leading),
                      &beta, result.data_ptr<float>(), gemm_m));
  } else {
    check(cublasSgemmStridedBatched(handle.classic, a.transpose, b.transpose, gemm_m, gemm_n, k,
                      &alpha, a.tensor.const_data_ptr<float>(), leading_a(a.transpose, gemm_m, k, a.leading), a.tensor.stride(0),
                      b.tensor.const_data_ptr<float>(), leading_b(b.transpose, gemm_n, k, b.leading), b.tensor.stride(0),
                      &beta, result.data_ptr<float>(), gemm_m, result.stride(0), batches));
  }
  return result;
}

Tensor bmm(const Tensor& left, const Tensor& right) {
  return batched_gemm(Tensor{}, left, right, 0, 1);
}

Tensor baddbmm(const Tensor& bias, const Tensor& left, const Tensor& right,
                 const at::Scalar& beta, const at::Scalar& alpha) {
  return batched_gemm(bias, left, right, beta.toFloat(), alpha.toFloat());
}

Tensor gemm(const Tensor& bias, const Tensor& left, const Tensor& right, float beta, float alpha) {
  const c10::DeviceGuard guard(left.device());
  TORCH_CHECK(left.scalar_type() == at::kFloat && right.scalar_type() == at::kFloat,
              "experimental GEMM requires FP32");
  auto result = at::empty({left.size(0), right.size(1)}, left.options());
  auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(left.device().index()));
  auto& handle = get_blas(left, stream);
  const at::native::cublasCommonArgs args(left, right, result);
  if (bias.defined() && bias.dim() == 1 && bias.is_contiguous() && beta == 1 &&
      args.m > 1 && args.n > 1 && args.k > 1 && fused_bias(args, bias, alpha, handle, stream)) {
    return result;
  }
  if (beta != 0) result.copy_(bias.expand_as(result));
  if (!result.numel()) return result;
  if (!left.size(1)) return beta == 0 ? result.zero_() : result.mul_(beta);
  const auto tr_a = args.transa == 't' ? CUBLAS_OP_T : CUBLAS_OP_N;
  const auto tr_b = args.transb == 't' ? CUBLAS_OP_T : CUBLAS_OP_N;
  check(cublasSgemm(handle.classic, tr_a, tr_b, args.m, args.n, args.k, &alpha,
                    args.mata->const_data_ptr<float>(), leading_a(tr_a, args.m, args.k, args.lda),
                    args.matb->const_data_ptr<float>(), leading_b(tr_b, args.n, args.k, args.ldb),
                    &beta, args.result->data_ptr<float>(), args.n <= 1 ? std::max<int64_t>(args.m,1) : args.result_ld));
  return result;
}

Tensor addmm(const Tensor& bias, const Tensor& left, const Tensor& right,
             const at::Scalar& beta, const at::Scalar& alpha) {
  return gemm(bias, left, right, beta.toFloat(), alpha.toFloat());
}

Tensor mm(const Tensor& left, const Tensor& right) {
  return gemm(Tensor{}, left, right, 0, 1);
}
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("addmm", TORCH_FN(addmm));
  m.impl("mm", TORCH_FN(mm));
  m.impl("bmm", TORCH_FN(bmm));
  m.impl("baddbmm", TORCH_FN(baddbmm));
}
