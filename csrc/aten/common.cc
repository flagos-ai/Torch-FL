// Copyright (c) 2026, BAAI. All rights reserved.

#include "common.h"

#include <ATen/Context.h>
#include <ATen/OpMathType.h>
#include <ATen/ExpandUtils.h>
#include <ATen/native/ReduceOpsUtils.h>
#include <ATen/native/layer_norm.h>
#include <ATen/ops/_conj_native.h>
#include <ATen/ops/_neg_view_native.h>
#include <ATen/ops/select_native.h>
#include <ATen/ops/view_as_real_native.h>
#include <flagos_env.h>

#include <algorithm>
#if defined(FLAGOS_HAS_MCBLAS)
#include "backends/flagos/metax_native_precision.h"
#include <ATen/MemoryOverlap.h>
#include <ATen/native/Resize.h>
#endif

#if defined(USE_ASCEND)
#include <runtime/allocator/acl_graph_allocations.h>
#endif

#include <atomic>
#include <cstring>
#include <limits>

namespace at::native::flagos {

namespace {
std::atomic<bool> strict_host_routes{false};
} // namespace

bool FlagGemsRejectsDtype(at::ScalarType dtype) {
#if defined(FLAGOS_ACCEL_METAX)
  // Triton's MetaX backend cannot lower complex pointers. FlagGems kernels
  // therefore fail before launch for every complex-valued op measured here
  // (the first FlagQuantum failure is flip):
  //
  //   KeyError: 'complex64'
  //
  // MetaX is CUDA ABI compatible, and boxing the same calls into the vendor
  // torch kernels preserves both the complex dtype and device residency.
  return dtype == at::kComplexFloat || dtype == at::kComplexDouble;
#elif defined(FLAGOS_ACCEL_DCU)
  // Same gap, same shape as MetaX, and measured separately in the shipped DCU
  // environment (torch 2.10.0+dtk2604, HIP 6.3.26113, DTK, `backends_hygon.conf`,
  // boxing ON). The released wheel predates this change, so it reproduces the
  // two defects below; the fix was measured on a libtorch_fl.so rebuilt from
  // this source and copied into that same environment.
  //
  // Without this arm a complex factory never failed loudly: it silently lost
  // its dtype before FlagGems was reached, because the wheel's dtype converter
  // had no complex arm (issue #540). The visible result was
  //
  //   torch.zeros(4, dtype=torch.complex64, device="flagos:0").dtype
  //   # -> torch.float32
  //
  // FlagGems' HCU Triton backend has no complex pointer type either, so simply
  // preserving the dtype in the converter is not enough -- the call must leave
  // the FlagGems route. With this escape the complex call reroutes to the DCU
  // CUDA boxing kernels, measured on the rebuilt build (FLAGOS_LOG=dispatch,
  // and values checked against the CPU reference):
  //
  //   zeros  -> cuda   complex64/128 preserved (was silent float32)
  //   ones   -> cuda   complex64/128 preserved (was silent float32)
  //   randn  -> cuda   complex64/128 preserved (was silent float32)
  //   abs    -> cuda   correct real result    (was KeyError: 'complex64')
  //   fill_  -> cuda   correct               (composed through the same escape)
  //
  // the last one because OnesKernelCuda and ZeroKernelCuda are compositional
  // (`at::empty(...).fill_(1)` / `.zero_()`), and the inner in-place call is
  // itself diverted -- `fill_` and `zero_` are registered on the FlagGems
  // route and the DCU codegen has a kBoxing kernel for each. The escape is
  // dtype-scoped, so the same op over float is untouched: measured
  // `ones(float32)` still logs `ones -> flagos_python`.
  //
  // ResolveFn returns the FlagGems route unchanged when no vendor kernel
  // exists, so an op outside this intersection keeps its own outcome (loud
  // failure) rather than changing route.
  return dtype == at::kComplexFloat || dtype == at::kComplexDouble;
#elif defined(USE_ILUVATAR)
  // FlagGems' complex elementwise path is wrong here: `add` returns zeros for
  // complex128, and `div` raises for complex64 (flag_gems/ops/add.py decomposes
  // both operands with `view_as_real` and then runs its own kernel). The
  // in-place spellings are handled by the conf, which routes them straight to
  // the native kernels; the out-of-place `add.Tensor`/`add.Scalar` are routed
  // to FlagGems because that is what the platform's callers need -- 545 calls
  // per forward of issue #667's model, measured 2757.9 -> 2369.4 ms when the
  // route moved -- so their complex operands have to leave the route at run
  // time instead.
  //
  // ResolveFn returns the FlagGems route unchanged when the dispatcher has no
  // kIluvatar slot, which today is every op except the add pair: register.cc's
  // USE_ILUVATAR arm publishes an out-of-place host round trip for exactly
  // those two. Nothing else changes route.
  return c10::isComplexType(dtype);
#elif defined(USE_ASCEND)
  // FlagTree cannot instantiate general complex kernels. The generated
  // native route decomposes supported complex operations into real kernels.
  return dtype == at::kDouble || c10::isComplexType(dtype);
#elif defined(USE_GCU)
  // See the declaration in common.h for the measurement. int64 is the dtype
  // that matters: it fails inside the compiler for every flag_gems pointwise
  // kernel that takes one, and for remainder.Tensor it does not fail at all --
  // it returns int32. float64 fails the same way but is deliberately left
  // alone, because one FlagGems float64 route in the same seven-op
  // intersection (remainder.Tensor) is correct today.
  return dtype == at::kLong;
#else
  // No vendor route is known to be dtype-limited in this way. MUSA's
  // FlagGems gaps are per-op (a Python-float operand against a bf16 tensor)
  // and are already recorded in NATIVE_TRITON_GAPS, so they are not reached
  // from here.
  (void)dtype;
  return false;
#endif
}

bool FlagGemsRejectsOpDtype(const char* op_name, at::ScalarType dtype) {
  if (FlagGemsRejectsDtype(dtype)) return true;
#if defined(USE_ASCEND)
  // The intersection this table exists for: a FlagGems kernel that does not
  // guard the element type it code-generates, for a dtype the reference
  // implementation of that op rejects outright. See the declaration in
  // common.h for why neither a conf entry nor the dtype-wide predicate can
  // state it.
  //
  // `neg` over bool. flag_gems/ops/neg.py is a bare pointwise `-x`, so a bool
  // operand is code-generated like any other element type and lowers to
  // `hivm.hir.vadd` over `i1`, which BiShengIR refuses to verify:
  //
  //   MLIRCompilationError: 'hivm.hir.vadd' op failed to verify that operand
  //   at idx 0 and 1 should have element type 16-bit signless integer or
  //   32-bit signless integer or 16-bit float or 32-bit float or 64-bit
  //   signless integer
  //
  // (Ascend910, CANN 9.0.0, FlagTree 0.6.2a1+ascend3.5.) Reached through the
  // vendor slot instead, the aclnn kernel falls back to at::neg on a CPU copy
  // for a dtype IsUnaryDtypeSupported does not cover -- which is where the
  // reference behaviour
  //
  //   RuntimeError: Negation, the `-` operator, on a bool tensor is not
  //   supported. If you are trying to invert a mask, use the `~` or
  //   `logical_not()` operator instead.
  //
  // is raised. tests/integration/test_dtype_coverage.py pins that contract.
  //
  // `neg_` is deliberately absent: its vendor template (T_INPLACE_UNARY) has
  // no dtype guard at all, so routing bool there reaches aclnnInplaceNeg and
  // fails with "aclnnInplaceNegGetWorkspaceSize failed, ret=161002" rather
  // than with the reference message. That is a separate defect in the
  // in-place codegen and is left visible rather than papered over here.
  //
  // `mm` and `mm.out` over the integral dtypes are the second entry, and the
  // only one where the op stays on the FlagGems route while part of its dtype
  // set leaves it. The FlagGems matmul kernel builds its tl.dot from the
  // operand element type, and the Ascend dot intrinsic takes floating point
  // only, so int64/int32/int16/uint8 operands die inside the compiler:
  //
  //   triton.compiler.errors.CompilationError: at 56:15:
  //     acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
  //   AssertionError('Unsupported lhs dtype int64')
  //
  // (Ascend910C, CANN 9.0.0, shipped backends_ascend.conf.) int8 is the
  // exception and is left alone: tl.dot accepts it and the FlagGems route is
  // correct for it. The aclnn kernel behind the vendor slot serves all four --
  // integer matmul is exact there, so this is not a precision trade. Measured
  // on the same conf: int64/int32/int16/uint8 `mm` on the vendor route agree
  // with the CPU reference exactly.
  //
  // A route cannot state this split, which is why the table has to. `mm` was
  // moved off the vendor route because the aclnn cube path downcasts fp32 to
  // HF32 across the whole float family -- 4.7e-3 against a CPU reference, where
  // tests/integration/runtime asserts 1e-3 and the FlagGems kernel answers
  // 8.6e-6 against that same reference (see NATIVE_TRITON_GAPS in
  // scripts/codegen/gen_vendor_confs.py). Leaving mm on the vendor route keeps
  // the float failure; leaving every dtype of it on FlagGems turns working
  // integral matmul into a compile error.
  struct OpDtypeGap {
    at::ScalarType dtype;
    const char* op_name;
  };
  static constexpr OpDtypeGap kGaps[] = {
      {at::kBool, "neg"},
      // The Ascend where override cannot lower an int64 select for a scalar
      // condition and a one-dimensional result (circuit basis indexing).
      {at::kLong, "where.self"},
      {at::kLong, "where.self_out"},
      // Integral matmul: the four dtypes the Ascend dot intrinsic refuses.
      // "mm.out" is its own conf key, so it needs its own entries.
      {at::kLong, "mm"},
      {at::kInt, "mm"},
      {at::kShort, "mm"},
      {at::kByte, "mm"},
      {at::kLong, "mm.out"},
      {at::kInt, "mm.out"},
      {at::kShort, "mm.out"},
      {at::kByte, "mm.out"},
  };

  for (const OpDtypeGap& gap : kGaps) {
    // dtype first, so the common path costs one enum compare per entry before
    // any strcmp -- this runs on every FlagGems dispatch.
    if (dtype == gap.dtype && std::strcmp(op_name, gap.op_name) == 0) {
      return true;
    }
  }
  return false;
#else
  // No vendor route is known to have a gap that is specific to one op and
  // dtype in this way. See the dtype-wide case above for what MUSA records
  // instead.
  (void)op_name;
  return false;
#endif
}

int64_t TritonMinDotContractExtent() {
#if defined(FLAGOS_ACCEL_METAX)
  // 16, measured. FlagTree's adaptive block size (AABS) shrinks a block that
  // is wider than the tensor -- `if bs > ts: updated_bs = next_power_of_2(ts)`
  // in triton/runtime/adjust_kernel_param.py -- so FlagGems' BLOCK_K of 32
  // becomes next_power_of_2(K) for a small K. Its `metax` arm then restores M
  // and N to >= 16 and leaves K where the shrink put it, while the `iluvatar`
  // and `sunrise` arms next to it restore all three. The dot intrinsic then
  // refuses the tile:
  //
  //   triton/spec/metax/triton/language/semantic.py: in dot
  //     assert lhs.shape[-2].value >= min_dot_size[0] and ...
  //   AssertionError: Input shapes should have M >= 1, N >= 1 and K >= 16
  //
  // Measured on a MetaX C550 (torch 2.10.0+metax3.8.1.0, flag_gems 5.4.0),
  // calling FlagGems' mm directly with a cold FLAGGEMS_CACHE_DIR:
  //
  //   (4, 4) x (4, 4)    CompilationError, the assertion above
  //   (4, 8) x (8, 4)    CompilationError, the assertion above
  //   (4, 16) x (16, 4)  OK, max_abs 4.4e-07 against a CPU fp64 reference
  //   (4, 32) x (32, 4)  OK, max_abs 1.8e-06
  //
  // The floor is 16 and not `next_power_of_2(K) < 16`: AABS only shrinks when
  // the block exceeds the extent, so a config that already carries a small
  // BLOCK_K trips the same assertion at a K the power-of-two rule would pass
  // (the thead measurement in scripts/codegen/gen_vendor_confs.py records
  // K = 4/8/8 failing while 8/8/15 passes -- which config the tuner draws
  // decides it). Padding every K below 16 costs a copy of a tensor with fewer
  // than 16 columns and removes the dependence on that draw.
  //
  // This is a shim for a vendor-wheel gap, and it has an expiry: FlagGems pads
  // K itself from 5.6, and FlagTree's metax arm should restore K the way its
  // iluvatar arm does. When either lands in the pinned cohort, delete this
  // value and the padding that reads it.
  return 16;
#else
  // No other platform that compiles a soft-lowp decode is known to impose a
  // contracted-extent floor. Hygon DCU's FlagTree arm also restores only M and
  // N, but its HIP dot intrinsic has not been measured to refuse a small K --
  // if its lane ever raises the assertion above, that is this same shim with
  // its own measurement, not a reason to widen this one on a guess.
  return 0;
#endif
}

int64_t MatmulContractDim(const at::Tensor& operand, bool is_rhs) {
  return is_rhs ? operand.size(-2) : operand.size(-1);
}

at::Tensor PadMatmulContractDim(const at::Tensor& operand, bool is_rhs,
                                int64_t target) {
  auto shape = operand.sizes().vec();
  const auto axis = is_rhs ? shape.size() - 2 : shape.size() - 1;
  const auto extent = shape[axis];
  shape[axis] = target;
  auto padded = at::empty(shape, operand.options());
  padded.zero_();
  padded.narrow(static_cast<int64_t>(axis), 0, extent).copy_(operand);
  return padded;
}

bool PadMatmulPairForDot(at::Tensor& lhs, at::Tensor& rhs) {
  const auto floor = TritonMinDotContractExtent();
  if (floor <= 0) {
    return false;
  }
  // Early out on the path that matters: a real GEMM has a contracted extent in
  // the hundreds or thousands and pays one integer compare here.
  const auto extent = MatmulContractDim(lhs, false);
  if (extent >= floor || extent == 0) {
    return false;
  }
  if (MatmulContractDim(rhs, true) != extent) {
    // Mismatched operands are the caller's error, and the kernel below reports
    // it with the shapes in the message. Padding them to a common target here
    // would turn that into a wrong answer.
    return false;
  }
  lhs = PadMatmulContractDim(lhs, false, floor);
  rhs = PadMatmulContractDim(rhs, true, floor);
  return true;
}

at::Tensor EmptyAll(const at::Tensor& self, at::OptionalIntArrayRef dims,
                    bool keepdim) {
  // An explicitly empty axis list leaves the input shape intact. A missing
  // list reduces all axes. The ATen mask also validates repeated axes.
  const auto mask = at::native::make_dim_mask(dims, self.dim(), /*allow_empty_dims=*/true);
  const auto shape = at::native::shape_from_dim_mask(self, mask, keepdim);
  const auto dtype = self.scalar_type() == at::kByte ? at::kByte : at::kBool;
  auto result = at::empty(shape, self.options().dtype(dtype));
  if (result.numel() != 0) result.fill_(1);
  return result;
}

namespace {
bool HasLstmTensor(const std::optional<at::Tensor>& tensor) {
  return tensor.has_value() && tensor->defined();
}

void CheckLstmOptions(const at::Tensor& tensor, const at::Tensor& like,
                      const char* name) {
  TORCH_CHECK(tensor.layout() == at::kStrided && tensor.device() == like.device() &&
                  tensor.scalar_type() == like.scalar_type(),
              "LSTM ", name, " must be strided and match the cell device and dtype");
}

void CheckLstmGateShape(const at::Tensor& gates, const at::Tensor& cx) {
  TORCH_CHECK(cx.dim() == 2 && gates.dim() == 2 && gates.size(0) == cx.size(0) &&
                  gates.size(1) % 4 == 0 && gates.size(1) / 4 == cx.size(1),
              "LSTM expected four gates for each cell element");
  const auto dtype = cx.scalar_type();
  TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kFloat ||
                  dtype == at::kDouble,
              "LSTM expected a floating-point cell dtype");
}
}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmCellForward(
    const at::Tensor& input_gates, const at::Tensor& hidden_gates,
    const at::Tensor& cx, const std::optional<at::Tensor>& input_bias,
    const std::optional<at::Tensor>& hidden_bias) {
  CheckLstmGateShape(input_gates, cx);
  CheckLstmOptions(input_gates, cx, "input gates");
  CheckLstmOptions(hidden_gates, cx, "hidden gates");
  TORCH_CHECK(hidden_gates.sizes() == input_gates.sizes(),
              "LSTM input and hidden gates must have the same shape");
  for (const auto* bias : {&input_bias, &hidden_bias}) {
    if (HasLstmTensor(*bias)) {
      CheckLstmOptions(**bias, cx, "bias");
      TORCH_CHECK((*bias)->dim() == 1 && (*bias)->size(0) == input_gates.size(1),
                  "LSTM bias must have one element per gate column");
    }
  }
  if (cx.numel() == 0) {
    return {at::empty(cx.sizes(), cx.options()), at::empty(cx.sizes(), cx.options()),
            at::empty(input_gates.sizes(), input_gates.options())};
  }

  // Derive the saved gate activations and both outputs from the same sums.
  // The published fused kernel saves rounded preactivations instead.
  const auto dtype = cx.scalar_type();
  const auto math_dtype = at::toOpMathType(dtype);
  auto gates = at::add(input_gates.to(math_dtype), hidden_gates.to(math_dtype));
  if (HasLstmTensor(input_bias)) gates = at::add(gates, input_bias->to(math_dtype));
  if (HasLstmTensor(hidden_bias)) gates = at::add(gates, hidden_bias->to(math_dtype));
  const auto width = cx.size(1);
  const auto i = gates.narrow(1, 0, width).sigmoid();
  const auto f = gates.narrow(1, width, width).sigmoid();
  const auto g = gates.narrow(1, 2 * width, width).tanh();
  const auto o = gates.narrow(1, 3 * width, width).sigmoid();
  const auto cy = at::add(at::mul(f, cx.to(math_dtype)), at::mul(i, g));
  const auto hy = at::mul(o, cy.tanh());
  return {hy.to(dtype).contiguous(), cy.to(dtype).contiguous(),
          at::cat({i, f, g, o}, 1).to(dtype)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> LstmCellBackward(
    const std::optional<at::Tensor>& grad_hy,
    const std::optional<at::Tensor>& grad_cy, const at::Tensor& cx,
    const at::Tensor& cy, const at::Tensor& workspace, bool has_bias) {
  const auto has_hy = HasLstmTensor(grad_hy);
  const auto has_cy = HasLstmTensor(grad_cy);
  if (!has_hy && !has_cy) return {};

  CheckLstmGateShape(workspace, cx);
  CheckLstmOptions(workspace, cx, "workspace");
  CheckLstmOptions(cy, cx, "cell output");
  TORCH_CHECK(cy.sizes() == cx.sizes(), "LSTM cell states must have the same shape");
  for (const auto* grad : {&grad_hy, &grad_cy}) {
    if (HasLstmTensor(*grad)) {
      CheckLstmOptions(**grad, cx, "output gradient");
      TORCH_CHECK((*grad)->sizes() == cx.sizes(),
                  "LSTM output gradients must match the cell shape");
    }
  }
  if (cx.numel() == 0) {
    auto bias = has_bias ? at::zeros({workspace.size(1)}, workspace.options()) : at::Tensor{};
    return {at::empty(workspace.sizes(), workspace.options()),
            at::empty(cx.sizes(), cx.options()), std::move(bias)};
  }

  const auto dtype = cx.scalar_type();
  const auto math_dtype = at::toOpMathType(dtype);
  const auto gh = has_hy ? grad_hy->to(math_dtype) : at::Tensor{};
  const auto width = cx.size(1);
  const auto gates = workspace.to(math_dtype);
  const auto i = gates.narrow(1, 0, width);
  const auto f = gates.narrow(1, width, width);
  const auto g = gates.narrow(1, 2 * width, width);
  const auto o = gates.narrow(1, 3 * width, width);
  const auto tanh_cy = cy.to(math_dtype).tanh();
  const auto dh_o = has_hy ? at::mul(gh, o) : at::mul(o, 0);
  const auto dh_tanh = has_hy ? at::mul(gh, tanh_cy) : at::mul(tanh_cy, 0);
  auto dc = at::mul(dh_o, at::rsub(at::mul(tanh_cy, tanh_cy), 1));
  if (has_cy) dc = at::add(dc, grad_cy->to(math_dtype));
  const auto di = at::mul(at::mul(at::mul(dc, g), i), at::rsub(i, 1));
  const auto df = at::mul(at::mul(at::mul(dc, cx.to(math_dtype)), f), at::rsub(f, 1));
  const auto dg = at::mul(at::mul(dc, i), at::rsub(at::mul(g, g), 1));
  const auto dout = at::mul(at::mul(dh_tanh, o), at::rsub(o, 1));
  auto grad_gates = at::cat({di, df, dg, dout}, 1).to(dtype);
  auto grad_cx = at::mul(dc, f).to(dtype).contiguous();
  auto grad_bias = has_bias ? grad_gates.sum(at::IntArrayRef{0}) : at::Tensor{};
  return {std::move(grad_gates), std::move(grad_cx), std::move(grad_bias)};
}

bool TryEmptyMatmul(const at::Tensor& lhs, const at::Tensor& rhs,
                    int64_t rank, at::Tensor& result) {
  if (lhs.numel() != 0 && rhs.numel() != 0) return false;
  TORCH_CHECK(lhs.dim() == rank && rhs.dim() == rank,
              "expected two rank-", rank, " matmul operands");
  TORCH_CHECK(lhs.device() == rhs.device(), "matmul operands must use the same device");
  TORCH_CHECK(lhs.scalar_type() == rhs.scalar_type(),
              "matmul operands must have the same dtype");
  TORCH_CHECK(lhs.size(-1) == rhs.size(-2),
              "matmul contraction dimensions do not match");
  TORCH_CHECK(rank == 2 || lhs.size(0) == rhs.size(0),
              "bmm batch dimensions do not match");

  auto shape = lhs.sizes().vec();
  shape.back() = rhs.size(-1);
  result = at::empty(shape, lhs.options());
  if (result.numel() > 0) result.zero_();
  return true;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> TryEmptyMixedLayerNorm(
    const at::Tensor& input, at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias) {
  if (input.numel() != 0) return {};
  const auto dtype = input.scalar_type();
  if (dtype != at::kHalf && dtype != at::kBFloat16) return {};
  const at::Tensor undefined;
  const auto& gamma = weight ? *weight : undefined;
  const auto& beta = bias ? *bias : undefined;
  const auto is_float = [](const at::Tensor& tensor) {
    return tensor.defined() && tensor.scalar_type() == at::kFloat;
  };
  if (!is_float(gamma) && !is_float(beta)) return {};

  TORCH_CHECK((!gamma.defined() || is_float(gamma)) && (!beta.defined() || is_float(beta)),
              "mixed layer_norm requires FP32 affine parameters");
  TORCH_CHECK((!gamma.defined() || gamma.device() == input.device()) &&
              (!beta.defined() || beta.device() == input.device()),
              "layer_norm inputs must use the same device");
  const auto rows = at::native::_check_layer_norm_inputs(
      input, normalized_shape, gamma, beta).first;
  auto stats_shape = input.sizes().vec();
  std::fill(stats_shape.end() - normalized_shape.size(), stats_shape.end(), 1);

  const auto stats_options = input.options().dtype(at::kFloat);
  auto output = at::empty(input.sizes(), input.options());
  if (rows == 0) {
    return {output, at::empty(stats_shape, stats_options),
            at::empty(stats_shape, stats_options)};
  }
  return {output, at::zeros(stats_shape, stats_options),
          at::full(stats_shape, std::numeric_limits<float>::quiet_NaN(), stats_options)};
}

#if defined(FLAGOS_HAS_MCBLAS)
at::Tensor TryMetaXTf32(const at::Tensor& lhs, const at::Tensor& rhs, int rank,
                       const at::Tensor* bias, const at::Scalar& beta,
                       const at::Scalar& alpha) {
  // The published FlagGems kernels opt out of TF32. Select the SDK compute
  // type per call so other products sharing this stream retain their policy.
  if (lhs.scalar_type() != at::kFloat || rhs.scalar_type() != at::kFloat ||
      !at::globalContext().allowTF32CuBLAS()) return {};
  TORCH_CHECK(lhs.dim() == rank && rhs.dim() == rank && lhs.device() == rhs.device() &&
              lhs.size(-1) == rhs.size(-2) && (rank == 2 || lhs.size(0) == rhs.size(0)),
              "incompatible matrix product inputs");
  c10::DeviceGuard guard(lhs.device());
  const int m = sdk_blas::Dimension(lhs.size(-2));
  const int n = sdk_blas::Dimension(rhs.size(-1));
  const int k = sdk_blas::Dimension(lhs.size(-1));
  auto shape = lhs.sizes().vec();
  shape.back() = n;
  auto result = at::empty(shape, lhs.options());
  const float scale = alpha.toFloat(), weight = beta.toFloat();
  if (bias) {
    TORCH_CHECK(bias->device() == lhs.device() && bias->scalar_type() == at::kFloat,
                "addmm: self must match matrix device and dtype");
    auto expanded = bias->expand(shape);
    if (weight != 0 && result.numel()) result.copy_(expanded);
  }
  if (!result.numel()) return result;
  if (!k) {
    if (weight == 0) return result.zero_();
    return result.mul_(weight);
  }
  const auto [a, b] = sdk_blas::ColumnMajorOperands(lhs, rhs, m, n, k);
  const auto ta = a.transpose ? MCBLAS_OP_T : MCBLAS_OP_N;
  const auto tb = b.transpose ? MCBLAS_OP_T : MCBLAS_OP_N;
  auto handle = metax_precision::StreamState(lhs).handle;
  if (rank == 2) {
    metax_precision::Check(mcblasGemmEx(handle, ta, tb, n, m, k,
        &scale, a.tensor.data_ptr(), MACA_R_32F, a.leading,
        b.tensor.data_ptr(), MACA_R_32F, b.leading, &weight,
        result.data_ptr(), MACA_R_32F, n, MCBLAS_COMPUTE_32F_FAST_TF32,
        MCBLAS_GEMM_DEFAULT_TENSOR_OP), "mcblasGemmEx");
  } else {
    metax_precision::Check(mcblasGemmStridedBatchedEx(handle, ta, tb, n, m, k,
        &scale, a.tensor.data_ptr(), MACA_R_32F, a.leading, a.tensor.stride(0),
        b.tensor.data_ptr(), MACA_R_32F, b.leading, b.tensor.stride(0), &weight,
        result.data_ptr(), MACA_R_32F, n, result.stride(0),
        sdk_blas::Dimension(lhs.size(0)), MCBLAS_COMPUTE_32F_FAST_TF32,
        MCBLAS_GEMM_DEFAULT_TENSOR_OP), "mcblasGemmStridedBatchedEx");
  }
  return result;
}

at::Tensor MetaXDoubleBmm(const at::Tensor& lhs, const at::Tensor& rhs,
                          at::Tensor* out) {
  TORCH_CHECK(lhs.dim() == 3 && rhs.dim() == 3 && lhs.size(0) == rhs.size(0) &&
              lhs.size(2) == rhs.size(1), "bmm(): incompatible batch matrix sizes");
  TORCH_CHECK(lhs.device() == rhs.device() && rhs.scalar_type() == at::kDouble,
              "bmm(): inputs must have matching devices and dtypes");
  if (out) {
    TORCH_CHECK(out->device() == lhs.device() && out->scalar_type() == at::kDouble,
                "bmm(): out must match the input device and dtype");
    at::assert_no_internal_overlap(*out);
    at::assert_no_partial_overlap(*out, lhs);
    at::assert_no_partial_overlap(*out, rhs);
  }
  c10::DeviceGuard guard(lhs.device());
  const int batch = sdk_blas::Dimension(lhs.size(0));
  const int m = sdk_blas::Dimension(lhs.size(1));
  const int k = sdk_blas::Dimension(lhs.size(2));
  const int n = sdk_blas::Dimension(rhs.size(2));
  auto result = at::empty({batch, m, n}, lhs.options());
  if (result.numel() && k) {
    const auto [a, b] = sdk_blas::ColumnMajorOperands(lhs, rhs, m, n, k);
    const double alpha = 1.0, beta = 0.0;
    metax_precision::Check(mcblasDgemmStridedBatched(
        metax_precision::StreamState(lhs).handle,
        a.transpose ? MCBLAS_OP_T : MCBLAS_OP_N,
        b.transpose ? MCBLAS_OP_T : MCBLAS_OP_N, n, m, k, &alpha,
        a.tensor.data_ptr<double>(), a.leading, a.tensor.stride(0),
        b.tensor.data_ptr<double>(), b.leading, b.tensor.stride(0), &beta,
        result.data_ptr<double>(), n, result.stride(0), batch),
        "mcblasDgemmStridedBatched");
  } else if (result.numel()) {
    auto stream = reinterpret_cast<mcStream_t>(GetCurrentStreamForDevice(lhs.device().index()));
    TORCH_CHECK(mcMemsetAsync(result.data_ptr(), 0, result.nbytes(), stream) == mcSuccess,
                "bmm(): failed to zero the empty contraction on MetaX");
  }
  if (!out) return result;
  at::native::resize_output(*out, result.sizes());
  if (!result.numel()) return *out;
  if (out->is_contiguous()) return out->copy_(result);
  // Generic strided device copies can require a host round trip on MetaX.
  const auto handle = metax_precision::StreamState(lhs).handle;
  const int step = n == 1 ? 1 : sdk_blas::Dimension(out->stride(2));
  auto* dst = out->data_ptr<double>();
  const auto* src = result.data_ptr<double>();
  for (int i = 0; i < batch; ++i) {
    for (int j = 0; j < m; ++j) {
      metax_precision::Check(mcblasDcopy(
          handle, n, src + i * result.stride(0) + j * result.stride(1), 1,
          dst + i * out->stride(0) + j * out->stride(1), step), "mcblasDcopy");
    }
  }
  return *out;
}
#endif

bool TryNativeHostBmmOuterProduct(const at::Tensor& lhs, const at::Tensor& rhs,
                                  at::Tensor& result) {
#if defined(FLAGOS_NATIVE_HOSTS) && defined(FLAGOS_ACCEL_METAX)
  if (lhs.dim() != 3 || rhs.dim() != 3 || lhs.size(0) != rhs.size(0) ||
      lhs.size(2) != 1 || rhs.size(1) != 1 || lhs.device() != rhs.device() ||
      lhs.scalar_type() != at::kFloat || rhs.scalar_type() != at::kFloat) {
    return false;
  }
  auto operand = [](const at::Tensor& input) {
    if (!at::globalContext().allowTF32CuBLAS()) return input;
    auto bits = input.contiguous().view(at::kInt);
    auto options = input.options().dtype(at::kInt);
    auto shift = at::full(at::IntArrayRef{}, 13, options);
    auto bias = at::full(at::IntArrayRef{}, 4095, options);
    auto low_bit = at::bitwise_and(at::bitwise_right_shift(bits, shift), 1);
    auto rounded = at::bitwise_and(at::add(at::add(bits, bias), low_bit), -8192).view(at::kFloat);
    auto special = at::ge(at::bitwise_and(bits, 0x7fffffff), 0x7f800000);
    return at::where(special, input, rounded);
  };
  result = at::mul(operand(lhs), operand(rhs));
  return true;
#else
  (void)lhs;
  (void)rhs;
  (void)result;
  return false;
#endif
}

void SetStrictHostRoutes(bool enabled) {
  strict_host_routes.store(enabled, std::memory_order_relaxed);
}

at::Tensor RestorePointwiseLayout(const at::Tensor& input, at::Tensor result) {
  if (input.is_contiguous()) return result;
  const auto strides = at::infer_dense_strides(input.sizes(), input.strides());
  if (result.strides().equals(strides)) return result;
  auto out = at::empty_strided(result.sizes(), strides, result.options());
  out.copy_(result);
  return out;
}

at::Tensor FlagGemsComplexAbs(const at::Tensor& input) {
  const auto dtype = c10::toRealValueType(input.scalar_type());
  if (input.numel() == 0) {
    return at::empty_strided(input.sizes(),
        at::infer_dense_strides(input.sizes(), input.strides()),
        input.options().dtype(dtype));
  }

  // The magnitude is invariant to both lazy sign bits. Clear them on views
  // so the provider only receives ordinary real operands.
  auto storage = input.is_conj() ? at::native::_conj(input) : input;
  if (storage.is_neg()) storage = at::native::_neg_view(storage);
  const auto parts = at::native::view_as_real(storage);
  const auto component = [](const at::Tensor& pair, int64_t index) {
    auto value = at::native::select_symint(pair, -1, index);
#if defined(USE_DCU)
    // Hygon cannot pack strided doubles directly. Copy the same bits as int64.
    if (value.scalar_type() == at::kDouble && !value.is_contiguous()) {
      return value.view(at::kLong).contiguous().view(at::kDouble);
    }
#endif
    return value;
  };
  const auto any_component = [&](const at::Tensor& pair) {
    return at::logical_or(component(pair, 0), component(pair, 1));
  };
  auto result = at::hypot(component(parts, 0), component(parts, 1));

  // The pinned hypot loses NaN when paired with zero and produces NaN for
  // two infinities. Identify infinities from their bits so a finite double
  // remains finite even when the provider's comparisons narrow to float32.
  const bool wide = dtype == at::kDouble;
  const int64_t infinity = wide ? 0x7ff0000000000000LL : 0x7f800000;
  const int64_t signless = wide ? 0x7fffffffffffffffLL : 0x7fffffff;
  const auto bits = parts.view(wide ? at::kLong : at::kInt);
  const auto from_infinity = at::bitwise_and(at::bitwise_xor(bits, infinity), signless);
  const auto has_infinity = any_component(at::eq(from_infinity, 0));
  const auto has_nan = any_component(at::isnan(parts));
  result = at::where(has_nan,
      at::full({}, std::numeric_limits<double>::quiet_NaN(), result.options()), result);
  result = at::where(has_infinity,
      at::full({}, std::numeric_limits<double>::infinity(), result.options()), result);
  return RestorePointwiseLayout(input, std::move(result));
}

bool CpuFallbackAllowed() {
#if defined(USE_ASCEND)
  if (c10::flagos::AscendGraphAllocations::capturing()) return false;
#endif
  static const bool disabled = flagos_env::EnvFlag("FLAGOS_DISABLE_CPU_FALLBACK");
  return !disabled && !strict_host_routes.load(std::memory_order_relaxed);
}

bool FlagGemsMatmulNeedsHost(at::ScalarType dtype) {
#if defined(FLAGOS_ACCEL_METAX)
  // See the declaration in common.h for the compiler assertion, the silent
  // wrong answer the same call produces on a development host, and why neither
  // FlagGemsRejectsOpDtype nor FlagGemsRejectsDtype nor a conf entry can state
  // this gap. float32 and below are correct on this route and stay on it.
  return dtype == at::kDouble;
#else
  (void)dtype;
  return false;
#endif
}

at::Tensor MatmulOnHost(const at::Tensor& lhs, const at::Tensor& rhs) {
  TORCH_CHECK(CpuFallbackAllowed(),
              "native FlagGems hosts do not permit CPU fallback: aten::mm (host matmul escape)");
  return at::mm(lhs.cpu(), rhs.cpu()).to(lhs.device());
}

namespace {

at::Tensor EmptyReductionResult(const at::Tensor& input, at::IntArrayRef shape,
                                at::ScalarType dtype) {
  auto result = at::empty(shape, input.options().dtype(dtype));
  if (result.numel() == 0) return result;
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  if (c10::isComplexType(dtype)) {
    at::view_as_real(result).fill_(nan);
  } else {
    result.fill_(nan);
  }
  return result;
}

} // namespace

at::Tensor EmptyMean(const at::Tensor& input, at::IntArrayRef shape,
                     std::optional<at::ScalarType> dtype) {
  const auto output_dtype = dtype.value_or(input.scalar_type());
  TORCH_CHECK(c10::isFloatingType(output_dtype) || c10::isComplexType(output_dtype),
              "mean(): input or output dtype must be floating point or complex");
  return EmptyReductionResult(input, shape, output_dtype);
}

std::tuple<at::Tensor, at::Tensor> EmptyVarMean(
    const at::Tensor& input, at::OptionalIntArrayRef dim,
    const std::optional<at::Scalar>& correction, bool keepdim) {
  const auto dtype = input.scalar_type();
  TORCH_CHECK(c10::isFloatingType(dtype) || c10::isComplexType(dtype),
              "var_mean only supports floating point and complex dtypes");
  const auto mask = at::native::make_dim_mask(dim, input.dim());
  const auto shape = at::native::shape_from_dim_mask(input, mask, keepdim);
  // ATen reports zero effective samples for a reduction on an empty input,
  // including when the result itself has no elements.
  if (correction.value_or(1).toDouble() >= 0) {
    TORCH_WARN("var_mean(): degrees of freedom is <= 0. Correction must be less than the reduction size.");
  }
  return {EmptyReductionResult(input, shape, c10::toRealValueType(dtype)),
          EmptyReductionResult(input, shape, dtype)};
}

} // namespace at::native::flagos
