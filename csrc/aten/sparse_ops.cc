// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

// Sparse COO support on the SparsePrivateUse1 ("Sparseflagos") dispatch key.
//
// WHY THIS KEY NEEDS ITS OWN REGISTRATION
//
// c10::DispatchKey::SparsePrivateUse1 is the sparse functionality key for the
// PrivateUse1 backend, so a COO tensor built on `device="flagos:0"` carries it
// and nothing else in this plugin serves it.  BackendSelect derives the key from
// the TensorOptions through c10::computeDispatchKey(dtype, layout, device), so
// `torch.sparse_coo_tensor(..., device="flagos:0")` arrives here directly -- the
// dense PrivateUse1 registrations in csrc/aten/register.cc are never consulted,
// even though PrivateUse1 is this key's backend component.  The boxed
// PrivateUse1 cpu_fallback registered there is unreachable from here as well:
// OperatorEntry::computeDispatchTableEntryWithDebug resolves a backend fallback
// by looking up the fallback slot of the exact key it is resolving and does not
// walk the key set down to a lower key's fallback.
//
// Without a kernel behind this key construction fails with
//   Could not run 'aten::_sparse_coo_tensor_with_dims_and_tensors' with
//   arguments from the 'Sparseflagos' backend. ... it is only available for
//   these backends: [PrivateUse1, Meta, SparseCPU, SparseCUDA, ...]
// which is flagos-ai/Torch-FL#294: a COO tensor could not be constructed on
// flagos at all, even though the same call works on CPU and on raw CUDA/DCU.
//
// WHY STRUCTURAL OPERATIONS REUSE ATEN IMPLEMENTATIONS
//
// None of these ops needs a vendor kernel.  Construction is metadata work --
// resize_/resize_and_clear_ only set sizes and fill indices_/values_ with
// at::empty(), and alias_into_sparse() shallow-copies the caller's tensors.
// The accessors below return the SparseTensorImpl's own indices_/values_, the
// flag ops flip a bool, and clone/copy move the two dense buffers with the
// dense copy kernels the plugin already claims.  Every dense primitive they
// reach (empty.memory_format, empty_like, resize_, copy_) is already claimed on
// PrivateUse1 for dense flagos tensors, so the ATen implementations run
// unchanged.
//
// The set registered here is drawn from the COO structure surface that upstream
// itself implements with a single device-agnostic symbol shared by SparseCPU
// and SparseCUDA (torchgen's native_functions.yaml lists both keys on one
// dispatch line), plus the two constructors; the handful of members of that
// surface which turn out to compute on values are listed at the end of this
// comment and left out.  Registering these symbols for this key introduces no
// new kernel and no new host/device assumption -- it is the same treatment
// upstream gives SparseMeta, which is likewise a sparse functionality key with
// no device of its own.
//
// The `device` option of the constructors is forwarded untouched rather than
// routed through CUDA and unboxed, which is what the generated kernels do for
// dense results.  That path cannot work for a sparse tensor: the
// DenseTensorImpl-only SetTensorImplDevice in csrc/aten/device_boxing.h
// dereferences the DataPtr of a Storage that a SparseTensorImpl never has
// (it is built by TensorImpl(key_set, data_type, device_opt) with a
// default-constructed Storage, so storage_impl_ is null).
//
// Arithmetic below composes device operations on dense indices and values.
// CPU sparse kernels must never dereference accelerator storage.
//
// See flagos-ai/Torch-FL#294 for the measured before/after behaviour of every
// operation in this table.

#include "fallback.h"
#include <ATen/Functions.h>
#include <c10/core/DeviceGuard.h>

#include <ATen/ops/_coalesced_native.h>
#include <ATen/ops/_dimI_native.h>
#include <ATen/ops/_dimV_native.h>
#include <ATen/ops/_indices_native.h>
#include <ATen/ops/_nnz_native.h>
#include <ATen/ops/_sparse_coo_tensor_with_dims_and_tensors_native.h>
#include <ATen/ops/_sparse_coo_tensor_with_dims_native.h>
#include <ATen/ops/_values_native.h>
#include <ATen/ops/clone_native.h>
#include <ATen/ops/copy_native.h>
#include <ATen/ops/copy_sparse_to_sparse_native.h>
#include <ATen/ops/dense_dim_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/indices_native.h>
#include <ATen/ops/is_coalesced_native.h>
#include <ATen/ops/sparse_dim_native.h>
#include <ATen/ops/values_native.h>
#include <ATen/ops/view_as_real.h>
#include <ATen/ops/zeros.h>
#include <torch/library.h>

namespace at::native::flagos {

namespace {
Tensor sparse_coo_to_dense(
    const Tensor& self,
    std::optional<ScalarType> dtype,
    std::optional<bool> /*masked_grad*/) {
  TORCH_CHECK(
      !dtype.has_value(), "dtype argument is not supported by sparse_to_dense");
  const auto value_type = self.scalar_type();
  auto accumulation_type = value_type;
  if (isReducedFloatingType(value_type)) {
    accumulation_type = kFloat;
  } else if (value_type == kBool) {
    // Counting true values gives an OR and the count is bounded by nnz.
    accumulation_type = kLong;
  } else if (value_type == kByte || value_type == kChar || value_type == kShort) {
    accumulation_type = kInt;
  }
  const auto options = self.options().layout(kStrided);
  const bool complex_values = isComplexType(value_type);
  Tensor dense = at::empty(self.sizes(), options.dtype(accumulation_type));
  Tensor accum = complex_values ? at::view_as_real(dense) : dense;
  accum.zero_();
  const auto nnz = self._nnz();
  if (nnz == 0 || dense.numel() == 0) {
    return dense.to(value_type);
  }

  // Linearize only the COO coordinates. The trailing dimensions form a value
  // block at each row, and index_put_ accumulates duplicate coordinates.
  const Tensor indices = self._indices();
  const auto sparse_dim = self.sparse_dim();
  Tensor rows = sparse_dim == 0 ? at::zeros({nnz}, indices.options())
                                : indices.select(0, 0);
  for (int64_t dim = 1; dim < sparse_dim; ++dim) {
    rows = rows.mul(self.size(dim)).add_(indices.select(0, dim));
  }
  Tensor blocks = sparse_dim == 0 ? accum.unsqueeze(0)
                                  : accum.flatten(0, sparse_dim - 1);
  Tensor values = self._values();
  if (complex_values) {
    // Accumulate real and imaginary components through the same dense kernel.
    values = at::view_as_real(values.resolve_conj());
  }
  const Tensor updates = values.to(blocks.scalar_type()).contiguous();
  blocks.index_put_({rows.contiguous()}, updates, /*accumulate=*/true);
  return value_type == kBool ? dense.ne(0) : dense.to(value_type);
}

// Construction.  These are the ops the composite forms
// (`_sparse_coo_tensor_with_dims.out`,
// `_sparse_coo_tensor_with_dims_and_tensors.out`, `sparse_coo_tensor.size`,
// `_sparse_coo_tensor_unsafe`, `empty_sparse`) dispatch into, so they are the
// underlying constructors. Guard the out variants before their composite
// device checks. The rest of the construction
// family carries a CompositeExplicitAutograd kernel, which the dispatcher uses
// as the default backend kernel for every key including this one.
//
// new_with_dims_sparse() and new_with_dims_and_tensor_sparse_symint() live in
// ATen/native/sparse/SparseTensor.cpp and are exported TORCH_API.  They pick the
// dispatch key from the device in the TensorOptions, and
// C10_FORALL_BACKEND_DEVICE_TYPES includes PrivateUse1, so `device=flagos:0`
// resolves to SparsePrivateUse1 and builds a SparseTensorImpl keyed for flagos.
//
// Delegate to these rather than to at::_sparse_coo_tensor_* / at::empty_sparse:
// those re-enter the dispatcher on the key being registered here.

// ATen creates sparse storage on the current device, including when the
// destination is inferred from the values. Match the generated CUDA guards.
at::Tensor NewSparse(
    int64_t sparse_dim, int64_t dense_dim, at::IntArrayRef size,
    std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
    std::optional<at::Device> device, std::optional<bool> pin_memory) {
  const c10::OptionalDeviceGuard guard(device);
  return at::native::new_with_dims_sparse(
      sparse_dim, dense_dim, size, dtype, layout, device, pin_memory);
}

at::Tensor NewSparseWithTensors(
    int64_t sparse_dim, int64_t dense_dim, c10::SymIntArrayRef size,
    const at::Tensor& indices, const at::Tensor& values,
    std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
    std::optional<at::Device> device, std::optional<bool> pin_memory,
    std::optional<bool> is_coalesced) {
  const c10::DeviceGuard guard(device.value_or(values.device()));
  return at::native::new_with_dims_and_tensor_sparse_symint(
      sparse_dim, dense_dim, size, indices, values, dtype, layout, device,
      pin_memory, is_coalesced);
}

at::Tensor& NewSparseOut(
    int64_t sparse_dim, int64_t dense_dim, at::IntArrayRef size, at::Tensor& out) {
  const c10::DeviceGuard guard(out.device());
  return at::native::_sparse_coo_tensor_with_dims_out(
      sparse_dim, dense_dim, size, out);
}

at::Tensor& NewSparseWithTensorsOut(
    int64_t sparse_dim, int64_t dense_dim, c10::SymIntArrayRef size,
    const at::Tensor& indices, const at::Tensor& values,
    std::optional<bool> is_coalesced, at::Tensor& out) {
  const c10::DeviceGuard guard(out.device());
  return at::native::_sparse_coo_tensor_with_dims_and_tensors_out_symint(
      sparse_dim, dense_dim, size, indices, values, is_coalesced, out);
}

at::Tensor CloneSparse(
    const at::Tensor& self, std::optional<at::MemoryFormat> memory_format) {
  const c10::DeviceGuard guard(self.device());
  return at::native::clone_sparse(self, memory_format);
}

// Values stay on the device. COO coordinates are sorted lexicographically
// without building an array proportional to the logical tensor size.
Tensor CoalesceCOO(const Tensor& x) {
  const c10::DeviceGuard guard(x.device());
  TORCH_CHECK(!x.is_coalesced(), "_coalesce expects uncoalesced input");
  auto indices = x._indices();
  auto values = x._values();
  const auto n = x._nnz();
  if (n < 2) {
    return at::sparse_coo_tensor(indices.clone(), values.clone(), x.sizes(),
                                 x.options(), true);
  }
  TORCH_CHECK(isFloatingType(x.scalar_type()) || x.scalar_type() == kLong ||
                  x.scalar_type() == kInt,
              "COO coalesce requires floating point or int32/int64 values");
  auto keys = at::zeros({n}, indices.options());
  for (int64_t d = 0; d < x.sparse_dim(); ++d) {
    keys.mul_(x.size(d)).add_(indices.select(0, d));
  }
  auto [sorted, order] = keys.sort();
  auto starts = at::cat({at::ones({1}, keys.options()),
                         sorted.slice(0, 1).ne(sorted.slice(0, 0, n - 1)).to(kLong)});
  auto first = starts.nonzero().reshape({-1});
  auto positions = order.index_select(0, first);
  auto unique = indices.index_select(1, positions);
  auto shape = values.sizes().vec();
  shape[0] = first.numel();
  const auto dtype = isReducedFloatingType(x.scalar_type()) ? kFloat : x.scalar_type();
  auto sums = at::zeros(shape, values.options().dtype(dtype));
  if (values.numel()) {
    auto blocks = values.reshape({n, -1}).index_select(0, order);
    auto groups = starts.cumsum(0).sub_(1);
    sums.view({shape[0], -1}).index_put_({groups}, blocks.to(dtype), true);
  }
  return at::sparse_coo_tensor(unique, sums.to(x.scalar_type()), x.sizes(),
                               x.options(), true);
}

// SparseAdam reads dense moments at sparse embedding rows, then adds
// sparse updates to the same rows of the dense moments and parameter.
void CheckRows(const Tensor& dense, const Tensor& sparse) {
  TORCH_CHECK(dense.layout() == kStrided && sparse.is_sparse() &&
                  sparse.sparse_dim() == 1 && dense.sizes() == sparse.sizes() &&
                  dense.device() == sparse.device(),
              "expected matching dense and row-sparse COO tensors");
}

Tensor MaskRows(const Tensor& dense, const Tensor& mask) {
  CheckRows(dense, mask);
  const c10::DeviceGuard guard(dense.device());
  auto indices = mask._indices().clone();
  auto values = dense.index_select(0, indices.select(0, 0));
  return at::sparse_coo_tensor(indices, values, dense.sizes(),
                               dense.options().layout(kSparse), mask.is_coalesced());
}

Tensor& AddRows(Tensor& dense, const Tensor& updates, const Scalar& alpha) {
  CheckRows(dense, updates);
  const c10::DeviceGuard guard(dense.device());
  TORCH_CHECK(dense.scalar_type() == updates.scalar_type(), "COO add dtype mismatch");
  auto values = updates._values().mul(alpha);
  dense.index_put_({updates._indices().select(0, 0).contiguous()}, values, true);
  return dense;
}

void CheckProduct(const Tensor& a, const Tensor& b) {
  TORCH_CHECK(a.is_sparse() && a.dim() == 2 && a.sparse_dim() == 2 &&
                  b.dim() == 2 && a.size(1) == b.size(0),
              "expected compatible matrices with a sparse COO left operand");
  TORCH_CHECK(a.device() == b.device() && a.scalar_type() == b.scalar_type() &&
                  isFloatingType(a.scalar_type()),
              "COO matrix product requires one device and matching floating dtypes");
}

Tensor COOAddmm(const Tensor& bias, const Tensor& a, const Tensor& b,
                const Scalar& beta, const Scalar& alpha) {
  CheckProduct(a, b);
  const c10::DeviceGuard guard(a.device());
  TORCH_CHECK(b.layout() == kStrided && bias.layout() == kStrided &&
                  bias.device() == a.device() && bias.scalar_type() == a.scalar_type(),
              "COO addmm requires a dense right matrix and matching bias");
  auto expanded = bias.expand({a.size(0), b.size(1)});
  auto out = beta.toDouble() == 0 ? at::zeros(expanded.sizes(), b.options())
                                  : expanded.mul(beta);
  // Bound temporary dense rows even for wide right operands.
  const int64_t chunk = std::max<int64_t>(1, 1048576 / std::max<int64_t>(1, b.size(1)));
  for (int64_t i = 0; i < a._nnz() && b.size(1); i += chunk) {
    auto ij = a._indices().slice(1, i, i + chunk);
    auto weights = a._values().slice(0, i, i + chunk).unsqueeze(1);
    auto rows = b.index_select(0, ij.select(0, 1).contiguous());
    out.index_put_({ij.select(0, 0).contiguous()}, rows.mul(weights).mul_(alpha), true);
  }
  return out;
}

Tensor COOProduct(const Tensor& a, const Tensor& b) {
  CheckProduct(a, b);
  TORCH_CHECK(b.is_sparse() && b.sparse_dim() == 2, "expected a COO right matrix");
  const c10::DeviceGuard guard(a.device());
  const std::array<int64_t, 2> shape{a.size(0), b.size(1)};
  auto left = a.coalesce();
  auto right = b.coalesce();
  auto li = left.indices();
  auto ri = right.indices();
  auto empty = [&]() {
    return at::sparse_coo_tensor(at::empty({2, 0}, li.options()),
                                 at::empty({0}, left.values().options()),
                                 shape, a.options(), true);
  };
  if (!left._nnz() || !right._nnz()) return empty();
  // Join each left column to a contiguous run in the coalesced right rows.
  auto counts = at::zeros({b.size(0)}, ri.options());
  counts.index_put_({ri.select(0, 0).contiguous()},
                    at::ones({right._nnz()}, ri.options()), true);
  auto inner = li.select(0, 1).contiguous();
  auto lengths = counts.index_select(0, inner);
  auto lhs = at::repeat_interleave(lengths);
  if (!lhs.numel()) return empty();
  auto offsets = counts.cumsum(0).sub_(counts).index_select(0, inner);
  offsets.sub_(lengths.cumsum(0).sub_(lengths));
  auto rhs = at::arange(lhs.numel(), li.options()).add_(offsets.index_select(0, lhs));
  auto ij = at::stack({li.select(0, 0).index_select(0, lhs),
                       ri.select(0, 1).index_select(0, rhs)});
  auto products = left.values().index_select(0, lhs).mul(right.values().index_select(0, rhs));
  return at::sparse_coo_tensor(ij, products, shape, a.options()).coalesce();
}

TORCH_LIBRARY_IMPL(aten, SparsePrivateUse1, m) {
  m.impl("_coalesce", CoalesceCOO);
  m.impl("sparse_mask", MaskRows);
  m.impl("add_.Tensor", AddRows);
  m.impl("addmm", COOAddmm);
  m.impl("_sparse_sparse_matmul", COOProduct);
  m.impl(
      "_sparse_coo_tensor_with_dims", NewSparse);
  m.impl("_sparse_coo_tensor_with_dims.out", NewSparseOut);
  m.impl(
      "_sparse_coo_tensor_with_dims_and_tensors",
      NewSparseWithTensors);
  m.impl("_sparse_coo_tensor_with_dims_and_tensors.out", NewSparseWithTensorsOut);

  // Structure queries: these read the SparseTensorImpl's own metadata
  // (sparse_dim, dense_dim, nnz, the coalesced flag) and never touch a buffer.
  m.impl("sparse_dim", at::native::sparse_dim_sparse);
  m.impl("dense_dim", at::native::dense_dim_sparse);
  m.impl("_dimI", at::native::sparse_dim_sparse);
  m.impl("_dimV", at::native::dense_dim_sparse);
  m.impl("_nnz", at::native::_nnz_sparse);
  m.impl("is_coalesced", at::native::is_coalesced_sparse);
  m.impl("_coalesced_", at::native::_coalesced_sparse_);

  // Index/value access.  `indices()`/`values()` are the checked forms the
  // Tensor API exposes (they require a coalesced tensor); `_indices()` and
  // `_values()` are the unchecked ones the rest of ATen builds on.
  m.impl("_indices", at::native::_indices_sparse);
  m.impl("_values", at::native::_values_sparse);
  m.impl("indices", at::native::indices_sparse);
  m.impl("values", at::native::values_sparse);

  // Buffer movement.  All three move the indices_/values_ tensors with the dense
  // kernels, so they are correct on whatever device the sparse tensor is tagged
  // for; none of them computes on values.
  m.impl("clone", CloneSparse);
  m.impl("copy_", at::native::copy_sparse_wrapper_);
  m.impl("copy_sparse_to_sparse_", at::native::copy_sparse_);

  m.impl("_to_dense", sparse_coo_to_dense);
}

} // namespace

} // namespace at::native::flagos
