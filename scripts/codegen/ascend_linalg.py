"""CANN matrix-factorization templates with ATen shape and dtype contracts."""

HELPERS = r"""
namespace ascend {
static void FillMatrixIdentity(at::Tensor& matrix) {
  matrix.zero_();
  auto diagonal = matrix.diagonal(0, -2, -1);
  diagonal.copy_(at::ones(diagonal.sizes(), matrix.options()));
}

// Scaling and squaring with a degree-18 Taylor polynomial. All matrix data
// stays on the device in its original precision; only the norm bound is read
// for the scaling decision. The entrywise 1-norm bounds the matrix 1-norm.
static at::Tensor MatrixExp(const at::Tensor& input) {
  TORCH_CHECK(input.dim() >= 2 && input.size(-1) == input.size(-2),
              "linalg.matrix_exp: expected batches of square matrices");
  TORCH_CHECK(input.is_floating_point() || input.is_complex(),
              "linalg.matrix_exp: expected floating or complex input");
  if (input.numel() == 0) return input.clone();
  const auto original_dtype = input.scalar_type();
  auto source = (original_dtype == at::kHalf || original_dtype == at::kBFloat16)
      ? input.to(at::kFloat) : input;
  const int64_t n = input.size(-1);
  auto matrices = source.reshape({-1, n, n});
  std::vector<at::Tensor> outputs;
  outputs.reserve(matrices.size(0));
  for (int64_t index = 0; index < matrices.size(0); ++index) {
    auto matrix = matrices[index];
    const double bound = at::abs(matrix).sum().item<double>();
    if (!std::isfinite(bound)) {
      outputs.push_back(at::full_like(matrix, std::numeric_limits<double>::quiet_NaN()));
      continue;
    }
    const int scaling = bound > 0.5
        ? static_cast<int>(std::ceil(std::log2(bound) + 1.0)) : 0;
    auto scaled = matrix * std::ldexp(1.0, -scaling);
    auto identity = at::empty_like(matrix);
    FillMatrixIdentity(identity);
    auto result = identity.clone();
    auto term = identity;
    for (int degree = 1; degree <= 18; ++degree) {
      term = at::mm(term, scaled) / degree;
      result = result + term;
    }
    for (int step = 0; step < scaling; ++step) result = at::mm(result, result);
    outputs.push_back(result);
  }
  return at::stack(outputs).reshape(input.sizes()).to(original_dtype);
}

static at::Tensor PivotSwap(const at::Tensor& rows, const at::Tensor& pivot,
                            int64_t column) {
  const auto pivot_row = pivot.unsqueeze(1);
  return at::where(rows.eq(column), pivot_row,
                   at::where(rows.eq(pivot_row), column, rows));
}

static at::Tensor GatherMatrix(const at::Tensor& matrix, int64_t dim,
                               const at::Tensor& order) {
  const auto indices = order.unsqueeze(dim == 1 ? 2 : 1).expand(matrix.sizes());
  if (!matrix.is_complex()) return at::gather(matrix, dim, indices);
  const auto components = at::view_as_real(matrix.resolve_conj().resolve_neg());
  return at::view_as_complex(at::gather(
      components, dim, indices.unsqueeze(-1).expand(components.sizes())));
}

static at::Tensor PivotIndex(const at::Tensor& magnitude) {
  if (magnitude.scalar_type() != at::kDouble) return magnitude.argmax(1);
  // Keep the FP64 comparison in its original dtype. The index reduction only
  // needs the first matching position and can use a float mask.
  const auto peak = at::amax(magnitude, {1}, true);
  const auto matches = at::where(peak.ne(peak), magnitude.ne(magnitude), magnitude.eq(peak));
  return matches.to(at::kFloat).argmax(1);
}

static at::Tensor NonzeroDiagonal(const at::Tensor& diagonal, const at::Tensor& zero) {
  if (!diagonal.is_complex()) return at::where(zero, 1, diagonal);
  const auto components = at::view_as_real(diagonal);
  return at::complex(at::where(zero, 1, components.select(-1, 0)), components.select(-1, 1));
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> PivotedLU(const at::Tensor& matrix) {
  const int64_t n = matrix.size(-1);
  const auto pivot_shape = matrix.sizes().slice(0, matrix.dim() - 1);
  const auto batch_shape = matrix.sizes().slice(0, matrix.dim() - 2);
  auto pivots = at::empty(pivot_shape, matrix.options().dtype(at::kInt));
  auto info = at::zeros(batch_shape, pivots.options());
  if (!matrix.numel()) return {matrix.clone(), pivots, info};

  auto lu = matrix.reshape({-1, n, n}).clone(at::MemoryFormat::Contiguous);
  auto flat_pivots = pivots.reshape({-1, n});
  auto flat_info = info.reshape({-1});
  const auto rows = at::arange(n, flat_pivots.options().dtype(at::kLong));
  for (int64_t column = 0; column < n; ++column) {
    const auto tail = lu.select(2, column).slice(1, column);
    at::Tensor score;
    if (tail.is_complex()) {
      // LAPACK complex pivoting uses |real| + |imag|.
      const auto components = at::view_as_real(tail);
      score = components.select(-1, 0).abs() + components.select(-1, 1).abs();
    } else {
      score = tail.abs();
    }
    const auto index = PivotIndex(score);
    const auto row = index + column;
    flat_pivots.select(1, column).copy_(row + 1);
    lu = GatherMatrix(lu, 1, PivotSwap(rows, row, column));

    const auto zero = score.gather(1, index.unsqueeze(1)).squeeze(1).eq(0);
    flat_info.copy_(at::where(zero & flat_info.eq(0), column + 1, flat_info));
    if (column + 1 == n) break;

    const auto diagonal = lu.select(1, column).select(1, column);
    auto entries = lu.select(2, column).slice(1, column + 1);
    const auto multipliers = entries / NonzeroDiagonal(diagonal, zero).unsqueeze(1);
    entries.copy_(multipliers);
    const auto pivot_tail = lu.narrow(1, column, 1).slice(2, column + 1);
    auto trailing = lu.slice(1, column + 1).slice(2, column + 1);
    trailing.copy_(trailing - multipliers.unsqueeze(2) * pivot_tail);
  }
  return {lu.reshape(matrix.sizes()), pivots, info};
}

static at::Tensor SolvePivotedLU(const at::Tensor& lu, const at::Tensor& pivots,
                                  const at::Tensor& rhs, bool left, bool adjoint) {
  at::native::checkInputsSolver(lu, rhs, left, "linalg.lu_solve");
  at::native::checkFloatingOrComplex(lu, "linalg.lu_solve", false);
  TORCH_CHECK(lu.scalar_type() == rhs.scalar_type(), "linalg.lu_solve: dtypes must match");
  TORCH_CHECK(lu.device() == rhs.device() && lu.device() == pivots.device(),
              "linalg.lu_solve: devices must match");
  const int64_t n = lu.size(-1);
  TORCH_CHECK(pivots.scalar_type() == at::kInt &&
                  pivots.sizes().equals(lu.sizes().slice(0, lu.dim() - 1)),
              "linalg.lu_solve: expected int32 pivots with shape LU.shape[:-1]");
  const auto b = adjoint ? rhs.mH() : rhs;
  const bool solve_left = left != adjoint;
  auto [shape, lu_shape] = at::native::_linalg_broadcast_batch_dims(b, lu);
  auto result = b.expand(shape);
  if (!result.numel()) {
    auto empty = at::empty(shape, b.options());
    return adjoint ? empty.mH() : empty;
  }
  result = result.reshape({-1, b.size(-2), b.size(-1)});
  auto pivot_shape = lu_shape;
  pivot_shape.pop_back();
  const auto flat_lu = lu.expand(lu_shape).reshape({-1, n, n});
  const auto flat_pivots = pivots.expand(pivot_shape).reshape({-1, n}).to(at::kLong) - 1;
  const auto rows = at::arange(n, flat_pivots.options());
  auto order = rows.expand(flat_pivots.sizes());
  // Right solves apply the inverse row permutation to their output columns.
  for (int64_t step = 0; step < n; ++step) {
    const int64_t column = solve_left ? step : n - 1 - step;
    order = order.gather(1, PivotSwap(rows, flat_pivots.select(1, column), column));
  }
  if (solve_left) result = GatherMatrix(result, 1, order);
  result = at::linalg_solve_triangular(flat_lu, result, !solve_left, solve_left, solve_left);
  result = at::linalg_solve_triangular(flat_lu, result, solve_left, solve_left, !solve_left);
  if (!solve_left) result = GatherMatrix(result, 2, order);
  result = result.reshape(shape);
  return adjoint ? result.mH() : result;
}

} // namespace ascend

"""

TEMPLATES = {
    "matrix_exp": """\
at::Tensor {kernel}(const at::Tensor& self) {{
  return ascend::MatrixExp(self);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
""",
    "matrix_exp_out": """\
at::Tensor& {kernel}(const at::Tensor& self, at::Tensor& out) {{
  TORCH_CHECK(out.device() == self.device(), "matrix_exp.out: expected the same device");
  TORCH_CHECK(at::canCast(self.scalar_type(), out.scalar_type()),
              "matrix_exp.out: result cannot be cast to the output dtype");
  auto result = ascend::MatrixExp(self);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
""",
    "linalg_qr": """\
std::tuple<at::Tensor, at::Tensor> {kernel}(const at::Tensor& A, c10::string_view mode) {{
  namespace ascend = at::native::flagos::ascend;
  TORCH_CHECK(A.dim() >= 2, "linalg.qr: input must have at least two dimensions");
  TORCH_CHECK(mode == "reduced" || mode == "complete" || mode == "r",
              "linalg.qr: expected reduced, complete, or r mode");
  TORCH_CHECK(A.is_floating_point() || A.is_complex(), "linalg.qr: expected floating or complex input");
  const int64_t m = A.size(-2), n = A.size(-1), k = std::min(m, n);
  int64_t mode_value = mode == "complete" ? 1 : (mode == "r" ? 2 : 0);
  auto q_shape = A.sizes().vec();
  q_shape.back() = mode == "complete" ? m : k;
  if (mode == "r") q_shape = {{0}};
  auto r_shape = A.sizes().vec();
  r_shape[r_shape.size() - 2] = mode == "complete" ? m : k;
  auto q = at::empty(q_shape, A.options());
  auto r = at::empty(r_shape, A.options());
  if (A.numel() == 0) {{
    if (mode == "complete") ascend::FillMatrixIdentity(q);
    r.zero_();
    return std::make_tuple(q, r);
  }}
  ascend::AclTensorWrapper input(A), q_out(q), r_out(r);
  EXEC_ASCEND_CMD({aclnn}, input.get(), mode_value, q_out.get(), r_out.get());
  return std::make_tuple(q, r);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
""",
    "linalg_svd": """\
std::tuple<at::Tensor, at::Tensor, at::Tensor> {kernel}(
    const at::Tensor& A, bool full_matrices, bool compute_uv,
    std::optional<c10::string_view> driver) {{
  namespace ascend = at::native::flagos::ascend;
  TORCH_CHECK(A.dim() >= 2, "linalg.svd: input must have at least two dimensions");
  TORCH_CHECK(A.is_floating_point() || A.is_complex(), "linalg.svd: expected floating or complex input");
  TORCH_CHECK(!driver.has_value(), "linalg.svd: CUDA driver selection is unavailable on Ascend");
  const int64_t m = A.size(-2), n = A.size(-1), k = std::min(m, n);
  auto s_shape = A.sizes().vec();
  s_shape.pop_back();
  s_shape.back() = k;
  auto u_shape = A.sizes().vec();
  u_shape.back() = full_matrices ? m : k;
  auto v_shape = A.sizes().vec();
  v_shape[v_shape.size() - 2] = n;
  v_shape.back() = full_matrices ? n : k;
  if (!compute_uv) {{ u_shape = {{0}}; v_shape = {{0}}; }}
  auto sigma = at::empty(s_shape, A.options());
  auto u = at::empty(u_shape, A.options());
  auto v = at::empty(v_shape, A.options());
  if (A.numel() == 0) {{
    if (compute_uv && full_matrices) {{
      ascend::FillMatrixIdentity(u);
      ascend::FillMatrixIdentity(v);
    }}
  }} else {{
    ascend::AclTensorWrapper input(A), s_out(sigma), u_out(u), v_out(v);
    EXEC_ASCEND_CMD({aclnn}, input.get(), full_matrices, compute_uv,
                    s_out.get(), u_out.get(), v_out.get());
  }}
  auto singular_values = A.is_complex() ? at::real(sigma).contiguous() : sigma;
  auto vh = compute_uv ? v.mH() : v;
  return std::make_tuple(u, singular_values, vh);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
""",
}

# Identity factories also serve MPS canonicalization. Construct the diagonal
# directly on the device, retaining complex/FP64 storage and strided out tensors.
for _category, _rectangular, _out in [
    ("eye", False, False),
    ("eye_m", True, False),
    ("eye_out", False, True),
    ("eye_m_out", True, True),
]:
    _parameters = "int64_t n, " + ("int64_t m, " if _rectangular else "")
    _parameters += (
        "at::Tensor& out"
        if _out
        else (
            "std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout, "
            "std::optional<at::Device> device, std::optional<bool> pin_memory"
        )
    )
    _body = "" if _rectangular else "  const int64_t m = n;\n"
    _body += (
        '  TORCH_CHECK(n >= 0 && m >= 0, "eye: dimensions must be non-negative");\n'
    )
    if _out:
        _body += "  out.resize_({{n, m}});\n"
    else:
        _body += """  auto options = at::TensorOptions()
    .dtype(dtype.value_or(c10::get_default_dtype_as_scalartype()))
    .layout(layout.value_or(at::kStrided))
    .device(device.value_or(at::Device(at::kPrivateUse1, 0)))
    .pinned_memory(pin_memory.value_or(false));
  auto out = at::empty({{n, m}}, options);
"""
    _body += "  ascend::FillMatrixIdentity(out);\n  return out;\n"
    TEMPLATES[_category] = (
        ("at::Tensor& " if _out else "at::Tensor ")
        + "{kernel}("
        + _parameters
        + ") {{\n"
        "  namespace ascend = at::native::flagos::ascend;\n" + _body + "}}\n"
        "REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})\n"
    )

TEMPLATES["solve_triangular"] = """\
at::Tensor {kernel}(const at::Tensor& self, const at::Tensor& B,
    bool upper, bool left, bool unitriangular) {{
  namespace ascend = at::native::flagos::ascend;
  TORCH_CHECK(self.dim() >= 2 && B.dim() >= 2, "linalg.solve_triangular: expected matrices");
  TORCH_CHECK(self.size(-1) == self.size(-2), "linalg.solve_triangular: A must be square");
  TORCH_CHECK(self.scalar_type() == B.scalar_type(), "linalg.solve_triangular: dtypes must match");
  TORCH_CHECK(self.device() == B.device(), "linalg.solve_triangular: devices must match");
  TORCH_CHECK(self.size(-1) == B.size(left ? -2 : -1),
              "linalg.solve_triangular: incompatible matrix dimensions");
  auto batch = at::infer_size(self.sizes().slice(0, self.dim() - 2),
                              B.sizes().slice(0, B.dim() - 2));
  auto a_shape = batch; a_shape.push_back(self.size(-2)); a_shape.push_back(self.size(-1));
  auto b_shape = batch; b_shape.push_back(B.size(-2)); b_shape.push_back(B.size(-1));
  auto a = self.resolve_conj().resolve_neg().expand(a_shape).contiguous();
  auto b = B.resolve_conj().resolve_neg().expand(b_shape).contiguous();
  if (!left) {{ a = a.transpose(-2, -1).contiguous(); b = b.transpose(-2, -1).contiguous(); }}
  // CANN's unitriangular variant rejects Double/complex on this SDK.
  // Materialize the implicit diagonal without modifying caller-owned A.
  if (unitriangular) {{
    a = a.clone();
    auto diagonal = a.diagonal(0, -2, -1);
    diagonal.copy_(at::ones(diagonal.sizes(), a.options()));
  }}
  auto out = at::empty(b.sizes(), b.options());
  if (out.numel() == 0) return left ? out : out.transpose(-2, -1);
  auto a_copy = at::empty(a.sizes(), a.options());
  ascend::AclTensorWrapper a_in(a), b_in(b), result(out), a_out(a_copy);
  EXEC_ASCEND_CMD({aclnn}, b_in.get(), a_in.get(), left ? upper : !upper,
                  false, false, result.get(), a_out.get());
  return left ? out : out.transpose(-2, -1);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

TEMPLATES["solve_triangular_out"] = """\
at::Tensor& {kernel}(const at::Tensor& self, const at::Tensor& B,
    bool upper, bool left, bool unitriangular, at::Tensor& out) {{
  TORCH_CHECK(out.scalar_type() == self.scalar_type(), "linalg.solve_triangular: out dtype must match");
  TORCH_CHECK(out.device() == self.device(), "linalg.solve_triangular: out device must match");
  auto result = at::linalg_solve_triangular(self, B, upper, left, unitriangular);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

TEMPLATES["linalg_solve_ex_result"] = """\
std::tuple<at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&> {kernel}(
    const at::Tensor& A, const at::Tensor& B, bool left, bool check_errors,
    at::Tensor& result, at::Tensor& lu, at::Tensor& pivots, at::Tensor& info) {{
  at::native::squareCheckInputs(A, "linalg.solve");
  at::native::checkFloatingOrComplex(A, "linalg.solve", false);
  TORCH_CHECK(A.device() == B.device() && result.device() == A.device() &&
                  lu.device() == A.device() && pivots.device() == A.device() && info.device() == A.device(),
              "linalg.solve: devices must match");
  TORCH_CHECK(A.scalar_type() == B.scalar_type() && result.scalar_type() == A.scalar_type() &&
                  lu.scalar_type() == A.scalar_type() && pivots.scalar_type() == at::kInt &&
                  info.scalar_type() == at::kInt,
              "linalg.solve: expected matching dtypes and int32 pivots and info");
  const bool vector = at::native::linalg_solve_is_vector_rhs(A, B);
  TORCH_CHECK(left || !vector, "linalg.solve: vector broadcasting requires left=True");
  const auto rhs = vector ? B.unsqueeze(-1) : B;
  at::native::checkInputsSolver(A, rhs, left, "linalg.solve");
  // Autograd consumes the same factors as ATen, including its transposed
  // factorization convention for contiguous real matrices.
  const bool use_transpose = A.is_contiguous() && !A.is_complex();
  auto [factors, row_pivots, status] = ascend::PivotedLU(use_transpose ? A.mT() : A);
  if (check_errors) at::_linalg_check_errors(status, "torch.linalg.solve_ex", A.dim() == 2);
  auto solved = ascend::SolvePivotedLU(factors, row_pivots, rhs, left, use_transpose);
  if (vector) solved = solved.squeeze(-1);
  at::native::resize_output(result, solved.sizes());
  at::native::resize_output(lu, factors.sizes());
  at::native::resize_output(pivots, row_pivots.sizes());
  at::native::resize_output(info, status.sizes());
  result.copy_(solved);
  lu.copy_(factors);
  pivots.copy_(row_pivots);
  info.copy_(status);
  return std::tie(result, lu, pivots, info);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

TEMPLATES["linalg_lu_solve"] = """\
at::Tensor {kernel}(const at::Tensor& lu, const at::Tensor& pivots,
    const at::Tensor& B, bool left, bool adjoint) {{
  return ascend::SolvePivotedLU(lu, pivots, B, left, adjoint);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

TEMPLATES["linalg_lu_solve_out"] = """\
at::Tensor& {kernel}(const at::Tensor& lu, const at::Tensor& pivots,
    const at::Tensor& B, bool left, bool adjoint, at::Tensor& out) {{
  TORCH_CHECK(out.device() == B.device() && out.scalar_type() == B.scalar_type(),
              "linalg.lu_solve: out dtype and device must match B");
  auto result = ascend::SolvePivotedLU(lu, pivots, B, left, adjoint);
  at::native::resize_output(out, result.sizes());
  out.copy_(result);
  return out;
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

# Shift a normalized Hermitian matrix into the positive-definite cone. Its SVD
# then supplies its orthonormal eigenbasis, with eigenvalues shifted back. The
# row-sum bound makes the shifted spectrum lie in [1, 3] for either input sign.
# All matrix work remains on-device and retains the original component dtype.
TEMPLATES["linalg_eigh"] = """\
std::tuple<at::Tensor, at::Tensor> {kernel}(const at::Tensor& A,
    c10::string_view UPLO, bool compute_v) {{
  TORCH_CHECK(A.dim() >= 2 && A.size(-1) == A.size(-2), "linalg.eigh: expected square matrices");
  TORCH_CHECK(A.scalar_type() == at::kFloat || A.scalar_type() == at::kDouble ||
              A.scalar_type() == at::kComplexFloat || A.scalar_type() == at::kComplexDouble,
              "linalg.eigh: expected float32, float64, complex64 or complex128");
  const bool lower = UPLO == "L" || UPLO == "l";
  TORCH_CHECK(lower || UPLO == "U" || UPLO == "u", "linalg.eigh: UPLO must be L or U");
  auto value_shape = A.sizes().vec(); value_shape.pop_back();
  auto values = at::empty(value_shape, A.options().dtype(c10::toRealValueType(A.scalar_type())));
  auto vectors = compute_v ? at::empty(A.sizes(), A.options()) : at::empty({{0}}, A.options());
  if (A.numel() == 0) return std::make_tuple(values, vectors);
  auto triangle = lower ? at::tril(A, -1) : at::triu(A, 1);
  auto hermitian = triangle + triangle.mH();
  auto diagonal = hermitian.diagonal(0, -2, -1);
  diagonal.copy_(at::real(A.diagonal(0, -2, -1)));
  auto scale = at::amax(at::sum(at::abs(hermitian), {{-1}}, true), {{-2}}, true);
  TORCH_CHECK(at::all(scale < std::numeric_limits<double>::infinity()).item<bool>(),
              "linalg.eigh: input must contain finite values");
  scale = at::where(scale == 0, at::ones_like(scale), scale);
  auto shifted = hermitian / scale + 2 * at::eye(A.size(-1), A.options());
  auto [u, singular, vh] = at::_linalg_svd(shifted, false, true, std::nullopt);
  values = (at::flip(singular, {{-1}}) - 2) * scale.squeeze(-1);
  if (compute_v) vectors = at::flip(u, {{-1}});
  return std::make_tuple(values, vectors);
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

# Device reductions needed by matrix-free dynamics, with strided/lazy views
# handled by the existing complex arithmetic and metadata kernels.
for _name in ("vdot", "trace"):
    _args = "const at::Tensor& self" + (
        ", const at::Tensor& other" if _name == "vdot" else ""
    )
    _check = (
        '  TORCH_CHECK(self.dim() == 1 && other.dim() == 1 && self.numel() == other.numel(), "vdot: expected equal-sized vectors");\n'
        '  TORCH_CHECK(self.device() == other.device() && self.scalar_type() == other.scalar_type(), "vdot: expected matching devices and dtypes");\n'
        if _name == "vdot"
        else '  TORCH_CHECK(self.dim() == 2, "trace: expected a matrix");\n'
    )
    _check += '  TORCH_CHECK(self.scalar_type() != at::kBool, "reduction: bool input is unsupported");\n'
    _dtype = (
        "self.scalar_type()"
        if _name == "vdot"
        else "(self.is_floating_point() || self.is_complex() ? self.scalar_type() : at::kLong)"
    )
    _value = (
        "at::sum(at::conj(self) * other, self.scalar_type())"
        if _name == "vdot"
        else "at::sum(self.diagonal(), " + _dtype + ")"
    )
    TEMPLATES["device_" + _name] = (
        "at::Tensor {kernel}("
        + _args
        + ") {{\n"
        + _check
        + "  return "
        + _value
        + ";\n}}\n"
        + "REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})\n"
    )
    TEMPLATES["device_" + _name + "_out"] = (
        "at::Tensor& {kernel}("
        + _args
        + ", at::Tensor& out) {{\n"
        + _check
        + "  TORCH_CHECK(out.device() == self.device() && out.scalar_type() == "
        + _dtype
        + ', "reduction.out: expected matching device and dtype");\n'
        + "  auto value = "
        + _value
        + ";\n  out.resize_({{}});\n  out.copy_(value);\n  return out;\n}}\n"
        + "REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})\n"
    )

# Logit and its backward retain the ATen clamp/domain semantics in device ops.
_HELPER_LOGIT = r"""
namespace ascend {
static at::Tensor DeviceLogit(const at::Tensor& self, std::optional<double> eps) {
  TORCH_CHECK(!self.is_complex(), "logit: complex input is unsupported");
  auto x = self.is_floating_point() ? self : self.to(at::kFloat);
  if (eps.has_value() && eps.value() >= 0) {
    auto low = at::full_like(x, eps.value());
    auto high = at::full_like(x, 1 - eps.value());
    // PyTorch 2.10's aarch64 CPU reference uses vectorized FP64 clipping
    // and scalar FP32 clipping; keep its inverted-bound behavior observable.
    x = x.scalar_type() == at::kDouble
        ? at::minimum(at::maximum(x, low), high)
        : at::where(x < eps.value(), low, at::where(x > 1 - eps.value(), high, x));
  }
  return at::log(x / (1 - x));
}
static at::Tensor DeviceLogitBackward(const at::Tensor& grad, const at::Tensor& self,
                                     std::optional<double> eps) {
  TORCH_CHECK(self.is_floating_point(), "logit_backward: expected floating input");
  auto value = grad / (self * (1 - self));
  const double bound = eps.value_or(-1);
  if (bound < 0) {
    return at::where((self < 0) | (self > 1),
        at::full_like(value, std::numeric_limits<double>::quiet_NaN()), value);
  }
  // The same pinned reference returns zero for a clamped FP64 NaN and
  // propagates the NaN in FP32. Neither choice changes finite-input gradients.
  if (self.scalar_type() == at::kDouble) {
    return at::where((self >= bound) & (self <= 1 - bound), value, at::zeros_like(value));
  }
  return at::where((self < bound) | (self > 1 - bound), at::zeros_like(value), value);
}
} // namespace ascend
"""
HELPERS += _HELPER_LOGIT
for _name, _backward, _out, _inplace in [
    ("logit_device", False, False, False),
    ("logit_device_out", False, True, False),
    ("logit_device_inplace", False, False, True),
    ("logit_device_backward", True, False, False),
    ("logit_device_backward_out", True, True, False),
]:
    _args = "const at::Tensor& grad, " if _backward else ""
    _args += (
        "at::Tensor& self" if _inplace else "const at::Tensor& self"
    ) + ", std::optional<double> eps"
    if _out:
        _args += ", at::Tensor& out"
    _call = (
        "ascend::DeviceLogitBackward(grad, self, eps)"
        if _backward
        else "ascend::DeviceLogit(self, eps)"
    )
    _body = "  auto value = " + _call + ";\n"
    if _inplace:
        _body = (
            '  TORCH_CHECK(self.is_floating_point(), "logit_: expected floating input");\n'
            + _body
        )
        _body += "  self.copy_(value);\n  return self;\n"
    elif _out:
        _body += '  TORCH_CHECK(out.device() == value.device() && at::canCast(value.scalar_type(), out.scalar_type()), "logit.out: incompatible output");\n'
        _body += "  out.resize_(value.sizes());\n  out.copy_(value);\n  return out;\n"
    else:
        _body += "  return value;\n"
    TEMPLATES[_name] = (
        ("at::Tensor& " if _out or _inplace else "at::Tensor ")
        + "{kernel}("
        + _args
        + ") {{\n"
        + _body
        + "}}\n"
        + "REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})\n"
    )

TEMPLATES["remainder_scalar"] = """\
at::Tensor {kernel}(const at::Tensor& self, const at::Scalar& other) {{
  auto dtype = at::result_type(self, other);
  auto compute_dtype = c10::isIntegralType(dtype, false) && c10::elementSize(dtype) < 4 ? at::kInt : dtype;
  auto source = self.to(compute_dtype);
  auto out = at::empty(self.sizes(), self.options().dtype(dtype));
  ascend::AclTensorWrapper input(source), output(out);
  ascend::AclScalarWrapper scalar(other, compute_dtype);
  EXEC_ASCEND_CMD({aclnn}, input.get(), scalar.get(), output.get());
  return out;
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""

TEMPLATES["remainder_tensor"] = """\
at::Tensor {kernel}(const at::Tensor& self, const at::Tensor& other) {{
  TORCH_CHECK(self.device() == other.device(), "remainder: expected the same device");
  auto dtype = at::result_type(self, other);
  auto compute_dtype = c10::isIntegralType(dtype, false) && c10::elementSize(dtype) < 4 ? at::kInt : dtype;
  auto shape = at::infer_size(self.sizes(), other.sizes());
  auto left = self.to(compute_dtype).expand(shape).contiguous();
  auto right = other.to(compute_dtype).expand(shape).contiguous();
  auto out = at::empty(shape, self.options().dtype(dtype));
  ascend::AclTensorWrapper a(left), b(right), result(out);
  EXEC_ASCEND_CMD({aclnn}, a.get(), b.get(), result.get());
  return out;
}}
REGISTER_IMPL_TO_DISPATCHER({fn}, {disp}, Backend::kAscend, {kernel})
"""
