# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit coverage for scripts/codegen/gen_vendor_confs.py.

The generator turns shared FlagGems coverage sources plus each platform's own
conf into one full-coverage conf per platform, where every op torch_fl can route
is listed exactly once as `flaggems_cpp`, `flaggems`, `tileops`,
`<vendor>`/`cuda` or `none`. Stating `none` explicitly is the point: "absent
from the file" and "known to be unsupported" used to look identical, so operator
support could not be counted and sparse confs rotted silently against a growing
codegen.

The load-bearing property is that **a conf cannot claim more than the platform
registers**. FlagGems coverage is measured on CUDA, so it is a ceiling, not a
per-platform routing set: the FlagGems wrapper is reached through the op's
PrivateUse1 registration, so routing an unregistered op to `flaggems` names a
kernel no call arrives at while the file reports it as covered. Vendor
registration sets are therefore read from the generated `*_register.inc` files
csrc/aten/register.cc includes -- the same list the compiler sees --
and test_vendor_routing_never_exceeds_registration pins the containment.

That also decides which platforms get a generated conf at all. `none` boxes to
cpu_fallback only where registration *skips* the op; metax, tsingmicro and dcu
register the full generated list, so `none` there would raise instead. They are
either boxing platforms (fallback `cuda`, no `none`) or hand-written.

For boxing platforms the generator still reads the file it rewrites, so two
measured sets have to survive the round trip:

  * the triton gap set, spelled `cuda` on an op FlagGems covers (MetaX
    Xnack/ATU faults, DCU hcu VMFault);
  * the measured FlagGems-C++ subset, which is NOT the shared fg_cpp set --
    backends_metax_flaggems_cpp.conf verifies 17 of 18 on-device and
    deliberately keeps `mm` boxed.

Both are sets the generator could plausibly re-derive from shared sources, and
doing so would silently reroute working kernels. These tests pin them.

Run: pytest tests/unit/test_gen_vendor_confs.py
"""

import importlib.util
from collections import Counter
from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "codegen" / "gen_vendor_confs.py"


def _load():
    """Import the generator by path -- scripts/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("gen_vendor_confs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g = pytest.importorskip("importlib") and _load()
policy = importlib.import_module("native_host_policy")
CONF_DIR = REPO_ROOT / "torch_fl" / "configs"


# ---------------------------------------------------------------------------
# route(): the four-key priority
# ---------------------------------------------------------------------------


def test_route_priority_is_cpp_then_python_then_tileops_then_vendor_then_none():
    fg_cpp, fg_py, native = {"a"}, {"b"}, {"c", "t"}
    tileops = {"t"}
    reg = {"a", "b", "c", "d", "t"}
    assert (
        g.route("a", "mthreads", fg_cpp, fg_py, native, reg, tileops) == "flaggems_cpp"
    )
    assert g.route("b", "mthreads", fg_cpp, fg_py, native, reg, tileops) == "flaggems"
    # tileops outranks the vendor kernel, and still records that it exists.
    assert (
        g.route("t", "mthreads", fg_cpp, fg_py, native, reg, tileops)
        == "tileops  # mthreads"
    )
    assert g.route("c", "mthreads", fg_cpp, fg_py, native, reg, tileops) == "mthreads"
    assert g.route("d", "mthreads", fg_cpp, fg_py, native, reg, tileops) == "none"


def test_route_loses_tileops_to_flaggems_and_withholds_it_when_unregistered():
    """tileops sits below both FlagGems keys and above the vendor, and is subject
    to the same registration ceiling as every other accelerated route."""
    both = {"t"}
    assert g.route("t", "mthreads", both, set(), set(), both, both) == "flaggems_cpp"
    assert g.route("t", "mthreads", set(), both, set(), both, both) == "flaggems"
    # unregistered: no route may be claimed, tileops included
    assert g.route("t", "mthreads", set(), set(), set(), set(), both) == "none"


def test_route_omits_tileops_when_the_platform_cannot_compile_the_slot():
    """TILEOPS_PLATFORMS gates the key. setup.py forces FLAGOS_BUILD_TILEOPS=OFF for
    every non-cuda accelerator, where kTileOps degrades to an equally empty
    cuda_fn_ -- so an ungated key would route a real op at nothing."""
    assert not g.TILEOPS_PLATFORMS
    for platform, (_, routes, _) in g.build_all(CONF_DIR).items():
        if platform.endswith("_tileops"):
            continue
        keys = {v.split("#", 1)[0].strip() for v in routes.values()}
        assert "tileops" not in keys


def test_route_withholds_flaggems_from_unregistered_ops():
    """The whole point of the rework: FlagGems coverage is a CUDA-measured
    ceiling. An op this platform never claims on PrivateUse1 cannot reach the
    FlagGems wrapper, so claiming `flaggems` would report coverage for a call
    path that boxes to CPU."""
    fg_cpp, fg_py = {"a"}, {"b"}
    assert g.route("a", "mthreads", fg_cpp, fg_py, set(), set()) == "none"
    assert g.route("b", "mthreads", fg_cpp, fg_py, set(), set()) == "none"
    # ...and it is the registration set that decides, not the coverage set.
    assert g.route("b", "mthreads", fg_cpp, fg_py, set(), {"b"}) == "flaggems"


def test_route_annotates_vendor_kernels_that_lose_to_flaggems():
    """The annotation is what tells a reader (and FLAGOS_FORCE_BACKEND=vendor)
    that a kernel exists behind an op FlagGems currently wins."""
    both = {"mm"}
    assert (
        g.route("mm", "mthreads", both, set(), both, both) == "flaggems_cpp  # mthreads"
    )
    assert g.route("mm", "mthreads", set(), both, both, both) == "flaggems  # mthreads"


# ---------------------------------------------------------------------------
# Recovery helpers: both spellings, so the round trip is lossless
# ---------------------------------------------------------------------------


def test_registered_impls_reads_the_generated_registrations(tmp_path):
    inc = tmp_path / "x_register.inc"
    inc.write_text(
        "// comment mentioning m.impl in prose\n"
        'm.impl("abs", TORCH_FN(wrapper_abs));\n'
        'm.impl( "add.Tensor" , TORCH_FN(wrapper_add));\n'
    )
    assert g.registered_impls(inc) == {"abs", "add.Tensor"}


def test_registered_impls_is_empty_for_a_missing_inc(tmp_path):
    """A vendor built without its codegen artifacts registers nothing, which must
    read as no coverage rather than crash the generator."""
    assert g.registered_impls(tmp_path / "absent.inc") == set()


def test_vendor_registered_ops_includes_the_flaggems_inc():
    """MUSA claims a second file whose wrappers route to the FlagGems Python
    slot. Those ops are registered without being native kernels, so the
    registered set must be strictly wider than the native set."""
    native = g.vendor_native_ops("mthreads")
    registered = g.vendor_registered_ops("mthreads")
    assert native < registered


def test_musa_eigvals_does_not_recursively_dispatch_to_flaggems():
    assert "_linalg_eigvals" not in g.vendor_registered_ops("mthreads")
    assert g.build_all(CONF_DIR)["mthreads"][1]["_linalg_eigvals"] == "none"


def test_musa_complex_views_use_native_metadata_kernels():
    """Complex rotary views cannot fall through to CPU because they alias storage."""
    routes = g.build_all(CONF_DIR)["mthreads"][1]
    native = g.vendor_native_ops("mthreads")
    for op in ("view_as_complex", "view_as_real"):
        assert op in native
        assert routes[op] == "mthreads"


def test_musa_registers_all_flaggems_ops_except_known_failures():
    """MUSA registers every FlagGems Python op, then routes it to flaggems except
    for the ops in NATIVE_TRITON_GAPS['musa'].

    Strategy: register everything → run CI → move failures to NATIVE_TRITON_GAPS.
    This maximizes coverage while maintaining correctness via the fallback list.

    Known failures (as of 2026-09-15 on MTT S5000, FlagGems 4d9c34775 +
    flagtree 0.6.2a3+mthreads3.6); the full diagnosis for each lives on the set
    itself in scripts/codegen/gen_vendor_confs.py:
      - _conj: flag_gems materializes the conjugation that ATen keeps as a lazy
        view, so test_math_bits_contract's `is_conj()` contract breaks. No mudnn
        kernel either, so this one routes to `none` and ATen's composite runs.
      - add/sub/div/mul.Tensor and their in-place forms add_/sub_/div_/mul_.Tensor:
        a Python-float operand arrives as a float64 0-dim tensor (ATen
        wrapped-number boxing) and flag_gems' pointwise promotion does not honour
        is_wrapped_number, so the kernel promotes to fp64 and mthreads' LLVM
        lowering has no double overload for llvm.musa.float2bfloat16. bf16 only.
        The .Scalar forms are unaffected, but ATen boxes them (and
        _foreach_add_, and so AdamW's foreach path) onto the .Tensor overload, so
        the in-place entries are what actually keep those callers off the failing
        kernel. mul_.Tensor is listed even though mul.Tensor is already native.
      - div.Tensor_mode/div_.Tensor_mode/floor_divide/floor_divide_.Tensor
        (issue #266): on integer inputs flag_gems loses the trailing store, so
        every non-power-of-two numel returns a stale last element. Both
        rounding-mode overloads and the base/in-place floor_divide spellings hit
        it, and the Scalar forms decompose onto them, so `a // b`, `a // 2`,
        torch.floor_divide(a, b) and a.div_(b, rounding_mode='floor') all do.
      - sort/sort.stable: flag_gems' radix sort casts its histogram to uint32
        internally and mudnn's CAST has no UInt16/32/64 case, so the cast raises
        before the sort runs. mudnn's own sort is correct here; argsort and
        msort decompose onto sort.
      - where.self_out: added 2026-09-19 from the MUSA CI run (flag_gems
        5.4.0rc2.post1+g437ba3938), not from a MTT S5000 sweep like the entries
        above -- the wrapper computes the broadcast shape only when `out is
        None` and hands a caller-supplied destination straight to
        `pointwise_dynamic.prepare_args`, which validates instead of resizing,
        so ATen's out= contract (grow a wrong-sized `out`) raises. This is a
        contract gap rather than a failure of the kernel's arithmetic, and
        mudnn's ternary SELECT serves the overload.

    index_add/index_add_ and randn/randn_like were removed from this set on
    2026-09-15: re-measured on MTT S5000 against both the current FlagGems and
    the CI pin, neither recorded signature reproduces, so both pairs route back
    to flaggems (the index pair was previously `none`, not `musa`). See the set
    itself in scripts/codegen/gen_vendor_confs.py for the per-op evidence and
    docs/reference/operator-support.md for the report.

    Ops in NATIVE_TRITON_GAPS are NOT registered (to avoid "backend not registered"
    errors when they route to none/musa).
    """
    routes = g.build_all(CONF_DIR)["mthreads"][1]
    native = g.vendor_native_ops("mthreads")
    # The ceiling this platform's conf was actually built from: cuda reads the
    # measured package set, every other vendor the frozen pre-2026-10-22 one.
    flaggems_py = g.flaggems_python_ops_for("mthreads")
    registered = g.vendor_registered_ops("mthreads")
    gaps = g.NATIVE_TRITON_GAPS.get("mthreads", set())

    # The shared ceiling is discovered from the installed flag_gems package, so it
    # is wider than any one vendor's measured cohort. Ops it gained after MUSA's
    # last FlagGems run are held on the mudnn kernel (FLAGGEMS_PENDING_NATIVE_OPS,
    # scripts/gen_vendor_confs.py) and are neither registered nor routed here, so
    # they are out of scope for this test. The cohort below is derived rather than
    # pinned: widening either coverage set moves it without an edit here.
    pending = (
        g.FLAGGEMS_PENDING_NATIVE_OPS
        if "mthreads" in g.FLAGGEMS_PENDING_NATIVE_VENDORS
        else set()
    )
    cohort = flaggems_py - pending

    # All FlagGems ops in the measured cohort, except those in gaps, are registered
    expected_registered_from_flaggems = cohort - gaps
    missing = sorted(expected_registered_from_flaggems - registered)
    assert not missing, f"FlagGems ops not registered: {missing}"

    # Count flaggems routes
    flaggems_routes = {
        op for op, key in routes.items() if policy.route_backends(key)[0] == "flaggems"
    }

    short = sorted(expected_registered_from_flaggems - flaggems_routes)
    extra = sorted(flaggems_routes - expected_registered_from_flaggems)
    assert not short and not extra, (
        f"cohort not routed to flaggems: {short}; "
        f"routed to flaggems outside the cohort: {extra}"
    )
    assert gaps == {
        "_conj",
        "_linalg_eigvals",
        "add.Tensor",
        "add_.Tensor",
        "addmm",
        "baddbmm",
        "div.Tensor",
        "div.Tensor_mode",
        "div_.Tensor",
        "div_.Tensor_mode",
        "floor_divide",
        "floor_divide_.Tensor",
        "mul_.Tensor",
        "sort",
        "sort.stable",
        "sub.Tensor",
        "sub_.Tensor",
        "where.self_out",
    }

    # Known failures should NOT be routed to flaggems or be registered
    for op in gaps:
        assert op not in flaggems_routes, (
            f"{op} in NATIVE_TRITON_GAPS but routed to flaggems"
        )
        # Ops in gaps that mudnn doesn't have will be unregistered
        if op not in native:
            assert op not in registered, (
                f"{op} in gaps without native impl should be unregistered"
            )

    # Coverage: every FlagGems op outside the gaps reaches the flaggems key, and
    # mudnn still backs the ops FlagGems has no kernel for. The absolute
    # accelerated total is reported in the PR; what is pinned here is the
    # invariant, so that adding an op to either coverage set never needs an edit.
    mudnn_only = native - flaggems_py
    assert mudnn_only, "mudnn must still back the ops FlagGems does not cover"
    unrouted = sorted(
        op for op in expected_registered_from_flaggems if routes.get(op) == "none"
    )
    assert not unrouted, f"FlagGems ops left with no route: {unrouted}"


def test_ascend_matmul_is_native_though_absent_from_its_inc():
    """matmul is claimed straight from register.cc under `#if defined(USE_ASCEND)`
    so the call hits fused aclnnMatmul instead of decomposing. WrapperMatmul
    reads this conf to decide, so losing the entry makes the kernel
    unreachable."""
    assert {"matmul", "matmul_backward"} <= g.vendor_native_ops("ascend")
    routes = g.build_all(CONF_DIR)["ascend"][1]
    assert routes["matmul"] == "ascend"


def test_cuda_abi_triton_gaps_only_counts_ops_flaggems_covers(tmp_path):
    (tmp_path / "b.conf").write_text(
        "real_gap = cuda\n"  # FlagGems covers it, pinned to cuda anyway
        "never_covered = cuda\n"  # just uncovered, not a gap
        "routed = flaggems\n"
    )
    gaps = g.cuda_abi_triton_gaps(tmp_path, "b.conf", {"real_gap"}, set())
    assert gaps == {"real_gap"}


def test_cuda_abi_cpp_ops_recovers_measured_subset(tmp_path):
    """Returns METAX_CPP_MEASURED ∩ fg_cpp for backends_metax.conf; empty for all others."""
    # Superset fg_cpp — only measured ops should survive the intersection.
    fg_cpp = g.METAX_CPP_MEASURED | {"extra_op_not_measured"}
    result = g.cuda_abi_cpp_ops(tmp_path, "backends_metax.conf", fg_cpp)
    assert result == g.METAX_CPP_MEASURED
    # Any other filename returns empty regardless of fg_cpp contents.
    assert g.cuda_abi_cpp_ops(tmp_path, "backends_other.conf", fg_cpp) == set()


def test_native_measured_python_ops_is_not_gated_on_the_platform_set(monkeypatch):
    """A measured op routes even for a vendor outside FLAGGEMS_PYTHON_PLATFORMS.

    The regression this pins: the row used to intersect against ``fg_py_here``,
    which ``build_all`` leaves empty for a vendor that is not in
    FLAGGEMS_PYTHON_PLATFORMS. Kunlunxin is exactly that vendor -- it has a
    measured escape hatch (NATIVE_FLAGGEMS_MEASURED) but no platform-set
    membership -- so every op added to KUNLUNXIN_FLAGGEMS_MEASURED was ANDed away
    and the documented extension point silently did nothing. Asserting on the
    helper rather than on a generated conf keeps the check independent of that
    set being empty in the shipped tree.
    """
    assert "kunlunxin" not in g.FLAGGEMS_PYTHON_PLATFORMS
    # An op from inside the ceiling, and the vendor's native set, so both halves
    # of the real intersection are exercised.
    measured = {"neg", "where.self"}
    assert measured <= g.flaggems_python_ops_for("kunlunxin")
    monkeypatch.setitem(g.NATIVE_FLAGGEMS_MEASURED, "kunlunxin", measured)
    assert g.native_measured_python_ops("kunlunxin") == measured


def test_kunlunxin_linalg_uses_xpu_with_and_without_xdnn():
    directory = REPO_ROOT / "csrc/aten/backends/kunlunxin/generated"
    claims = g.registered_impls(directory / "kunlunxin_flaggems_register.inc")
    conf = (CONF_DIR / "backends_kunlunxin.conf").read_text().splitlines()
    for op in ("_linalg_eigvals", "linalg_ldl_factor_ex"):
        assert op not in claims
        assert op in g.vendor_native_ops("kunlunxin")
        assert f"{op} = kunlunxin" in conf
        staged = g.render_kunlunxin_without_xdnn({op: "kunlunxin"})
        assert f"{op} = kunlunxin" in staged.splitlines()
    for op in ("erfinv_", "sum"):
        assert op not in claims
        assert f"{op} = flaggems; Double:kunlunxin  # kunlunxin" in conf


def test_native_measured_python_ops_is_bounded_by_the_ceiling(monkeypatch):
    """An op dropped from FLAGGEMS_PYTHON_OPS cannot linger on a measured route.

    That is the guard the row already stated ("an op dropped from the FlagGems
    set cannot linger here"); fixing the platform gate must not lose it.
    """
    monkeypatch.setitem(
        g.NATIVE_FLAGGEMS_MEASURED, "kunlunxin", {"neg", "not_a_flaggems_op"}
    )
    assert "not_a_flaggems_op" not in g.FLAGGEMS_PYTHON_OPS
    assert g.native_measured_python_ops("kunlunxin") == {"neg"}


def test_native_measured_python_ops_is_empty_for_an_unknown_vendor():
    """An unknown vendor claims nothing.

    Kunlunxin used to be the example here because it had no measurement; it now
    has one (the P800 route survey), so the empty case is spelled on a name that
    does not exist rather than on a vendor whose state can legitimately change.
    """
    assert g.native_measured_python_ops("not_a_vendor") == set()


def test_kunlunxin_measured_set_is_a_measured_subset_of_the_ceiling():
    """The shipped Kunlunxin routes are ones a survey vouched for, and no others.

    Measured entries stay inside the FlagGems ceiling. The vendor fragment
    provides the shared wrapper for the int64 comparison dtype routes.
    """
    measured = g.NATIVE_FLAGGEMS_MEASURED["kunlunxin"]
    assert measured, "the Kunlunxin routes are gone; did the survey get reverted?"
    assert measured <= g.flaggems_python_ops_for("kunlunxin")
    dual_routes = measured & g.vendor_native_ops("kunlunxin")
    assert dual_routes == g.KUNLUNXIN_DTYPE_ROUTES.keys()
    path = g.CONF_DIR / "backends_kunlunxin.conf"
    conf = path.read_text()
    staged = g.render_native_host_config("kunlunxin", g.parse_conf(path))
    for op in dual_routes:
        assert f"{op} = flaggems; {g.KUNLUNXIN_DTYPE_ROUTES[op]}  # kunlunxin\n" in conf
        assert f"{op} = flaggems; {g.KUNLUNXIN_DTYPE_ROUTES[op]}\n" in staged
    assert "kunlunxin" not in g.FLAGGEMS_PYTHON_PLATFORMS
    assert g.native_measured_python_ops("kunlunxin") == measured


# ---------------------------------------------------------------------------
# The shipped confs
# ---------------------------------------------------------------------------


def test_hold_list_matches_codegen_ops():
    """``FLAGGEMS_HOLDS`` is a data copy of codegen_ops' own hold sets.

    The generators read the data copy because ``codegen_ops`` cannot be imported
    everywhere (it exits from import when torchgen is absent, and an empty hold
    list silently changes the generated confs). This keeps the two equal: adding
    an op to ``FLAGGEMS_RUNTIME_BROKEN`` without updating the copy is a routing
    change that would otherwise ship unreviewed.
    """
    import ast

    from backend_coverage import FLAGGEMS_HOLDS

    src = (REPO_ROOT / "scripts/codegen/codegen_ops.py").read_text()
    tree = ast.parse(src)
    runtime_broken = None
    recursive = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "FLAGGEMS_RUNTIME_BROKEN" for t in node.targets
        ):
            runtime_broken = set(ast.literal_eval(node.value))
        if isinstance(node, ast.AnnAssign) and (
            getattr(node.target, "id", None) == "FLAGGEMS_RECURSIVE_FALLBACK"
        ):
            if isinstance(node.value, ast.Call) and not node.value.args:
                recursive = set()
            else:
                recursive = set(ast.literal_eval(node.value))
    assert runtime_broken is not None, "FLAGGEMS_RUNTIME_BROKEN not found"
    expected = runtime_broken | recursive
    assert set(FLAGGEMS_HOLDS) == expected, (
        "backend_coverage.FLAGGEMS_HOLDS and codegen_ops' hold sets disagree: "
        f"only in data {sorted(set(FLAGGEMS_HOLDS) - expected)}, "
        f"only in codegen_ops {sorted(expected - set(FLAGGEMS_HOLDS))}"
    )


def test_shipped_confs_are_up_to_date():
    """Same contract as `gen_vendor_confs.py --check` in CI."""
    built = g.build_all(CONF_DIR)
    stale = [
        f"backends_{p}.conf"
        for p, (text, _, _) in built.items()
        if (CONF_DIR / f"backends_{p}.conf").read_text() != text
    ]
    assert not stale, f"stale: {stale}; run scripts/codegen/gen_vendor_confs.py"


def test_enflame_native_host_experiment_preserves_every_unmeasured_route(
    tmp_path, monkeypatch
):
    built = g.build_all(CONF_DIR)
    path = tmp_path / "experiment.conf"
    monkeypatch.setattr(
        "sys.argv", [str(SCRIPT), "--enflame-native-host-conf", str(path)]
    )
    assert g.main() == 0
    routes = {}
    for line in path.read_text().splitlines():
        op, sep, value = line.split("#", 1)[0].partition("=")
        if sep:
            routes[op.strip()] = value.strip()
    assert set(routes) == set(built["enflame"][1])
    for op, value in built["enflame"][1].items():
        expected = (
            "flaggems; Long:enflame"
            if op in g.ENFLAME_NATIVE_HOST_FLAGGEMS
            else value.split("#", 1)[0].strip()
        )
        if op == "add.Tensor":
            expected = "flaggems; Int:enflame; Long:enflame"
        assert routes[op] == expected, op
    assert len(g.ENFLAME_NATIVE_HOST_FLAGGEMS) == 9
    assert (
        built["enflame"][1]["silu"].split("#", 1)[0].strip()
        == "flaggems; BFloat16:enflame"
    )
    assert built["enflame"][1]["_softmax"] == "enflame"


def test_generation_is_idempotent():
    """Regenerating from already-generated confs reproduces them exactly.

    This is the round trip: build_all() re-reads the confs it wrote, so any
    measured set it fails to recover shows up here as a second-run diff.
    """
    first = {p: t for p, (t, _, _) in g.build_all(CONF_DIR).items()}
    second = {p: t for p, (t, _, _) in g.build_all(CONF_DIR).items()}
    assert first == second


@pytest.mark.parametrize(
    "route",
    [
        "boxing",
        "cuda",
        "flaggems; Float:boxing",
        "flaggems; BFloat16:cuda",
        "flaggems; Float:CUDA",
    ],
)
def test_default_boxing_guard_checks_dtype_branches(route):
    with pytest.raises(SystemExit, match="to boxing"):
        g._reject_boxing_routes("backends_nvidia.conf", {"mm": route})


def test_native_nvidia_dtype_route_is_distinct_from_boxing():
    g._reject_boxing_routes("backends_nvidia.conf", {"mm": "flaggems; BFloat16:nvidia"})


def test_ascend_fsdp_routes_in_ordinary_and_native_host_wheels():
    ordinary, routes, _ = g.build_all(CONF_DIR)["ascend"]
    native = g.render_native_host_config("ascend", routes)
    for op in ("addmm", "zeros_like"):
        assert op in g.vendor_native_ops("ascend")
        expected = f"{op} = flaggems; Float,Half,BFloat16:ascend  # ascend"
        assert expected in ordinary.splitlines()
        assert expected in native.splitlines()


def test_ascend_fp32_inplace_routes_in_ordinary_and_native_host_wheels():
    ordinary, routes, _ = g.build_all(CONF_DIR)["ascend"]
    native = g.render_native_host_config("ascend", routes)
    for op in ("clamp_", "clamp_.Tensor", "clamp_min_", "erfinv_"):
        assert op in g.vendor_native_ops("ascend")
        expected = f"{op} = flaggems; Float:ascend  # ascend"
        assert expected in ordinary.splitlines()
        assert expected in native.splitlines()


def test_ascend_softmax_precision_exception_preserves_flaggems_base():
    text, routes, _ = g.build_all(CONF_DIR)["ascend"]
    assert routes["_softmax"] == "flaggems; Float:ascend  # ascend"
    assert "_softmax = flaggems; Float:ascend  # ascend" in text
    assert policy.route_backends(routes["_softmax"]) == ["flaggems", "ascend"]
    assert policy.route_backends(routes["rsqrt"])[0] == "flaggems"
    assert policy.route_backends(routes["mean.dim"])[0] == "flaggems"
    count = int(re.search(r"(?m)^#\s+flaggems\s+(\d+)$", text).group(1))
    assert count == sum(
        policy.route_backends(value)[0] == "flaggems" for value in routes.values()
    )


@pytest.mark.parametrize("vendor", sorted(g.VENDORS))
def test_every_vendor_conf_covers_the_whole_op_list(vendor):
    built = g.build_all(CONF_DIR)
    routes = built[vendor][1]
    op_count = len(next(iter(built.values()))[1])
    assert len(routes) == op_count
    allowed = {"flaggems_cpp", "flaggems", "tileops", vendor, "none"}
    for op, value in routes.items():
        for key in policy.route_backends(value):
            assert key in allowed, f"{vendor}: {op} routed to unexpected {key!r}"


@pytest.mark.parametrize("platform", sorted(g.CUDA_ABI_PLATFORMS))
def test_default_confs_never_route_boxing(platform):
    """The default conf states the platform's real accelerator coverage.

    Only Hygon has a DTK FFT fragment in this group. Its three primary
    routes must match those registered kernels exactly.
    """
    routes = g.build_all(CONF_DIR)[platform][1]
    assert routes, f"{platform} produced no routes"
    sdk = set()
    if platform == "hygon":
        sdk = g.registered_impls(
            g.CSRC_DIR / g.PLATFORM_REGISTRATIONS[platform]["vendor"]
        )
        assert sdk == {"_fft_c2c", "_fft_c2r", "_fft_r2c"}
    for op, value in routes.items():
        from native_host_policy import configured_dtype_routes, route_backends

        keys = route_backends(value)
        if op in sdk:
            assert keys == [platform]
            continue
        assert keys[0] in {"flaggems_cpp", "flaggems", "tileops", "none"}, op
        if len(keys) > 1:
            assert platform == "hygon"
            assert (
                value.split(";", 1)[1].strip() == configured_dtype_routes(platform)[op]
            )
            assert keys[1:] == [platform]
        assert not {"boxing", "cuda", "nvidia"}.intersection(keys), op


def test_every_platform_covers_the_same_op_set():
    """Coverage is only comparable across files if the op set is identical.

    build_all() widens the CUDA-derived op list by the union of vendor-only ops
    (metax's _to_copy / _local_scalar_dense, ascend's matmul) precisely so this
    holds; a per-platform op list would make the counts in each header
    incommensurable.
    """
    built = g.build_all(CONF_DIR)
    op_sets = {platform: frozenset(v[1]) for platform, v in built.items()}
    assert len(set(op_sets.values())) == 1, {
        platform: len(ops) for platform, ops in op_sets.items()
    }


def test_hygon_eigvals_avoids_recursive_dispatch():
    ordinary = g.build_all(CONF_DIR)["hygon"][1]
    native = g.native_host_routes("hygon", ordinary)
    assert ordinary["_linalg_eigvals"] == native["_linalg_eigvals"] == "none"


def test_hygon_reference_routes_are_staged_with_native_hosts():
    ordinary = g.build_all(CONF_DIR)["hygon"][1]
    native = g.native_host_routes("hygon", ordinary)
    for op in (
        "div.out",
        "erfc.out",
        "maximum.out",
        "minimum.out",
        "relu",
        "relu_",
        "sign.out",
    ):
        assert ordinary[op] == "none"
        assert native[op] == "flaggems"


def test_flaggems_cpp_only_appears_where_the_slot_is_compiled_in():
    """`flaggems_cpp` is Backend::kFlagGemsCpp, registered in flaggems_cpp_kernels.cc
    behind `#ifdef FLAGOS_FLAGGEMS_CPP` -- which csrc/CMakeLists.txt defines only
    for FLAGOS_BUILD_FLAGGEMS_CPP=ON. That switch defaults ON only for cuda and
    tsingmicro and OFF everywhere else, and CMakeLists.txt pins it OFF for dcu,
    musa and bpu. For those, the slot is empty and Dispatcher::GetFn degrades to
    the boxing kernel instead of raising.

    backends_metax.conf is the only generated conf that routes any ops to the C++
    path. The vendor confs (musa/gcu/ascend) omit the key entirely: every C++ op
    is also a Python op, so they route it to `flaggems` and reach the same kernel
    through python_op_caller, losing only the GIL-free entry point.
    """
    for platform, (_, routes, _) in g.build_all(CONF_DIR).items():
        uses_cpp = {
            op
            for op, v in routes.items()
            if v.split("#", 1)[0].strip() == "flaggems_cpp"
        }
        if platform in g.FLAGGEMS_CPP_PLATFORMS:
            assert uses_cpp, f"{platform} should route to the C++ runtime"
        else:
            assert not uses_cpp, (
                f"{platform} routes {sorted(uses_cpp)[:5]} to flaggems_cpp, but that "
                "build has no kFlagGemsCpp kernel registered"
            )


def test_flaggems_cpp_set_is_a_subset_of_the_python_set():
    """Why withholding `flaggems_cpp` costs no coverage: every C++ op is also a
    Python op, so it falls to `flaggems` and reaches the same FlagGems kernel --
    only the GIL-free C++ entry point is given up, not the operator."""
    cpp, py = g.flaggems_cpp_ops(CONF_DIR), g.flaggems_python_ops(CONF_DIR)
    assert cpp, "expected a non-empty C++ coverage set"
    assert cpp <= py, f"C++-only ops would lose coverage: {sorted(cpp - py)}"


def test_tileops_set_survived_the_conf_deletion():
    """backends_tileops.conf carried this set as 60 `tileops` lines in a 2060-line
    file that was otherwise a copy of backends_nvidia.conf. It is now
    TILEOPS_OPS in scripts/codegen/backend_coverage.py, regenerated in place by
    scripts/codegen/codegen_tileops.py. The count is pinned because losing entries here
    silently shrinks what FLAGOS_FORCE_BACKEND=tileops can repin."""
    ops = g.tileops_ops()
    assert len(ops) == 60, f"expected 60 tileops ops, got {len(ops)}"


def test_tileops_experiment_confs_are_closed_and_exclude_flaggems():
    """The request-specific confs contain only their stated backend sets."""
    expected = {
        "ascend": {"tileops": 49, "ascend": 387, "none": 1609},
        "mthreads": {"tileops": 59, "mthreads": 114, "none": 1872},
        "metax": {"tileops": 60, "none": 1985},
    }
    for platform, counts in expected.items():
        path = CONF_DIR / f"backends_{platform}_tileops.conf"
        assert path.is_file(), f"missing {path.name}"
        routes = [
            line.split("=", 1)[1].split("#", 1)[0].strip()
            for line in path.read_text().splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        ]
        assert Counter(routes) == counts


def test_metax_tileops_experiment_uses_a_tileops_registration_subset():
    text = (CONF_DIR / "backends_metax_tileops.conf").read_text()
    assert "Routing priority: tileops > none." in text
    assert "CPU fallback" in text


@pytest.mark.parametrize("vendor", sorted(g.VENDORS))
def test_vendor_routing_never_exceeds_registration(vendor):
    """Every accelerated route must be an op the platform actually claims.

    This is the invariant the earlier generator broke: it used the CUDA-measured
    FlagGems set as every vendor's coverage, so backends_mthreads.conf routed 482 ops
    to `flaggems` against 158 registered -- 324 claims for calls that box to CPU.
    Equality (not just containment) also pins the converse: a registered op is
    never left at `none`, which would send a real kernel to cpu_fallback.
    """
    routes = g.build_all(CONF_DIR)[vendor][1]
    routed = {op for op, v in routes.items() if v.split("#", 1)[0].strip() != "none"}
    assert routed == g.vendor_registered_ops(vendor)


def test_only_registration_subset_platforms_get_a_generated_vendor_conf():
    """`none` boxes to cpu_fallback only where registration skips the op.

    MetaX and Hygon use the CUDA-ABI measurement pass. Hygon also includes
    the DTK FFT registration fragment in that pass. TsingMicro uses
    generated/register_flaggems_tsingmicro.inc, the list derived from its own conf
    -- but it stays hand-written for a different reason: the conf is the source
    of that claim, so generating it full-coverage would claim every generated op
    and put the `none` raise back.
    kunlunxin *is* a native-kernel vendor (its own generated registration claims
    only the ops it routes to the vendor XPU SDK), so it belongs in VENDORS.
    mps is likewise a native-kernel vendor: its generated registration
    (backends/mps/generated/mps_register.inc) claims only the MPSGraph kernels
    it ships, so it is a generated full-coverage conf too.
    drobotics joins them for the same reason: backends/bpu/generated/
    bpu_register.inc claims only the ops with a kernel behind them, so a `none`
    route there falls back instead of raising. cambricon joins them for the
    iluvatar reason rather than the mps one: it has no native .inc at all yet
    (its VENDORS row names the empty slot), and register.cc includes only its
    FlagGems .inc, so registration skips every op FlagGems does not cover and
    `none` does fall back to cpu_fallback. biren is a native-kernel vendor: its
    generated registration claims only the floating-point kernels in
    BIREN_DTYPES -- the suBLAS GEMM/unary ops (`addmm`, `bmm`, `mm`, `neg`),
    pointwise `add.Tensor`/`mul.Tensor`, and the Transformer forward ops
    (`_softmax`, `gelu`, `native_layer_norm`) -- so it belongs in VENDORS and
    its generated conf leaves every other op on `none`.
    """
    assert set(g.VENDORS) == {
        "mthreads",
        "enflame",
        "ascend",
        "kunlunxin",
        "iluvatar",
        "apple",
        "drobotics",
        "cambricon",
        "biren",
    }
    assert "metax" not in g.VENDORS
    assert "tsingmicro" not in g.VENDORS
    # backends_metax.conf is now AUTO-GENERATED (boxing conf), so skip that check
    conf = CONF_DIR / "backends_tsingmicro.conf"
    text = conf.read_text()
    assert "AUTO-GENERATED" not in text, (
        "backends_tsingmicro.conf must stay hand-written"
    )
    assert {op for op, route in g.parse_conf(conf).items() if route == "none"} == {
        "embedding_dense_backward",
        "index.Tensor",
    }


def test_biren_native_conf_routes_only_measured_dtypes():
    """Check both registration and the dtype boundary for each Biren route."""
    assert "biren" in g.VENDORS
    assert "biren" not in g.FLAGGEMS_PYTHON_PLATFORMS
    assert "biren" not in g.FLAGGEMS_CPP_PLATFORMS
    native = {
        "_softmax",
        "add.Tensor",
        "addmm",
        "bmm",
        "gelu",
        "mm",
        "mul.Tensor",
        "native_layer_norm",
        "neg",
        "sigmoid",
        "sigmoid_backward",
        "silu",
        "silu_backward",
        "tanh",
        "tanh_backward",
    }
    assert g.vendor_native_ops("biren") == native
    assert g.vendor_registered_ops("biren") == native
    _, routes, _ = g.build_all(CONF_DIR)["biren"]
    assert len(routes) == 2045
    assert set(routes.values()) == {"none; Float,Half,BFloat16:biren", "none"}
    assert {op for op, route in routes.items() if route != "none"} == native
    assert all(policy.route_backends(routes[op]) == ["none", "biren"] for op in native)
    assert all(g._coverage_backend(routes[op]) == "biren" for op in native)


def test_biren_cannot_claim_unmeasured_dtypes(monkeypatch):
    monkeypatch.delitem(g.BIREN_DTYPES, "addmm")
    with pytest.raises(ValueError, match="Biren registrations and dtype policy"):
        g.build_all(CONF_DIR)


def test_sdpa_composite_is_measured_on_exactly_the_platforms_that_took_it():
    """``scaled_dot_product_attention`` is a hand-held measurement, per platform.

    The op is a composite whose fused-backend selection runs inside it, so it is
    outside the FlagGems coverage ceiling no coverage scan can see, and
    ``cuda_abi_measured_python_ops`` is the only thing that can route it at all.
    That makes it exactly the kind of route that leaks: widening the function to
    hand back one set for every platform would route MetaX's measurement on DCU
    and DCU's on MetaX, and routing it on a third platform would claim a kernel
    nobody measured there.

    Iluvatar and Kunlunxin route the composite to their own vendor slots.
    Each slot selects the vendor fused library from the shared override.
    """
    assert g.METAX_COMPOSITE_FLAGGEMS == {"scaled_dot_product_attention"}
    assert g.DCU_COMPOSITE_FLAGGEMS == {"scaled_dot_product_attention"}
    assert g.COMPOSITE_NATIVE == {
        platform: {"scaled_dot_product_attention"}
        for platform in ("iluvatar", "kunlunxin")
    }
    assert g.cuda_abi_measured_python_ops("backends_metax.conf") == (
        g.METAX_FLAGGEMS_MEASURED | g.METAX_COMPOSITE_FLAGGEMS
    )
    assert g.cuda_abi_measured_python_ops("backends_hygon.conf") == (
        g.DCU_COMPOSITE_FLAGGEMS
        | g.SOFT_LOWP_FLAGGEMS_MEASURED["hygon"]
        | g.HYGON_HOST_FLAGGEMS_MEASURED
    )
    # Named the other way round on purpose: a platform that never measured the
    # op gets nothing, and backends_metax.conf's set must not arrive here.
    assert g.cuda_abi_measured_python_ops("backends_mthreads.conf") == set()

    built = g.build_all(CONF_DIR)
    for platform, (_, routes, _) in built.items():
        route = routes["scaled_dot_product_attention"].split("#", 1)[0].strip()
        if platform in ("hygon", "metax"):
            assert route == "flaggems", f"{platform} routes the op to {route}"
        elif platform in g.COMPOSITE_NATIVE:
            assert route == platform, f"{platform} routes the op to {route}"
        else:
            assert route != "flaggems", f"{platform} took a route it never measured"
            assert route not in g.COMPOSITE_NATIVE, (
                f"{platform} took another vendor's attention route: {route}"
            )


def test_metax_routes_mm_to_flaggems():
    """The two metax confs deliberately disagree about `mm`.

    Default conf: `flaggems`. The soft-lowp matrix claim needs the key
    registered -- at `none` codegen emits no `m.impl("mm", ...)`, so an fp8/fp4
    `mm` reaches cpu_fallback and multiplies the undecoded bytes -- and a default
    conf may not route `boxing` (AGENTS.md), with no MetaX vendor matmul to take
    instead. METAX_FLAGGEMS_MEASURED is the lever; see its note for the C550
    measurements that retired the gap entry's stated SPLIT_K reason.

    `mm.out` stays at `none`; FlagGems ships no out= matmul on this build.
    """
    routes = g.build_all(CONF_DIR)["metax"][1]
    assert routes["mm"].split("#", 1)[0].strip() == "flaggems"
    assert routes["mm.out"].split("#", 1)[0].strip() == "none"

    # The route comes from the measured set, not from the C++ slot: `mm` was
    # never verified servable through MetaX's FlagGems C++ path, and a
    # flaggems_cpp route raises on the fp32 operands aten::bmm must serve.
    assert "mm" not in g.METAX_CPP_MEASURED
    assert "mm" in g.METAX_FLAGGEMS_MEASURED
    # The measurement overrides the historical gap entry.
    assert "mm" in g.CUDA_ABI_TRITON_GAPS["metax"]
    assert "mm.out" in g.CUDA_ABI_TRITON_GAPS["metax"]


def test_iluvatar_570_gaps_leave_the_flaggems_path():
    """The op families the Iluvatar CI lane fails on (issue #570) are not
    routed to FlagGems, and the fix is a gap rather than a route change.

    `mean.dim` returns wrong values through the generic FlagGems kernel on a
    non-inner dimension (NaN), so it may not stay on `flaggems`; `mean` (the
    whole-tensor reduction) was re-measured clean on u180 and has left the gap.
    `mm` and `mm.out` both leave:
    the float64 failure is the `_iluvatar` tuning perf model raising "dtype not
    supported" during config pruning, and the first landing of this fix left
    `mm` routed, which only moved the failure from `matmul_prob` to `matmul` on
    the next CI run. The other two are the lane's next-reported failures:
    `slice_backward` assumes a contiguous grad_output, and `where.self_out`
    does not grow an `out` the way ATen does. `bmm` and its out=/dtype=
    spellings leave next: FlagGems 5.4.0's generic bmm compiles with a
    BLOCK_SIZE_K that FlagTree refuses in `tl.dot` ("M >= 1, N >= 1 and K >= 16")
    before any kernel runs, which was the last main-op failure of the lane.

    The `addmm` family leaves last, for a wrong-value defect with the same root
    as the one under `linear`: every small-shape `nn.Linear` is
    `addmm(x, W.t())`, and the `_iluvatar` kernels are wrong when the operand is
    a transposed view (measured on u180 at (1,4,2), (4,4,8) and (8,8,8)).

    `bmm`, `mm` and `addmm` themselves take the native ixblas kernel that the
    gap moves into `iluvatar_register.inc`; their out=/dtype= spellings have no
    native kernel and reach `cpu_fallback`.

    `_conj` and `_conj_copy.out` leave last, for a contract rather than a value
    defect: FlagGems' `_conj` is an eager kernel and ATen's is a lazy view, and
    on iluvatar the `_iluvatar` lowering of it returns the unconjugated storage.

    `_conj` then moves on to `iluvatar` rather than staying at `none`, because
    a view operator cannot take `cpu_fallback` at all (ATen refuses a fallback
    for views, since storage is not shareable): register.cc's USE_ILUVATAR arm
    publishes ATen's metadata implementation for it, listed in EXTRA_NATIVE,
    and NATIVE_KERNEL_PREFERRED is what keeps the route on that slot instead
    of subtracting it back to `none`. `_conj_copy.out` is a copy, not a view,
    so `none` serves it on the fallback.

    `view_as_real` is the same view contract one step downstream: FlagGems'
    complex arithmetic decomposes both operands with `torch.view_as_real`, and
    with no flagos impl for it the calls warn and return zero-filled storage,
    which is why `complex128 + 0` read `[0j, 0j]` on u180 while `complex128 * 1`
    was correct. It moves to the native slot exactly as `_conj` does.

    The add/div overloads move with it, for the residual defect the view fix
    exposed rather than caused: FlagGems' complex `add` returns zeros for
    complex128 and its complex `div` raises for complex64. They are not views,
    but `none` is no answer either -- the boxed fallback mutates a CPU copy, so
    `self.add_(other)` measured unchanged. register.cc publishes ATen's add_/
    div_ for the five overloads, and the conf spells them all on that slot.

    `add.Tensor` left this set on 2026-11-10 and is no longer gapped for that
    defect: the out-of-place spelling is now routed straight to FlagGems (545
    calls per forward of issue #667's model, measured 2790.0 -> 2400.7 ms), and
    the complex operand that route cannot serve leaves it through
    `FlagGemsRejectsDtype`'s USE_ILUVATAR arm instead, landing on the host round
    trip register.cc publishes in the kIluvatar slot. `add.Scalar` is not gapped
    either, and not routed: FlagGems 5.4.0 ships no kernel for that overload, so
    the route is `none` for lack of coverage rather than for a defect.
    """
    routes = g.build_all(CONF_DIR)["iluvatar"][1]

    def route(op):
        return routes[op].split("#", 1)[0].strip()

    gaps = (
        "addmm",
        "addmm.dtype",
        "addmm.dtype_out",
        "addmm.out",
        "addmm_",
        "add_.Scalar",
        "add_.Tensor",
        "_conj_copy.out",
        "bmm",
        "bmm.dtype",
        "bmm.dtype_out",
        "bmm.out",
        "div_.Tensor",
        "mean.dim",
        "mm",
        "mm.out",
        "slice_backward",
        "view_as_real",
        "where.self_out",
    )
    for op in gaps:
        assert op in g.NATIVE_TRITON_GAPS["iluvatar"]
        assert route(op) != "flaggems", op
    for op in ("addmm", "bmm", "mm"):
        assert route(op) == "iluvatar", op
    # Registered straight from register.cc, not by the FLAGOS_ILUVATAR_KERNEL
    # .inc, so it reaches the native slot through EXTRA_NATIVE. FlagGems is
    # not preferred for it: its `_conj` is the eager kernel the gap describes.
    assert "_conj" in g.EXTRA_NATIVE["iluvatar"]
    assert "iluvatar" in g.NATIVE_KERNEL_PREFERRED
    assert route("_conj") == "iluvatar"
    # CMake supplies the shared ATen view for Iluvatar's existing route.
    assert "view_as_real" in g.EXTRA_NATIVE["iluvatar"]
    assert route("view_as_real") == "iluvatar"
    # The complex add/div family, answered from the same arm: not views, but a
    # FlagGems kernel that is wrong or raises, and a fallback that cannot write.
    for op in (
        "add_.Scalar",
        "add_.Tensor",
        "div_.Tensor",
    ):
        assert op in g.EXTRA_NATIVE["iluvatar"], op
        assert route(op) == "iluvatar", op
    # `add.Scalar` is neither gapped nor routed: FlagGems 5.4.0 has no kernel
    # for that overload, so there is nothing to route it to and the route stays
    # `none` -- the complex escape never sees it, because the escape only fires
    # on a `flaggems` route.
    assert "add.Scalar" not in g.NATIVE_TRITON_GAPS["iluvatar"]
    assert "add.Scalar" not in g.EXTRA_NATIVE["iluvatar"]
    assert route("add.Scalar") not in ("flaggems", "flaggems_cpp")
    # `add.Tensor` is routed to FlagGems, with the complex operands leaving that
    # route at run time through FlagGemsRejectsDtype's USE_ILUVATAR arm. It is
    # not claimed here: its m.impl belongs to the FlagGems wrapper, and the
    # landing is a kIluvatar dispatcher slot rather than a second registration.
    assert "add.Tensor" not in g.NATIVE_TRITON_GAPS["iluvatar"]
    assert "add.Tensor" not in g.EXTRA_NATIVE["iluvatar"]
    assert route("add.Tensor") == "flaggems"
    for op in (
        "_conj_copy.out",
        "addmm.dtype",
        "addmm.dtype_out",
        "addmm.out",
        "addmm_",
    ):
        assert route(op) == "none", op


@pytest.mark.parametrize("platform", sorted(g.CUDA_ABI_PLATFORMS))
def test_default_confs_route_only_measured_flaggems(platform):
    """FlagGems routes must be covered or explicitly measured."""
    routes = g.build_all(CONF_DIR)[platform][1]
    accelerated = {
        op
        for op, value in routes.items()
        if policy.route_backends(value)[0] not in {"none", platform}
    }
    fg = g.flaggems_python_ops_for(platform) | g.flaggems_cpp_ops(CONF_DIR)
    measured = g.cuda_abi_measured_python_ops(f"backends_{platform}.conf")
    stray = sorted(accelerated - (fg | measured))
    assert not stray, f"{platform} accelerates {stray[:5]} with no FlagGems route"


# ---------------------------------------------------------------------------
# Retired FlagGems host APIs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vendor", sorted(g.PLATFORM_REGISTRATIONS))
def test_retired_hosts_never_select_flaggems(vendor):
    path = CONF_DIR / f"backends_{vendor}.conf"
    base = g.parse_conf(path)
    assert base
    variants = [base, g.native_host_routes(vendor, base)]
    tileops = path.with_stem(f"backends_{vendor}_tileops")
    if tileops.exists():
        variants.append(g.parse_conf(tileops))
    for routes in variants:
        for op, route in routes.items():
            if g.vendor_only(op):
                assert set(policy.route_backends(route)) <= {vendor, "none"}, (
                    vendor,
                    op,
                )


@pytest.mark.parametrize(
    "route", ["flaggems", "flaggems_cpp", "none; Half:flaggems", "tileops"]
)
def test_retired_hosts_cannot_be_reintroduced_by_a_route_clause(route):
    with pytest.raises(SystemExit, match="retired host"):
        g._reject_boxing_routes("example", {"transpose.int": route})


@pytest.mark.parametrize(
    "op", ["lift.out", "unsqueeze_", "slice.Tensor", "vsplit.int", "_make_dep_token"]
)
def test_retired_host_overloads_are_vendor_only(op):
    assert g.route(op, "example", {op}, {op}, {op}, {op}) == "example"
    assert g.route(op, "example", {op}, {op}, set(), {op}) == "none"
    assert g.route_tileops(op, "example", {op}, {op}, {op}) == "example"
    assert g.route_metax_tileops(op, {op}, {op}) == "none"


@pytest.mark.parametrize(
    "op", ["slice_scatter", "alias_copy.out", "transpose_copy.int", "unfold_backward"]
)
def test_retired_hosts_do_not_match_other_operators(op):
    assert not g.vendor_only(op)


@pytest.mark.parametrize(
    "platform,route",
    [
        ("metax", "flaggems_cpp"),
        ("ascend_tileops", "tileops"),
        ("metax_tileops", "flaggems; Double:tileops"),
    ],
)
def test_optional_routes_require_a_platform_implementation(platform, route):
    routes = {"mm": route}
    g._validate_optional_routes(platform, routes, {"mm"}, {"mm"})
    with pytest.raises(SystemExit, match="missing .* implementation for mm"):
        g._validate_optional_routes(platform, routes, set(), set())
    with pytest.raises(SystemExit, match="missing .* implementation for mm"):
        g._validate_optional_routes("hygon", routes, {"mm"}, {"mm"})


@pytest.mark.parametrize("op", ["nll_loss_backward", "amin", "amax"])
def test_ascend_wheels_use_registered_aclnn(op):
    ordinary = g.build_all(CONF_DIR)["ascend"][1]
    native = g.native_host_routes("ascend", ordinary)
    assert ordinary[op] == native[op] == "ascend"
    assert op in g.vendor_native_ops("ascend")
