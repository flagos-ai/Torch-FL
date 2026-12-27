# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Execute the real config reader and dispatcher with CPU tensors and test kernels."""

import ast
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = r"""
#include "aten/dispatcher.h"
#include "aten/fallback.h"
#include "runtime/generator.h"
// The CPU-only route probe has no accelerator generator. Fail on any draw.
uint64_t c10::flagos::ReserveSeed(
    const std::optional<at::Generator>&, c10::DeviceIndex) {
  TORCH_CHECK(false, "unexpected RNG use in the route probe");
}
#ifdef USE_ASCEND
#include "runtime/allocator/acl_graph_allocations.h"
// The policy probe links no graph runtime and never enters capture.
bool c10::flagos::AscendGraphAllocations::capturing() noexcept { return false; }
#endif
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>

using namespace at::native::flagos;
using Fn = at::Tensor (*)(const at::Tensor&, const at::Tensor&);
at::Tensor Gems(const at::Tensor&, const at::Tensor&) { return at::scalar_tensor(11); }
at::Tensor Vendor(const at::Tensor&, const at::Tensor&) { return at::scalar_tensor(22); }

int main(int argc, char** argv) {
  try {
    SetBackendConfigPath(argv[1]);
    const std::string mode(argv[2]);
    if (mode == "name") {
      std::cout << BackendLogName(GetBackendForOp("mm")) << '\n';
      return 0;
    }
    if (mode == "scalar") {
      int wrong = 0;
      for (auto dtype : {at::kFloat, at::kDouble, at::kHalf, at::kBFloat16}) {
        for (double value : {-0.0, 0.1, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()}) {
          auto tensor = at::scalar_tensor(value, at::TensorOptions().dtype(dtype));
          tensor.unsafeGetTensorImpl()->set_wrapped_number(true);
          const double a = TypedWrappedScalar(tensor).toDouble(), b = tensor.item().toDouble();
          wrong += std::memcmp(&a, &b, sizeof(a)) != 0;
        }
      }
      for (int64_t value : {INT64_MIN, int64_t(9007199254740999LL), INT64_MAX}) {
        auto tensor = at::scalar_tensor(value, at::TensorOptions().dtype(at::kLong));
        tensor.unsafeGetTensorImpl()->set_wrapped_number(true);
        wrong += TypedWrappedScalar(tensor).toLong() != value;
      }
      auto negative = at::scalar_tensor(2.0);
      negative.unsafeGetTensorImpl()->set_wrapped_number(true);
      negative._set_neg(true);
      wrong += TypedWrappedScalar(negative).toDouble() != negative.item().toDouble();
      bool rejected = false;
      try { TypedWrappedScalar(at::ones({2})); } catch (const std::exception&) { rejected = true; }
      std::cout << wrong << ' ' << rejected << '\n';
      return 0;
    }
    if (mode == "wrapped") {
      auto scalar = at::scalar_tensor(0.5);
      auto regular = at::scalar_tensor(0.5);
      auto complex = at::scalar_tensor(c10::complex<double>(0.5, 1.0),
                                     at::TensorOptions().dtype(at::kComplexDouble));
      scalar.unsafeGetTensorImpl()->set_wrapped_number(true);
      complex.unsafeGetTensorImpl()->set_wrapped_number(true);
      const auto mask = uint64_t{1} << static_cast<unsigned>(at::kFloat);
      PublishedSourceGuard ordinary(mask), enabled(mask, false, 1, false, true);
      std::cout << ordinary.Check(scalar) << ' ' << enabled.Check(scalar) << ' '
                << enabled.Check(regular) << ' ' << enabled.HasTensor() << ' '
                << PublishedSourceAccepts<true>(mask, scalar) << ' '
                << enabled.Check(complex) << '\n';
      return 0;
    }
    if (mode == "empty" || mode == "wrapper" || mode == "explicit" || mode == "error") {
      Dispatcher<int (*)()> plain("mm");
      plain.RegisterKernel(Backend::kFlagGems, [] { return 11; });
      plain.RegisterKernel(Backend::kNvidia, [] { return 22; });
      if (mode == "error") plain.RegisterKernel(Backend::kFlagGems, []() -> int {
        throw std::runtime_error("kernel failed");
      });
      try {
        if (mode == "wrapper") std::cout << plain.DispatchWithFallback([] { return 33; });
        if (mode == "empty") std::cout << plain();
        if (mode == "explicit") std::cout << plain.DispatchBackend(Backend::kFlagGemsCpp);
        if (mode == "error") std::cout << plain.DispatchAs("other");
      } catch (const c10::Error&) { std::cout << "missing"; }
        catch (const std::runtime_error& e) {
          if (std::string(e.what()) == "kernel failed") std::cout << "kernel_error";
          else if (std::string(e.what()).find("FLAGOS_FORCE_BACKEND") != std::string::npos)
            std::cout << "forced";
          else throw;
        }
      for (auto& pair : RouteStats(true)) std::cout << ' ' << pair.first << '=' << pair.second;
      return 0;
    }
    if (mode == "mixed") {
      // Missing first match, two live matches in declaration order, and a
      // zero-length BF16 tensor after an undefined tensor in the list.
      using Maybe = std::optional<at::Tensor>;
      Dispatcher<int (*)(Maybe, at::TensorList)> list("mm");
      list.RegisterKernel(Backend::kFlagGems, [](Maybe, at::TensorList) { return 11; });
      list.RegisterKernel(Backend::kNvidia, [](Maybe, at::TensorList) { return 22; });
      list.RegisterKernel(Backend::kHygon, [](Maybe, at::TensorList) { return 33; });
      Maybe first = at::ones({1});
      at::Tensor missing;
      auto bf = at::empty({0}, at::TensorOptions().dtype(at::kBFloat16));
      const at::Tensor entries[] = {missing, bf};
      std::cout << list(Maybe(), at::TensorList()) << ' '
                << list(Maybe(missing), at::TensorList(entries, 1)) << ' '
                << list(first, at::TensorList(entries, 2));
      for (auto& pair : RouteStats(true)) std::cout << ' ' << pair.first << '=' << pair.second;
      return 0;
    }
    if (mode == "race") {
      Dispatcher<int (*)()> plain("mm");
      plain.RegisterKernel(Backend::kFlagGems, [] { return 11; });
      std::atomic<int> wrong{0};
      std::atomic<int64_t> counted{0};
      auto drain = [&] {
        for (auto& pair : RouteStats(true)) {
          if (pair.first != "mm|flaggems|flaggems|direct|returned") ++wrong;
          counted += pair.second;
        }
      };
      std::vector<std::thread> threads;
      for (int i = 0; i < 4; ++i) threads.emplace_back([&, i] {
        for (int j = 0; j < 1000; ++j) {
          if (i == 0) plain.RegisterKernel(Backend::kFlagGems, [] { return 22; });
          auto value = plain();
          if (value != 11 && value != 22) ++wrong;
          if (j % 31 == 0) drain();
        }
      });
      for (auto& thread : threads) thread.join();
      drain();
      std::cout << wrong.load() << ' ' << counted.load();
      return 0;
    }
    if (mode == "cpu") {
      auto handle = c10::Dispatcher::singleton().findSchemaOrThrow("aten::add", "Tensor");
      torch::jit::Stack stack{at::ones({1}), at::ones({1}), 1};
      try {
        at::native::flagos::cpu_fallback(handle, &stack);
        std::cout << stack.back().toTensor().item<int>();
      } catch (const c10::Error&) { std::cout << "error"; }
      auto stats = c10::Dispatcher::singleton().findSchemaOrThrow("flagos::route_stats", "");
      torch::jit::Stack snapshot{true};
      stats.callBoxed(&snapshot);
      auto counts = snapshot.back().toGenericDict();
      for (const auto& pair : counts)
        std::cout << ' ' << pair.key().toStringRef() << '=' << pair.value().toInt();
      TORCH_CHECK(RouteStats(false).empty());
      return 0;
    }
    Dispatcher<Fn> op("mm");
    op.RegisterKernel(Backend::kFlagGems, &Gems);
#ifdef FLAGOS_FLAGGEMS_CPP
    if (mode == "cpp") op.RegisterKernel(Backend::kFlagGemsCpp, &Vendor);
#endif
#ifdef FLAGOS_TILEOPS
    if (mode == "tile") op.RegisterKernel(Backend::kTileOps, &Vendor);
#endif
    if (mode == "guard" || mode == "no-vendor" || mode == "guard-error" ||
        mode == "no-vendor-error") {
      Dispatcher<Fn> neg("neg");
      const bool fail = mode.find("-error") != std::string::npos;
      Fn throwing = [](const at::Tensor& x, const at::Tensor& y) {
        TORCH_CHECK(x.scalar_type() == at::kFloat, "kernel rejected dtype");
        return Gems(x, y);
      };
      neg.RegisterKernel(Backend::kFlagGems, fail ? throwing : &Gems);
      if (mode == "guard" || mode == "guard-error")
        neg.RegisterKernel(Backend::kAscend, fail ? throwing : &Vendor);
      for (auto dtype : {at::kFloat, at::kDouble, at::kBool}) {
        auto x = at::empty({1}, at::TensorOptions().dtype(dtype));
        try { std::cout << neg(x, x).item<int>() << ' '; }
        catch (const c10::Error& e) {
          if (std::string(e.what()).find("kernel rejected dtype") == std::string::npos) throw;
          std::cout << "error ";
        }
      }
      for (auto& pair : RouteStats(true)) std::cout << pair.first << '=' << pair.second << ' ';
      return 0;
    }
    if (mode == "dtypes") {
      op.RegisterKernel(Backend::kAscend, &Vendor);
      for (auto dtype : {at::kFloat, at::kDouble, at::kBool}) {
        auto input = at::empty({1}, at::TensorOptions().dtype(dtype));
        std::cout << op(input, input).item<int>() << ' ';
      }
      return 0;
    }
    if (mode == "host-disabled") {
      SetStrictHostRoutes(false);
      TORCH_CHECK(!CpuFallbackAllowed());
      return 0;
    }
    if (mode == "host") {
      auto value = at::ones({2, 2}, at::TensorOptions().dtype(at::kDouble));
      TORCH_CHECK(CpuFallbackAllowed());
      auto expected = MatmulOnHost(value, value);
      SetStrictHostRoutes(true);
      TORCH_CHECK(!CpuFallbackAllowed());
      bool rejected = false;
      try {
        MatmulOnHost(value, value);
      } catch (const c10::Error& error) {
        rejected = std::string(error.what()).find("host matmul escape") != std::string::npos;
      }
      TORCH_CHECK(rejected, "strict host matmul was not rejected");
      SetStrictHostRoutes(false);
      TORCH_CHECK(CpuFallbackAllowed());
      TORCH_CHECK(at::equal(MatmulOnHost(value, value), expected));
      std::cout << "allowed rejected restored\n";
      return 0;
    }
    if (mode == "native" || mode == "threads") op.RegisterKernel(Backend::kNvidia, &Vendor);
    if (mode == "hygon") op.RegisterKernel(Backend::kHygon, &Vendor);
    auto bf = at::empty({1}, at::TensorOptions().dtype(at::kBFloat16));
    if (mode == "lookup") {
      TORCH_CHECK(!op.HasKernel(Backend::kFlagGemsCpp) && !op.RouteAcceptsDecoded("mm"));
      try { op.DecodedKernel("mm"); }
      catch (const std::runtime_error&) {
        TORCH_CHECK(RouteStats(false).empty());
        std::cout << "refused";
        return 0;
      }
      return 3;
    }
    if (mode == "stats" || mode == "stats-cpp") {
#ifdef FLAGOS_FLAGGEMS_CPP
      if (mode == "stats-cpp") op.RegisterKernel(Backend::kFlagGemsCpp, &Vendor);
#endif
      for (int i = 0; i < 2; ++i) {
        try { std::cout << op(bf, bf).item<int>() << ' '; }
        catch (const c10::Error&) { std::cout << "error "; }
      }
      auto snapshot = RouteStats(false);
      TORCH_CHECK(snapshot == RouteStats(true) && RouteStats(false).empty());
      for (auto& pair : snapshot) std::cout << pair.first << '=' << pair.second;
      return 0;
    }
    if (mode == "decoded") {
      op.RegisterKernel(Backend::kFlagGemsCpp, &Vendor);
      op.RegisterKernel(Backend::kHygon, &Vendor);
      op.RegisterKernel(Backend::kNvidia, &Vendor);
      std::cout << op.DecodedKernel("mm")(bf, bf).item<int>() << '\n';
      return 0;
    }
    if (mode == "late") {
      std::cout << op(bf, bf).item<int>() << ' ';
      op.RegisterKernel(Backend::kNvidia, &Vendor);
    }
    if (mode == "threads") {
      std::atomic<int> wrong{0};
      std::vector<std::thread> threads;
      for (int i = 0; i < 4; ++i) threads.emplace_back([&] {
        for (int j = 0; j < 100; ++j) if (op(bf, bf).item<int>() != 22) ++wrong;
      });
      for (auto& thread : threads) thread.join();
      std::cout << wrong.load() << '\n';
      return 0;
    }
    for (auto dtype : {at::kFloat, at::kBFloat16, at::kDouble}) {
      auto input = at::empty({1}, at::TensorOptions().dtype(dtype));
      std::cout << op(input, input).item<int>() << ' ';
    }
    std::cout << op.DispatchConfigured(bf, bf).item<int>() << ' '
              << op.DispatchAs("other", bf, bf).item<int>() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
"""


@pytest.fixture(scope="module")
def executable(tmp_path_factory):
    return build_probe(tmp_path_factory)


@pytest.fixture(scope="module")
def optional_executable(tmp_path_factory):
    return build_probe(tmp_path_factory, optional=True)


@pytest.fixture(scope="module")
def ascend_executable(tmp_path_factory):
    return build_probe(tmp_path_factory, ascend=True)


def build_probe(tmp_path_factory, *, optional=False, ascend=False):
    torch = pytest.importorskip("torch")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("C++ compiler is unavailable")
    root = tmp_path_factory.mktemp("configured-routes")
    source, binary = root / "main.cc", root / "routes"
    entry_source = ROOT / "torch_fl/native_host/compiler/entries.py"
    header = next(
        ast.literal_eval(node.value)
        for node in ast.parse(entry_source.read_text()).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "HEADER"
            for target in node.targets
        )
    )
    source.write_text("#include <ATen/ATen.h>\n" + header + SOURCE)
    torch_root = Path(torch.__file__).parent
    kernels = "flaggems,vendor"
    flags = []
    if optional:
        kernels += ",flaggems_cpp,tileops"
        flags.extend(["-DFLAGOS_FLAGGEMS_CPP", "-DFLAGOS_TILEOPS"])
    if ascend:
        flags.append("-DUSE_ASCEND")
    command = [
        compiler,
        "-std=c++17",
        "-O0",
        "-pthread",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f'-DFLAGOS_SOURCE_ROOT="{ROOT}"',
        *flags,
        f'-DFLAGOS_BUILTIN_KERNELS="{kernels}"',
        "-I" + str(ROOT / "csrc"),
        "-I" + str(ROOT / "csrc/include"),
        "-I" + str(torch_root / "include"),
        "-I" + str(torch_root / "include/torch/csrc/api/include"),
        str(source),
        str(ROOT / "csrc/aten/common.cc"),
        str(ROOT / "csrc/aten/fallback.cc"),
        str(ROOT / "csrc/aten/route.cc"),
        "-L" + str(torch_root / "lib"),
        "-Wl,-rpath," + str(torch_root / "lib"),
        "-ltorch_cpu",
        "-lc10",
        "-o",
        str(binary),
    ]
    if sys.platform.startswith("linux"):
        command.append("-ldl")
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return binary


def run(executable, tmp_path, config, mode="native", **overrides):
    path = tmp_path / "backends.conf"
    path.write_text(config + "\nother = flaggems\n")
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("FLAGOS_")
    }
    env.update(overrides)
    return subprocess.run(
        [str(executable), str(path), mode], env=env, capture_output=True, text=True
    )


@pytest.mark.parametrize(
    "config,mode,expected",
    [
        ("mm = flaggems", "native", "11 11 11 11 11"),
        ("mm = flaggems; BFloat16:hygon", "hygon", "11 22 11 22 11"),
        ("mm = flaggems; BFloat16:hygon", "native", "11 11 11 11 11"),
        ("mm = flaggems; BFloat16:nvidia", "hygon", "11 11 11 11 11"),
        ("mm = flaggems; BFloat16:nvidia", "native", "11 22 11 22 11"),
        ("mm = flaggems; Float:nvidia", "native", "22 11 11 11 11"),
        ("mm = flaggems; Float,BFloat16:nvidia", "native", "22 22 11 22 11"),
        ("mm = flaggems; BFloat16:nvidia", "none", "11 11 11 11 11"),
        ("mm = flaggems; BFloat16:nvidia", "late", "11 11 22 11 22 11"),
        ("mm = flaggems; BFloat16:nvidia\nmm = flaggems", "native", "11 11 11 11 11"),
        ("mm = flaggems; BFloat16:nvidia", "threads", "0"),
    ],
)
def test_config_is_the_only_dtype_route_source(
    executable, tmp_path, config, mode, expected
):
    result = run(executable, tmp_path, config, mode)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    "override", [{"FLAGOS_OP_mm": "flaggems"}, {"FLAGOS_FORCE_BACKEND": "flaggems"}]
)
def test_explicit_flaggems_override_removes_native_conditions(
    executable, tmp_path, override
):
    result = run(executable, tmp_path, "mm = flaggems; BFloat16:nvidia", **override)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "11 11 11 11 11"


def test_vendor_force_retains_the_measured_dtype_boundary(executable, tmp_path):
    result = run(
        executable,
        tmp_path,
        "mm = flaggems; BFloat16:nvidia",
        FLAGOS_FORCE_BACKEND="vendor",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "11 22 11 22 11"


def test_shipped_conf_selects_the_measured_native_dtype(executable, tmp_path):
    config = (ROOT / "torch_fl/configs/backends_nvidia.conf").read_text()
    result = run(executable, tmp_path, config)
    assert result.returncode == 0, result.stderr
    assert "unknown backend" not in result.stderr
    assert result.stdout.strip() == "11 22 11 22 11"


def test_plain_override_replaces_an_included_dtype_rule(executable, tmp_path):
    (tmp_path / "included.conf").write_text("mm = flaggems; BFloat16:nvidia\n")
    result = run(executable, tmp_path, "include included.conf\nmm = flaggems")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "11 11 11 11 11"


@pytest.mark.parametrize(
    "key,log_name",
    [
        ("FLAGOS", "flagos"),
        ("flaggems_python", "flagos_python"),
        ("FLAGOS_PYTHON", "flagos_python"),
        ("musa", "musa"),
        ("gcu", "gcu"),
        ("mps", "mps"),
        ("bpu", "drobotics"),
        ("thead", "thead"),
        ("nvidia", "nvidia"),
        ("hygon", "hygon"),
    ],
)
def test_legacy_conf_names_resolve_to_the_expected_backend(
    executable, tmp_path, key, log_name
):
    result = run(executable, tmp_path, f"mm = {key}", mode="name")
    assert result.returncode == 0, result.stderr
    assert "unknown backend" not in result.stderr
    assert result.stdout.strip() == log_name


@pytest.mark.parametrize("key", ["boxing", "CuDa"])
@pytest.mark.parametrize("source", ["base", "dtype", "override", "decoded"])
def test_retired_boxing_route_requires_migration(executable, tmp_path, key, source):
    config = "mm = flaggems"
    mode = "name"
    environment = {}
    if source == "base":
        config = f"mm = {key}"
    elif source == "dtype":
        config += f"; Float:{key}"
    elif source == "override":
        environment["FLAGOS_OP_mm"] = key
    else:
        config = "mm = metax"
        mode = "decoded"
        environment["FLAGOS_SOFT_LOWP_STAY_ON_ROUTE"] = key
    result = run(executable, tmp_path, config, mode=mode, **environment)
    assert result.returncode != 0
    assert "boxing route has been removed" in result.stderr


def test_path_from_binding_takes_priority_over_the_env(executable, tmp_path):
    env_conf = tmp_path / "env.conf"
    env_conf.write_text("mm = none\n")
    result = run(
        executable,
        tmp_path,
        "mm = flaggems_cpp",
        mode="name",
        FLAGOS_BACKEND_CONFIG=str(env_conf),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "flagos"


@pytest.mark.parametrize(
    "key,log_name",
    [
        ("flagos", "flagos"),
        ("hygon", "hygon"),
        ("nvidia", "nvidia"),
    ],
)
def test_decoded_route_pins_only_supported_kernel_slots(
    executable, tmp_path, key, log_name
):
    result = run(
        executable,
        tmp_path,
        "mm = metax",
        mode="decoded",
        FLAGOS_SOFT_LOWP_STAY_ON_ROUTE=key,
        FLAGOS_LOG="dispatch",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "22"
    assert f"[flagos dispatch] mm -> {log_name}" in result.stderr


def test_decoded_route_rejects_a_valid_conf_key_for_an_ineligible_slot(
    executable, tmp_path
):
    result = run(
        executable,
        tmp_path,
        "mm = metax",
        mode="decoded",
        FLAGOS_SOFT_LOWP_STAY_ON_ROUTE="mps",
    )
    assert result.returncode != 0
    assert 'FLAGOS_SOFT_LOWP_STAY_ON_ROUTE="mps" names no live slot' in result.stderr


def test_uncompiled_kernel_set_is_named_in_dispatch_error(executable, tmp_path):
    result = run(executable, tmp_path, "mm = tileops")
    assert result.returncode != 0
    assert "the 'tileops' kernel set was not compiled into this wheel" in result.stderr


def test_forced_vendor_route_reports_a_missing_kernel(executable, tmp_path):
    result = run(
        executable,
        tmp_path,
        "mm = flaggems # nvidia",
        mode="none",
        FLAGOS_FORCE_BACKEND="vendor",
    )
    assert result.returncode != 0
    assert "FLAGOS_FORCE_BACKEND=vendor but no vendor kernel" in result.stderr


def test_host_matmul_uses_the_shared_strict_fallback_policy(executable, tmp_path):
    result = run(executable, tmp_path, "mm = flaggems", mode="host")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "allowed rejected restored"


def test_fallback_disable_cannot_be_overridden_by_host_routes(executable, tmp_path):
    result = run(
        executable,
        tmp_path,
        "mm = flaggems",
        mode="host-disabled",
        FLAGOS_DISABLE_CPU_FALLBACK="1",
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "clause",
    [
        "",
        ":nvidia",
        "Float,:nvidia",
        "Unknown:nvidia",
        "Float:typo",
        "Float:none",
        "Float:nvidia; Float:flaggems",
    ],
)
def test_invalid_dtype_rules_fail_explicitly(executable, tmp_path, clause):
    result = run(executable, tmp_path, "mm = flaggems; " + clause)
    assert result.returncode != 0
    assert "flagos:" in result.stderr


def test_published_source_scalar_admission_requires_a_real_device_tensor(
    executable, tmp_path
):
    result = run(executable, tmp_path, "mm = flaggems", mode="wrapped")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0 1 0 0 0 0"


def test_wrapped_scalar_conversion_preserves_bits_and_item_errors(executable, tmp_path):
    result = run(executable, tmp_path, "mm = flaggems", mode="scalar")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0 1"


@pytest.mark.parametrize(
    "route,mode,outputs,effective,reason",
    [
        ("flaggems_cpp", "cpp", "22 22 22 22 11", "flagos", None),
        (
            "flaggems_cpp",
            "none",
            "11 11 11 11 11",
            "flagos_python",
            "optional_slot_missing",
        ),
        ("tileops", "tile", "22 22 22 22 11", "tileops", None),
        ("tileops", "cpp", "22 22 22 22 11", "flagos", "optional_slot_missing"),
        (
            "flaggems; Double,Bool:ascend",
            "dtypes",
            "11 22 22",
            "ascend",
            "dtype_override",
        ),
        (
            "flaggems; Double,Bool:ascend",
            "none",
            "11 11 11 11 11",
            "flagos_python",
            "dtype_slot_missing",
        ),
        (
            "flaggems; Double:flaggems_cpp",
            "none",
            "11 11 11 11 11",
            "flagos_python",
            "dtype_slot_missing",
        ),
    ],
)
def test_effective_route_and_reason(
    executable, optional_executable, tmp_path, route, mode, outputs, effective, reason
):
    binary = optional_executable if mode in ("cpp", "tile") else executable
    result = run(binary, tmp_path, f"mm = {route}", mode, FLAGOS_LOG="dispatch")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == outputs
    assert f"[flagos dispatch] mm -> {effective}\n" in result.stderr
    if reason:
        assert (
            f"[flagos route] mm effective={effective} reason={reason}" in result.stderr
        )
    else:
        assert "[flagos route] mm " not in result.stderr


@pytest.mark.parametrize("route", ["flaggems", "flaggems_cpp"])
def test_python_substitution_still_checks_ascend_dtypes(
    ascend_executable, tmp_path, route
):
    result = run(
        ascend_executable, tmp_path, f"neg = {route}", "guard", FLAGOS_LOG="dispatch"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "11 22 22"
    assert result.stderr.count("effective=ascend reason=dtype_rejected") == 2


@pytest.mark.parametrize(
    "config,expected",
    [
        ("mm = nvidia; BFloat16:flaggems", "22 22 22 22 11"),
        ("mm = nvidia; BFloat16:flaggems_cpp", "22 22 22 22 11"),
        ("mm = tileops # nvidia", "22 22 22 22 11"),
        ("mm = flaggems; BFloat16:nvidia", "11 22 11 22 11"),
    ],
)
def test_vendor_force_respects_family(executable, tmp_path, config, expected):
    result = run(executable, tmp_path, config, FLAGOS_FORCE_BACKEND="vendor")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_per_op_override_wins_over_vendor_force(executable, tmp_path):
    result = run(
        executable,
        tmp_path,
        "mm = nvidia; BFloat16:flaggems",
        FLAGOS_FORCE_BACKEND="vendor",
        FLAGOS_OP_mm="flaggems",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "11 11 11 11 11"


@pytest.mark.parametrize(
    "config,mode,value,path",
    [
        ("flaggems_cpp", "stats", "11", "flaggems|optional_slot_missing|returned"),
        ("flaggems_cpp", "stats-cpp", "22", "flaggems_cpp|direct|returned"),
        (
            "flaggems; BFloat16:flaggems_cpp",
            "stats",
            "11",
            "flaggems|dtype_slot_missing|returned",
        ),
        (
            "flaggems; BFloat16:flaggems_cpp",
            "stats-cpp",
            "22",
            "flaggems_cpp|dtype_override|returned",
        ),
        ("tileops", "stats-cpp", "22", "flaggems_cpp|optional_slot_missing|returned"),
        ("tileops", "stats", "error", "none|kernel_set_missing|error"),
        ("none", "stats", "error", "none|configured_none|error"),
    ],
)
def test_route_stats(
    executable, optional_executable, tmp_path, config, mode, value, path
):
    if mode == "stats-cpp":
        executable = optional_executable
    for enabled in (False, True):
        env = {"FLAGOS_ROUTE_STATS": "1"} if enabled else {}
        result = run(executable, tmp_path, f"mm = {config}", mode, **env)
        assert result.returncode == 0, result.stderr
        base = config.split(";")[0]
        stats = f" mm|{base}|{path}=2" if enabled else ""
        assert result.stdout.strip() == f"{value} {value}{stats}"


def test_build_capability_vs_registration(optional_executable, tmp_path):
    result = run(
        optional_executable, tmp_path, "mm = tileops", "stats", FLAGOS_ROUTE_STATS="1"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "error error mm|tileops|none|kernel_missing|error=2"


@pytest.mark.parametrize(
    "mode,config,value,event,force",
    [
        (
            "empty",
            "flaggems; BFloat16:nvidia",
            "11",
            "mm|flaggems|flaggems|direct|returned",
            "",
        ),
        (
            "explicit",
            "flaggems",
            "missing",
            "mm|flaggems_cpp|none|kernel_set_missing|error",
            "",
        ),
        (
            "wrapper",
            "none",
            "33",
            "mm|none|wrapper_fallback|configured_none|returned",
            "",
        ),
        (
            "wrapper",
            "hygon",
            "forced",
            "mm|hygon|none|forced_backend_missing|error",
            "vendor",
        ),
        (
            "error",
            "flaggems",
            "kernel_error",
            "other|flaggems|flaggems|direct|error",
            "",
        ),
        ("lookup", "flaggems_cpp", "refused", "", ""),
    ],
)
def test_call_boundary(executable, tmp_path, mode, config, value, event, force):
    for enabled in ("0", "1"):
        result = run(
            executable,
            tmp_path,
            f"mm = {config}",
            mode,
            FLAGOS_ROUTE_STATS=enabled,
            FLAGOS_FORCE_BACKEND=force,
        )
        assert result.returncode == 0, result.stderr
        suffix = f" {event}=1" if enabled == "1" and event else ""
        assert result.stdout.strip() == value + suffix


@pytest.mark.parametrize(
    "clauses,value,vendor",
    [
        ("Float:metax; BFloat16:nvidia", "22", "nvidia"),
        ("BFloat16:nvidia; Float:hygon", "22", "nvidia"),
        ("Float:hygon; BFloat16:nvidia", "33", "hygon"),
    ],
)
def test_first_registered_match(ascend_executable, tmp_path, clauses, value, vendor):
    for enabled in ("0", "1"):
        result = run(
            ascend_executable,
            tmp_path,
            f"mm = flaggems; {clauses}",
            "mixed",
            FLAGOS_ROUTE_STATS=enabled,
        )
        assert result.returncode == 0, result.stderr
        values, stats = result.stdout.split()[:3], result.stdout.split()[3:]
        assert values == ["11", "11", value]
        expected = {
            "mm|flaggems|flaggems|direct|returned=2",
            f"mm|flaggems|{vendor}|dtype_override|returned=1",
        }
        assert set(stats) == (expected if enabled == "1" else set())


@pytest.mark.parametrize("enabled,total", [("0", 0), ("1", 4000)])
def test_racing_snapshot_reset(executable, tmp_path, enabled, total):
    result = run(
        executable, tmp_path, "mm = flaggems", "race", FLAGOS_ROUTE_STATS=enabled
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"0 {total}"


@pytest.mark.parametrize(
    "disabled,value,path",
    [
        ("0", "2", "cpu_fallback|unregistered|returned"),
        ("1", "error", "none|cpu_fallback_disallowed|error"),
    ],
)
def test_cpu_stats(executable, tmp_path, disabled, value, path):
    for enabled in ("0", "1"):
        result = run(
            executable,
            tmp_path,
            "add.Tensor = none",
            "cpu",
            FLAGOS_ROUTE_STATS=enabled,
            FLAGOS_DISABLE_CPU_FALLBACK=disabled,
            FLAGOS_LOG="fallback",
        )
        assert result.returncode == 0, result.stderr
        suffix = f" add.Tensor|unregistered|{path}=1" if enabled == "1" else ""
        assert result.stdout.strip() == value + suffix
        assert ("[flagos cpu_fallback] aten::add.Tensor" in result.stderr) == (
            disabled == "0"
        )


@pytest.mark.parametrize(
    "mode,values,path",
    [
        ("guard", "11 22 22", "ascend|dtype_rejected|returned=2"),
        ("no-vendor", "11 11 11", "flaggems|no_vendor_slot|returned=2"),
        ("guard-error", "11 error error", "ascend|dtype_rejected|error=2"),
        ("no-vendor-error", "11 error error", "flaggems|no_vendor_slot|error=2"),
    ],
)
def test_dtype_guard_after_cpp_degradation(
    ascend_executable, tmp_path, mode, values, path
):
    for enabled in ("0", "1"):
        result = run(
            ascend_executable,
            tmp_path,
            "neg = flaggems_cpp",
            mode,
            FLAGOS_ROUTE_STATS=enabled,
            FLAGOS_LOG="dispatch",
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith(values)
        assert result.stderr.count(f"reason={path.split('|')[1]}") == 2
        if enabled == "1":
            parse_event = runpy.run_path(str(ROOT / "scripts/tools/route_support.py"))[
                "_event"
            ]
            for entry in result.stdout.split()[3:]:
                parse_event(entry.split("=")[0])
            assert f"neg|flaggems_cpp|{path}" in result.stdout
            assert (
                "neg|flaggems_cpp|flaggems|optional_slot_missing|returned=1"
                in result.stdout
            )
        else:
            assert result.stdout.strip() == values
