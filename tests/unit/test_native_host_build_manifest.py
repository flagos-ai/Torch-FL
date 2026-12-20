# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native-host build's source and manifest assembly."""

import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from native_host_test_utils import torch_fl_source


@pytest.fixture
def builder(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    package = ModuleType("torch_fl")
    package.__path__ = [str(torch_fl_source(""))]
    package._build_config = SimpleNamespace(ACCELERATOR="nvidia", KERNELS=("flaggems",))
    monkeypatch.setitem(sys.modules, "torch_fl", package)
    # Load an isolated package namespace through the public module names used by
    # the builder. pytest restores the modules it would otherwise share.
    for name in tuple(sys.modules):
        if name.startswith("torch_fl.native_host"):
            monkeypatch.delitem(sys.modules, name)

    module_names = (
        "torch_fl.native_host",
        "torch_fl.native_host.build",
        "torch_fl.native_host.backend",
        "torch_fl.native_host.source_variants",
        "torch_fl.native_host.vendor_cohort",
    )
    for name in module_names:
        monkeypatch.setitem(sys.modules, name, None)
        sys.modules.pop(name)
    build = importlib.import_module("torch_fl.native_host.build")
    backend = importlib.import_module("torch_fl.native_host.backend")
    provider = SimpleNamespace(
        config=SimpleNamespace(vendor="nvidia", compiler_distribution="flagtree")
    )
    provider.initialize_runtime = Mock()
    monkeypatch.setattr(backend, "get_backend", Mock(return_value=provider))
    monkeypatch.setattr(
        backend,
        "build_record",
        Mock(return_value={"vendor": "nvidia", "abi_version": 2}),
    )
    monkeypatch.setattr(backend, "build_extensions", Mock(return_value=[]))

    triton = ModuleType("triton")
    triton.__file__ = str(tmp_path / "triton.py")
    Path(triton.__file__).touch()
    triton.__version__ = "test"
    monkeypatch.setitem(sys.modules, "triton", triton)
    # These tests exercise assembly without loading accelerator runtime modules.
    reductions = ModuleType("torch_fl.compat.flaggems.reductions")
    reductions.__all__ = ()
    monkeypatch.setitem(sys.modules, reductions.__name__, reductions)

    cythonize = Mock(side_effect=lambda extensions, **kwargs: extensions)
    monkeypatch.setitem(
        sys.modules, "Cython.Build", SimpleNamespace(cythonize=cythonize)
    )
    monkeypatch.setitem(
        sys.modules,
        "Cython.Compiler",
        SimpleNamespace(Options=SimpleNamespace(error_on_unknown_names=True)),
    )
    policy = importlib.import_module("torch_fl.native_host.vendor_cohort")
    monkeypatch.setattr(policy, "source_policy_for_build", lambda *_: None)
    return build, provider, cythonize


def stage_flaggems(tmp_path, monkeypatch):
    path = tmp_path / "flag_gems.py"
    path.write_text(
        """
def relu(value):
    return value.relu()

def nll_loss_nd_forward(value):
    return value

def nll_loss_nd_backward(value):
    return value

def make_add(amount):
    def add(value):
        return value + amount
    return add

shift = make_add(2)
_FULL_CONFIG = [('relu', relu), ('shift', shift)]
""",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("flag_gems", path)
    gems = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    spec.loader.exec_module(gems)
    gems.runtime = SimpleNamespace(device=SimpleNamespace(vendor_name="nvidia"))
    module = ModuleType("flag_gems.utils.pointwise_dynamic")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return gems


def test_emit_only_assembles_registered_hosts_and_closure_manifest(
    builder, tmp_path, monkeypatch, capsys
):
    build, provider, cythonize = builder
    gems = stage_flaggems(tmp_path, monkeypatch)
    license_file = Path("flagtree-test.dist-info/LICENSE.txt")
    license_payload = tmp_path / "license"
    license_payload.write_text("published compiler license", encoding="utf-8")
    monkeypatch.setattr(
        build.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            files=[license_file] if name == "flagtree" else [],
            locate_file=lambda _: license_payload,
        ),
    )
    output = tmp_path / "wheel-root"
    monkeypatch.setattr(
        sys, "argv", ["native-host", "--output", str(output), "--emit-only"]
    )
    build.main()

    package = output / "fg_aot"
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["backend"] == {"vendor": "nvidia", "abi_version": 2}
    assert manifest["ops"]["relu"] == ["flag_gems", "relu"]
    assert manifest["ops"]["nll_loss_nd_forward"] == [
        "flag_gems",
        "nll_loss_nd_forward",
    ]
    closure = manifest["closures"][build.function_identity(gems.shift)]
    assert closure["provider"] == "flag_gems" and closure["attribute"] == "shift"
    assert (
        package / "licenses/flagtree-LICENSE.txt"
    ).read_text() == license_payload.read_text()
    extensions = cythonize.call_args.args[0]
    assert {ext.name for ext in extensions} == {
        "fg_aot.runtime",
        "fg_aot." + build.module_name("triton"),
        "fg_aot." + build.module_name("flag_gems"),
        "fg_aot." + closure["module"],
    }
    assert all(Path(ext.sources[0]).is_file() for ext in extensions)
    assert (
        "return value.relu()"
        in (
            output / "build/sources" / (build.module_name("flag_gems") + ".pyx")
        ).read_text()
    )
    assert json.loads(capsys.readouterr().out)["compiled"] is False
    provider.initialize_runtime.assert_called_once_with()


def test_launcher_only_does_not_initialize_flaggems(builder, tmp_path, monkeypatch):
    build, provider, cythonize = builder
    monkeypatch.setattr(
        build.importlib.metadata, "distribution", lambda name: SimpleNamespace(files=[])
    )
    output = tmp_path / "launcher-wheel"
    monkeypatch.setattr(
        sys,
        "argv",
        ["native-host", "--output", str(output), "--launcher-only", "--emit-only"],
    )
    build.main()
    manifest = json.loads((output / "fg_aot/manifest.json").read_text())
    assert manifest["modules"] == {}
    assert "ops" not in manifest
    provider.initialize_runtime.assert_not_called()
    cythonize.assert_not_called()


def test_launcher_build_replaces_stale_extensions_and_stages_sources(
    builder, tmp_path, monkeypatch, capsys
):
    import setuptools

    build, provider, cythonize = builder
    backend = importlib.import_module("torch_fl.native_host.backend")
    stage_sources = Mock()
    monkeypatch.setattr(backend, "stage_native_sources", stage_sources)
    monkeypatch.setattr(
        build.importlib.metadata, "distribution", lambda _: SimpleNamespace(files=[])
    )
    output = tmp_path / "wheel"
    package = output / "fg_aot"
    package.mkdir(parents=True)
    stale = package / "stale.so"
    stale.write_text("superseded binary")
    target = package / "new.so"

    def compile_launcher():
        target.write_text("compiled test launcher")

    command = SimpleNamespace(
        ensure_finalized=Mock(),
        run=Mock(side_effect=compile_launcher),
        get_ext_fullpath=lambda _: str(target),
    )
    extension = SimpleNamespace(name="fg_aot.new")
    backend.build_extensions.return_value = [extension]
    distribution = Mock()
    distribution.return_value.get_command_obj.return_value = command
    monkeypatch.setattr(setuptools, "Distribution", distribution)
    torch_fl = sys.modules["torch_fl"]
    monkeypatch.setattr(
        torch_fl, "_env", SimpleNamespace(value=lambda _: None), raising=False
    )
    staged = Mock()
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.native_host.device_artifacts",
        SimpleNamespace(stage=staged, BUILD_BUNDLE="test-bundle"),
    )
    source = Path(__file__).resolve().parents[2]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "native-host",
            "--output",
            str(output),
            "--launcher-only",
            "--jobs",
            "2",
            "--source-root",
            str(source),
        ],
    )

    build.main()

    distribution.assert_called_once_with(
        {"name": "torch-fl-host-probe", "ext_modules": [extension]}
    )
    command.ensure_finalized.assert_called_once_with()
    command.run.assert_called_once_with()
    assert command.parallel == 2
    assert Path(command.build_lib) == output
    assert target.read_text() == "compiled test launcher"
    assert not stale.exists()
    stage_sources.assert_called_once_with(
        provider, source / "csrc/native_host", package / "csrc"
    )
    staged.assert_called_once_with(None, package, backend_data=None)
    provider.initialize_runtime.assert_not_called()
    cythonize.assert_not_called()
    assert json.loads(capsys.readouterr().out) == {
        "output": str(output),
        "host_modules": 1,
    }


def test_wheel_build_binds_typed_hosts_and_stages_device_artifacts(
    builder, tmp_path, monkeypatch
):
    import setuptools

    build, provider, _ = builder
    stage_flaggems(tmp_path, monkeypatch)
    monkeypatch.setattr(
        build.importlib.metadata, "distribution", lambda _: SimpleNamespace(files=[])
    )
    output = tmp_path / "wheel"
    build_temp = tmp_path / "temporary-build"
    backend = importlib.import_module("torch_fl.native_host.backend")
    stage_sources = Mock()
    monkeypatch.setattr(backend, "stage_native_sources", stage_sources)
    build_ext = Mock()
    build_ext.get_ext_fullpath.side_effect = lambda name: str(
        output / (name.replace(".", "/") + ".so")
    )
    distribution = Mock()
    distribution.return_value.get_command_obj.return_value = build_ext
    monkeypatch.setattr(setuptools, "Distribution", distribution)

    events = []
    provider.prepare_runtime = Mock(side_effect=lambda: events.append("prepare"))
    provider.record_device_artifact_data = Mock(return_value={"toolkit": "staged"})
    launcher = Mock(side_effect=lambda *args, **kw: events.append("launcher"))
    hosts = Mock()
    hosts.return_value.activate.side_effect = lambda: events.append("activate")

    def compile_typed(*args, **kwargs):
        events.append("compile")
        return {
            "compiled": ["relu", "nll_loss_nd_forward"],
            "fallback": ["nll_loss_nd_backward"],
            "coverage": {"count": 3},
        }

    typed = Mock(side_effect=compile_typed)
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.native_host.compiler.bundle",
        SimpleNamespace(build=typed),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.native_host.load",
        SimpleNamespace(Hosts=hosts, install_launcher=launcher),
    )
    torch_fl = sys.modules["torch_fl"]
    device_bundle = tmp_path / "device-cache"
    monkeypatch.setattr(
        torch_fl,
        "_env",
        SimpleNamespace(value=lambda name: device_bundle),
        raising=False,
    )
    staged = Mock()
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.native_host.device_artifacts",
        SimpleNamespace(stage=staged, BUILD_BUNDLE="device-bundle"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "native-host",
            "--output",
            str(output),
            "--build-temp",
            str(build_temp),
            "--package",
            backend.WHEEL_PACKAGE,
            "--functions",
            "relu",
        ],
    )

    build.main()

    package = output.joinpath(*backend.WHEEL_PACKAGE.split("."))
    manifest = json.loads((package / "manifest.json").read_text())
    assert set(manifest["ops"]) == {
        "relu",
        "nll_loss_nd_forward",
        "nll_loss_nd_backward",
    }
    assert manifest["typed_hosts"] == {
        "compiled": 2,
        "fallback": 1,
        "coverage": {"count": 3},
    }
    assert events == ["prepare", "launcher", "activate", "compile"]
    launcher.assert_called_once_with(
        backend.WHEEL_PACKAGE, enforce_native_compilation=False
    )
    hosts.assert_called_once_with(package)
    assert typed.call_args.args == (
        package / "typed",
        hosts.return_value,
        set(manifest["ops"]),
    )
    assert typed.call_args.kwargs["build_temp"] == build_temp / "typed"
    assert build_ext.build_temp == str(build_temp / "objects")
    assert stage_sources.call_args.args[-1] == package.parent / "csrc"
    provider.record_device_artifact_data.assert_called_once_with(tmp_path)
    staged.assert_called_once_with(
        device_bundle, package, backend_data={"toolkit": "staged"}
    )
