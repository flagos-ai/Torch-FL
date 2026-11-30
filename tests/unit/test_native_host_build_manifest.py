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
