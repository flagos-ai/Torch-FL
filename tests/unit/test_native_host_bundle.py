# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Native Host bundle's generated source and fallback records."""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from native_host_test_utils import import_native_host

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def bundle_inputs(tmp_path, monkeypatch):
    provider_path = tmp_path / "flag_gems.py"
    provider_path.write_text(
        """import torch

def relu(value):
    return torch.relu(value)

def neg(value):
    yield torch.neg(value)

def update_descriptor(metadata):
    width = metadata["width"]
    if not metadata["transpose"]:
        metadata["input"].block_shape = [width, 4]
    else:
        metadata["input"].block_shape = [4, width]
""",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("flag_gems", provider_path)
    provider = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "flag_gems", provider)
    spec.loader.exec_module(provider)
    provider._FULL_CONFIG = [("relu", provider.relu), ("neg", provider.neg)]

    distribution = tmp_path / "flag_gems-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Name: flag_gems\nVersion: 1.0\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    package = ModuleType("torch_fl")
    package._build_config = SimpleNamespace(ACCELERATOR="nvidia")
    monkeypatch.setitem(sys.modules, "torch_fl", package)
    monkeypatch.setattr(
        torch.ops.flagos, "native_source_typed_catalog", lambda: "[]", raising=False
    )
    bundle = import_native_host("compiler.bundle")
    monkeypatch.setattr(bundle, "flag_gems", provider)
    hosts = SimpleNamespace(
        originals={provider.__name__: provider},
        original_ops={"relu": provider.relu, "neg": provider.neg},
        objects={},
        modules={},
        manifest={
            "torch": torch.__version__,
            "triton": "test",
            "backend": {
                "compiler_distribution": {"name": "flagtree", "version": "test"}
            },
            "modules": {},
        },
        resolve=lambda function: function,
    )
    return bundle, hosts


@pytest.mark.parametrize("with_fallback", [False, True])
def test_emitted_bundle_reports_compiled_and_fallback_hosts(
    tmp_path, bundle_inputs, with_fallback
):
    bundle, hosts = bundle_inputs
    output = tmp_path / "bundle"
    names = {"relu", "neg"} if with_fallback else {"relu"}

    generated = bundle.build(
        output,
        hosts,
        names,
        source_root=ROOT,
        build_temp=tmp_path / "build",
        emit_only=True,
    )

    assert [entry["name"] for entry in generated["compiled"]] == ["relu"]
    assert [entry["name"] for entry in generated["fallback"]] == (
        ["neg"] if with_fallback else []
    )
    if with_fallback:
        assert "yield" in generated["fallback"][0]["error"].lower()
    source = Path(generated["source"]).read_text(encoding="utf-8")
    assert "PYBIND11_MODULE(_source_hosts," in source
    assert "at::_ops::relu::call(" in source
    assert 'callbacks["relu"]' in source
    assert 'callbacks["neg"]' not in source
    assert source.count('metadata_hooks["') == 1
    assert 'values.at("transpose")' in source
    assert source.count('.insert_or_assign("block_shape",') == 2
    assert not any(output.glob("*.so"))

    diagnostics = json.loads((output / "diagnostics.json").read_text())
    assert diagnostics == {key: generated[key] for key in ("compiled", "fallback")}
    report = json.loads((output / "coverage.json").read_text())
    assert report["lowering_complete"] is True
    assert report["native_artifact_built"] is False
    assert report["summary"] == generated["coverage"]
    assert report["summary"]["lowered_signatures"] == 1
    assert report["summary"]["fallback_signatures"] == int(with_fallback)
    assert report["summary"]["pending_signatures"] == 0


def test_bundle_with_no_compiled_hosts_keeps_fallback_diagnostics(
    tmp_path, bundle_inputs
):
    bundle, hosts = bundle_inputs
    output = tmp_path / "bundle"
    build_temp = tmp_path / "build"

    with pytest.raises(RuntimeError, match="no native roots compiled"):
        bundle.build(
            output,
            hosts,
            {"neg"},
            source_root=ROOT,
            build_temp=build_temp,
            emit_only=True,
        )

    diagnostics = json.loads((output / "diagnostics.json").read_text())
    assert diagnostics["compiled"] == []
    assert [entry["name"] for entry in diagnostics["fallback"]] == ["neg"]
    assert "yield" in diagnostics["fallback"][0]["error"].lower()
    report = json.loads((output / "coverage.json").read_text())
    assert report["lowering_complete"] is True
    assert report["native_artifact_built"] is False
    assert report["summary"]["fallback_signatures"] == 1
    assert not (build_temp / "source_hosts.cpp").exists()
