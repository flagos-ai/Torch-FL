# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Portable tests for the MetaX CUDA-shaped JIT metadata contract."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

MODULE = (
    Path(__file__).resolve().parents[2] / "torch_fl/accelerator/metax/_jit_compat.py"
)


@pytest.fixture
def jit(monkeypatch, tmp_path):
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.delenv("PYTORCH_NVCC", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    cuda = SimpleNamespace(
        device_count=lambda: 2,
        get_device_capability=lambda index: (10, 2),
        get_arch_list=lambda: ["original"],
        get_gencode_flags=lambda: "original",
    )
    extension = SimpleNamespace(
        CUDA_HOME=None, _get_cuda_arch_flags=lambda flags=None: ["original"]
    )
    torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda=None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "torch.utils", SimpleNamespace(cpp_extension=extension)
    )
    spec = importlib.util.spec_from_file_location("metax_jit_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bridge = tmp_path / "tools/cu-bridge"
    for name in ("bin/cucc", "include/cuda_runtime.h"):
        path = bridge / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return SimpleNamespace(
        module=module,
        torch=torch,
        cuda=cuda,
        extension=extension,
        sdk=tmp_path,
        bridge=bridge,
    )


def test_import_is_passive(jit):
    assert jit.cuda.get_arch_list() == ["original"]
    assert jit.extension._get_cuda_arch_flags() == ["original"]


def test_reports_native_capability_without_nvidia_allowlist(jit):
    assert jit.module.get_arch_list() == ["sm_102"]
    assert jit.module.get_cuda_arch_flags() == ["-gencode=arch=compute_102,code=sm_102"]
    assert jit.module.get_gencode_flags() == ("-gencode=arch=compute_102,code=sm_102")


def test_collects_all_visible_native_targets(jit):
    jit.cuda.get_device_capability = lambda index: [(10, 2), (10, 1)][index]
    assert jit.module.get_arch_list() == ["sm_101", "sm_102"]


def test_empty_device_inventory_is_not_fabricated(jit):
    jit.cuda.device_count = lambda: 0
    assert jit.module.get_arch_list() == []
    assert jit.module.get_cuda_arch_flags() == []


@pytest.mark.parametrize("requested", ["10.2", "native", ""])
def test_explicit_native_architecture(jit, monkeypatch, requested):
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", requested)
    assert jit.module.get_cuda_arch_flags() == ["-gencode=arch=compute_102,code=sm_102"]


@pytest.mark.parametrize("requested", ["8.0", "Ampere", "10.2+PTX", "10.2;"])
def test_rejects_unsupported_architecture_and_ptx(jit, monkeypatch, requested):
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", requested)
    with pytest.raises(ValueError, match="visible native targets"):
        jit.module.get_cuda_arch_flags()


def test_preserves_explicit_compiler_architecture_flags(jit):
    assert jit.module.get_cuda_arch_flags(["--offload-arch=native"]) == []
    assert jit.module.get_cuda_arch_flags(
        ["-DTORCH_EXTENSION_NAME=architecture_test"]
    ) == ["-gencode=arch=compute_102,code=sm_102"]


def test_install_uses_real_bridge_and_is_idempotent(jit, monkeypatch):
    assert jit.module.install(jit.sdk)
    first = jit.extension._get_cuda_arch_flags
    assert jit.extension.CUDA_HOME == str(jit.bridge)
    assert jit.cuda.get_arch_list() == ["sm_102"]
    assert __import__("os").environ["CXX"] == str(jit.bridge / "bin/cucc")
    assert __import__("os").environ["PYTORCH_NVCC"] == str(jit.bridge / "bin/cucc")
    assert jit.module.install(jit.sdk)
    assert jit.extension._get_cuda_arch_flags is first


def test_respects_explicit_host_compiler(jit, monkeypatch):
    monkeypatch.setenv("CXX", "/configured/compiler")
    monkeypatch.setenv("PYTORCH_NVCC", "/configured/cuda-compiler")
    assert jit.module.install(jit.sdk)
    assert __import__("os").environ["CXX"] == "/configured/compiler"
    assert __import__("os").environ["PYTORCH_NVCC"] == "/configured/cuda-compiler"


def test_missing_development_tools_do_not_partially_install(jit):
    (jit.bridge / "bin/cucc").unlink()
    assert not jit.module.install(jit.sdk)
    assert jit.cuda.get_arch_list() == ["original"]
    assert jit.extension.CUDA_HOME is None


def test_vendor_torch_keeps_its_existing_toolchain(jit):
    jit.torch.version.cuda = "11.6"
    assert not jit.module.install(jit.sdk)
    assert jit.cuda.get_arch_list() == ["original"]


def test_invalid_runtime_capability_is_not_replaced_with_default(jit):
    jit.cuda.get_device_capability = lambda index: (0, 0)
    with pytest.raises(RuntimeError, match="invalid compute capability"):
        jit.module.get_arch_list()
    with pytest.raises(RuntimeError, match="invalid compute capability"):
        jit.module.get_cuda_arch_flags()


def test_missing_sdk_root_leaves_compiler_unmodified(jit):
    assert not jit.module.install(None)
    assert jit.extension.CUDA_HOME is None
    assert jit.cuda.get_arch_list() == ["original"]
