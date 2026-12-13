# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from native_host_test_utils import torch_fl_source

SOURCE = torch_fl_source("native_host/device_artifacts.py")
SPEC = importlib.util.spec_from_file_location("native_device_artifacts_test", SOURCE)
artifacts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(artifacts)


def compiler_output(path, key, binary=b"device binary"):
    group = path / "compiler-directory"
    group.mkdir(parents=True)
    (group / "kernel.json").write_text(json.dumps({"hash": key}))
    (group / "kernel.fatbin").write_bytes(binary)
    (group / "__grp__kernel.json").write_text("{}")
    (group / "kernel.llir").write_text("compiler intermediate")
    return path


def test_build_stages_only_verified_device_artifacts(tmp_path):
    key = "1" * 64
    source = compiler_output(tmp_path / "build", key)
    bundle = tmp_path / "bundle"
    artifacts.bundle([source], bundle, "fatbin")

    package = tmp_path / "wheel"
    package.mkdir()
    artifacts.stage(bundle, package)
    installed = package / artifacts.ARTIFACT_DIRECTORY
    assert {p.name for p in installed.rglob("*") if p.is_file()} == {
        "index.json",
        "kernel.json",
        "kernel.fatbin",
    }
    (bundle / key / "kernel.fatbin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        artifacts.stage(bundle, package)
    assert (installed / key / "kernel.fatbin").read_bytes() == b"device binary"

    different = compiler_output(tmp_path / "different-build", key, b"different")
    with pytest.raises(ValueError, match="Conflicting device artifacts"):
        artifacts.bundle([source, different], tmp_path / "combined", "fatbin")


@pytest.mark.parametrize(
    "backend,extension", [("cuda", "cubin"), ("musa", "mubin"), ("txda", "so")]
)
def test_bundle_merges_identical_kernels_from_separate_builds(
    tmp_path, backend, extension
):
    key = "2" * 64
    builds = [tmp_path / name for name in ("first", "second")]
    for build in builds:
        group = build / "compile-key"
        group.mkdir(parents=True)
        binary = group / f"kernel.{extension}"
        binary.write_bytes(b"device binary")
        record = {
            "hash": key,
            "target": {"backend": backend, "arch": 1, "warp_size": 16},
            "shared": 0,
        }
        if backend == "txda":
            record["kernel_path"] = str(binary)
        (group / "kernel.json").write_text(json.dumps(record))
    output = tmp_path / "bundle"
    artifacts.bundle(builds, output, extension)
    records, _ = artifacts._read_index(output)
    assert list(records["artifacts"]) == [key]

    metadata = builds[1] / "compile-key/kernel.json"
    payload = json.loads(metadata.read_bytes())
    payload["shared"] = 64
    metadata.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Conflicting device artifacts"):
        artifacts.bundle(builds, tmp_path / "conflict", extension)


def test_incremental_bundle_preserves_installed_pointwise_recipes(tmp_path):
    old_key, new_key = "1" * 64, "2" * 64
    old_selector, new_selector = "3" * 64, "4" * 64

    def report(name, selector, result):
        source = tmp_path / f"{name}.py"
        source.write_text(f"def kernel_source():\n    return {result}\n")
        build_report = tmp_path / f"{name}.json"
        build_report.write_text(
            json.dumps(
                {
                    "native_host": {
                        "pointwise_sources": {
                            selector: {
                                "path": str(source),
                                "sha256": hashlib.sha256(
                                    source.read_bytes()
                                ).hexdigest(),
                                "helpers": None,
                            }
                        }
                    }
                }
            )
        )
        return build_report

    base = tmp_path / "base"
    old_build = compiler_output(tmp_path / "old", old_key)
    artifacts.bundle(
        [old_build],
        base,
        "fatbin",
        pointwise_reports=[report("old_recipe", old_selector, 1)],
    )
    index, _ = artifacts._read_index(base)
    index["backend_fingerprints"] = {"ppu-target": "compiler-and-sdk"}
    (base / artifacts.INDEX_NAME).write_text(json.dumps(index))
    first_wheel = tmp_path / "first_wheel"
    first_wheel.mkdir()
    artifacts.stage(base, first_wheel, backend_data={"thead": "build data"})
    installed_base = first_wheel / artifacts.ARTIFACT_DIRECTORY

    new_build = compiler_output(tmp_path / "new", new_key)
    output = tmp_path / "incremental"
    artifacts.bundle(
        [new_build],
        output,
        "fatbin",
        base_bundle=installed_base,
        pointwise_reports=[report("new_recipe", new_selector, 2)],
    )
    rebuilt = tmp_path / "rebuilt"
    rebuilt.mkdir()
    artifacts.stage(output, rebuilt)
    installed = artifacts.DeviceArtifacts(
        rebuilt / artifacts.ARTIFACT_DIRECTORY, None, required=True
    )
    assert set(installed.records) == {old_key, new_key}
    assert installed.backend_fingerprints == index["backend_fingerprints"]
    assert installed.backend_data == {"thead": "build data"}
    for selector, result in ((old_selector, 1), (new_selector, 2)):
        path, helpers = installed.pointwise_module(selector)
        assert helpers is None
        assert path.read_text() == f"def kernel_source():\n    return {result}\n"

    conflict = tmp_path / "conflict"
    with pytest.raises(ValueError, match="Conflicting pointwise source"):
        artifacts.bundle(
            [new_build],
            conflict,
            "fatbin",
            base_bundle=installed_base,
            pointwise_reports=[report("conflicting_recipe", old_selector, 0)],
        )
    assert not conflict.exists()

    (installed_base / old_key / "kernel.fatbin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        artifacts.bundle([new_build], conflict, "fatbin", base_bundle=installed_base)
    assert not conflict.exists()


def test_required_device_artifacts_load_without_compiler_fallback(
    tmp_path, monkeypatch
):
    full_key = "compiler source, target, options and environment"
    digest = hashlib.sha256(full_key.encode()).hexdigest()
    output = compiler_output(tmp_path / "build", digest)
    bundle = tmp_path / "bundle"
    artifacts.bundle([output], bundle, "fatbin")

    class ASTSource:
        name = "kernel"

        def parse_options(self):
            return {"num_warps": 4}

    def select_key(src, backend, options, env):
        assert backend.binary_ext == "fatbin"
        assert options == {"num_warps": 4, "num_stages": 2}
        assert env == {"TOOLCHAIN": "published"}
        return full_key if src.name == "kernel" else src.name

    def compile_original(*args, **kwargs):
        raise AssertionError("The original compiler must not run")

    compiler = ModuleType("triton.compiler.compiler")
    compiler.ASTSource = ASTSource
    compiler.get_cache_key = select_key
    compiler.get_cache_invalidating_env_vars = lambda: {"TOOLCHAIN": "published"}
    compiler.make_backend = lambda target: SimpleNamespace(
        binary_ext="fatbin", parse_options=lambda options: options
    )
    compiler.CompiledKernel = lambda _src, files, _key: Path(
        files["kernel.fatbin"]
    ).read_bytes()
    compiler.compile = compile_original
    compiler.get_cache_manager = compile_original
    triton = ModuleType("triton")
    triton.compiler = ModuleType("triton.compiler")
    runtime_jit = ModuleType("triton.runtime.jit")
    for module in (triton, triton.compiler, compiler, runtime_jit):
        module.compile = compile_original
        monkeypatch.setitem(sys.modules, module.__name__, module)

    installed = artifacts.install(bundle, required=True)
    source = ASTSource()
    options = {"num_stages": 2}
    assert (
        runtime_jit.compile(source, target="enflame", options=options)
        == b"device binary"
    )
    assert installed.audit()["loaded_specializations"] == 1
    source.name = "unexpected"
    with pytest.raises(
        RuntimeError, match="Missing precompiled Native Host device kernel"
    ):
        triton.compile(source, target="enflame", options=options)
    with pytest.raises(RuntimeError, match="Runtime device compilation is forbidden"):
        compiler.get_cache_manager(digest)
    with pytest.raises(RuntimeError, match="wheel has no precompiled"):
        artifacts.install(tmp_path / "unbundled", required=True)


def test_wheel_loads_packaged_pointwise_bytecode_at_the_installed_source_path(tmp_path):
    digest = "7" * 64
    selector = "9" * 64
    source = tmp_path / "generated.py"
    source.write_text("def kernel_source():\n    return 42\n")
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    report = tmp_path / "build.json"
    report.write_text(
        json.dumps(
            {
                "native_host": {
                    "pointwise_sources": {
                        selector: {
                            "path": str(source),
                            "sha256": source_sha,
                            "helpers": None,
                        },
                    },
                },
            },
        ),
    )
    output = compiler_output(tmp_path / "build", digest)
    bundle = tmp_path / "device-artifacts"
    artifacts.bundle([output], bundle, "fatbin", pointwise_reports=[report])
    package = tmp_path / "wheel"
    package.mkdir()
    artifacts.stage(bundle, package)

    installed = artifacts.DeviceArtifacts(
        package / artifacts.ARTIFACT_DIRECTORY, None, required=True
    )
    module_path, helpers = installed.pointwise_module(selector)
    assert helpers is None
    name = "native_artifact_test_kernel_source"
    loader = artifacts.PointwiseArtifactLoader(name, str(module_path))
    spec = importlib.util.spec_from_file_location(name, module_path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    assert module.kernel_source() == 42
    assert module.kernel_source.__code__.co_filename == str(module_path)
    assert not (module_path.parent / "__pycache__").exists()

    module_path.with_suffix(".pyc").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="pointwise artifact checksum mismatch"):
        installed.pointwise_module(selector)
    with pytest.raises(
        RuntimeError, match="Missing packaged Native Host pointwise module"
    ):
        installed.pointwise_module("uncovered")


@pytest.mark.parametrize(
    "version,published",
    [("3.5.0", True), ("3.4.0+mlu2.1.1", False), ("3.4.0", False)],
)
def test_device_specialization_uses_the_admitted_compiler_key(
    monkeypatch, version, published
):
    monkeypatch.setattr("importlib.metadata.version", lambda _: version)
    compiler = SimpleNamespace(triton_key=lambda: "compiler")
    source = SimpleNamespace(hash=lambda: "source")
    backend = SimpleNamespace(hash=lambda: "backend")
    options = SimpleNamespace(hash=lambda: "options")
    env = {"Z": "2", "A": "1"}
    if published:
        compiler.get_cache_key = lambda *args: "published key"
        assert (
            artifacts._specialization_key_function(compiler) is compiler.get_cache_key
        )
    elif version == "3.4.0+mlu2.1.1":
        key = artifacts._specialization_key_function(compiler)
        assert key(source, backend, options, env) == (
            "compiler-source-backend-options-[('A', '1'), ('Z', '2')]"
        )
    else:
        with pytest.raises(RuntimeError, match="device specialization key"):
            artifacts._specialization_key_function(compiler)


def test_nvidia_bundle_uses_published_compiler_fingerprint_and_checks_binary(
    tmp_path, monkeypatch
):
    build_key = "nvidia compiler key"
    digest = hashlib.sha256(build_key.encode()).hexdigest()
    output = compiler_output(tmp_path / "build", digest)
    target = SimpleNamespace(backend="cuda", arch=80, warp_size=32)
    metadata = output / "compiler-directory/kernel.json"
    metadata.write_text(json.dumps({"hash": digest, "target": vars(target)}))

    class ASTSource:
        name = "kernel"

        def parse_options(self):
            return {"num_warps": 4}

    def key(source, backend, options, env):
        assert source.name == "kernel"
        assert backend.hash() == "build toolkit"
        assert options == {"num_warps": 4}
        assert env == {"SM": "80"}
        return build_key

    backend = SimpleNamespace(
        binary_ext="fatbin",
        parse_options=lambda options: options,
        hash=lambda: "build toolkit",
    )
    compiler = SimpleNamespace(
        ASTSource=ASTSource,
        GPUTarget=SimpleNamespace,
        get_cache_key=key,
        driver=SimpleNamespace(
            active=SimpleNamespace(get_current_target_inside=lambda: target)
        ),
        make_backend=lambda current: backend,
        get_cache_invalidating_env_vars=lambda: {"SM": "80"},
        CompiledKernel=lambda _src, files, _key: Path(
            files["kernel.fatbin"]
        ).read_bytes(),
    )
    monkeypatch.setitem(sys.modules, "triton.compiler.compiler", compiler)
    bundle = tmp_path / "bundle"
    artifacts.bundle([output], bundle, "fatbin", record_backend=True)
    installed = artifacts.DeviceArtifacts(bundle, compiler, required=True)
    backend.hash = lambda: "runtime toolkit"
    assert installed.lookup(ASTSource(), None, None, None) == (b"device binary", digest)
    with pytest.raises(RuntimeError, match="no compiler fingerprint"):
        installed.lookup(
            ASTSource(),
            SimpleNamespace(backend="cuda", arch=90, warp_size=32),
            None,
            None,
        )
    (bundle / digest / "kernel.fatbin").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="artifact checksum mismatch"):
        installed.lookup(ASTSource(), target, None, None)
