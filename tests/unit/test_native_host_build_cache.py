# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "hygon_native_host_cache", ROOT / ".github/scripts/hygon_native_host_cache.py"
)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


def integration_steps():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/integration-tests.yml").read_text()
    )
    return workflow["jobs"]["integration-tests"]["steps"]


def test_hygon_ci_only_builds_with_a_verified_restored_cache():
    steps = integration_steps()
    prepare = next(step for step in steps if step.get("id") == "hygon-cache")
    restore = next(step for step in steps if step.get("id") == "hygon-cache-restore")
    build = next(step for step in steps if step.get("id") == "build")
    verify = next(step for step in steps if step.get("id") == "hygon-cache-verify")
    fallback = next(step for step in steps if step.get("id") == "hygon-cache-fallback")
    fallback_verify = next(
        step for step in steps if step.get("id") == "hygon-cache-fallback-verify"
    )
    select = next(step for step in steps if step.get("id") == "hygon-cache-selected")
    integration = next(step for step in steps if step.get("id") == "integration-tests")
    eligibility = next(step for step in steps if step.get("id") == "hygon-cache-ready")
    save = next(
        step for step in steps if step.get("name") == "Save Hygon Native Host cache"
    )
    cache_dir = integration["env"]["TORCH_FL_CI_NATIVE_HOST_CACHE_DIR"]

    assert (
        steps.index(prepare)
        < steps.index(restore)
        < steps.index(verify)
        < steps.index(fallback)
        < steps.index(fallback_verify)
        < steps.index(select)
        < steps.index(build)
        < steps.index(integration)
    )
    for key in (
        "TORCH_FL_CI_HYGON_CACHE_SNAPSHOT",
        "TORCH_FL_CI_NATIVE_HOST_CACHE_SOURCE",
    ):
        assert build["env"][key] == integration["env"][key]
    assert build["env"]["TORCH_FL_CI_NATIVE_HOST_CACHE_DIR"] == cache_dir
    assert "inputs.platform == 'hygon'" in prepare["if"]
    assert "'native_host_build'" in prepare["if"]
    assert "steps.hygon-cache.outputs.restore_run != ''" in restore["if"]
    assert restore["with"]["run-id"] == "${{ steps.hygon-cache.outputs.restore_run }}"
    assert restore["with"]["github-token"] == (
        "${{ github.run_attempt == 1 && github.token || '' }}"
    )
    assert restore["with"]["path"].endswith("/restored")
    assert verify["if"] == "steps.hygon-cache-restore.outcome == 'success'"
    assert verify["env"]["CACHE_DIR"] == restore["with"]["path"]
    assert "steps.hygon-cache-verify.outcome != 'success'" in fallback["if"]
    assert "steps.hygon-cache.outputs.fallback_run != ''" in fallback["if"]
    assert fallback["with"]["run-id"] == "${{ steps.hygon-cache.outputs.fallback_run }}"
    assert fallback["with"]["name"] == "${{ steps.hygon-cache.outputs.fallback_name }}"
    assert fallback["with"]["github-token"] == "${{ github.token }}"
    assert fallback["with"]["path"].endswith("/main")
    assert fallback_verify["if"] == "steps.hygon-cache-fallback.outcome == 'success'"
    assert fallback_verify["env"]["CACHE_DIR"] == fallback["with"]["path"]
    assert verify["run"] == fallback_verify["run"]
    assert select["env"]["PRIMARY_VERIFIED"] == (
        "${{ steps.hygon-cache-verify.outcome == 'success' }}"
    )
    assert select["env"]["FALLBACK_VERIFIED"] == (
        "${{ steps.hygon-cache-fallback-verify.outcome == 'success' }}"
    )
    assert cache_dir == "${{ steps.hygon-cache-selected.outputs.path }}"
    assert eligibility["env"]["CACHE_DIR"] == cache_dir
    assert save["with"]["name"] == "${{ steps.hygon-cache.outputs.artifact }}"
    assert save["with"]["path"] == "${{ steps.hygon-cache-ready.outputs.path }}/"
    assert "steps.hygon-cache-verify.outcome != 'success'" in eligibility["if"]
    assert "!cancelled()" in eligibility["if"]
    assert "!cancelled()" in save["if"]
    assert "steps.hygon-cache-ready.outputs.path != ''" in save["if"]
    assert all(
        step["continue-on-error"]
        for step in (restore, verify, fallback, fallback_verify, select, save)
    )
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    seed = next(
        step
        for step in ci["jobs"]["discover-platforms"]["steps"]
        if step.get("id") == "hygon-seed"
    )
    assert seed["if"] == "contains(fromJSON(steps.detect.outputs.platforms), 'hygon')"


@pytest.mark.parametrize(
    ("producer", "attempt", "seed", "restore_run", "restore_main", "fallback_run"),
    [
        (False, 1, "", None, False, None),
        (False, 1, "123", "123", True, None),
        (False, 1, "456", None, False, None),
        (False, 1, "not-a-run", None, False, None),
        (False, 2, "123", "456", False, "123"),
        (False, 2, "456", "456", False, None),
        (False, 2, "not-a-run", "456", False, None),
        (True, 1, "123", "123", True, None),
        (True, 2, "123", "456", True, "123"),
    ],
)
def test_hygon_ci_selects_cache_by_event_and_attempt(
    tmp_path, producer, attempt, seed, restore_run, restore_main, fallback_run
):
    prepare = next(
        step for step in integration_steps() if step.get("id") == "hygon-cache"
    )
    condition = prepare["env"]["MAIN_SEED_PRODUCER"]
    assert "github.event_name == 'push'" in condition
    assert "github.ref == 'refs/heads/main'" in condition
    assert (
        "(inputs.checkout_repository || github.repository) == github.repository"
        in condition
    )
    assert "(inputs.checkout_ref || github.sha) == github.sha" in condition
    output = tmp_path / "output"
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    subprocess.run(
        ["bash", "-e", "-c", prepare["run"]],
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_WORKSPACE": str(workspace),
            "RUNNER_WORKSPACE": str(workspace),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_RUN_ID": "456",
            "GITHUB_RUN_ATTEMPT": str(attempt),
            "MAIN_SEED_PRODUCER": str(producer).lower(),
            "MAIN_SEED_RUN": seed,
        },
        check=True,
        timeout=10,
    )
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    main_artifact = "hygon-native-host-main-cache-v2"
    attempt_artifact = "hygon-native-host-cache-v2"
    assert values["artifact"] == (main_artifact if producer else attempt_artifact)
    assert values.get("restore_run") == restore_run
    if restore_run:
        expected_artifact = main_artifact if restore_main else attempt_artifact
        assert values["restore_name"] == expected_artifact
    else:
        assert "restore_name" not in values
    assert values.get("fallback_run") == fallback_run
    assert values.get("fallback_name") == (main_artifact if fallback_run else None)


@pytest.mark.parametrize(
    ("attempt", "primary", "fallback", "location", "source"),
    [
        (1, True, False, "restored", "main"),
        (1, False, False, "fresh", "cold"),
        (2, True, False, "restored", "attempt"),
        (2, False, True, "main", "main"),
        (2, False, False, "fresh", "cold"),
    ],
)
def test_hygon_ci_uses_the_verified_retry_cache_for_build_and_save(
    tmp_path, attempt, primary, fallback, location, source
):
    select = next(
        step for step in integration_steps() if step.get("id") == "hygon-cache-selected"
    )
    output = tmp_path / "output"
    cache = tmp_path / "cache"
    subprocess.run(
        ["bash", "-e", "-c", select["run"]],
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_RUN_ATTEMPT": str(attempt),
            "CACHE_ROOT": str(cache),
            "PRIMARY_VERIFIED": str(primary).lower(),
            "FALLBACK_VERIFIED": str(fallback).lower(),
        },
        check=True,
        timeout=10,
    )
    assert output.read_text().splitlines() == [
        f"path={cache / location}",
        f"source={source}",
    ]


@pytest.mark.parametrize("build_status", [None, "not_run", "failed", "passed"])
@pytest.mark.parametrize("default_installed", [False, True])
def test_hygon_ci_saves_only_a_validated_build_cache(
    tmp_path, build_status, default_installed
):
    script = next(
        step["run"]
        for step in integration_steps()
        if step.get("id") == "hygon-cache-ready"
    )
    output = tmp_path / "output"
    output.touch()
    directory = tmp_path / "cache"
    directory.mkdir()
    (directory / "objects").mkdir()
    (directory / "objects/entry").write_bytes(b"compiled object")
    if build_status is not None:
        groups = [
            {"group_id": "native_host_build", "status": build_status},
            {"group_id": "common_regression", "status": "failed"},
        ]
        (tmp_path / "groups.json").write_text(json.dumps({"groups": groups}))

    subprocess.run(
        ["bash", "-e", "-c", script],
        env={
            **os.environ,
            "FLAGCICD_REPORT_DIR": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "DEFAULT_WHEEL_INSTALLED": str(default_installed).lower(),
            "CACHE_DIR": str(directory),
        },
        cwd=ROOT,
        check=True,
        timeout=10,
    )

    can_publish = default_installed or build_status == "passed"
    assert output.read_text() == (f"path={directory}\n" if can_publish else "")
    assert (directory / CACHE.MANIFEST_NAME).is_file() == can_publish


def test_verified_snapshot_has_the_same_namespace_on_main_and_pull_requests(
    tmp_path, monkeypatch
):
    # The Hygon CI image uses Python 3.10, without hashlib.file_digest.
    monkeypatch.delattr(CACHE.hashlib, "file_digest", raising=False)
    directory = tmp_path / "snapshot"
    (directory / "cython/compiler").mkdir(parents=True)
    (directory / "cython/compiler/example.gz").write_bytes(b"generated C")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image:version")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    CACHE.seal_snapshot(directory, ROOT)
    old_local = CACHE.cache_namespace(ROOT, snapshot=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_REF", "refs/pull/18/merge")
    CACHE.verify_snapshot(directory, ROOT)
    assert old_local != CACHE.cache_namespace(ROOT, snapshot=False)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "corrupt",
        "extra",
        "symlink",
        "different-image",
        "different-pins",
        "different-version",
    ],
)
def test_hygon_snapshot_rejects_a_bad_transfer_or_different_cohort(
    tmp_path, monkeypatch, change
):
    directory = tmp_path / "snapshot"
    (directory / "objects").mkdir(parents=True)
    entry = directory / "objects/object"
    entry.write_bytes(b"build object")
    source = tmp_path / "source"
    pins = source / ".github/version-pins.env"
    pins.parent.mkdir(parents=True)
    pins.write_text("VERSION=1\n")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image:version")
    CACHE.seal_snapshot(directory, source)
    if change == "missing":
        entry.unlink()
    elif change == "corrupt":
        entry.write_bytes(b"changed build object")
    elif change == "extra":
        (directory / "objects/extra").touch()
    elif change == "symlink":
        (directory / "objects/extra").symlink_to(entry)
    elif change == "different-image":
        monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image:changed")
    elif change == "different-pins":
        pins.write_text("VERSION=2\n")
    else:
        monkeypatch.setattr(CACHE.importlib.metadata, "version", lambda name: "99.0")
    with pytest.raises(ValueError, match="Native Host cache|Unexpected symlink"):
        CACHE.verify_snapshot(directory, source)


def test_independent_build_roots_share_the_runner_cache(tmp_path, monkeypatch):
    cache = tmp_path / "runner" / "work" / ".torch-fl-native-host-cache" / "hygon"
    checkout = tmp_path / "runner" / "work" / "Torch-FL" / "Torch-FL"
    monkeypatch.setenv("GITHUB_WORKSPACE", str(checkout))
    monkeypatch.delenv("RUNNER_WORKSPACE", raising=False)
    monkeypatch.delenv("TORCH_FL_CI_NATIVE_HOST_CACHE_DIR", raising=False)
    monkeypatch.setenv("GITHUB_REF", "refs/pull/10/merge")
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image@sha256:first")
    monkeypatch.delenv("CMAKE_C_COMPILER_LAUNCHER", raising=False)
    monkeypatch.delenv("CMAKE_CXX_COMPILER_LAUNCHER", raising=False)
    monkeypatch.setattr(CACHE, "prepare_ccache", lambda _, work: work / "ccache")
    environments = []
    for name, sha in (("cold", "first"), ("warm", "second")):
        monkeypatch.setenv("GITHUB_SHA", sha)
        source = tmp_path / name / "source"
        (source / ".github").mkdir(parents=True)
        (source / ".github/version-pins.env").write_text("PINNED=1\n")
        tools = tmp_path / name / "tools"
        tools.mkdir()
        with ExitStack() as resources:
            environments.append(CACHE.cache_environment(source, tools, resources))
    first, second = environments
    assert first["CCACHE_BASEDIR"] != second["CCACHE_BASEDIR"]
    assert first["CCACHE_STATSLOG"] != second["CCACHE_STATSLOG"]
    assert first["CCACHE_NAMESPACE"] == second["CCACHE_NAMESPACE"]
    assert first["CCACHE_DIR"] == second["CCACHE_DIR"] == str(cache / "objects")
    for environment in (first, second):
        assert (
            environment["CMAKE_C_COMPILER_LAUNCHER"]
            == environment["CMAKE_CXX_COMPILER_LAUNCHER"]
            == environment["_TORCH_FL_NATIVE_HOST_CCACHE"]
        )
    assert (
        first["CYTHON_CACHE_DIR"] == second["CYTHON_CACHE_DIR"] == str(cache / "cython")
    )
    monkeypatch.setenv("TORCH_FL_CI_IMAGE", "ci-image@sha256:second")
    with ExitStack() as resources:
        changed = CACHE.cache_environment(source, tools, resources)
    assert changed["CCACHE_NAMESPACE"] != second["CCACHE_NAMESPACE"]


def test_cython_and_compiler_caches_can_fall_back_independently(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TORCH_FL_CI_NATIVE_HOST_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CYTHON_CACHE_DIR", raising=False)
    monkeypatch.delenv("_TORCH_FL_NATIVE_HOST_CCACHE", raising=False)
    monkeypatch.delenv("CMAKE_C_COMPILER_LAUNCHER", raising=False)
    monkeypatch.setenv("CMAKE_CXX_COMPILER_LAUNCHER", "custom-launcher")
    source = tmp_path / "source"
    (source / ".github").mkdir(parents=True)
    (source / ".github/version-pins.env").touch()
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    def missing_binary(*_args):
        raise OSError("download unavailable")

    monkeypatch.setattr(CACHE, "prepare_ccache", missing_binary)
    with ExitStack() as writer, ExitStack() as reader:
        environment = CACHE.cache_environment(source, first, writer)
        assert "CYTHON_CACHE_DIR" in environment
        assert "_TORCH_FL_NATIVE_HOST_CCACHE" not in environment
        assert "CMAKE_C_COMPILER_LAUNCHER" not in environment
        assert environment["CMAKE_CXX_COMPILER_LAUNCHER"] == "custom-launcher"
        monkeypatch.setattr(CACHE, "prepare_ccache", lambda _, work: work / "ccache")
        environment = CACHE.cache_environment(source, second, reader)
        assert "CYTHON_CACHE_DIR" not in environment
        assert "_TORCH_FL_NATIVE_HOST_CCACHE" in environment
        assert environment["CMAKE_CXX_COMPILER_LAUNCHER"] == "custom-launcher"


@pytest.mark.parametrize("valid", [True, False])
def test_ccache_archive_is_checked_before_use(tmp_path, monkeypatch, valid):
    monkeypatch.setattr(CACHE.shutil, "which", lambda _: None)
    monkeypatch.setattr(CACHE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(CACHE.platform, "machine", lambda: "x86_64")
    binary = b"pinned ccache executable"
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        member = tarfile.TarInfo(f"{CACHE.CCACHE_RELEASE}/ccache")
        member.size = len(binary)
        archive.addfile(member, io.BytesIO(binary))
    data = stream.getvalue()
    monkeypatch.setattr(CACHE, "CCACHE_SHA256", hashlib.sha256(data).hexdigest())
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    saved = cache_root / CACHE.CCACHE_ARCHIVE
    saved.write_bytes(b"partial archive")
    tools = tmp_path / "tools"
    tools.mkdir()
    calls = []

    def download(command, **_kwargs):
        calls.append(command)
        Path(command[command.index("--output") + 1]).write_bytes(
            data if valid else b"unexpected bytes"
        )

    monkeypatch.setattr(CACHE.subprocess, "run", download)
    if valid:
        assert CACHE.prepare_ccache(cache_root, tools).read_bytes() == binary
        assert CACHE.prepare_ccache(cache_root, tools).read_bytes() == binary
        assert saved.read_bytes() == data
    else:
        with pytest.raises(ValueError, match="SHA256"):
            CACHE.prepare_ccache(cache_root, tools)
        assert not (tools / "ccache").exists()
        assert saved.read_bytes() == b"partial archive"
    assert len(calls) == 1


@pytest.mark.parametrize("cache_available", [True, False])
def test_wheel_build_keeps_its_result_and_records_cache_stats(
    tmp_path, monkeypatch, cache_available
):
    def configure(_source, tools, _resources):
        if not cache_available:
            return {}
        return {
            "_TORCH_FL_NATIVE_HOST_CCACHE": str(tools / "ccache"),
            "CCACHE_STATSLOG": str(tools / "stats"),
        }

    def run(command, *, env, **_kwargs):
        if command[-1] == "--print-log-stats":
            return subprocess.CompletedProcess(command, 0, "direct_cache_hit\t2\n")
        assert command[1:] == ["setup.py", "bdist_wheel", "--dist-dir", str(tmp_path)]
        if cache_available:
            Path(env["CCACHE_STATSLOG"]).touch()
        else:
            assert env == {}
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(CACHE, "cache_environment", configure)
    monkeypatch.setattr(CACHE.subprocess, "run", run)
    assert CACHE.build(tmp_path) == 7
    report = json.loads((tmp_path / "native-host-cache.json").read_text())
    assert report["ccache_enabled"] is cache_available
    assert report["ccache"] == ({"direct_cache_hit": 2} if cache_available else {})
