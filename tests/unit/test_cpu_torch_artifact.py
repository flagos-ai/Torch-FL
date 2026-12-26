# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU wheel delivery preserves the published artifact and works offline."""

from collections import Counter
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from urllib.error import HTTPError
import zipfile

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/prepare_cpu_torch.py"
SPEC = importlib.util.spec_from_file_location("prepare_cpu_torch", SCRIPT)
CPU = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CPU)
RECEIVE_SPEC = importlib.util.spec_from_file_location(
    "receive_cpu_torch", ROOT / ".github/scripts/receive_cpu_torch.py"
)
RECEIVE = importlib.util.module_from_spec(RECEIVE_SPEC)
RECEIVE_SPEC.loader.exec_module(RECEIVE)
VERSION = "2.10.0"
INDEX = "https://download.pytorch.org/whl/cpu"
TORCH = "torch-2.10.0+cpu-cp311-cp311-linux_aarch64.whl"


def _cohort(directory):
    files = {
        TORCH: b"original published wheel",
        "dependency-1-py3-none-any.whl": b"dep",
    }
    for name, data in files.items():
        (directory / name).write_bytes(data)
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    record = {
        "schema_version": 1,
        "index_url": INDEX,
        "torch_wheel": TORCH,
        "files": checksums,
    }
    (directory / "cohort.json").write_text(json.dumps(record))
    return checksums[TORCH]


def test_delivered_wheels_match_the_original_cohort(tmp_path):
    checksum = _cohort(tmp_path)
    result = CPU.verify(tmp_path, VERSION, checksum, INDEX)
    assert result["torch_wheel"] == TORCH


@pytest.mark.parametrize("failure", [None, "different-cohort", "damaged-wheel"])
def test_ascend_cache_materializes_only_the_verified_cohort(tmp_path, failure):
    source = tmp_path / "download"
    source.mkdir()
    torch_sha = _cohort(source)
    cohort_sha = RECEIVE.checksum(source / "cohort.json")
    cache = tmp_path / "cache"
    assert RECEIVE.stage_cached_cohort(source, cache, cohort_sha, store=True)

    if failure == "different-cohort":
        cohort_sha = "0" * 64
    if failure == "damaged-wheel":
        (cache / "cohort" / TORCH).write_bytes(b"partial")
    destination = tmp_path / "next-job"
    destination.mkdir()
    restored = RECEIVE.stage_cached_cohort(destination, cache, cohort_sha)
    if failure:
        assert not restored and not list(destination.iterdir())
    else:
        assert restored
        assert (
            CPU.verify(destination, VERSION, torch_sha, INDEX)["torch_wheel"] == TORCH
        )
        (destination / TORCH).write_bytes(b"job-private edit")
        assert RECEIVE.checksum(cache / "cohort" / TORCH) == torch_sha


def test_cached_wheelhouse_bypasses_network_on_a_verified_hit(tmp_path, monkeypatch):
    source = tmp_path / "download"
    source.mkdir()
    _cohort(source)
    cohort_sha = RECEIVE.checksum(source / "cohort.json")
    cache = tmp_path / "cache"
    assert RECEIVE.stage_cached_cohort(source, cache, cohort_sha, store=True)
    destination = tmp_path / "next-job"
    destination.mkdir()
    monkeypatch.delenv("TORCH_FL_ARTIFACT_TOKEN", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "receive_cpu_torch.py",
            "--directory",
            str(destination),
            "--repository",
            "test/repo",
            "--artifact-id",
            "1",
            "--run-id",
            "1",
            "--name",
            "unneeded-artifact",
            "--sha256",
            "0" * 64,
            "--cache-root",
            str(cache),
            "--cohort-sha256",
            cohort_sha,
        ],
    )
    RECEIVE.main()
    assert RECEIVE.checksum(destination / "cohort.json") == cohort_sha


@pytest.fixture
def ranged_artifact(tmp_path, monkeypatch):
    original = tmp_path / "producer"
    original.mkdir()
    torch_sha = _cohort(original)
    directory = tmp_path / "consumer"
    directory.mkdir()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as package:
        for file in original.iterdir():
            package.write(file, file.name)
    data = archive.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    metadata = {
        "id": 15595050327,
        "workflow_run": {"id": 46861388321},
        "name": "published-wheels-ascend-example",
        "digest": f"sha256:{digest}",
        "size_in_bytes": len(data),
        "expired": False,
    }
    api = (
        "https://api.github.com/repos/flagos-ai/Torch-FL/actions/artifacts/15595050327"
    )
    first_blob = "https://example.blob.core.windows.net/artifact?signature=expired"
    second_blob = "https://example.blob.core.windows.net/artifact?signature=valid"
    ranges = []
    permits = []
    failures = []
    monkeypatch.setattr(RECEIVE, "RANGE_SIZE", len(data) // 2)
    monkeypatch.setattr(RECEIVE.time, "sleep", lambda _: None)

    def open_url(url, headers):
        if url.startswith(api):
            assert headers["Authorization"] == "Bearer fixture-token"
            if url == api:
                return io.BytesIO(json.dumps(metadata).encode())
            assert url == f"{api}/zip"
            permits.append(url)
            location = first_blob if len(permits) == 1 else second_blob
            raise HTTPError(url, 302, "", {"Location": location}, io.BytesIO())
        assert url in (first_blob, second_blob)
        assert set(headers) == {"Range", "Accept-Encoding"}
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        ranges.append(start)
        contents = data[start : end + 1]
        response_range = f"bytes {start}-{end}/{len(data)}"
        if start == 0 and failures:
            failure = failures.pop(0)
            if failure == "expired":
                assert url == first_blob
                raise HTTPError(url, 403, "", {}, io.BytesIO())
            if failure == "truncated":
                contents = contents[:-1]
            elif failure == "wrong-range":
                response_range = f"bytes 1-{end}/{len(data)}"
            elif failure == "corrupt":
                contents = b"\x00" * len(contents)
        response = io.BytesIO(contents)
        response.status = 206
        response.headers = {"Content-Range": response_range}
        return response

    monkeypatch.setattr(RECEIVE, "open_url", open_url)

    def download():
        RECEIVE.receive(
            directory,
            "flagos-ai/Torch-FL",
            15595050327,
            46861388321,
            "published-wheels-ascend-example",
            digest,
            "fixture-token",
        )

    return SimpleNamespace(
        download=download,
        directory=directory,
        torch_sha=torch_sha,
        metadata=metadata,
        ranges=ranges,
        permits=permits,
        failures=failures,
    )


@pytest.mark.parametrize("failure", ["expired", "truncated", "wrong-range"])
def test_only_interrupted_ranges_are_retried(ranged_artifact, failure):
    ranged_artifact.failures.append(failure)
    ranged_artifact.download()
    offsets = range(0, ranged_artifact.metadata["size_in_bytes"], RECEIVE.RANGE_SIZE)
    assert Counter(ranged_artifact.ranges) == {
        start: 2 if start == 0 else 1 for start in offsets
    }
    assert len(ranged_artifact.permits) == 2
    result = CPU.verify(
        ranged_artifact.directory, VERSION, ranged_artifact.torch_sha, INDEX
    )
    assert result["torch_wheel"] == TORCH


def test_permanent_range_failure_is_bounded(ranged_artifact, capsys):
    ranged_artifact.failures.extend(["truncated"] * RECEIVE.RANGE_ATTEMPTS)
    with pytest.raises(RECEIVE.DeliveryError, match="did not complete"):
        ranged_artifact.download()
    assert ranged_artifact.ranges.count(0) == RECEIVE.RANGE_ATTEMPTS
    assert not list(ranged_artifact.directory.iterdir())
    assert "signature=" not in capsys.readouterr().out


@pytest.mark.parametrize("field", ["id", "workflow_run", "name", "digest"])
def test_other_artifacts_are_rejected_before_downloading(ranged_artifact, field):
    ranged_artifact.metadata[field] = None
    with pytest.raises(RECEIVE.DeliveryError, match="metadata differs"):
        ranged_artifact.download()
    assert not ranged_artifact.ranges
    assert not ranged_artifact.permits
    assert not list(ranged_artifact.directory.iterdir())


def test_zip_digest_mismatch_does_not_publish_a_cohort(ranged_artifact):
    ranged_artifact.failures.append("corrupt")
    with pytest.raises(RECEIVE.DeliveryError, match="SHA-256 differs"):
        ranged_artifact.download()
    assert not list(ranged_artifact.directory.iterdir())


def test_interrupted_extraction_does_not_publish_a_cohort(ranged_artifact, monkeypatch):
    def unpack(archive, target, *, compiler_cache):
        assert not compiler_cache
        (target / "partial.whl").write_bytes(b"wheel")
        raise OSError("storage full")

    monkeypatch.setattr(RECEIVE, "unpack", unpack)
    with pytest.raises(OSError, match="storage full"):
        ranged_artifact.download()
    assert not list(ranged_artifact.directory.iterdir())


def test_zip_paths_are_checked_before_any_extraction(tmp_path):
    archive = tmp_path / "wheelhouse.zip"
    directory = tmp_path / "wheels"
    directory.mkdir()
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("cohort.json", b"{}")
        package.writestr("../test.whl", b"wheel")
    with pytest.raises(RECEIVE.DeliveryError, match="flat wheelhouse"):
        RECEIVE.unpack(archive, directory)
    assert not list(directory.iterdir())
    assert not (tmp_path / "test.whl").exists()


@pytest.mark.parametrize("invalid", [None, "objects/../escape", "objects/link"])
def test_compiler_cache_zip_accepts_only_regular_snapshot_members(tmp_path, invalid):
    archive = tmp_path / "cache.zip"
    directory = tmp_path / "cache"
    directory.mkdir()
    files = {
        "cache-manifest.json": b"{}",
        "cython/compiler/module.c.gz": b"cython",
        "objects/0/item": b"object",
        "ccache-4.14.3-linux-aarch64-musl-static.tar.gz": b"ccache",
    }
    with zipfile.ZipFile(archive, "w") as package:
        for name, contents in files.items():
            package.writestr(name, contents)
        if invalid == "objects/link":
            link = zipfile.ZipInfo(invalid)
            link.external_attr = 0o120777 << 16
            package.writestr(link, b"../escape")
        elif invalid:
            package.writestr(invalid, b"outside the cache objects")

    if invalid:
        with pytest.raises(RECEIVE.DeliveryError, match="Ascend compiler cache"):
            RECEIVE.unpack(archive, directory, compiler_cache=True)
        assert not list(directory.iterdir())
    else:
        RECEIVE.unpack(archive, directory, compiler_cache=True)
        actual = {
            entry.relative_to(directory).as_posix(): entry.read_bytes()
            for entry in directory.rglob("*")
            if entry.is_file()
        }
        assert actual == files


@pytest.mark.parametrize("damage", ["torch", "dependency", "missing", "extra"])
def test_incomplete_or_changed_delivery_is_rejected(tmp_path, damage):
    checksum = _cohort(tmp_path)
    if damage == "missing":
        (tmp_path / TORCH).unlink()
    elif damage == "extra":
        (tmp_path / "unexpected-1-py3-none-any.whl").write_bytes(b"extra")
    else:
        filename = TORCH if damage == "torch" else "dependency-1-py3-none-any.whl"
        (tmp_path / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="file set|checksum"):
        CPU.verify(tmp_path, VERSION, checksum, INDEX)


@pytest.mark.parametrize("pin", ["version", "index", "sha256"])
def test_a_different_cpu_build_is_rejected(tmp_path, pin):
    checksum = _cohort(tmp_path)
    with pytest.raises(ValueError, match="pin"):
        CPU.verify(
            tmp_path,
            "2.11.0" if pin == "version" else VERSION,
            "0" * 64 if pin == "sha256" else checksum,
            "https://other.invalid/cpu" if pin == "index" else INDEX,
        )


def test_hosted_download_targets_the_hardware_python_and_original_index(
    tmp_path, monkeypatch
):
    commands = []

    def run(command, *, check):
        assert check
        commands.append(command)
        _cohort(tmp_path)

    monkeypatch.setattr(CPU.subprocess, "run", run)
    checksum = hashlib.sha256(b"original published wheel").hexdigest()
    CPU.download(tmp_path, VERSION, "3.11", INDEX, TORCH, checksum)
    command = commands[0]
    assert command[:5] == [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--only-binary=:all:",
    ]
    assert command[command.index("--index-url") + 1] == INDEX
    assert command[command.index("--abi") + 1] == "cp311"
    assert command[-1] == "torch==2.10.0"
    assert "--no-deps" not in command
    assert "linux_aarch64" in command


@pytest.mark.parametrize("wrong_hash", [False, True])
def test_accelerator_download_keeps_its_exact_release_and_original_bytes(
    tmp_path, monkeypatch, wrong_hash
):
    commands = []
    wheel = "flagtree-0.7.0+ascend3.5-cp311-cp311-linux_aarch64.whl"
    payload = b"published compiler wheel"
    checksum = hashlib.sha256(payload).hexdigest()

    def run(command, *, check):
        assert check
        commands.append(command)
        if command[-1] == "torch==2.10.0":
            _cohort(tmp_path)
        else:
            (tmp_path / wheel).write_bytes(payload)

    monkeypatch.setattr(CPU.subprocess, "run", run)
    args = (
        tmp_path,
        VERSION,
        "3.11",
        INDEX,
        TORCH,
        hashlib.sha256(b"original published wheel").hexdigest(),
        [
            (
                "flagtree",
                "0.7.0+ascend3.5",
                "https://published.invalid/simple",
                wheel,
                "0" * 64 if wrong_hash else checksum,
            )
        ],
    )
    if wrong_hash:
        with pytest.raises(ValueError, match="Published wheel differs"):
            CPU.download(*args)
    else:
        result = CPU.download(*args)
        assert result["files"][wheel] == checksum
    assert len(commands) == 2
    command = commands[-1]
    assert "--no-deps" in command
    assert command[-1] == "flagtree===0.7.0+ascend3.5"
    assert (
        command[command.index("--index-url") + 1] == "https://published.invalid/simple"
    )


@pytest.mark.parametrize(
    "diagnostics,recover,attempts",
    [
        (
            "WARNING: Retrying after connection broken by ConnectTimeoutError\n"
            "ERROR: No matching distribution found for flagtree",
            True,
            2,
        ),
        ("Could not fetch URL: ResponseError('too many 503 error responses')", True, 2),
        ("ERROR: ReadTimeoutError downloading the wheel", False, 2),
        ("ERROR: No matching distribution found for flagtree", False, 1),
        ("ERROR: SSLCertVerificationError", False, 1),
    ],
    ids=[
        "connect-timeout",
        "service-unavailable",
        "retry-exhausted",
        "missing-release",
        "certificate-error",
    ],
)
def test_prefetch_retries_only_the_interrupted_pinned_download(
    tmp_path, monkeypatch, diagnostics, recover, attempts
):
    torch_bytes = b"original published wheel"
    release_bytes = b"original FlagTree wheel"
    release = "flagtree-0.7.0+ascend3.5-cp311-cp311-linux_aarch64.whl"
    downloaded = []
    delays = []

    def run(command, *, check):
        assert check
        downloaded.append(command[-1])
        if command[-1] == "torch==2.10.0":
            (tmp_path / TORCH).write_bytes(torch_bytes)
        elif recover and len(downloaded) == 3:
            (tmp_path / release).write_bytes(release_bytes)
        else:
            Path(command[command.index("--log") + 1]).write_text(diagnostics)
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(CPU.subprocess, "run", run)
    monkeypatch.setattr(CPU.time, "sleep", delays.append)
    release_hash = hashlib.sha256(release_bytes).hexdigest()
    args = (
        tmp_path,
        VERSION,
        "3.11",
        INDEX,
        TORCH,
        hashlib.sha256(torch_bytes).hexdigest(),
        [
            (
                "flagtree",
                "0.7.0+ascend3.5",
                "https://published.invalid/simple",
                release,
                release_hash,
            )
        ],
    )
    if recover:
        assert CPU.download(*args)["files"][release] == release_hash
    else:
        with pytest.raises(subprocess.CalledProcessError):
            CPU.download(*args)
        assert not (tmp_path / "cohort.json").exists()
    assert downloaded == ["torch==2.10.0"] + ["flagtree===0.7.0+ascend3.5"] * attempts
    assert len(delays) == attempts - 1


@pytest.mark.parametrize(
    "function,distribution,prefix",
    [
        ("install_flagtree", "flagtree", "FLAGTREE"),
        ("install_flag_gems", "flag-gems", "FLAGGEMS"),
        ("install_flagcx", "flagcx", "FLAGCX"),
    ],
)
@pytest.mark.parametrize("changed", [False, True])
def test_accelerator_install_uses_pinned_delivery_even_when_preinstalled(
    tmp_path, function, distribution, prefix, changed
):
    checksum = _cohort(tmp_path)
    target = "DEFAULT" if prefix == "FLAGGEMS" else "ascend"
    wheel = f"{distribution.replace('-', '_')}-1.0-py3-none-any.whl"
    original = hashlib.sha256(b"published release").hexdigest()
    payload = b"changed release" if changed else b"published release"
    (tmp_path / wheel).write_bytes(payload)
    alternate = wheel.replace("-py3-", "-2-py3-", 1)
    (tmp_path / alternate).write_bytes(b"alternate build")
    record_path = tmp_path / "cohort.json"
    record = json.loads(record_path.read_text())
    record["files"][wheel] = hashlib.sha256(payload).hexdigest()
    record["files"][alternate] = hashlib.sha256(b"alternate build").hexdigest()
    record_path.write_text(json.dumps(record))
    done = subprocess.run(
        [
            "bash",
            "-c",
            f'set -euo pipefail\nsource "{ROOT}/.github/scripts/lib/set_env_common.sh"\n'
            "prefer_direct_route() { echo UNEXPECTED-NETWORK; return 1; }\n"
            "flag_gems_installed() { return 0; }\n"
            'pip_retry() { printf "PIP %s\\n" "$*"; }\n'
            f"{function}\n",
        ],
        env={
            **os.environ,
            "TORCH_FL_CPU_TORCH_WHEELHOUSE": str(tmp_path),
            "CPU_TORCH_VERSION": VERSION,
            "CPU_TORCH_INDEX_URL": INDEX,
            "CPU_TORCH_WHEEL_ascend": TORCH,
            "CPU_TORCH_WHEEL_SHA256_ascend": checksum,
            "FLAGOS_ACCELERATOR": "ascend",
            "PIP_RETRY_PYTHON": sys.executable,
            f"{prefix}_VERSION": "1.0",
            f"{prefix}_WHEEL_{target}": wheel,
            f"{prefix}_WHEEL_SHA256_{target}": original,
        },
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert "UNEXPECTED-NETWORK" not in done.stdout
    if changed:
        assert done.returncode != 0
        assert "PIP " not in done.stdout
        assert "Published wheel differs" in done.stderr
    else:
        assert done.returncode == 0, done.stderr
        assert f"--no-index --find-links {tmp_path}" in done.stdout
        assert (
            f"--force-reinstall --no-deps --only-binary=:all: {tmp_path / wheel}"
            in done.stdout
        )


@pytest.mark.parametrize("changed", [False, True])
def test_install_uses_only_verified_delivery_without_index_probes(tmp_path, changed):
    checksum = _cohort(tmp_path)
    alternate = TORCH.replace("-cp311-", "-2-cp311-", 1)
    (tmp_path / alternate).write_bytes(b"alternate build")
    record_path = tmp_path / "cohort.json"
    record = json.loads(record_path.read_text())
    record["files"][alternate] = hashlib.sha256(b"alternate build").hexdigest()
    record_path.write_text(json.dumps(record))
    if changed:
        (tmp_path / TORCH).write_bytes(b"different build")
    done = subprocess.run(
        [
            "bash",
            "-c",
            f'set -euo pipefail\nsource "{ROOT}/.github/scripts/lib/set_env_common.sh"\n'
            "prepare_cpu_torch_index_route() { echo UNEXPECTED-NETWORK; return 1; }\n"
            'pip_retry() { printf "PIP %s\\n" "$*"; }\n'
            "install_cpu_torch --no-cache-dir\n",
        ],
        env={
            **os.environ,
            "TORCH_FL_CPU_TORCH_WHEELHOUSE": str(tmp_path),
            "CPU_TORCH_VERSION": VERSION,
            "CPU_TORCH_INDEX_URL": INDEX,
            "CPU_TORCH_WHEEL_ascend": TORCH,
            "CPU_TORCH_WHEEL_SHA256_ascend": checksum,
            "FLAGOS_ACCELERATOR": "ascend",
            "PIP_RETRY_PYTHON": sys.executable,
        },
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert "UNEXPECTED-NETWORK" not in done.stdout
    if changed:
        assert done.returncode != 0
        assert "PIP " not in done.stdout
        assert "checksum mismatch" in done.stderr
    else:
        assert done.returncode == 0, done.stderr
        assert (
            f"PIP --no-index --find-links {tmp_path} --force-reinstall "
            f"--no-cache-dir {tmp_path / TORCH}" in done.stdout
        )


@pytest.mark.parametrize(
    "workflow,job",
    [
        ("integration-tests.yml", "integration-tests"),
        ("build-wheel-common.yml", "build"),
    ],
)
def test_only_ascend_prefetches_and_other_hardware_lanes_still_run(workflow, job):
    data = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    jobs = data["jobs"]
    assert "== 'ascend'" in jobs["cpu-torch"]["if"]
    consumer = jobs[job]
    assert "needs.cpu-torch.result == 'skipped'" in consumer["if"]
    assert "!cancelled()" in consumer["if"]
    steps = consumer["steps"]
    receive = next(
        i for i, step in enumerate(steps) if step.get("id") == "receive-wheelhouse"
    )
    assert consumer["permissions"]["actions"] == "read"
    assert steps[receive]["timeout-minutes"] == 45
    assert (
        steps[receive]["env"]["COHORT_SHA256"]
        == "${{ needs.cpu-torch.outputs.cohort_sha256 }}"
    )
    seed_gate = steps[receive]["env"]["CACHE_SEED_ALLOWED"]
    assert "github.event_name == 'push'" in seed_gate
    assert "github.ref == 'refs/heads/main'" in seed_gate
    assert "inputs.checkout_ref == github.sha" in seed_gate
    checkout = steps[receive - 1]
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert checkout["with"]["persist-credentials"] is False
    control = checkout["with"]["path"]
    assert control == "wheelhouse-control"
    assert (
        f"python3.11 -I {control}/.github/scripts/receive_cpu_torch.py"
        in steps[receive]["run"]
    )
    assert all("inputs.checkout_ref" not in str(step) for step in steps[:receive])
    artifact_token_steps = [
        step["id"] for step in steps if "TORCH_FL_ARTIFACT_TOKEN" in step.get("env", {})
    ]
    assert artifact_token_steps == (
        ["receive-wheelhouse", "ascend-cache-restore"]
        if workflow == "integration-tests.yml"
        else ["receive-wheelhouse"]
    )
    setup = next(
        i
        for i, step in enumerate(steps)
        if "TORCH_FL_CPU_TORCH_WHEELHOUSE" in step.get("env", {})
    )
    guard = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Require completed published-wheel download"
    )
    source = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Checkout resolved Torch-FL source"
    )
    repair = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Start Ascend source checkout with fresh Git metadata"
    )
    verify = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Verify the Ascend source checkout"
    )
    assert receive - 1 < receive < guard < repair < source < verify < setup
    assert steps[repair]["if"] == steps[verify]["if"] == steps[receive]["if"]
    assert "path" not in steps[source]["with"]
    assert "sparse-checkout" not in steps[source]["with"]
    assert steps[guard]["if"] == (
        f"{steps[receive]['if']} && steps.receive-wheelhouse.outputs.download-path == ''"
    )
    assert steps[receive]["if"].endswith("== 'ascend'")
    result = subprocess.run(
        ["bash", "-c", steps[guard]["run"]],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert "::error::" in result.stdout
    assert all(
        "TORCH_FL_CPU_TORCH_WHEELHOUSE" not in step.get("run", "") for step in steps
    )
    assert "--check-build-env" in next(
        step["run"]
        for step in steps
        if step.get("name") == "Validate wheel compatibility manifest"
    )


@pytest.mark.parametrize(
    ("workflow", "job"),
    [
        ("integration-tests.yml", "integration-tests"),
        ("build-wheel-common.yml", "build"),
    ],
)
@pytest.mark.parametrize("sparse_configuration", [True, False])
def test_ascend_checks_out_requested_source_after_a_stale_sparse_checkout(
    tmp_path, workflow, job, sparse_configuration
):
    recipe = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    steps = recipe["jobs"][job]["steps"]
    repair = next(
        step["run"]
        for step in steps
        if step.get("name") == "Start Ascend source checkout with fresh Git metadata"
    )
    verify = next(
        step["run"]
        for step in steps
        if step.get("name") == "Verify the Ascend source checkout"
    )
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    setup = workspace / ".github/scripts/set_env.sh"
    setup.parent.mkdir(parents=True)
    complete_source = "#!/usr/bin/env bash\n"
    setup.write_text(complete_source)
    (workspace / "retained").write_text("source reference\n")
    tracked = workspace / "benchmarks/former-tree.txt"
    tracked.parent.mkdir()
    tracked.write_text("original tracked content\n")
    wheelhouse = tmp_path / "published-wheels"
    wheelhouse.mkdir()
    wheel = wheelhouse / "verified.whl"
    wheel.write_bytes(b"verified payload")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(workspace), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "source",
    )
    previous = git("rev-parse", "HEAD").strip()
    tracked.unlink()
    git("add", "-u")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "next source",
    )
    requested = git("rev-parse", "HEAD").strip()
    git("checkout", "--quiet", previous)
    git("sparse-checkout", "set", "--no-cone", "/retained")
    assert not setup.exists()
    assert "S .github/scripts/set_env.sh" in git("ls-files", "-t")
    if not sparse_configuration:
        git("config", "--worktree", "core.sparseCheckout", "false")
    tracked.parent.mkdir(exist_ok=True)
    tracked.write_text("stale previous checkout content\n")

    env = {
        **os.environ,
        "GITHUB_WORKSPACE": str(workspace),
        "RUNNER_TEMP": str(tmp_path),
    }
    missing = subprocess.run(
        ["bash", "-c", verify], capture_output=True, text=True, env=env, timeout=10
    )
    assert missing.returncode == 1
    assert "missing its environment script" in missing.stdout
    subprocess.run(["bash", "-c", repair], check=True, env=env, timeout=10)
    assert not (workspace / ".git").exists()
    (old_source,) = tmp_path.glob("previous-source-git.*/.git")
    assert (old_source / "index").is_file()
    # actions/checkout clears the destination and initializes a Git repository
    # when it finds no .git directory there. Use the archived repo as a local
    # fetch source so this test needs no network.
    for entry in workspace.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    git("init", "-q")
    git("fetch", "--quiet", old_source.as_uri(), requested)
    git("checkout", "--quiet", "--force", "FETCH_HEAD")
    assert not tracked.exists()
    assert setup.read_text() == complete_source
    assert git("rev-parse", "HEAD").strip() == requested
    assert all(not row.startswith("S ") for row in git("ls-files", "-t").splitlines())
    subprocess.run(["bash", "-c", verify], check=True, env=env, timeout=10)
    assert wheel.read_bytes() == b"verified payload"

    (workspace / "retained").unlink()
    partial = subprocess.run(
        ["bash", "-c", verify], capture_output=True, text=True, env=env, timeout=10
    )
    assert partial.returncode == 1
    assert "D\tretained" in partial.stdout


@pytest.mark.parametrize(
    "workflow,job",
    [
        ("integration-tests.yml", "integration-tests"),
        ("build-wheel-common.yml", "build"),
    ],
)
def test_delivery_does_not_reuse_a_previous_jobs_wheels(tmp_path, workflow, job):
    data = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())
    steps = data["jobs"][job]["steps"]
    prepare = next(step for step in steps if step.get("id") == "wheelhouse")
    old = tmp_path / "cpu-torch-wheelhouse"
    old.mkdir()
    (old / "old-release.whl").write_bytes(b"previous cohort")
    output = tmp_path / "github-output"
    directories = []
    for _ in range(2):
        output.write_text("")
        subprocess.run(
            ["bash", "-c", prepare["run"]],
            env={
                **os.environ,
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_OUTPUT": str(output),
            },
            check=True,
            capture_output=True,
            timeout=10,
        )
        path = Path(output.read_text().strip().removeprefix("path="))
        assert path.parent == tmp_path
        assert list(path.iterdir()) == []
        directories.append(path)
    assert directories[0] != directories[1]
    assert (old / "old-release.whl").read_bytes() == b"previous cohort"
    receive = next(step for step in steps if step.get("id") == "receive-wheelhouse")
    setup = next(
        step for step in steps if "TORCH_FL_CPU_TORCH_WHEELHOUSE" in step.get("env", {})
    )
    expected = "${{ steps.wheelhouse.outputs.path }}"
    assert receive["env"]["WHEELHOUSE_PATH"] == expected
    assert setup["env"]["TORCH_FL_CPU_TORCH_WHEELHOUSE"] == expected
