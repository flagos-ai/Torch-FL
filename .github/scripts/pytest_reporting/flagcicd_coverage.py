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

"""Collect installed-wheel coverage from integration tests and their children."""

from contextlib import contextmanager, nullcontext
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import pytest


NATIVE_HOST_COVERAGE_DIR = "FLAGCICD_NATIVE_HOST_COVERAGE_DIR"
# Groups that prepend the verified Native Host installation to PYTHONPATH.
NATIVE_HOST_WHEEL_GROUPS = {
    "eager_ops_regression",
    "nvidia_native_training",
    "native_source_hosts",
    "native_source_hosts_metax",
    "native_source_hosts_hygon",
}
WHEEL_UNIT_PROBE_DIRECTORIES = {
    "1": "unit-probe",
    "extended": "extended-unit-probe",
}
SUBPROCESS_COVERAGE_PLATFORMS = {
    "apple",
    "ascend",
    "enflame",
    "hygon",
    "iluvatar",
    "kunlunxin",
    "metax",
    "mthreads",
}


class CoverageSession:
    def __init__(self, collector, marker, package):
        self.collector = collector
        self.marker = marker
        self.package = package
        self.saved = False

    def run_host_compiler_worker(self, command, **kwargs):
        """Trace the explicit worker from the NVIDIA host-program tests."""
        if command[1:3] != ["-m", "torch_fl.host_compiler.worker"]:
            return subprocess.run(command, **kwargs)
        try:
            marker = coverage_marker(self.marker.parent, "NVIDIA Host Compiler worker")
        except OSError as error:
            print(f"::warning::Cannot record worker coverage: {error}", file=sys.stderr)
            return subprocess.run(command, **kwargs)
        result = subprocess.run(
            [
                command[0],
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                f"--data-file={marker.with_suffix('.data')}",
                f"--source={self.package}",
                *command[1:],
            ],
            **kwargs,
        )
        try:
            record_exitcode(marker, result.returncode)
        except OSError as error:
            print(
                f"::warning::Cannot finalize worker coverage: {error}", file=sys.stderr
            )
        return result

    def save(self, exitstatus=None):
        if self.saved:
            return
        self.saved = True
        try:
            self.collector.stop()
            self.collector.save()
            if self.collector.get_option("run:parallel"):
                # Coverage.py gives each process its own file. Fold them into
                # the existing pytest session file before marking it complete.
                import coverage

                combined = coverage.Coverage(
                    data_file=str(self.marker.with_suffix(".data")), config_file=False
                )
                combined.combine(strict=True)
                combined.save()
            if exitstatus is not None:
                record_exitcode(self.marker, exitstatus)
        except Exception as error:
            # Metrics are best effort; preserve pytest's original verdict.
            print(f"::warning::Cannot save Python coverage: {error}", file=sys.stderr)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        self.save(exitstatus)

    def pytest_unconfigure(self, config):
        self.save()


def coverage_marker(directory, group):
    marker = directory / f"coverage-{uuid.uuid4().hex}.pending"
    marker.write_text(json.dumps({"group": group}), encoding="utf-8")
    return marker


def record_exitcode(marker, exitstatus):
    marker.with_suffix(".complete").write_text(
        json.dumps({"exitcode": int(exitstatus)}), encoding="utf-8"
    )


def start_coverage(directory, package, group, *, subprocesses=False):
    marker = coverage_marker(directory, group)
    import coverage

    with tempfile.TemporaryDirectory() if subprocesses else nullcontext() as temp:
        config_file = False
        if temp is not None:
            config_path = Path(temp) / ".coveragerc"
            config_path.write_text("[run]\npatch = subprocess\n", encoding="utf-8")
            config_file = str(config_path)
        collector = coverage.Coverage(
            data_file=str(marker.with_suffix(".data")),
            config_file=config_file,
            source=[str(package)],
            branch=False,
        )
        collector.start()
    return CoverageSession(collector, marker, package)


def native_host_directory(directory, ordinary_package):
    """Use the wheel recorded after the current plan's native-host preflight."""
    runner_temp = Path(os.environ["RUNNER_TEMP"])
    evidence_file = runner_temp / "torch-fl-native-host-evidence/wheel.json"
    evidence = json.loads(evidence_file.read_text(encoding="utf-8"))
    context = json.loads(os.environ.get("CI_PLAN_CONTEXT") or "{}")
    package = Path(evidence["package"]).resolve()
    expected = (runner_temp / "torch-fl-native-host-install/torch_fl").resolve()
    if (
        evidence["plan"] != context
        or package != expected
        or package == ordinary_package
        or not package.is_dir()
    ):
        raise ValueError("Native-host coverage requires this plan's isolated wheel")
    native = directory / "native-host"
    native.mkdir(exist_ok=True)
    manifest_file = native / "manifest.json"
    manifest = {"package_root": str(package), "wheel_sha256": evidence["sha256"]}
    if manifest_file.is_file():
        if json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Native-host wheel changed between coverage sessions")
    else:
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    return native, package


def warn_native_host(directory, group, error):
    message = f"{group}: {error}"
    print(
        f"::warning::Cannot start native-host Python coverage: {message}",
        file=sys.stderr,
    )
    try:
        directory.mkdir(exist_ok=True)
        with (directory / "collection-warnings.txt").open("a", encoding="utf-8") as log:
            log.write(f"{message}\n")
    except OSError as log_error:
        print(
            f"::warning::Cannot save native-host coverage warning: {log_error}",
            file=sys.stderr,
        )


def imports_package(package):
    spec = importlib.util.find_spec("torch_fl")
    return spec and spec.origin and Path(spec.origin).resolve().parent == package


@contextmanager
def native_host_coverage(package):
    """Collect a common regression's native-host child before its first import."""
    session = None
    directory = Path(os.environ.pop(NATIVE_HOST_COVERAGE_DIR))
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if Path(manifest["package_root"]) != package:
            raise ValueError("Native-host child uses a different wheel")
        session = start_coverage(directory, package, "Common regression")
    except Exception as error:
        warn_native_host(directory, "Common regression", error)
    exitcode = 1
    try:
        yield
        exitcode = 0
    finally:
        if session is not None:
            session.save(exitcode)


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config):
    directory = os.environ.pop("FLAGCICD_COVERAGE_DIR", "")
    nvidia_probe = os.environ.pop("FLAGCICD_NVIDIA_UNIT_PROBE", "")
    unit_probe = os.environ.pop("FLAGCICD_WHEEL_UNIT_PROBE", nvidia_probe)
    if not directory:
        return
    # Only the runner starts new pytest sessions. Subprocess coverage below
    # shares its parent session and is limited to the same wheel.
    plugins = [
        name
        for name in os.environ.get("PYTEST_PLUGINS", "").split(",")
        if name.strip() not in ("", "flagcicd_coverage")
    ]
    if plugins:
        os.environ["PYTEST_PLUGINS"] = ",".join(plugins)
    else:
        os.environ.pop("PYTEST_PLUGINS", None)
    try:
        directory = Path(directory).resolve()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        package = Path(manifest["package_root"])
        group_id = os.environ.get("FLAGCICD_GROUP_ID")
        group = os.environ.get("FLAGCICD_TEST_GROUP", "")
        platform = os.environ.get("REPORT_PLATFORM")
        uses_native_wheel = group_id in NATIVE_HOST_WHEEL_GROUPS
        if unit_probe:
            try:
                probe_directory = WHEEL_UNIT_PROBE_DIRECTORIES[unit_probe]
            except KeyError:
                raise ValueError(
                    f"Unknown wheel unit probe marker: {unit_probe!r}"
                ) from None
            directory /= probe_directory
            directory.mkdir(exist_ok=True)
            if not imports_package(package):
                raise ValueError("Unit probe imports a different wheel")
            (directory / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
        elif manifest.get("default_native_host"):
            if not imports_package(package):
                warn_native_host(directory, group, "Test imports a different wheel")
                return
            if platform in {"nvidia", "thead"} and group_id == "common_regression":
                os.environ[NATIVE_HOST_COVERAGE_DIR] = str(directory)
        elif (
            platform
            and platform != "apple"
            and (uses_native_wheel or group_id == "common_regression")
        ):
            try:
                native, native_package = native_host_directory(directory, package)
                if uses_native_wheel:
                    if not imports_package(native_package):
                        raise ValueError("pytest imports a different wheel")
                    directory, package = native, native_package
                else:
                    os.environ[NATIVE_HOST_COVERAGE_DIR] = str(native)
            except Exception as error:
                warn_native_host(directory / "native-host", group, error)
                if uses_native_wheel:
                    return
        early_config.pluginmanager.register(
            start_coverage(
                directory,
                package,
                group,
                subprocesses=platform in SUBPROCESS_COVERAGE_PLATFORMS,
            ),
            "flagcicd_python_coverage_session",
        )
    except Exception as error:
        print(f"::warning::Cannot start Python coverage: {error}", file=sys.stderr)
