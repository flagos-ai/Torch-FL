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

"""Exercise real pytest processes and native coverage.py data without hardware."""

import importlib.util
import json
import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github/scripts"
SPEC = importlib.util.spec_from_file_location(
    "python_coverage", SCRIPTS / "python_coverage.py"
)
REPORTING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORTING)
PYTHON = shlex.quote(sys.executable)
# Both CI and FlagCICD Entry use the same plan schema.
PLAN_CONTEXT = '{"schema_version": "flagcicd.plan/v1", "profile": "pr"}'


def _setup(tmp_path, initializer="INITIAL = 1\n"):
    site = tmp_path / "installed wheel"
    package = site / "torch_fl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(initializer)
    (package / "model.py").write_text(
        "def choose(value):\n"
        "    if value:\n"
        "        return 'yes'\n"
        "    return 'no'\n"
        "\n"
        "def unused():\n"
        "    return 'unused'\n"
    )
    (package / "unimported.py").write_text("def untouched():\n    return 42\n")
    metadata = site / "torch_fl-99.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: torch_fl\nVersion: 99.0\n")
    workdir = tmp_path / "wheel-only"
    workdir.mkdir()
    reports = tmp_path / "coverage sessions"
    environment = os.environ.copy()
    for name in (
        "PYTEST_ADDOPTS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "PYTEST_PLUGINS",
        "FLAGCICD_REPORT_DIR",
        "FLAGCICD_COVERAGE_DIR",
    ):
        environment.pop(name, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(site), str(SCRIPTS / "pytest_reporting"))
    )
    _prepare(workdir, reports, environment)
    environment.update(
        FLAGCICD_COVERAGE_DIR=str(reports),
        FLAGCICD_REPORT_DIR=str(tmp_path / "pytest sessions"),
        PYTEST_PLUGINS="flagcicd_report,flagcicd_coverage",
        INTEGRATION_WORKDIR=str(workdir),
        INTEGRATION_ENVIRONMENT="{}",
    )
    return workdir, reports, environment, site


def _prepare(workdir, reports, environment):
    env_file = workdir / "github-env"
    env_file.unlink(missing_ok=True)
    prepared = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "python_coverage.py"),
            "prepare",
            "--report-dir",
            str(reports),
            "--env-file",
            str(env_file),
        ],
        env=environment,
        cwd=workdir,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    assert env_file.read_text() == f"FLAGCICD_COVERAGE_DIR={reports}\n"


def _run(environment, groups):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "run_integration_tests.py")],
        env={**environment, "INTEGRATION_TESTS": json.dumps(groups)},
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )


def _group(name, file):
    return {"name": name, "command": f"{PYTHON} -m pytest {file} -q"}


def _merge(
    reports,
    outcome="success",
    platform="cuda",
    *,
    codegen_artifact=None,
    agnostic_artifact=None,
    wheel_probe_outcomes=None,
    allow_unscoped=False,
):
    output = reports.parent / "coverage.json"
    REPORTING.merge(
        reports,
        output,
        platform,
        outcome,
        "flagos-ai/Torch-FL",
        "a" * 40,
        codegen_artifact=codegen_artifact,
        agnostic_artifact=agnostic_artifact,
        wheel_probe_outcomes=wheel_probe_outcomes,
        allow_unscoped=allow_unscoped,
    )
    return json.loads(output.read_text())


def _metadata(reports):
    return json.loads((reports / "metadata.json").read_text())


SCOPE_RETAINED_STUBS = {
    "torch_fl/accelerator/ascend/_ascend_compat.py",
    "torch_fl/accelerator/enflame/_gcu_compat.py",
    "torch_fl/accelerator/mthreads/musa_stream.py",
    "torch_fl/accelerator/tsingmicro/_tsingmicro_compat.py",
}


def write_scope_retained_stubs(package):
    """The Hygon scope retains these files, so they must exist to be measured."""
    for relative in SCOPE_RETAINED_STUBS:
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("RETAINED = True\n")


def _package_root(reports):
    return Path(
        json.loads((reports / "manifest.json").read_text())["package_root"]
    ).parent


def test_separate_wheel_collection_tracks_manifest_groups():
    steps = yaml.safe_load((ROOT / ".github/integration-manifest.yml").read_text())[
        "steps"
    ]
    plugin = runpy.run_path(str(SCRIPTS / "pytest_reporting/flagcicd_coverage.py"))
    assert plugin["NATIVE_HOST_WHEEL_GROUPS"] == {
        step["id"]
        for step in steps
        if "torch-fl-native-host-install" in step["command"]
    }


@pytest.fixture
def native_host_wheel(tmp_path):
    workdir, reports, environment, site = _setup(tmp_path)
    runner_temp = tmp_path / "runner"
    install = runner_temp / "torch-fl-native-host-install"
    package = install / "torch_fl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from types import SimpleNamespace\n"
        "native_host = SimpleNamespace(_model_runtime=lambda: True)\n"
        "_build_config = SimpleNamespace(NATIVE_HOSTS=False)\n"
    )
    (package / "model.py").write_text(
        "def common():\n"
        "    return 'common'\n"
        "def eager():\n"
        "    return 'eager'\n"
        "def sample():\n"
        "    return 'sample'\n"
    )
    evidence = runner_temp / "torch-fl-native-host-evidence"
    evidence.mkdir()
    (evidence / "wheel.json").write_text(
        json.dumps({"package": str(package), "sha256": "1" * 64, "plan": {}})
    )
    environment.update(
        RUNNER_TEMP=str(runner_temp), REPORT_PLATFORM="nvidia", CI_PLAN_CONTEXT=""
    )
    return workdir, reports, environment, install


@pytest.mark.parametrize(
    "platform",
    ["nvidia", "ascend", "kunlunxin", "metax", "enflame", "iluvatar", "mthreads"],
)
def test_native_host_collects_selected_groups_and_common_child_in_their_own_wheel(
    native_host_wheel, platform
):
    workdir, reports, environment, install = native_host_wheel
    environment["REPORT_PLATFORM"] = platform
    helper = ROOT / "tests/integration/common/_native_host.py"
    sample = (
        f"import sys; sys.path.insert(0, {str(install)!r}); "
        "from torch_fl import model; model.sample()"
    )
    ordinary_package = _package_root(reports) / "torch_fl"
    source = "def conformance():\n    return 'verified'\n"
    for package in (ordinary_package, install / "torch_fl"):
        (package / "conformance.py").write_text(source)
    (workdir / "torch.py").touch()
    (workdir / "test_common.py").write_text(
        "import os, runpy, subprocess, sys\n"
        "from torch_fl import model\n"
        "def common_child():\n"
        "    from torch_fl import conformance\n"
        "    assert 'COVERAGE_PROCESS_CONFIG' not in os.environ\n"
        "    assert conformance.conformance() == 'verified'\n"
        "    assert model.common() == 'common'\n"
        "def test_common(pytestconfig):\n"
        "    assert model.choose(True) == 'yes'\n"
        f"    runpy.run_path({str(helper)!r})['run_native_host_case'](common_child, pytestconfig)\n"
        f"    subprocess.run([sys.executable, '-c', {sample!r}], check=True)\n"
    )
    (workdir / "test_eager.py").write_text(
        "from torch_fl import model\ndef test_eager(): assert model.eager() == 'eager'\n"
    )
    common = {
        **_group("Common regression", "test_common.py"),
        "group_id": "common_regression",
    }
    eager = {
        **_group("Eager operator regression", "test_eager.py"),
        "group_id": "eager_ops_regression",
        "environment": {
            "PYTHONPATH": os.pathsep.join((str(install), environment["PYTHONPATH"]))
        },
    }
    groups = [common, eager]
    if platform in {"ascend", "metax"}:
        (workdir / "test_conformance.py").write_text(
            "from torch_fl import conformance\n"
            "def test_conformance(): assert conformance.conformance() == 'verified'\n"
        )
        groups.append(
            {
                **_group("Native FlagGems host conformance", "test_conformance.py"),
                "group_id": "native_source_hosts_metax"
                if platform == "metax"
                else "native_source_hosts",
                "environment": eager["environment"],
            }
        )
    result = _run(environment, groups)
    assert result.returncode == 0, result.stdout + result.stderr
    published = _merge(reports, platform=platform)
    ordinary = json.loads((reports / "coverage-ordinary-wheel.json").read_text())
    native = reports / "native-host"
    report = json.loads((native / "coverage-native-host.json").read_text())
    metadata = json.loads((native / "native-host-metadata.json").read_text())
    assert metadata["complete"]
    assert metadata["wheel_variant"] == "native-host"
    assert metadata["wheel_sha256"] == "1" * 64
    assert sorted(s["group"] for s in metadata["sessions"]) == sorted(
        group["name"] for group in groups
    )
    assert report["files"]["torch_fl/model.py"]["executed_lines"] == [1, 2, 3, 4, 5]
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [6]
    assert report["files"]["torch_fl/__init__.py"]["executed_lines"] == [1, 2, 3]
    assert ordinary["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
    assert published["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
    assert [s["group"] for s in _metadata(reports)["sessions"]] == ["Common regression"]
    assert _metadata(reports)["coverage_inputs"] == ["ordinary", "native_host"]
    path = "torch_fl/conformance.py"
    assert ordinary["files"][path]["executed_lines"] == []
    assert published["files"][path]["executed_lines"] == [1, 2]
    experiment = json.loads((reports / f"{platform}-experiment.json").read_text())
    assert experiment["native_host"]["new_lines_by_file"] == {path: [1, 2]}
    assert published["totals"]["num_statements"] == ordinary["totals"]["num_statements"]
    assert list(reports.rglob("metadata.json")) == [reports / "metadata.json"]

    warning = "Common regression: Native-host child uses a different wheel"
    (native / "collection-warnings.txt").write_text(f"{warning}\n")
    _merge(reports, platform=platform)
    metadata = json.loads((native / "native-host-metadata.json").read_text())
    assert not metadata["complete"]
    assert metadata["collection_warnings"] == [warning]
    assert not _metadata(reports)["complete"]
    assert _metadata(reports)["missing_coverage_inputs"] == ["native_host"]
    assert _metadata(reports)["coverage_inputs"] == ["ordinary"]


@pytest.mark.parametrize("platform", ["nvidia", "ascend", "hygon", "thead"])
def test_default_native_host_wheel_is_the_primary_coverage_source(
    native_host_wheel,
    platform,
    monkeypatch,
):
    workdir, reports, environment, install = native_host_wheel
    metadata = install / "torch_fl-99.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: torch_fl\nVersion: 99.0\n")
    (metadata / "direct_url.json").write_text(
        json.dumps({"archive_info": {"hashes": {"sha256": "1" * 64}}})
    )
    environment["FLAGCICD_NATIVE_HOST_DEFAULT"] = "1"
    environment["REPORT_PLATFORM"] = platform
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(install), environment["PYTHONPATH"])
    )
    _prepare(workdir, reports, environment)

    helper = ROOT / "tests/integration/common/_native_host.py"
    (workdir / "torch.py").touch()
    (workdir / "test_common.py").write_text(
        "import runpy\n"
        "from torch_fl import model\n"
        "def child():\n"
        "    assert model.common() == 'common'\n"
        "def test_common(pytestconfig):\n"
        "    assert model.eager() == 'eager'\n"
        f"    runpy.run_path({str(helper)!r})['run_native_host_case'](child, pytestconfig)\n"
    )
    result = _run(
        environment,
        [
            {
                **_group("Common regression", "test_common.py"),
                "group_id": "common_regression",
            }
        ],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if platform == "hygon":
        write_scope_retained_stubs(_package_root(reports))
    monkeypatch.setenv("CI_PLAN_CONTEXT", PLAN_CONTEXT)
    report = _merge(
        reports,
        platform=platform,
        codegen_artifact="",
        agnostic_artifact="",
        wheel_probe_outcomes={
            "unit_probe": "skipped",
            "extended_unit_probe": "skipped",
        },
    )
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [6]
    metadata = _metadata(reports)
    assert metadata["wheel_variant"] == "native-host"
    assert metadata["missing_coverage_inputs"] == ["codegen", "agnostic"]
    assert not (reports / "native-host").exists()


@pytest.mark.parametrize(
    ("platform", "group_id"),
    [
        ("nvidia", "eager_ops_regression"),
        ("ascend", "eager_ops_regression"),
        ("ascend", "native_source_hosts"),
    ],
)
def test_rejects_wrong_native_wheel_without_losing_ordinary_coverage(
    native_host_wheel, capsys, platform, group_id
):
    workdir, reports, environment, _ = native_host_wheel
    environment["REPORT_PLATFORM"] = platform
    (workdir / "test_good.py").write_text(
        "from torch_fl import model\ndef test_good(): assert model.choose(True)\n"
    )
    result = _run(
        environment,
        [
            _group("Ordinary regression", "test_good.py"),
            {
                **_group("Native regression", "test_good.py"),
                "group_id": group_id,
            },
        ],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    warnings = (reports / "native-host/collection-warnings.txt").read_text()
    assert "Native regression: pytest imports a different wheel" in warnings
    _merge(reports, platform=platform)
    assert "Cannot report native-host Python coverage" in capsys.readouterr().err
    assert not (reports / "native-host/coverage-native-host.json").exists()
    metadata = _metadata(reports)
    assert not metadata["complete"]
    assert metadata["missing_coverage_inputs"] == ["native_host"]
    assert [s["group"] for s in metadata["sessions"]] == ["Ordinary regression"]


@pytest.mark.parametrize(
    ("platform", "missing_lines"),
    [("nvidia", [4, 7]), ("thead", [4, 7])]
    + [
        (platform, [])
        for platform in (
            "apple",
            "ascend",
            "enflame",
            "hygon",
            "iluvatar",
            "kunlunxin",
            "metax",
            "mthreads",
        )
    ],
)
def test_wheel_subprocesses_are_combined_for_enabled_platforms(
    tmp_path, platform, missing_lines
):
    workdir, reports, environment, _ = _setup(tmp_path)
    write_scope_retained_stubs(_package_root(reports))
    environment["REPORT_PLATFORM"] = platform
    (workdir / "probe.py").write_text(
        "import subprocess, sys\n"
        "from torch_fl import model\n"
        "assert model.choose(False) == 'no'\n"
        "subprocess.run([sys.executable, '-c', 'from torch_fl import model; "
        "model.unused()'], check=True)\n"
    )
    (workdir / "test_probe.py").write_text(
        "import subprocess, sys\n"
        "from torch_fl import model\n"
        "def test_probe():\n"
        "    assert model.choose(True) == 'yes'\n"
        "    subprocess.run([sys.executable, 'probe.py'], check=True)\n"
    )
    result = _run(
        environment,
        [
            {
                **_group("Runtime conformance", "test_probe.py"),
                "group_id": "runtime_conformance",
            }
        ],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = _merge(reports, platform=platform)
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == missing_lines
    metadata = _metadata(reports)
    assert metadata["complete"]
    assert [session["group"] for session in metadata["sessions"]] == [
        "Runtime conformance"
    ]


@pytest.mark.parametrize(
    ("probe_exitcode", "probe_outcome"),
    [
        (0, "success"),
        (0, "failure"),
        (1, "failure"),
        (None, "failure"),
        (None, "skipped"),
        (0, "skipped"),
    ],
)
def test_ascend_merges_only_successful_wheel_probe(
    tmp_path, monkeypatch, probe_exitcode, probe_outcome
):
    workdir, reports, environment, _ = _setup(tmp_path)
    write_scope_retained_stubs(_package_root(reports))
    environment["REPORT_PLATFORM"] = "ascend"
    (workdir / "test_base.py").write_text(
        "from torch_fl import model\ndef test_base(): assert model.choose(True) == 'yes'\n"
    )
    integration = _run(environment, [_group("Integration", "test_base.py")])
    assert integration.returncode == 0, integration.stdout + integration.stderr
    if probe_exitcode is not None:
        expected = "no" if probe_exitcode == 0 else "wrong"
        (workdir / "test_wheel.py").write_text(
            "from torch_fl import model\n"
            f"def test_wheel(): assert model.choose(False) == {expected!r}\n"
        )
        probe = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "test_wheel.py"],
            cwd=workdir,
            env={
                **environment,
                "PYTEST_PLUGINS": "flagcicd_coverage",
                "FLAGCICD_WHEEL_UNIT_PROBE": "1",
                "FLAGCICD_TEST_GROUP": "Ascend installed-wheel unit probe",
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert probe.returncode == probe_exitcode, probe.stdout + probe.stderr

    monkeypatch.delenv("CI_PLAN_CONTEXT", raising=False)
    report = _merge(
        reports,
        platform="ascend",
        wheel_probe_outcomes={"unit_probe": probe_outcome},
    )
    metadata = _metadata(reports)
    assert [session["group"] for session in metadata["sessions"]] == ["Integration"]
    base = json.loads((reports / "coverage-ordinary-wheel.json").read_text())
    experiment = json.loads((reports / "ascend-experiment.json").read_text())
    path = "torch_fl/model.py"
    assert base["files"][path]["missing_lines"] == [4, 7]
    if probe_exitcode is not None and probe_outcome != "skipped":
        probe_dir = reports / "unit-probe"
        probe_metadata = json.loads(
            (probe_dir / "unit-probe-metadata.json").read_text()
        )
        assert probe_metadata["sessions"][0]["exitcode"] == probe_exitcode
        assert probe_metadata["complete"] is (probe_outcome == "success")
        assert list(probe_dir.glob("coverage-*.data"))
    if probe_outcome == "success":
        assert report["files"][path]["missing_lines"] == [7]
        assert metadata["complete"]
        assert metadata["coverage_inputs"] == ["ordinary", "unit_probe"]
        assert experiment["unit_probe"]["new_lines_by_file"] == {path: [4]}
    elif probe_outcome == "skipped":
        assert report["files"][path]["missing_lines"] == [4, 7]
        assert metadata["complete"]
        assert metadata["coverage_inputs"] == ["ordinary"]
        assert "unit_probe" not in experiment
    else:
        assert report["files"][path]["missing_lines"] == [4, 7]
        assert not metadata["complete"]
        assert metadata["missing_coverage_inputs"] == ["unit_probe"]
        reason = (
            "report_unavailable" if probe_exitcode is None else "incomplete_evidence"
        )
        assert experiment["unit_probe"] == {"available": False, "reason": reason}


def test_nvidia_experiment_counts_matching_lines_once_and_isolates_unit_probe(
    native_host_wheel, monkeypatch
):
    from coverage import CoverageData

    workdir, reports, environment, install = native_host_wheel
    ordinary_package = _package_root(reports) / "torch_fl"
    native_package = install / "torch_fl"
    shared = (
        "def baseline():\n    return 1\n"
        "def native():\n    return 2\n"
        "def unit():\n    return 3\n"
        "# A traced line outside the executable statement set.\n"
        "def extended():\n    return 4\n"
    )
    for package in (ordinary_package, native_package):
        (package / "shared.py").write_text(shared)
    (native_package / "native_only.py").write_text("VALUE = 1\n")
    (workdir / "test_base.py").write_text(
        "from torch_fl import shared\ndef test_base(): assert shared.baseline() == 1\n"
    )
    (workdir / "test_eager.py").write_text(
        "from torch_fl import model, native_only, shared\n"
        "def test_eager():\n"
        "    assert (shared.baseline(), shared.native()) == (1, 2)\n"
        "    assert model.eager() == 'eager' and native_only.VALUE == 1\n"
    )
    (workdir / "test_units.py").write_text(
        "from torch_fl import shared\n"
        "def test_units(): assert (shared.native(), shared.unit()) == (2, 3)\n"
    )
    (workdir / "test_extended.py").write_text(
        "from torch_fl import shared\n"
        "def test_extended(): assert (shared.unit(), shared.extended()) == (3, 4)\n"
    )
    eager = {
        **_group("Eager operator regression", "test_eager.py"),
        "group_id": "eager_ops_regression",
        "environment": {
            "PYTHONPATH": os.pathsep.join((str(install), environment["PYTHONPATH"]))
        },
    }
    integration = _run(environment, [_group("Ordinary", "test_base.py"), eager])
    assert integration.returncode == 0, integration.stdout + integration.stderr

    for mode, filename in (("1", "test_units.py"), ("extended", "test_extended.py")):
        probe = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", filename],
            cwd=workdir,
            env={
                **environment,
                "PYTEST_PLUGINS": "flagcicd_coverage",
                "FLAGCICD_NVIDIA_UNIT_PROBE": mode,
                "FLAGCICD_TEST_GROUP": "Wheel unit probe",
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert probe.returncode == 0, probe.stdout + probe.stderr
    data_file = next(reports.glob("coverage-*.data"))
    data = CoverageData(basename=str(data_file))
    data.read()
    data.add_lines({str(ordinary_package / "shared.py"): {7}})
    data.write()

    published = _merge(
        reports,
        platform="nvidia",
        wheel_probe_outcomes={
            "unit_probe": "success",
            "extended_unit_probe": "success",
        },
    )
    assert _metadata(reports)["complete"]
    baseline = json.loads((reports / "coverage-ordinary-wheel.json").read_text())
    path = "torch_fl/shared.py"
    assert baseline["files"][path]["executed_lines"] == [1, 2, 3, 5, 7, 8]
    assert baseline["files"][path]["summary"]["covered_lines"] == 5
    assert published["files"][path]["missing_lines"] == []
    assert published["files"][path]["functions"]["unit"]["missing_lines"] == []
    assert set(baseline["files"]) == set(published["files"])
    covered = baseline["totals"]["covered_lines"]
    assert published["totals"]["covered_lines"] == covered + 3
    assert published["totals"]["num_statements"] == baseline["totals"]["num_statements"]
    ordinary_data = CoverageData(basename=str(reports / "combined.data"))
    ordinary_data.read()
    assert not {4, 6, 9}.intersection(
        ordinary_data.lines(str(ordinary_package / "shared.py"))
    )
    summary = reports / "nvidia-experiment.json"
    experiment = json.loads(summary.read_text())
    assert experiment["native_host"]["new_lines_by_file"] == {path: [4]}
    assert experiment["native_host"]["covered_lines"] == covered + 1
    assert (
        experiment["native_host"]["omitted_files"]["torch_fl/model.py"]
        == "different_source"
    )
    assert (
        experiment["native_host"]["omitted_files"]["torch_fl/native_only.py"]
        == "outside_ordinary_wheel"
    )
    assert experiment["unit_probe"]["relative_to"] == "native_host"
    assert experiment["unit_probe"]["new_lines_by_file"] == {path: [6]}
    assert experiment["unit_probe"]["covered_lines"] == covered + 2
    assert experiment["extended_unit_probe"]["relative_to"] == "unit_probe"
    assert experiment["extended_unit_probe"]["new_lines_by_file"] == {path: [9]}
    assert experiment["extended_unit_probe"]["covered_lines"] == covered + 3
    assert _metadata(reports)["coverage_inputs"] == [
        "ordinary",
        "native_host",
        "unit_probe",
        "extended_unit_probe",
    ]
    assert list(reports.rglob("metadata.json")) == [reports / "metadata.json"]
    extended_complete = next(
        (reports / "extended-unit-probe").glob("coverage-*.complete")
    )
    extended_complete.write_text('{"exitcode":1}')
    monkeypatch.setenv("CI_PLAN_CONTEXT", PLAN_CONTEXT)
    partial = _merge(
        reports,
        platform="nvidia",
        codegen_artifact="",
        wheel_probe_outcomes={
            "unit_probe": "success",
            "extended_unit_probe": "failure",
        },
    )
    assert partial["totals"]["covered_lines"] == covered + 2
    assert not _metadata(reports)["complete"]
    assert _metadata(reports)["missing_coverage_inputs"] == [
        "extended_unit_probe",
        "codegen",
        "agnostic",
    ]
    assert not json.loads(summary.read_text())["extended_unit_probe"]["available"]
    complete = next((reports / "unit-probe").glob("coverage-*.complete"))
    complete.write_text('{"exitcode":1}')
    partial = _merge(
        reports, platform="nvidia", wheel_probe_outcomes={"unit_probe": "success"}
    )
    assert partial["totals"]["covered_lines"] == covered + 1
    assert _metadata(reports)["coverage_inputs"] == ["ordinary", "native_host"]
    experiment = json.loads(summary.read_text())
    assert experiment["native_host"]["added_lines"] == 1
    assert experiment["unit_probe"] == {
        "available": False,
        "reason": "incomplete_evidence",
    }


@pytest.fixture
def cpu_coverage(tmp_path, monkeypatch):
    """Collect two branches from independent wheel and source checkouts."""
    workdir, reports, environment, _ = _setup(tmp_path)
    installed = _package_root(reports) / "torch_fl"
    write_scope_retained_stubs(_package_root(reports))
    (workdir / "test_ordinary.py").write_text(
        "from torch_fl import model\ndef test_ordinary(): assert model.choose(True)\n"
    )
    result = _run(environment, [_group("Ordinary", "test_ordinary.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    monkeypatch.setenv("CI_PLAN_CONTEXT", PLAN_CONTEXT)

    checkout = tmp_path / "codegen checkout"
    package = checkout / "torch_fl"
    package.mkdir(parents=True)
    for name in ("__init__.py", "model.py"):
        (package / name).write_bytes((installed / name).read_bytes())
    for root in (package, installed):
        (root / "accelerator/bpu").mkdir(parents=True)
        (root / "accelerator/__init__.py").touch()
        (root / "accelerator/bpu/__init__.py").touch()
        (root / "accelerator/bpu/backend.py").write_text("BPU = True\n")
    (package / "unimported.py").write_text("def other():\n    return 42\n")
    (checkout / "probe.py").write_text(
        "from torch_fl import model, unimported\n"
        "from torch_fl.accelerator.bpu import backend\n"
        "assert model.choose(False) == 'no' and unimported.other() == 42 and backend.BPU\n"
    )
    data = str(checkout / "coverage.data")
    report = checkout / "coverage.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--rcfile=/dev/null",
            "--data-file",
            data,
            "--include",
            "*/torch_fl/*",
            "probe.py",
        ],
        cwd=checkout,
        check=True,
        timeout=15,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "json",
            "--rcfile=/dev/null",
            "--data-file",
            data,
            "-o",
            str(report),
        ],
        cwd=checkout,
        check=True,
        timeout=15,
    )
    monkeypatch.setenv("GITHUB_RUN_ID", "812")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setattr(REPORTING, "ROOT", checkout)
    return reports, report


def install_cpu_report(reports, report, variant):
    evidence = reports / variant
    evidence.mkdir()
    artifact = evidence / f"{variant}-coverage.json"
    REPORTING.pack_source_coverage(report, artifact, "flagos-ai/Torch-FL", "a" * 40)
    return artifact


@pytest.mark.parametrize(
    ("platform", "variant"),
    [
        ("nvidia", "codegen"),
        ("nvidia", "agnostic"),
        ("ascend", "agnostic"),
        ("kunlunxin", "codegen"),
        ("apple", "codegen"),
    ],
)
def test_platform_accepts_cpu_coverage_only_for_matching_run_and_source(
    cpu_coverage, monkeypatch, platform, variant
):
    reports, report = cpu_coverage
    artifact = install_cpu_report(reports, report, variant)
    published = _merge(reports, platform=platform)
    ordinary_path = reports / "coverage-ordinary-wheel.json"
    ordinary = json.loads(ordinary_path.read_text())
    assert ordinary["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
    assert published["totals"]["num_statements"] == ordinary["totals"]["num_statements"]
    assert (
        published["totals"]["covered_lines"] == ordinary["totals"]["covered_lines"] + 1
    )
    assert published["files"]["torch_fl/model.py"]["missing_lines"] == [7]
    assert published["files"]["torch_fl/unimported.py"]["executed_lines"] == []
    assert "torch_fl/accelerator/bpu/backend.py" not in published["files"]
    assert _metadata(reports)["coverage_inputs"] == ["ordinary", variant]
    experiment_path = reports / f"{platform}-experiment.json"
    experiment = json.loads(experiment_path.read_text())
    assert experiment[variant]["new_lines_by_file"] == {"torch_fl/model.py": [4]}
    omitted = experiment[variant]["omitted_files"]
    assert omitted["torch_fl/unimported.py"] == "different_source"
    assert omitted["torch_fl/accelerator/bpu/backend.py"] == "outside_ordinary_wheel"

    partial = _merge(reports, outcome="failure", platform=platform)
    assert partial["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
    assert _metadata(reports)["coverage_inputs"] == ["ordinary"]
    assert (
        json.loads(experiment_path.read_text())[variant]["reason"]
        == "integration_failed"
    )
    assert variant not in _metadata(reports).get("missing_coverage_inputs", [])

    payload = json.loads(artifact.read_text())
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "3")
    retained_artifact = {f"{variant}_artifact": f"{variant}-coverage-2"}
    wheel_probe_outcomes = {
        "nvidia": {"unit_probe": "skipped", "extended_unit_probe": "success"},
        "ascend": {"unit_probe": "success"},
    }.get(platform)
    rerun = _merge(
        reports,
        platform=platform,
        wheel_probe_outcomes=wheel_probe_outcomes,
        **retained_artifact,
    )
    assert rerun["files"] == published["files"]
    assert rerun["totals"] == published["totals"]
    metadata = _metadata(reports)
    assert metadata["coverage_inputs"] == ["ordinary", variant]
    missing = [] if platform == "apple" else ["native_host"]
    if platform == "nvidia":
        missing.append("extended_unit_probe")
    if platform == "ascend":
        missing.append("unit_probe")
    missing.append("agnostic" if variant == "codegen" else "codegen")
    assert not metadata["complete"]
    assert metadata["missing_coverage_inputs"] == missing

    if platform == "apple":
        monkeypatch.delenv("CI_PLAN_CONTEXT")

        def fail_merge(*args):
            assert not _metadata(reports)["complete"]
            raise OSError("cannot write merged coverage")

        with monkeypatch.context() as failure:
            failure.setattr(REPORTING, "write_merged_coverage", fail_merge)
            with pytest.raises(OSError, match="cannot write merged coverage"):
                _merge(reports, platform=platform, **retained_artifact)
        assert not _metadata(reports)["complete"]
        assert json.loads(ordinary_path.read_text())["files"] == ordinary["files"]

        write_text = Path.write_text

        def fail_experiment(path, *args, **kwargs):
            if path == experiment_path:
                raise OSError("cannot write coverage diagnostics")
            return write_text(path, *args, **kwargs)

        with monkeypatch.context() as failure:
            failure.setattr(Path, "write_text", fail_experiment)
            with pytest.raises(OSError, match="cannot write coverage diagnostics"):
                _merge(reports, platform=platform, **retained_artifact)
        assert not _metadata(reports)["complete"]
        recovered = _merge(reports, platform=platform, **retained_artifact)
        assert recovered["totals"] == published["totals"]
        assert _metadata(reports)["complete"]

    for unexpected_artifact in (
        f"{variant}-coverage-1",
        f"{variant}-coverage-4",
        "other-2",
    ):
        ordinary = _merge(
            reports, platform=platform, **{f"{variant}_artifact": unexpected_artifact}
        )
        assert ordinary["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
        assert variant in _metadata(reports)["missing_coverage_inputs"]

    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    for key, stale in (
        ("run_id", "811"),
        ("run_attempt", 1),
        ("source_ref", "b" * 40),
        ("source_repository", "another/Torch-FL"),
    ):
        artifact.write_text(json.dumps({**payload, key: stale}))
        ordinary = _merge(reports, platform=platform)
        assert ordinary["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
        assert _metadata(reports)["coverage_inputs"] == ["ordinary"]
        assert (
            json.loads(experiment_path.read_text())[variant]["reason"]
            == "invalid_report"
        )


@pytest.mark.parametrize("variant", ["codegen", "agnostic"])
def test_inconsistent_cpu_lines_reject_the_entire_input(cpu_coverage, variant):
    reports, source = cpu_coverage
    artifact = install_cpu_report(reports, source, variant)
    payload = json.loads(artifact.read_text())
    files = payload["report"]["files"]
    # Put a valid gain before a corrupt record to check atomic rejection.
    init = files["torch_fl/__init__.py"] = files.pop("torch_fl/__init__.py")
    init["missing_lines"] = [999]
    init["summary"]["covered_lines"] = 0
    artifact.write_text(json.dumps(payload))
    report = _merge(reports, platform="apple")
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
    assert not _metadata(reports)["complete"]
    assert variant in _metadata(reports)["missing_coverage_inputs"]

    # Preserve the summary counts while inventing a hit and a missing line.
    init["missing_lines"] = []
    init["summary"]["covered_lines"] = 1
    model = files["torch_fl/model.py"]
    model["executed_lines"].append(7)
    model["missing_lines"].remove(7)
    model["missing_lines"].append(999)
    artifact.write_text(json.dumps(payload))
    report = _merge(reports, platform="apple")
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]
    assert variant not in _metadata(reports)["coverage_inputs"]
    assert not _metadata(reports)["complete"]
    diagnostic = json.loads((reports / "apple-experiment.json").read_text())
    assert diagnostic[variant]["reason"] == "invalid_report"

    other = "agnostic" if variant == "codegen" else "codegen"
    install_cpu_report(reports, source, other)
    report = _merge(reports, platform="apple")
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [7]
    assert _metadata(reports)["coverage_inputs"] == ["ordinary", other]
    assert not _metadata(reports)["complete"]


def test_coverage_delta_ignores_non_statement_traces(tmp_path):
    package = tmp_path / "torch_fl"
    package.mkdir()
    (package / "model.py").write_text("a = 1\n\nb = 2\n")
    name = "torch_fl/model.py"
    base = {
        "summary": {"num_statements": 2, "covered_lines": 1},
        "executed_lines": [0, 1, 2],
        "missing_lines": [3],
        "excluded_lines": [],
    }
    extra = {**base, "executed_lines": [0, 2, 3], "missing_lines": [1]}
    hashes = REPORTING.source_hashes([name], package)
    delta = REPORTING.coverage_delta(
        {name: base}, {name: extra}, hashes, hashes, {name: {3}}, package=package
    )
    assert delta["new_lines_by_file"] == {name: [3]}


def test_planned_cpu_inputs_require_matching_execution_but_allow_overlap(cpu_coverage):
    reports, source = cpu_coverage
    # Both inputs hit the same statements. Only the first can raise coverage.
    install_cpu_report(reports, source, "codegen")
    artifact = install_cpu_report(reports, source, "agnostic")
    kwargs = dict(
        platform="nvidia",
        codegen_artifact="codegen-coverage-2",
        agnostic_artifact="agnostic-coverage-2",
    )
    manifest = reports / "manifest.json"
    manifest.write_text(
        json.dumps({**json.loads(manifest.read_text()), "default_native_host": True})
    )
    report = _merge(reports, **kwargs)
    assert _metadata(reports)["complete"]
    assert _metadata(reports)["coverage_inputs"] == ["ordinary", "codegen", "agnostic"]
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [7]
    experiment = reports / "nvidia-experiment.json"
    assert json.loads(experiment.read_text())["agnostic"]["added_lines"] == 0

    payload = json.loads(artifact.read_text())
    hashes = payload["source_sha256"]
    zero_hashes = dict.fromkeys(hashes, "0" * 64)
    empty = {**payload["report"], "files": {}}
    for changes, reason in (
        ({"report": empty, "source_sha256": {}}, "invalid_report"),
        ({"source_sha256": zero_hashes}, "no_matching_execution"),
    ):
        artifact.write_text(json.dumps({**payload, **changes}))
        _merge(reports, **kwargs)
        metadata = _metadata(reports)
        assert not metadata["complete"]
        assert metadata["missing_coverage_inputs"] == ["agnostic"]
        assert json.loads(experiment.read_text())["agnostic"]["reason"] == reason

    artifact.unlink()
    artifact.parent.rmdir()
    for name, reason in (
        ("agnostic-coverage-2", "artifact_not_downloaded"),
        ("", "artifact_not_produced"),
    ):
        _merge(reports, **{**kwargs, "agnostic_artifact": name})
        assert not _metadata(reports)["complete"]
        assert json.loads(experiment.read_text())["agnostic"]["reason"] == reason


def test_invalid_session_completion_blocks_publication(cpu_coverage):
    reports, source = cpu_coverage
    for variant in ("codegen", "agnostic"):
        install_cpu_report(reports, source, variant)
    marker = next(reports.glob("*.complete"))
    for completion in ({}, {"exitcode": False}, {"exitcode": "0"}):
        marker.write_text(json.dumps(completion))
        _merge(reports, platform="apple")
        metadata = _metadata(reports)
        assert not metadata["complete"]
        assert metadata["incomplete_sessions"] == [marker.with_suffix(".data").name]
        assert "missing_coverage_inputs" not in metadata
        experiment = json.loads((reports / "apple-experiment.json").read_text())
        assert experiment["codegen"]["reason"] == "incomplete_primary"


@pytest.fixture
def scoped_wheel(tmp_path):
    workdir, reports, environment, _ = _setup(tmp_path)
    package = tmp_path / "installed wheel/torch_fl"
    modules = {
        "accelerator/__init__.py": "",
        "accelerator/nvidia/__init__.py": "CUDA = True\n",
        "accelerator/ascend/__init__.py": "ASCEND = True\n",
        "native_host/__init__.py": "",
        "native_host/backends/__init__.py": "",
        "native_host/backends/driver.py": "SHARED = True\n",
        "native_host/backends/metax.py": "METAX = True\n",
        "compile/__init__.py": "",
        "compile/metal.py": "METAL = True\n",
        "compile/flagtree_ascend_policy.py": "ASCEND = True\n",
        "compile/flagtree_ascend_tle.py": "SHARED = True\n",
        "quantization/__init__.py": "",
        "quantization/_scaled_mm.py": "SOFTWARE_FP8 = True\n",
        "quantization/_scaled_mm_kernel.py": "SOFTWARE_FP8 = True\n",
        "quantization/formats.py": "SHARED = True\n",
    }
    for name, source in modules.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    excluded_files = {
        "torch_fl/accelerator/ascend/__init__.py",
        "torch_fl/native_host/backends/metax.py",
        "torch_fl/compile/metal.py",
        "torch_fl/compile/flagtree_ascend_policy.py",
        "torch_fl/quantization/_scaled_mm.py",
        "torch_fl/quantization/_scaled_mm_kernel.py",
    } | SCOPE_RETAINED_STUBS
    return workdir, reports, environment, excluded_files


def test_preparation_resolves_installed_wheel_without_importing_it(tmp_path):
    _, reports, _, _ = _setup(tmp_path, "raise RuntimeError('accelerator imported')\n")
    manifest = json.loads((reports / "manifest.json").read_text())
    assert Path(manifest["package_root"]) == tmp_path / "installed wheel/torch_fl"


def test_groups_union_executed_lines_and_count_unimported_modules(tmp_path):
    workdir, reports, environment, _ = _setup(tmp_path)
    for name, value in (("first", True), ("second", False)):
        (workdir / f"test_{name}.py").write_text(
            "from torch_fl import model\n"
            f"def test_case(): assert model.choose({value!r})\n"
        )
    result = _run(
        environment,
        [_group("first", "test_first.py"), _group("second", "test_second.py")],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = _merge(reports)
    assert report["meta"]["branch_coverage"] is False
    assert set(report["files"]) == {
        "torch_fl/__init__.py",
        "torch_fl/model.py",
        "torch_fl/unimported.py",
    }
    assert report["files"]["torch_fl/model.py"]["executed_lines"] == [1, 2, 3, 4, 6]
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [7]
    assert report["files"]["torch_fl/unimported.py"]["executed_lines"] == []
    assert report["totals"]["covered_lines"] == 6
    assert report["totals"]["num_statements"] == 9
    assert report["totals"]["percent_covered"] == pytest.approx(100 * 6 / 9)
    assert _metadata(reports)["complete"]
    assert {s["group"] for s in _metadata(reports)["sessions"]} == {"first", "second"}
    assert (
        len(list(Path(environment["FLAGCICD_REPORT_DIR"]).glob("pytest-*.json"))) == 2
    )


def test_collection_imports_and_failed_test_lines_are_measured(tmp_path):
    workdir, reports, environment, _ = _setup(tmp_path)
    (workdir / "conftest.py").write_text(
        "from torch_fl import model\nmodel.choose(True)\n"
    )
    (workdir / "test_failure.py").write_text(
        "from torch_fl import model\n"
        "def test_failure():\n    model.choose(False)\n    assert False\n"
    )
    result = _run(environment, [_group("failure", "test_failure.py")])
    assert result.returncode == 1, result.stdout + result.stderr
    report = _merge(reports, "failure")
    assert report["files"]["torch_fl/model.py"]["executed_lines"] == [1, 2, 3, 4, 6]
    assert not _metadata(reports)["complete"]
    assert _metadata(reports)["sessions"][0]["exitcode"] == 1
    assert _metadata(reports)["incomplete_sessions"] == []


@pytest.mark.parametrize("platform", ["cuda", "hygon"])
def test_per_file_runner_keeps_child_coverage_in_the_parent_session(tmp_path, platform):
    workdir, reports, environment, _ = _setup(tmp_path)
    write_scope_retained_stubs(_package_root(reports))
    environment["REPORT_PLATFORM"] = platform
    child_source = (
        "from torch_fl import model\n"
        "def test_child():\n    model.choose(False)\n    assert False\n"
    )
    (workdir / "test_first.py").write_text(
        "import os, subprocess, sys\nfrom torch_fl import model\n"
        "def test_parent(tmp_path):\n"
        "    assert 'FLAGCICD_COVERAGE_DIR' not in os.environ\n"
        "    assert model.choose(True)\n"
        "    child = tmp_path / 'test_child.py'\n"
        f"    child.write_text({child_source!r})\n"
        "    result = subprocess.run([sys.executable, '-m', 'pytest', str(child), '-q'])\n"
        "    assert result.returncode == 1\n"
    )
    (workdir / "test_second.py").write_text("def test_other(): pass\n")
    groups = [
        {
            "name": "unit files",
            "command": f"{PYTHON} {shlex.quote(str(SCRIPTS / 'run_unit_tests.py'))} --test-dir .",
        }
    ]
    result = _run(environment, groups)
    assert result.returncode == 0, result.stdout + result.stderr
    report = _merge(reports, platform=platform)
    assert len(_metadata(reports)["sessions"]) == 2
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == (
        [7] if platform == "hygon" else [4, 7]
    )
    assert (
        len(list(Path(environment["FLAGCICD_REPORT_DIR"]).glob("pytest-*.json"))) == 2
    )


@pytest.mark.parametrize("exitcode", [0, 3])
def test_host_compiler_worker_contributes_its_lines(tmp_path, exitcode):
    workdir, reports, environment, _ = _setup(tmp_path)
    package = Path(json.loads((reports / "manifest.json").read_text())["package_root"])
    compiler = package / "host_compiler"
    compiler.mkdir()
    (compiler / "__init__.py").touch()
    (compiler / "worker.py").write_text(
        "import sys\nfrom pathlib import Path\nfrom torch_fl import model\n"
        "Path(sys.argv[1]).write_text(model.choose(False))\n"
        f"raise SystemExit({exitcode})\n"
    )
    (workdir / "test_worker.py").write_text(
        "import sys\nfrom torch_fl import model\n"
        "def test_worker(pytestconfig, tmp_path):\n"
        "    assert model.choose(True) == 'yes'\n"
        "    output = tmp_path / 'compiler artifact'\n"
        "    session = pytestconfig.pluginmanager.get_plugin('flagcicd_python_coverage_session')\n"
        "    result = session.run_host_compiler_worker(\n"
        "        [sys.executable, '-m', 'torch_fl.host_compiler.worker', str(output)],\n"
        "        capture_output=True, check=False,\n"
        "    )\n"
        f"    assert result.returncode == {exitcode}, result.stderr\n"
        "    assert output.read_text() == 'no'\n"
    )
    result = _run(environment, [_group("host compiler", "test_worker.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    report = _merge(reports, platform="nvidia")
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [7]
    assert report["files"]["torch_fl/host_compiler/worker.py"]["missing_lines"] == []
    metadata = _metadata(reports)
    sessions = {
        session["group"]: session["exitcode"] for session in metadata["sessions"]
    }
    assert sessions == {"host compiler": 0, "NVIDIA Host Compiler worker": exitcode}
    assert metadata["complete"]


@pytest.mark.parametrize("damage", ["crash", "corrupt"])
def test_partial_coverage_preserves_completed_data_and_missing_sessions(
    tmp_path, damage
):
    workdir, reports, environment, _ = _setup(tmp_path)
    (workdir / "test_first.py").write_text(
        "from torch_fl import model\ndef test_first(): assert model.choose(True)\n"
    )
    (workdir / "test_second.py").write_text(
        "import os\nfrom torch_fl import model\n"
        "def test_second():\n    model.choose(False)\n"
        + ("    os._exit(3)\n" if damage == "crash" else "    assert True\n")
    )
    result = _run(
        environment,
        [_group("first", "test_first.py"), _group("second", "test_second.py")],
    )
    assert result.returncode == (3 if damage == "crash" else 0)
    if damage == "corrupt":
        for marker in reports.glob("*.pending"):
            if json.loads(marker.read_text())["group"] == "second":
                marker.with_suffix(".data").write_bytes(b"truncated database")
    report = _merge(reports, "failure" if damage == "crash" else "success")
    assert not _metadata(reports)["complete"]
    assert len(_metadata(reports)["incomplete_sessions"]) == 1
    assert report["files"]["torch_fl/model.py"]["missing_lines"] == [4, 7]


def test_no_pytest_or_no_measured_package_does_not_fabricate_coverage(tmp_path):
    workdir, reports, environment, _ = _setup(tmp_path)
    result = _run(environment, [{"name": "environment", "command": "exit 7"}])
    assert result.returncode == 7
    with pytest.raises(ValueError, match="No pytest coverage data"):
        _merge(reports, "failure")
    (workdir / "test_unrelated.py").write_text("def test_pass(): pass\n")
    result = _run(environment, [_group("unrelated", "test_unrelated.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    with pytest.raises(ValueError, match="No installed torch_fl Python files"):
        _merge(reports)


def test_workflow_merger_and_uploader_use_same_container_relative_report(
    tmp_path, scoped_wheel
):
    assert set(REPORTING.COVERAGE_SCOPES) == {
        path.stem for path in (ROOT / ".github/configs").glob("*.yml")
    }
    workdir, reports, environment, vendor_files = scoped_wheel
    (workdir / "test_good.py").write_text(
        "from torch_fl import model\n"
        "from torch_fl.accelerator import nvidia\n"
        "from torch_fl.compile import flagtree_ascend_tle\n"
        "def test_good():\n"
        "    assert model.choose(True) and nvidia.CUDA and flagtree_ascend_tle.SHARED\n"
    )
    result = _run(environment, [_group("good", "test_good.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    job = yaml.safe_load(
        (ROOT / ".github/workflows/integration-tests.yml").read_text()
    )["jobs"]["integration-tests"]
    steps = {s.get("id", s.get("name")): s for s in job["steps"]}
    ascend_probe = steps["ascend-wheel-unit-probe"]
    assert ascend_probe["env"]["FLAGCICD_WHEEL_UNIT_PROBE"] == "1"
    assert ascend_probe["env"]["REPORT_PLATFORM"] == "${{ inputs.platform }}"
    assert "codegen_coverage_artifact" not in ascend_probe["if"]
    probe_commands = shlex.split(ascend_probe["run"])
    assert "tests/unit/test_process_group_collectives.py" not in probe_commands
    assert (
        "tests/unit/test_process_group_collectives.py::test_staged_gloo_preserves_cpu_tensor_collectives"
        in probe_commands
    )
    download = steps["Download Codegen line coverage"]
    # Coverage still runs if retaining the pytest reports fails.
    assert download["if"] == (
        "${{ !cancelled() && inputs.codegen_coverage_artifact != '' && "
        "steps.coverage-setup.outcome == 'success' }}"
    )
    agnostic = steps["Download platform-agnostic line coverage"]
    assert agnostic["if"] == (
        "${{ !cancelled() && "
        "inputs.agnostic_coverage_artifact != '' && "
        "steps.coverage-setup.outcome == 'success' }}"
    )
    assert agnostic["with"]["path"] == "${{ env.FLAGCICD_COVERAGE_DIR }}/agnostic"
    workflows = ROOT / ".github/workflows"
    ci = yaml.safe_load((workflows / "ci.yml").read_text())["jobs"]
    entry = yaml.safe_load((workflows / "flagcicd-entry.yml").read_text())["jobs"]
    discovery = ci["discover-platforms"]
    pipeline = ci["platform-pipeline"]
    assert set(pipeline["needs"]) == {"resolve-checkout", "discover-platforms"}
    for producer in ("codegen", "agnostic"):
        artifact = f"{producer}_coverage_artifact"
        assert f"{producer}-checks" in discovery["needs"]
        assert discovery["outputs"][artifact] == (
            "${{ needs." + producer + "-checks.outputs.coverage_artifact }}"
        )
        assert pipeline["with"][artifact] == (
            "${{ needs.discover-platforms.outputs." + artifact + " }}"
        )
        assert producer in entry["platforms"]["needs"]
        assert entry["platforms"]["with"][artifact] == (
            "${{ needs." + producer + ".outputs.coverage_artifact }}"
        )
    workspace = tmp_path / "container workspace"
    workspace.mkdir()
    step_output = tmp_path / "github-output"
    merge_environment = {
        **environment,
        "GITHUB_WORKSPACE": str(workspace),
        "GITHUB_OUTPUT": str(step_output),
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "REPORT_PLATFORM": "nvidia",
        "TEST_OUTCOME": "success",
        "SOURCE_REPOSITORY": "flagos-ai/Torch-FL",
        "SOURCE_REF": "b" * 40,
    }
    merge_environment.pop("CODEGEN_COVERAGE_ARTIFACT", None)
    merge_step = steps["merge-coverage"]
    assert merge_step["env"]["WHEEL_UNIT_PROBE_OUTCOME"] == (
        "${{ steps.ascend-wheel-unit-probe.outcome }}"
    )
    assert merge_step["env"]["EXTENDED_WHEEL_UNIT_PROBE_OUTCOME"] == (
        "${{ steps.nvidia-extended-wheel-unit-probe.outcome }}"
    )
    result = subprocess.run(
        ["bash", "-e", "-c", steps["merge-coverage"]["run"]],
        cwd=ROOT,
        env=merge_environment,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    upload = steps["Upload Python coverage to FlagCICD"]
    assert upload["with"]["file_type"] == "coverage"
    assert upload["with"]["job_name"] == "coverage-${{ inputs.platform }}"
    assert upload["with"]["fail_on_error"] == "false"
    assert upload["continue-on-error"] is True
    filename = upload["with"]["report_path"].replace("${{ inputs.platform }}", "nvidia")
    output = workspace / filename
    report = json.loads(output.read_text())
    metadata = _metadata(reports)
    assert metadata["source_ref"] == "b" * 40
    assert metadata["scope_version"] == "nvidia-v2"
    assert metadata["complete"]
    assert step_output.read_text() == "complete=true\n"
    # Nothing retains a module on the NVIDIA lane, so the fixture files it
    # never writes are absent from the scope rather than counted through it.
    assert set(metadata["excluded_files"]) == vendor_files - SCOPE_RETAINED_STUBS
    assert metadata["excluded_statements"] == len(vendor_files - SCOPE_RETAINED_STUBS)
    assert metadata["scope_conflicts"] == []
    full = json.loads((reports / "coverage-full-wheel.json").read_text())
    assert (
        set(full["files"]) - set(report["files"]) == vendor_files - SCOPE_RETAINED_STUBS
    )
    assert report["files"]["torch_fl/unimported.py"]["summary"]["num_statements"] == 2
    assert report["files"]["torch_fl/unimported.py"]["executed_lines"] == []
    assert "torch_fl/native_host/backends/driver.py" in report["files"]
    assert "torch_fl/quantization/formats.py" in report["files"]
    assert report["totals"]["covered_lines"] == full["totals"]["covered_lines"]
    scoped = vendor_files - SCOPE_RETAINED_STUBS
    assert report["totals"]["num_statements"] == full["totals"]["num_statements"] - len(
        scoped
    )
    replay = REPORTING.summarize_scope(full, metadata, "b" * 40, "nvidia")
    assert replay["applicable"]["available"]
    assert replay["applicable"]["covered_lines"] == report["totals"]["covered_lines"]
    assert replay["applicable"]["num_statements"] == report["totals"]["num_statements"]
    assert replay["applicable"]["percent_covered"] == pytest.approx(
        report["totals"]["percent_covered"]
    )
    with pytest.raises(ValueError, match="Expected full-wheel coverage"):
        REPORTING.summarize_scope(report, metadata, "b" * 40, "nvidia")
    assert report["totals"]["percent_covered"] > 0
    assert (
        upload["with"]["report_path"] in steps["Retain Python coverage"]["with"]["path"]
    )

    step_output.unlink()
    result = subprocess.run(
        ["bash", "-e", "-c", steps["merge-coverage"]["run"]],
        cwd=ROOT,
        env={
            **merge_environment,
            "CODEGEN_COVERAGE_ARTIFACT": "",
            "CI_PLAN_CONTEXT": PLAN_CONTEXT,
            "WHEEL_UNIT_PROBE_OUTCOME": "success",
            "EXTENDED_WHEEL_UNIT_PROBE_OUTCOME": "failure",
        },
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.is_file()
    assert step_output.read_text() == "complete=false\n"
    assert _metadata(reports)["missing_coverage_inputs"] == [
        "native_host",
        "unit_probe",
        "extended_unit_probe",
        "codegen",
        "agnostic",
    ]


@pytest.mark.parametrize(
    "change", [{"platform": "ascend"}, {"source_ref": "c" * 40}, {"complete": False}]
)
def test_nvidia_replay_rejects_incomplete_or_wrong_metadata(change):
    metadata = {
        "platform": "nvidia",
        "source_ref": "b" * 40,
        "complete": True,
        **change,
    }
    with pytest.raises(ValueError, match="Expected complete NVIDIA line coverage"):
        REPORTING.summarize_scope({}, metadata, "b" * 40, "nvidia")


def test_unscoped_platform_requires_explicit_full_wheel_diagnostics(scoped_wheel):
    workdir, reports, environment, vendor_files = scoped_wheel
    (workdir / "test_good.py").write_text(
        "from torch_fl import model\ndef test_good(): assert model.choose(True)\n"
    )
    result = _run(environment, [_group("good", "test_good.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    with pytest.raises(ValueError, match="No Python coverage scope for 'bpu'"):
        _merge(reports, platform="bpu")
    assert not _metadata(reports)["complete"]
    report = _merge(reports, platform="bpu", allow_unscoped=True)
    assert vendor_files - SCOPE_RETAINED_STUBS <= set(report["files"])
    assert "scope_version" not in _metadata(reports)
    assert not (reports / "coverage-full-wheel.json").exists()


def test_scopes_exclude_foreign_vendors_from_the_platform_registry():
    registered = json.loads((ROOT / "cmake/flagos_platforms.json").read_text())
    vendors = {entry["vendor"] for entry in registered["accelerators"].values()}
    vendors.update(
        directory.name
        for directory in (ROOT / "torch_fl/accelerator").iterdir()
        if directory.is_dir() and not directory.name.startswith("_")
    )
    for platform in REPORTING.COVERAGE_SCOPES:
        # NVIDIA's accelerator directory includes compatibility code used by
        # other vendors and is scoped file by file.
        paths = {
            path
            for vendor in vendors - {platform, "nvidia"}
            for path in (
                f"torch_fl/accelerator/{vendor}/backend.py",
                f"torch_fl/native_host/backends/{vendor}.py",
            )
        }
        full = {
            "files": {
                path: {"summary": {"covered_lines": 0, "num_statements": 1}}
                for path in paths
            }
        }
        assert set(REPORTING.coverage_scope(full, platform)["excluded_files"]) == paths


def test_retained_hygon_files_exist_and_survive_effective_scope():
    paths = REPORTING.SCOPE_RETAINED_MODULES["hygon"]
    assert paths == SCOPE_RETAINED_STUBS
    assert not {path for path in paths if not (ROOT / path).is_file()}
    full = {
        "files": {
            path: {"summary": {"covered_lines": 1, "num_statements": 2}}
            for path in paths
        }
    }
    scope = REPORTING.coverage_scope(full, "hygon")
    assert paths.isdisjoint(scope["excluded_files"])
    assert not scope["scope_conflicts"]


@pytest.mark.parametrize(
    "platform", ["apple", "enflame", "iluvatar", "kunlunxin", "metax", "mthreads"]
)
def test_accelerator_reports_keep_applicable_wheel_files(scoped_wheel, platform):
    workdir, reports, environment, _ = scoped_wheel
    package = Path(json.loads((reports / "manifest.json").read_text())["package_root"])
    (package / "accelerator" / platform).mkdir(exist_ok=True)
    (package / "accelerator" / platform / "__init__.py").write_text("ADAPTER = True\n")
    (package / "accelerator/nvidia/_cuda_compat.py").write_text("SHARED = True\n")
    (package / "accelerator/nvidia/fa3.py").write_text("NVIDIA = True\n")
    hygon = package / "compat/flaggems"
    hygon.mkdir(parents=True)
    (hygon.parent / "__init__.py").touch()
    (hygon / "__init__.py").touch()
    (hygon / "hygon_rng.py").write_text("DCU = True\n")
    (package / f"native_host/backends/{platform}.py").write_text("OWN = True\n")
    (workdir / "test_compat.py").write_text(
        f"from torch_fl.accelerator import {platform}\n"
        "from torch_fl.accelerator.nvidia import _cuda_compat\n"
        f"def test_compat(): assert {platform}.ADAPTER and _cuda_compat.SHARED\n"
    )
    result = _run(environment, [_group("Compatibility", "test_compat.py")])
    assert result.returncode == 0, result.stdout + result.stderr

    report = _merge(reports, platform=platform)
    metadata = _metadata(reports)
    full = json.loads((reports / "coverage-full-wheel.json").read_text())
    assert metadata["scope_version"] == f"{platform}-v1"
    assert metadata["complete"]
    assert metadata["coverage_inputs"] == ["ordinary"]
    assert metadata["scope_conflicts"] == []
    files = report["files"]
    assert files[f"torch_fl/accelerator/{platform}/__init__.py"]["executed_lines"] == [
        1
    ]
    assert files["torch_fl/accelerator/nvidia/_cuda_compat.py"]["executed_lines"] == [1]
    assert files[f"torch_fl/native_host/backends/{platform}.py"]["missing_lines"] == [1]
    assert "torch_fl/compile/flagtree_ascend_tle.py" in files
    assert "torch_fl/compile/flagtree_ascend_policy.py" not in files
    assert "torch_fl/accelerator/nvidia/fa3.py" not in files
    assert "torch_fl/compat/flaggems/hygon_rng.py" not in files
    assert "torch_fl/accelerator/ascend/__init__.py" not in files
    assert ("torch_fl/compile/metal.py" in files) == (platform == "apple")
    assert ("torch_fl/quantization/_scaled_mm_kernel.py" in files) == (
        platform == "metax"
    )
    assert report["totals"]["covered_lines"] == full["totals"]["covered_lines"]
    assert report["totals"]["num_statements"] == (
        full["totals"]["num_statements"] - metadata["excluded_statements"]
    )


def test_ascend_report_keeps_shared_cuda_compatibility_in_its_scope(scoped_wheel):
    workdir, reports, environment, _ = scoped_wheel
    package = Path(json.loads((reports / "manifest.json").read_text())["package_root"])
    nvidia = package / "accelerator/nvidia"
    (nvidia / "_cuda_compat.py").write_text("SHARED = True\n")
    (nvidia / "_cudnn.py").write_text("CUDA = True\n")
    (nvidia / "fa3.py").write_text("CUDA = True\n")
    (package / "native_host/backends/ascend.py").write_text("ASCEND = True\n")
    (package / "native_host/backends/nvidia.py").write_text("CUDA = True\n")
    compat = package / "compat/flaggems"
    compat.mkdir(parents=True)
    (package / "compat/__init__.py").touch()
    (compat / "__init__.py").touch()
    (compat / "hygon_rng.py").write_text("DCU = True\n")
    (workdir / "test_good.py").write_text(
        "from torch_fl.accelerator import ascend\n"
        "from torch_fl.accelerator.nvidia import _cuda_compat\n"
        "def test_good(): assert ascend.ASCEND and _cuda_compat.SHARED\n"
    )
    result = _run(environment, [_group("good", "test_good.py")])
    assert result.returncode == 0, result.stdout + result.stderr

    report = _merge(reports, platform="ascend")
    metadata = _metadata(reports)
    full = json.loads((reports / "coverage-full-wheel.json").read_text())
    files = report["files"]
    excluded = {
        "torch_fl/accelerator/nvidia/_cudnn.py",
        "torch_fl/accelerator/nvidia/fa3.py",
        "torch_fl/compat/flaggems/hygon_rng.py",
        "torch_fl/native_host/backends/metax.py",
        "torch_fl/native_host/backends/nvidia.py",
        "torch_fl/compile/metal.py",
        "torch_fl/quantization/_scaled_mm.py",
        "torch_fl/quantization/_scaled_mm_kernel.py",
    }
    assert metadata["scope_version"] == "ascend-v2"
    assert metadata["complete"]
    assert metadata["coverage_inputs"] == ["ordinary"]
    experiment = json.loads((reports / "ascend-experiment.json").read_text())
    assert experiment["codegen"] == {"available": False, "reason": "report_unavailable"}
    assert metadata["scope_conflicts"] == []
    assert (
        set(metadata["excluded_files"]) == set(full["files"]) - set(files) == excluded
    )
    assert files["torch_fl/accelerator/nvidia/__init__.py"]["executed_lines"] == [1]
    assert files["torch_fl/accelerator/nvidia/_cuda_compat.py"]["executed_lines"] == [1]
    assert files["torch_fl/native_host/backends/ascend.py"]["missing_lines"] == [1]
    assert "torch_fl/compile/flagtree_ascend_policy.py" in files
    assert files["torch_fl/unimported.py"]["summary"]["num_statements"] == 2
    assert report["totals"]["covered_lines"] == full["totals"]["covered_lines"]
    assert report["totals"]["num_statements"] == full["totals"]["num_statements"] - 8
    replay = REPORTING.summarize_scope(full, metadata, "a" * 40, "ascend")
    assert replay["applicable"]["available"]
    assert replay["applicable"]["percent_covered"] == pytest.approx(
        report["totals"]["percent_covered"]
    )


def test_hygon_scope_retains_its_adapter_and_cross_platform_unit_test_sources(
    scoped_wheel,
):
    workdir, reports, environment, _ = scoped_wheel
    package = _package_root(reports) / "torch_fl"
    write_scope_retained_stubs(_package_root(reports))
    (package / "accelerator/ascend/__init__.py").write_text('"""Ascend support."""\n')
    for relative in (
        "accelerator/nvidia/_cuda_compat.py",
        "accelerator/nvidia/_cudnn.py",
        "accelerator/ascend/_ascend_compat.py",
        "native_host/backends/hygon.py",
    ):
        (package / relative).write_text("ACTIVE = True\n")
    (package / "compile/flagtree_ascend_policy.py").write_text(
        "ACTIVE = True\nif not ACTIVE:\n    ACTIVE = False\n"
    )
    (workdir / "test_compatibility.py").write_text(
        "from torch_fl.accelerator.ascend import _ascend_compat\n"
        "from torch_fl.accelerator.nvidia import _cuda_compat\n"
        "from torch_fl.compile import flagtree_ascend_policy\n"
        "def test_compatibility():\n"
        "    assert _ascend_compat.ACTIVE and _cuda_compat.ACTIVE\n"
        "    assert flagtree_ascend_policy.ACTIVE\n"
    )
    result = _run(environment, [_group("Compatibility", "test_compatibility.py")])
    assert result.returncode == 0, result.stdout + result.stderr

    report = _merge(reports, platform="hygon")
    metadata = _metadata(reports)
    full = json.loads((reports / "coverage-full-wheel.json").read_text())
    files = report["files"]
    assert metadata["complete"]
    assert metadata["scope_version"] == "hygon-v1"
    assert metadata["coverage_inputs"] == ["ordinary"]
    assert metadata["scope_conflicts"] == []
    assert "torch_fl/accelerator/nvidia/_cudnn.py" not in files
    assert files["torch_fl/accelerator/ascend/_ascend_compat.py"]["executed_lines"] == [
        1
    ]
    assert files["torch_fl/accelerator/nvidia/_cuda_compat.py"]["executed_lines"] == [1]
    policy = "torch_fl/compile/flagtree_ascend_policy.py"
    assert files[policy]["executed_lines"] == [1, 2]
    assert files[policy]["missing_lines"] == [3]
    assert policy not in metadata["excluded_files"]
    assert report["totals"]["num_statements"] == (
        full["totals"]["num_statements"] - metadata["excluded_statements"]
    )
    assert files["torch_fl/native_host/backends/hygon.py"]["missing_lines"] == [1]
    assert files["torch_fl/unimported.py"]["summary"]["num_statements"] == 2
    assert report["totals"]["covered_lines"] == full["totals"]["covered_lines"]
    replay = REPORTING.summarize_scope(full, metadata, "a" * 40, "hygon")
    assert replay["applicable"]["percent_covered"] == pytest.approx(
        report["totals"]["percent_covered"]
    )


def test_thead_scope_keeps_ppu_and_shared_cuda_and_flagtree_sources(scoped_wheel):
    workdir, reports, environment, excluded = scoped_wheel
    package = Path(json.loads((reports / "manifest.json").read_text())["package_root"])
    (package / "accelerator/thead").mkdir(exist_ok=True)
    (package / "accelerator/thead/__init__.py").touch()
    for name in (
        "accelerator/thead/_ppu_libtorch_link.py",
        "accelerator/nvidia/_cuda_compat.py",
        "accelerator/nvidia/_cudnn.py",
        "accelerator/nvidia/fa3.py",
        "native_host/backends/thead.py",
        "native_host/backends/nvidia.py",
    ):
        (package / name).write_text("ACTIVE = True\n")
    (workdir / "test_compatibility.py").write_text(
        "from torch_fl.accelerator.nvidia import _cuda_compat\n"
        "from torch_fl.accelerator.thead import _ppu_libtorch_link\n"
        "from torch_fl.compile import flagtree_ascend_tle\n"
        "def test_compatibility():\n"
        "    assert _cuda_compat.ACTIVE and _ppu_libtorch_link.ACTIVE\n"
        "    assert flagtree_ascend_tle.SHARED\n"
    )
    result = _run(environment, [_group("Compatibility", "test_compatibility.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    write_scope_retained_stubs(_package_root(reports))

    report = _merge(reports, platform="thead")
    metadata = _metadata(reports)
    full = json.loads((reports / "coverage-full-wheel.json").read_text())
    files = report["files"]
    assert metadata["scope_version"] == "thead-v2"
    assert metadata["complete"]
    assert metadata["coverage_inputs"] == ["ordinary"]
    assert (
        set(metadata["excluded_files"])
        == (
            excluded
            | {
                "torch_fl/accelerator/nvidia/_cudnn.py",
                "torch_fl/accelerator/nvidia/fa3.py",
                "torch_fl/native_host/backends/nvidia.py",
            }
        )
        - SCOPE_RETAINED_STUBS
    )
    assert SCOPE_RETAINED_STUBS.isdisjoint(metadata["excluded_files"])
    assert SCOPE_RETAINED_STUBS.isdisjoint(files)
    assert files["torch_fl/accelerator/nvidia/_cuda_compat.py"]["executed_lines"] == [1]
    assert files["torch_fl/accelerator/thead/_ppu_libtorch_link.py"][
        "executed_lines"
    ] == [1]
    assert files["torch_fl/compile/flagtree_ascend_tle.py"]["executed_lines"] == [1]
    assert files["torch_fl/native_host/backends/thead.py"]["missing_lines"] == [1]
    assert report["totals"]["covered_lines"] == full["totals"]["covered_lines"]
    replay = REPORTING.summarize_scope(full, metadata, "a" * 40, "thead")
    assert replay["applicable"]["num_statements"] == report["totals"]["num_statements"]
    assert replay["applicable"]["percent_covered"] == pytest.approx(
        report["totals"]["percent_covered"]
    )


@pytest.mark.parametrize(
    ("platform", "import_from", "module", "attribute", "path", "label"),
    [
        (
            "nvidia",
            "accelerator",
            "ascend",
            "ASCEND",
            "accelerator/ascend/__init__.py",
            "NVIDIA",
        ),
        (
            "ascend",
            "native_host.backends",
            "metax",
            "METAX",
            "native_host/backends/metax.py",
            "Ascend",
        ),
    ],
)
def test_platform_report_flags_execution_outside_its_scope(
    scoped_wheel, platform, import_from, module, attribute, path, label
):
    workdir, reports, environment, vendor_files = scoped_wheel
    (workdir / "test_good.py").write_text(
        f"from torch_fl.{import_from} import {module}\n"
        f"def test_good(): assert {module}.{attribute}\n"
    )
    result = _run(environment, [_group("good", "test_good.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    write_scope_retained_stubs(_package_root(reports))
    with pytest.raises(ValueError, match=f"{label} coverage executed excluded files"):
        _merge(reports, platform=platform)
    metadata = _metadata(reports)
    assert not metadata["complete"]
    assert metadata["scope_conflicts"] == [f"torch_fl/{path}"]
    full = json.loads((reports / "coverage-full-wheel.json").read_text())
    # Retained modules stay in every Ascend report, so only what the scoped
    # wheel still carries is excluded, minus each lane's retained files.
    expected = vendor_files - SCOPE_RETAINED_STUBS
    if platform == "ascend":
        expected -= {
            "torch_fl/accelerator/ascend/__init__.py",
            "torch_fl/compile/flagtree_ascend_policy.py",
        }
    assert set(metadata["excluded_files"]) == expected
    assert full["files"][metadata["scope_conflicts"][0]]["executed_lines"] == [1]


def test_uploaded_json_matches_native_coverage_json_export(tmp_path):
    workdir, reports, environment, _ = _setup(tmp_path)
    (workdir / "test_good.py").write_text(
        "from torch_fl import model\ndef test_good(): assert model.choose(True)\n"
    )
    result = _run(environment, [_group("good", "test_good.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    report = _merge(reports)
    package = Path(json.loads((reports / "manifest.json").read_text())["package_root"])
    config = tmp_path / "coverage.ini"
    config.write_text(f"[run]\nsource = {package}\nbranch = false\n")
    native_output = tmp_path / "native-coverage.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "json",
            "--rcfile",
            str(config),
            "--data-file",
            str(reports / "combined.data"),
            "-o",
            str(native_output),
        ],
        cwd=package.parent,
        env=environment,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    native = json.loads(native_output.read_text())
    assert set(report) == {"meta", "files", "totals"}
    report["meta"].pop("timestamp")
    native["meta"].pop("timestamp")
    assert report == native
    for filename, data in report["files"].items():
        assert filename.startswith("torch_fl/")
        assert data["summary"]["covered_lines"] == len(data["executed_lines"])
        assert data["summary"]["missing_lines"] == len(data["missing_lines"])
    assert report["totals"]["percent_covered"] == pytest.approx(
        100 * report["totals"]["covered_lines"] / report["totals"]["num_statements"]
    )


@pytest.mark.parametrize(
    "installed,apt_fails", [(True, False), (False, False), (False, True)]
)
def test_metax_upload_tool_preparation_is_idempotent_and_reports_install_failure(
    tmp_path, installed, apt_fails
):
    job = yaml.safe_load(
        (ROOT / ".github/workflows/integration-tests.yml").read_text()
    )["jobs"]["integration-tests"]
    step = next(
        s for s in job["steps"] if s.get("name") == "Prepare MetaX upload tools"
    )
    assert step["continue-on-error"] is True
    assert "inputs.platform == 'metax'" in step["if"]
    assert "steps.flagcicd-auth.outputs.available == 'true'" in step["if"]
    binaries = tmp_path / "bin"
    binaries.mkdir()
    curl = binaries / "curl"
    curl_body = "#!/bin/sh\nprintf 'curl test stub\\n'\n"
    if installed:
        curl.write_text(curl_body)
        curl.chmod(0o755)
    log = tmp_path / "apt.log"
    apt = binaries / "apt-get"
    apt.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$APT_LOG"\n'
        + (
            "exit 42\n"
            if apt_fails
            else 'if [ "$1" = install ]; then\n'
            f"  printf '%s' {shlex.quote(curl_body)} > \"$CURL_STUB\"\n"
            '  /bin/chmod +x "$CURL_STUB"\nfi\n'
        )
    )
    apt.chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-e", "-o", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": str(binaries),
            "APT_LOG": str(log),
            "CURL_STUB": str(curl),
        },
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == (42 if apt_fails else 0), result.stderr
    if installed:
        assert not log.exists()
    elif not apt_fails:
        assert log.read_text().splitlines() == [
            "update",
            "install -y --no-install-recommends curl ca-certificates",
        ]


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("nvidia", False), ("ascend", False), ("thead", False), ("hygon", True)],
)
def test_hygon_only_sources_are_scoped_to_the_hygon_lane(
    scoped_wheel, platform, expected
):
    workdir, reports, environment, _ = scoped_wheel
    package = _package_root(reports) / "torch_fl"
    if platform == "hygon":
        write_scope_retained_stubs(_package_root(reports))
    compat = package / "compat/flaggems"
    compat.mkdir(parents=True)
    (package / "compat/__init__.py").touch()
    (compat / "__init__.py").touch()
    (compat / "hygon_rng.py").write_text("DCU = True\n")
    (workdir / "test_good.py").write_text(
        "from torch_fl import model\ndef test_good(): assert model.choose(True)\n"
    )
    result = _run(environment, [_group("good", "test_good.py")])
    assert result.returncode == 0, result.stdout + result.stderr
    report = _merge(reports, platform=platform)
    assert ("torch_fl/compat/flaggems/hygon_rng.py" in report["files"]) is expected
