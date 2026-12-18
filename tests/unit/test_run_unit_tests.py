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

"""Tests for the per-file unit test runner's result classification."""

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


_RUNNER_PATH = Path(__file__).resolve().parents[2] / ".github/scripts/run_unit_tests.py"
_SPEC = importlib.util.spec_from_file_location("run_unit_tests", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)


_CLEAN = "........................                                                 [100%]\n24 passed in 19.28s\n"
_BANNERED_CLEAN = (
    "........................                                                 [100%]\n"
    "===== 24 passed, 1 skipped in 19.28s =====\n"
)
_WITH_FAILURE = "F.                                                                        [100%]\n1 failed, 1 passed in 3.10s\n"


@pytest.fixture(autouse=True)
def _default_teardown_policy(monkeypatch):
    """Pin the module's opt-in to its default for every test in this file.

    ``_ALLOW_TEARDOWN_CRASH`` is read from the environment at import time, and
    the CI step that runs this very file sets ``UNIT_TESTS_ALLOW_TEARDOWN_CRASH=1``
    (that is what makes the surrounding suite pass on containers whose RDMA stack
    faults during ``exit()``). Without this pin the assertions below would mean
    different things depending on how the runner was invoked -- which is how the
    signal-classification test failed in the first CI run of that step.
    """
    monkeypatch.setattr(_RUNNER, "_ALLOW_TEARDOWN_CRASH", False)


@pytest.fixture
def allow_teardown_crash(monkeypatch):
    monkeypatch.setattr(_RUNNER, "_ALLOW_TEARDOWN_CRASH", True)


def test_codegen_resolves_the_installed_wheel_in_the_unit_test_workspace(
    monkeypatch, tmp_path
):
    source = tmp_path / "source"
    source_package = source / "torch_fl"
    source_package.mkdir(parents=True)
    (source_package / "__init__.py").write_text("origin = 'checkout'\n")
    scripts = source / "scripts" / "codegen"
    scripts.mkdir(parents=True)
    codegen_path = Path("scripts/codegen/codegen_tileops.py")
    (source / codegen_path).write_text(
        (_RUNNER_PATH.parents[2] / codegen_path).read_text()
    )
    test_file = source / "tests/unit/test_probe.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "def test_probe():\n"
        "    root = Path(__file__).resolve().parents[2]\n"
        "    generator = runpy.run_path(root / 'scripts/codegen/codegen_tileops.py')\n"
        "    assert generator['UNARY'] == 'UNARY'\n"
    )
    runner_temp = tmp_path / "runner-temp"
    wheel_package = runner_temp / "torch-fl-native-host-install" / "torch_fl"
    tileops = wheel_package / "tileops"
    tileops.mkdir(parents=True)
    (wheel_package / "__init__.py").write_text("origin = 'installed wheel'\n")
    (tileops / "spec.py").write_text(
        (_RUNNER_PATH.parents[2] / "torch_fl/tileops/spec.py").read_text()
    )
    monkeypatch.setattr(_RUNNER, "ROOT", source)
    monkeypatch.setenv("RUNNER_TEMP", str(runner_temp))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)

    assert _RUNNER.run_all_on_installed_wheel([test_file], sys.executable, 10, 1) == [
        (test_file, "PASS", 0, False)
    ]


def test_success_is_a_pass():
    assert _RUNNER.classify(0, _CLEAN) == ("PASS", False)


def test_pytest_reported_failure_is_a_failure():
    assert _RUNNER.classify(1, _WITH_FAILURE) == ("FAIL", False)


def test_summary_line_is_recognised_with_a_banner_and_without_one():
    # ``-q`` prints the bare counts; the default reporter wraps them in "=".
    assert _RUNNER.clean_summary("24 passed in 19.28s") == "24 passed in 19.28s"
    assert (
        _RUNNER.clean_summary("===== 24 passed, 1 skipped in 19.28s =====")
        == "24 passed, 1 skipped in 19.28s"
    )


def test_progress_lines_that_look_like_durations_are_not_the_summary():
    # A slow test prints its own "in Ns" only in the summary; a stack trace that
    # quotes "took 1.5s" must not be mistaken for a completed run.
    assert _RUNNER.clean_summary("Traceback: worker took 1.5s then died") is None


def test_crash_without_a_summary_is_never_tolerated(allow_teardown_crash):
    # SIGSEGV before pytest could report: nothing says the tests themselves ran,
    # so the opt-in for teardown crashes must not swallow it.
    assert (
        _RUNNER.classify(-signal.SIGSEGV, "Fatal Python error: Segmentation fault\n")[0]
        == "CRASH"
    )


def test_crash_after_a_clean_summary_is_tolerated_only_when_opted_in(
    monkeypatch, allow_teardown_crash
):
    monkeypatch.setattr(_RUNNER, "_ALLOW_TEARDOWN_CRASH", False)
    assert _RUNNER.classify(-signal.SIGSEGV, _CLEAN)[0] == "CRASH"

    monkeypatch.setattr(_RUNNER, "_ALLOW_TEARDOWN_CRASH", True)
    assert _RUNNER.classify(-signal.SIGSEGV, _CLEAN) == (
        "PASS (crash after summary)",
        True,
    )


def test_crash_after_a_bannered_clean_summary_is_tolerated(allow_teardown_crash):
    assert _RUNNER.classify(-signal.SIGSEGV, _BANNERED_CLEAN) == (
        "PASS (crash after summary)",
        True,
    )


def test_subprocess_style_exit_codes_are_classified_like_signals():
    # subprocess reports a signal death as a negative return code, but a shell
    # wrapper reports 128 + signal; both spellings must reach the same verdict.
    assert _RUNNER.classify(128 + signal.SIGSEGV, _CLEAN)[0] == "CRASH"
    assert _RUNNER.classify(128 + signal.SIGABRT, _CLEAN)[0] == "CRASH"


def test_crash_after_a_failed_summary_stays_a_failure(allow_teardown_crash):
    # The tests did report, and what they reported was a failure; the crash that
    # followed must not launder it into a pass.
    assert _RUNNER.classify(-signal.SIGSEGV, _WITH_FAILURE)[0] == "CRASH"


def test_timeout_is_reported_as_such():
    assert _RUNNER.classify(124, _CLEAN) == ("TIMEOUT", False)


def test_tolerated_teardown_crash_does_not_fail_the_run(
    monkeypatch, tmp_path, allow_teardown_crash
):
    """A file forgiven under the opt-in must not then be counted as a failure.

    ``main()`` used to build its failure list from the status string alone, so
    every tolerated file was reported as a ``::warning::`` and the run still
    exited 1 -- an opt-in that bought nothing. The CI step exits on that code.
    """
    (tmp_path / "test_one.py").write_text("")
    monkeypatch.setattr(
        _RUNNER, "run_file", lambda *args, **kwargs: (-signal.SIGSEGV, _CLEAN, False)
    )
    monkeypatch.setattr(sys, "argv", ["run_unit_tests.py", "--test-dir", str(tmp_path)])
    assert _RUNNER.main() == 0


def test_a_real_failure_still_fails_the_run(monkeypatch, tmp_path):
    (tmp_path / "test_one.py").write_text("")
    monkeypatch.setattr(
        _RUNNER, "run_file", lambda *args, **kwargs: (1, _WITH_FAILURE, False)
    )
    monkeypatch.setattr(sys, "argv", ["run_unit_tests.py", "--test-dir", str(tmp_path)])
    assert _RUNNER.main() == 1


@pytest.mark.parametrize(
    "command,owned",
    [
        (
            "python -m pytest tests/unit/test_cpu.py -v --tb=short -p no:cacheprovider",
            True,
        ),
        (
            'python -m coverage run --rcfile=/dev/null --include="$PWD/torch_fl/*" '
            "-m pytest tests/unit/test_cpu.py -q",
            True,
        ),
        (
            "python -m coverage run --rcfile=/dev/null -m pytest tests/unit/test_cpu.py -k smoke",
            False,
        ),
        (
            "python3 tests/unit/run_cpu_runtime_tests.py tests/unit/test_cpu.py -q",
            True,
        ),
        (
            'python3 -m coverage run --append --rcfile=/dev/null --include "$PWD/torch_fl/*" '
            "tests/unit/run_cpu_runtime_tests.py tests/unit/test_cpu.py -q",
            True,
        ),
        (
            "python3 tests/unit/run_cpu_runtime_tests.py tests/unit/test_cpu.py -k smoke",
            False,
        ),
        ("python3 -m pytest tests/unit/test_cpu.py -k smoke", False),
        ("python -m pytest tests/unit/test_cpu.py::test_one", False),
        ("python -m pytest tests/unit/test_cpu.py --deselect x", False),
    ],
)
def test_only_complete_pytest_files_have_a_shared_cpu_owner(tmp_path, command, owned):
    import yaml

    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True)
    for name in ("agnostic-checks.yml", "codegen-checks.yml"):
        (workflows / name).write_text(
            yaml.safe_dump({"jobs": {"cpu": {"steps": [{"run": command}]}}})
        )
    assert (
        (tmp_path / "tests/unit/test_cpu.py").resolve()
        in _RUNNER.shared_cpu_files(tmp_path)
    ) is owned


def test_array_based_pytest_command_has_a_shared_cpu_owner(tmp_path):
    import yaml

    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True)
    command = """set -euo pipefail
tests=(
  tests/unit/test_cpu.py
)
tests+=(
  tests/unit/test_runtime.py
)
python -m pytest "${tests[@]}" -v --tb=short -p no:cacheprovider
"""
    for name in ("agnostic-checks.yml", "codegen-checks.yml"):
        (workflows / name).write_text(
            yaml.safe_dump({"jobs": {"cpu": {"steps": [{"run": command}]}}})
        )

    owned = _RUNNER.shared_cpu_files(tmp_path)
    assert {
        (tmp_path / "tests/unit/test_cpu.py").resolve(),
        (tmp_path / "tests/unit/test_runtime.py").resolve(),
    } <= owned


def test_hardware_runner_leaves_cpu_checks_to_their_owner_and_retains_runtime(
    tmp_path, monkeypatch
):
    import yaml

    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True)
    tests = tmp_path / "tests/unit"
    tests.mkdir(parents=True)
    for name in ("test_cpu.py", "test_runtime.py", "test_device.py"):
        (tests / name).write_text("")
    command = "python -m pytest tests/unit/test_cpu.py tests/unit/test_runtime.py -v"
    for name in ("agnostic-checks.yml", "codegen-checks.yml"):
        (workflows / name).write_text(
            yaml.safe_dump({"jobs": {"cpu": {"steps": [{"run": command}]}}})
        )
    ran = []

    def run_file(python, path, timeout, *, cwd=None):
        ran.append(path.name)
        return 0, _CLEAN, False

    monkeypatch.setattr(_RUNNER, "ROOT", tmp_path)
    monkeypatch.setattr(_RUNNER, "run_file", run_file)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_unit_tests.py",
            "--test-dir",
            str(tests),
            "--exclude-shared-cpu",
            "--retain",
            "tests/unit/test_runtime.py",
        ],
    )
    assert _RUNNER.main() == 0
    assert ran == ["test_device.py", "test_runtime.py"]


def test_default_native_host_uses_wheel_for_unit_tests_and_child_processes(
    tmp_path, monkeypatch, capsys
):
    checkout = tmp_path / "checkout"
    tests = checkout / "tests/unit"
    tests.mkdir(parents=True)
    (checkout / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["."]\n'
    )
    source_package = checkout / "torch_fl"
    source_package.mkdir()
    (source_package / "__init__.py").write_text('origin = "source"\n')
    (checkout / "scripts").mkdir()
    (checkout / "scripts/source.txt").write_text("checkout")

    runner_temp = tmp_path / "runner"
    package = runner_temp / "torch-fl-native-host-install/torch_fl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('origin = "wheel"\n')
    (tests / "test_origin.py").write_text(
        f"""
import inspect
import subprocess
import sys
from pathlib import Path

import torch_fl


def test_origin(request):
    assert torch_fl.origin == "wheel"
    assert request.node.nodeid == "tests/unit/test_origin.py::test_origin"
    assert inspect.getsource(test_origin).startswith("def test_origin(")
    assert Path(__file__).resolve().parents[2] == Path({str(checkout)!r})
    assert Path("scripts/source.txt").read_text() == "checkout"
    subprocess.run(
        [sys.executable, "-c", "import torch_fl; assert torch_fl.origin == 'wheel'"],
        check=True,
    )
"""
    )
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(_RUNNER, "ROOT", checkout)
    monkeypatch.setattr(sys, "argv", ["run_unit_tests.py", "--jobs", "2"])
    monkeypatch.setenv("FLAGCICD_NATIVE_HOST_DEFAULT", "1")
    monkeypatch.setenv("RUNNER_TEMP", str(runner_temp))
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join((str(checkout), str(package.parent)))
    )
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)

    output_before = subprocess.run(
        [sys.executable, "-c", "import torch_fl; print(torch_fl.origin)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert output_before.stdout.strip() == "source"
    for _ in range(2):
        result = _RUNNER.main()
        assert result == 0, capsys.readouterr().out
        assert not list(runner_temp.glob("torch-fl-unit-tests.*"))
        assert not list(tests.glob("__pycache__/*pytest*.pyc"))


def test_cpu_ownership_keeps_hardware_variants_explicit():
    import shlex
    import yaml

    root = _RUNNER_PATH.parents[2]
    owned = _RUNNER.shared_cpu_files(root)
    assert (root / "tests/unit/test_ci_functional_profiles.py").resolve() in owned
    assert (root / "tests/unit/test_ci_resolution.py").resolve() in owned
    assert (
        root / "tests/unit/test_conf_registration_consistency.py"
    ).resolve() in owned
    for filename in (
        "test_native_host_constants.py",
        "test_native_vendor_cohort.py",
        "test_host_program_admission.py",
        "test_tileops_runtime.py",
        "test_gloo_redirect.py",
        "test_vendor_routing.py",
        "test_nccl_extension_fallback.py",
        "test_ascend_double_collectives.py",
    ):
        assert (root / "tests/unit" / filename).resolve() in owned
    manifest = yaml.safe_load((root / ".github/integration-manifest.yml").read_text())
    command = next(
        s["command"] for s in manifest["steps"] if s["id"] == "unit_tests_per_file"
    )
    words = shlex.split(command)
    assert "--exclude-shared-cpu" in words
    retained = {words[i + 1] for i, word in enumerate(words) if word == "--retain"}
    assert retained == {
        "tests/unit/test_startup_subprocess.py",
        "tests/unit/test_vendor_libtorch_overlay.py",
    }
    assert {(root / path).resolve() for path in retained} <= owned
    assert (root / "tests/unit/test_compile_platform_profile.py").resolve() not in owned


def test_exited_process_group_during_timeout_is_still_a_timeout(monkeypatch):
    class FinishedProcess:
        pid = 12345
        calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("pytest", timeout)
            return _CLEAN, None

    process = FinishedProcess()
    monkeypatch.setattr(_RUNNER.subprocess, "Popen", lambda *a, **k: process)

    def gone(*args):
        raise ProcessLookupError("the process group exited before killpg")

    monkeypatch.setattr(_RUNNER.os, "killpg", gone)
    assert _RUNNER.run_file(sys.executable, "test_example.py", 1) == (124, _CLEAN, True)


def test_jobs_defaults_to_one_and_rejects_zero(monkeypatch, tmp_path):
    """Parallelism is opt-in: most files touch an accelerator.

    64 of the 117 files in tests/unit reference a device, and concurrent
    interpreters compete for its memory rather than for CPU. A default above 1
    would make that contention the normal case for every caller, so the flag
    starts at 1 and a lane opts in with a device count in mind.
    """
    monkeypatch.setattr(sys, "argv", ["run_unit_tests.py", "--test-dir", str(tmp_path)])
    assert _RUNNER.parse_args().jobs == 1

    monkeypatch.setattr(
        sys, "argv", ["run_unit_tests.py", "--test-dir", str(tmp_path), "--jobs", "0"]
    )
    with pytest.raises(SystemExit):
        _RUNNER.parse_args()


def test_the_summary_keeps_file_order_under_parallelism(monkeypatch, tmp_path, capsys):
    """Lanes compare this summary across runs; completion order must not leak in.

    Under --jobs the files finish in whatever order the pool happens to schedule
    them, so the results are sorted back into the order ``sorted(glob())``
    produced before the summary is printed.
    """
    names = ["test_a.py", "test_b.py", "test_c.py"]
    for name in names:
        (tmp_path / name).write_text("")

    # Files finish in reverse order of their names, so a summary built from
    # completion order would print c, b, a. Three workers are needed for that
    # to be observable: with fewer, submission order serialises them again.
    def slow(python, test_file, timeout, *, cwd=None):
        time.sleep(
            {"test_a.py": 0.30, "test_b.py": 0.15, "test_c.py": 0.0}[
                Path(test_file).name
            ]
        )
        return 0, _CLEAN, False

    monkeypatch.setattr(_RUNNER, "run_file", slow)
    monkeypatch.setattr(
        sys, "argv", ["run_unit_tests.py", "--test-dir", str(tmp_path), "--jobs", "3"]
    )
    assert _RUNNER.main() == 0

    summary = capsys.readouterr().out.split("===== unit test summary =====")[1]
    assert [line.split()[-1] for line in summary.strip().splitlines()[:-1]] == sorted(
        str(tmp_path / name) for name in names
    )
