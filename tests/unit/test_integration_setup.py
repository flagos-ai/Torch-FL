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

"""Exercise integration device setup through pytest without loading torch."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[2]
_INTEGRATION_DIR = _REPO_ROOT / "tests" / "integration"

_TORCH_FL_STUB = r"""
import os
from pathlib import Path
from types import SimpleNamespace

events = Path("device-events.txt")
events.write_text("import\n")
state = os.environ["TEST_FLAGOS_STATE"]
if state == "broken-import":
    raise ImportError("backend extension is missing")


def is_available():
    with events.open("a") as output:
        output.write("check\n")
    return state != "unavailable"


def init():
    with events.open("a") as output:
        output.write("init\n")
    if state == "broken-init":
        raise RuntimeError("driver initialization failed")


flagos = SimpleNamespace(is_available=is_available, init=init)
"""

_CASES = """
from pathlib import Path

import pytest


def test_first():
    assert Path("device-events.txt").read_text().splitlines() == [
        "import", "check", "init"
    ]


def test_second():
    test_first()


@pytest.mark.skip(reason="platform marker")
def test_marked():
    pytest.fail("a marked case should never execute")


@pytest.mark.xfail(run=False, reason="unsupported on this platform")
def test_xfail_without_running():
    pytest.fail("a run=False case should never execute")


@pytest.mark.xfail(reason="known operator failure")
def test_xfail():
    pytest.fail("expected operator failure")
"""


@pytest.fixture
def integration_session(tmp_path):
    # Use the real conftest, including its plugin and fixture registration.
    shutil.copyfile(_INTEGRATION_DIR / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "torch_fl.py").write_text(_TORCH_FL_STUB)
    (tmp_path / "test_cases.py").write_text(_CASES)

    def run(*selection, state="ready"):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *selection],
            cwd=tmp_path,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(map(str, (_REPO_ROOT, _INTEGRATION_DIR))),
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "TEST_FLAGOS_STATE": state,
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        events = tmp_path / "device-events.txt"
        return result, events.read_text().splitlines() if events.exists() else []

    return run


@pytest.mark.parametrize(
    "selection, exit_code, summary",
    [
        (("-m", "unmatched"), pytest.ExitCode.NO_TESTS_COLLECTED, "5 deselected"),
        (("--collect-only",), pytest.ExitCode.OK, "5 tests collected"),
        (("-k", "marked"), pytest.ExitCode.OK, "1 skipped"),
        (("-k", "xfail_without"), pytest.ExitCode.OK, "1 xfailed"),
    ],
)
def test_unexecuted_cases_do_not_import_the_runtime(
    integration_session, selection, exit_code, summary
):
    result, events = integration_session(*selection, state="broken-import")

    assert result.returncode == exit_code, result.stdout + result.stderr
    assert summary in result.stdout
    assert events == []


def test_runnable_cases_initialize_once_before_the_first_test(integration_session):
    result, events = integration_session("-k", "first or second")

    assert result.returncode == pytest.ExitCode.OK, result.stdout + result.stderr
    assert "2 passed" in result.stdout
    assert events == ["import", "check", "init"]


def test_built_wheel_loads_before_test_modules_import_torch(
    integration_session, tmp_path
):
    package = tmp_path / "torch_fl"
    package.mkdir()
    (tmp_path / "torch_fl.py").rename(package / "__init__.py")
    (package / "_C.py").touch()
    (tmp_path / "torch.py").write_text(
        "from pathlib import Path\n"
        'assert Path("device-events.txt").read_text() == "import\\n"\n'
    )
    cases = tmp_path / "test_cases.py"
    cases.write_text("import torch\n" + _CASES)

    result, events = integration_session("-k", "marked")

    assert result.returncode == pytest.ExitCode.OK, result.stdout + result.stderr
    assert "1 skipped" in result.stdout
    assert events == ["import"]


@pytest.mark.parametrize(
    "state, message, events",
    [
        (
            "unavailable",
            "flagos device is not available for flagos:0",
            ["import", "check"],
        ),
        ("broken-import", "ImportError: backend extension is missing", ["import"]),
        (
            "broken-init",
            "RuntimeError: driver initialization failed",
            ["import", "check", "init"],
        ),
    ],
)
def test_device_setup_aborts_even_when_the_first_case_is_xfailed(
    integration_session, state, message, events
):
    result, actual_events = integration_session(
        "test_cases.py::test_xfail", state=state
    )

    assert result.returncode == pytest.ExitCode.USAGE_ERROR, (
        result.stdout + result.stderr
    )
    assert message in result.stdout + result.stderr
    assert "xfailed" not in result.stdout
    assert actual_events == events
