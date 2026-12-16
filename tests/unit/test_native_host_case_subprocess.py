# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy
import sys
from types import ModuleType

import pytest


CASES = """\
from pathlib import Path
import subprocess
import sys
import time
import torch

def exits_with_helper():
    assert torch.strict
    subprocess.Popen([sys.executable, __file__])

def wait_for_release():
    release = Path(__file__).with_suffix('.release')
    end = time.monotonic() + 10
    while not release.exists() and time.monotonic() < end:
        time.sleep(0.05)

def blocked_case():
    assert torch.strict
    print('before the wait')
    time.sleep(60)

def falls_back():
    print('[flagos cpu_fallback]', file=sys.stderr)

if __name__ == '__main__':
    wait_for_release()
"""


@pytest.fixture
def native_case(monkeypatch, tmp_path):
    source = Path(__file__).resolve().parents[1] / "integration/common/_native_host.py"
    package = tmp_path / "torch_fl"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text(
        "from types import SimpleNamespace\n"
        "native_host = SimpleNamespace(_model_runtime=lambda: object())\n"
        "_build_config = SimpleNamespace(NATIVE_HOSTS=True)\n"
    )
    (tmp_path / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "strict = False\n"
        "def strict_host_routes(value):\n"
        "    global strict\n"
        "    strict = value\n"
        "ops = SimpleNamespace(flagos=SimpleNamespace(strict_host_routes=strict_host_routes))\n"
    )
    fake = ModuleType("torch_fl")
    fake.__file__ = str(init)
    monkeypatch.setitem(sys.modules, "torch_fl", fake)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.delenv("RUNNER_TEMP", raising=False)
    run_case = runpy.run_path(str(source))["run_native_host_case"]
    run_case.__globals__["_CASE_TIMEOUT_SECONDS"] = 1.5
    test_cases = tmp_path / "cases.py"
    test_cases.write_text(CASES)
    return run_case, runpy.run_path(str(test_cases)), test_cases.with_suffix(".release")


def test_native_host_subprocess_waits_for_the_case_only(native_case):
    run_case, cases, release = native_case
    try:
        run_case(cases["exits_with_helper"], None)
    finally:
        release.touch()


def test_native_host_subprocess_timeout_preserves_the_traceback(native_case):
    run_case, cases, _ = native_case
    with pytest.raises(
        AssertionError, match="Native Host case blocked_case exceeded 1.5s"
    ) as info:
        run_case(cases["blocked_case"], None)
    assert "before the wait" in str(info.value)
    assert "in blocked_case" in str(info.value)


def test_native_host_subprocess_rejects_a_cpu_fallback(native_case):
    run_case, cases, _ = native_case
    with pytest.raises(AssertionError, match=r"\[flagos cpu_fallback\]"):
        run_case(cases["falls_back"], None)
