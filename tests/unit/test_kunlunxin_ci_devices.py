# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pytest


root = Path(__file__).resolve().parents[2]
spec = spec_from_file_location(
    "check_kunlunxin_devices", root / ".github/scripts/check_kunlunxin_devices.py"
)
check = module_from_spec(spec)
spec.loader.exec_module(check)

DEFAULT = "0000:03:00.0"
ALTERNATE = "0000:16:00.0"


@pytest.fixture
def calls(monkeypatch):
    probes = []

    def probe(binary, arguments, env):
        probes.append((arguments, env))
        if arguments == ["--list"]:
            return f"XPU PCI {DEFAULT}\nXPU PCI {ALTERNATE}\n"
        if env.get("UNHEALTHY") == arguments[0]:
            raise check.StreamWaitError("xpu_wait timed out")
        if env.get("BAD_MAPPING") and arguments[0] == ALTERNATE:
            raise RuntimeError("XRE visibility does not match")
        return ""

    monkeypatch.setattr(check, "run_probe", probe)
    return probes


def test_healthy_default_keeps_all_devices(calls):
    assert check.select_device("probe", {}) == ""
    assert calls == [(["--list"], {}), ([DEFAULT, "2"], {})]


def test_unhealthy_default_uses_a_pci_verified_alternate(calls):
    env = {"UNHEALTHY": DEFAULT}
    assert check.select_device("probe", env) == "1"
    assert calls[-1] == ([ALTERNATE, "1"], {**env, "XPU_VISIBLE_DEVICES": "1"})
    assert "XPU_VISIBLE_DEVICES" not in env


@pytest.mark.parametrize("visibility", check.VISIBILITY_VARIABLES)
def test_explicit_visibility_is_respected(calls, visibility):
    with pytest.raises(RuntimeError, match="configured XPU visibility"):
        check.select_device("probe", {"UNHEALTHY": DEFAULT, visibility: "0,1"})
    assert len(calls) == 2


def test_alternate_with_unexpected_visibility_fails(calls):
    with pytest.raises(RuntimeError, match="XRE visibility does not match"):
        check.select_device("probe", {"UNHEALTHY": DEFAULT, "BAD_MAPPING": "1"})
    assert len(calls) == 3


def test_unhealthy_inventory_fails(monkeypatch):
    def probe(binary, arguments, env):
        if arguments == ["--list"]:
            return f"XPU PCI {DEFAULT}\nXPU PCI {ALTERNATE}\n"
        raise check.StreamWaitError("xpu_wait timed out")

    monkeypatch.setattr(check, "run_probe", probe)
    with pytest.raises(RuntimeError, match="no healthy Kunlunxin device"):
        check.select_device("probe", {})


def test_only_native_wait_timeout_qualifies_for_replacement(monkeypatch):
    monkeypatch.setattr(check, "PROBE_TIMEOUT", 0.5)
    command = "import time; print({!r}, flush=True); time.sleep(60)"
    with pytest.raises(check.StreamWaitError, match="xpu_wait timed out"):
        check.run_probe(
            sys.executable, ["-c", command.format("XPU stream wait started")], None
        )
    with pytest.raises(RuntimeError, match="XRE probe timed out") as exc:
        check.run_probe(
            sys.executable, ["-c", command.format("before XRE startup")], None
        )
    assert not isinstance(exc.value, check.StreamWaitError)
