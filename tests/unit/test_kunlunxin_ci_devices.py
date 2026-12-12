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
SECOND_ALTERNATE = "0000:1c:00.0"
THIRD_ALTERNATE = "0000:84:00.0"
INVENTORY = [DEFAULT, ALTERNATE, SECOND_ALTERNATE, THIRD_ALTERNATE]


@pytest.fixture
def calls(monkeypatch):
    probes = []

    def probe(binary, arguments, env):
        probes.append((arguments, env))
        if arguments == ["--list"]:
            mask = env.get("XPU_VISIBLE_DEVICES")
            devices = (
                [INVENTORY[int(index)] for index in mask.split(",")]
                if mask
                else INVENTORY
            )
            if env.get("BAD_PAIR") and mask:
                devices.reverse()
            return "\n".join(f"XPU PCI {device}" for device in devices)
        if arguments[0] in env.get("UNHEALTHY", "").split(","):
            raise check.DeviceOperationError("native operation timed out")
        if env.get("BAD_MAPPING") and arguments[0] == ALTERNATE:
            raise RuntimeError("XRE visibility does not match")
        return ""

    monkeypatch.setattr(check, "run_probe", probe)
    return probes


def test_healthy_default_keeps_all_devices(calls):
    assert check.select_devices("probe", {}) == ""
    assert calls == [(["--list"], {}), ([DEFAULT, "4"], {})]


def test_unhealthy_default_uses_a_pci_verified_pair(calls):
    env = {"UNHEALTHY": DEFAULT}
    assert check.select_devices("probe", env) == "1,2"
    assert calls[-3:] == [
        ([ALTERNATE, "1"], {**env, "XPU_VISIBLE_DEVICES": "1"}),
        ([SECOND_ALTERNATE, "1"], {**env, "XPU_VISIBLE_DEVICES": "2"}),
        (["--list"], {**env, "XPU_VISIBLE_DEVICES": "1,2"}),
    ]
    assert "XPU_VISIBLE_DEVICES" not in env


def test_unhealthy_first_alternate_tries_the_next_card(calls):
    env = {"UNHEALTHY": f"{DEFAULT},{ALTERNATE}"}
    assert check.select_devices("probe", env) == "2,3"
    assert calls[-3:] == [
        ([SECOND_ALTERNATE, "1"], {**env, "XPU_VISIBLE_DEVICES": "2"}),
        ([THIRD_ALTERNATE, "1"], {**env, "XPU_VISIBLE_DEVICES": "3"}),
        (["--list"], {**env, "XPU_VISIBLE_DEVICES": "2,3"}),
    ]


@pytest.mark.parametrize("visibility", check.VISIBILITY_VARIABLES)
def test_explicit_visibility_is_respected(calls, visibility):
    with pytest.raises(RuntimeError, match="configured XPU visibility"):
        check.select_devices("probe", {"UNHEALTHY": DEFAULT, visibility: "0,1"})
    assert len(calls) == 2


def test_alternate_with_unexpected_visibility_fails(calls):
    with pytest.raises(RuntimeError, match="XRE visibility does not match"):
        check.select_devices("probe", {"UNHEALTHY": DEFAULT, "BAD_MAPPING": "1"})
    assert len(calls) == 3


def test_pair_with_reordered_visibility_fails(calls):
    with pytest.raises(
        RuntimeError, match="XRE visibility does not match the verified pair"
    ):
        check.select_devices("probe", {"UNHEALTHY": DEFAULT, "BAD_PAIR": "1"})


def test_insufficient_health_for_rng_coverage_fails(calls):
    env = {"UNHEALTHY": f"{DEFAULT},{ALTERNATE},{SECOND_ALTERNATE}"}
    with pytest.raises(RuntimeError, match="fewer than two healthy Kunlunxin devices"):
        check.select_devices("probe", env)


def test_runner_with_only_one_visible_device_fails(calls):
    with pytest.raises(RuntimeError, match="needs two visible XPUs"):
        check.select_devices("probe", {"XPU_VISIBLE_DEVICES": "0"})


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("XPU stream wait started", "xpu_wait"),
        ("XPU FP16 matmul started", "FP16 matmul"),
    ],
)
def test_native_operation_timeout_qualifies_for_replacement(monkeypatch, stage, error):
    monkeypatch.setattr(check, "PROBE_TIMEOUT", 0.5)
    command = "import time; print({!r}, flush=True); time.sleep(60)"
    with pytest.raises(check.DeviceOperationError, match=f"{error} timed out"):
        check.run_probe(sys.executable, ["-c", command.format(stage)], None)


@pytest.mark.parametrize("stage", ["before XRE startup", "XPU FP16 matmul completed"])
def test_timeout_outside_a_native_operation_fails(monkeypatch, stage):
    monkeypatch.setattr(check, "PROBE_TIMEOUT", 0.5)
    command = f"import time; print({stage!r}, flush=True); time.sleep(60)"
    with pytest.raises(RuntimeError, match="XRE probe timed out") as exc:
        check.run_probe(sys.executable, ["-c", command], None)
    assert not isinstance(exc.value, check.DeviceOperationError)
