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

"""Tests for the data-driven integration test runner."""

import ctypes
import importlib.util
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, closing
from pathlib import Path

import pytest


_RUNNER_PATH = (
    Path(__file__).resolve().parents[2] / ".github/scripts/run_integration_tests.py"
)
_SPEC = importlib.util.spec_from_file_location("run_integration_tests", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)


@pytest.mark.parametrize("mismatch", [None, "source_sha", "run_id"])
def test_plan_identity_with_different_checkout_owner(tmp_path, mismatch):
    source = tmp_path / "source"
    script = source / ".github/scripts/run_integration_tests.py"
    script.parent.mkdir(parents=True)
    script.write_bytes(_RUNNER_PATH.read_bytes())
    global_config = tmp_path / "gitconfig"
    global_config.write_text("")
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": str(global_config),
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    environment.pop("GIT_TEST_ASSUME_DIFFERENT_OWNER", None)
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Test checkout",
        ],
    ):
        subprocess.run(
            ["git", "-C", str(source), *args],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
    git_head = ["git", "-C", str(source), "rev-parse", "HEAD"]
    sha = subprocess.check_output(git_head, env=environment, text=True).strip()
    context = {"source_sha": sha, "run_id": "42"}
    if mismatch:
        context[mismatch] = "different"
    workdir = tmp_path / "work"
    workdir.mkdir()
    reports = tmp_path / "reports"
    environment.update(
        GIT_TEST_ASSUME_DIFFERENT_OWNER="1",
        CI_PLAN_CONTEXT=json.dumps(context),
        GITHUB_RUN_ID="42",
        GITHUB_RUN_ATTEMPT="1",
        REPORT_PLATFORM="nvidia",
        INTEGRATION_TESTS=json.dumps(
            [{"name": "probe", "command": "printf checked > executed"}]
        ),
        INTEGRATION_ENVIRONMENT="{}",
        INTEGRATION_WORKDIR=str(workdir),
        FLAGCICD_REPORT_DIR=str(reports),
    )
    rejected = subprocess.run(
        git_head, env=environment, capture_output=True, text=True, timeout=15
    )
    assert rejected.returncode == 128
    assert "dubious ownership" in rejected.stderr

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=workdir,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if mismatch:
        assert result.returncode != 0
        assert "execution source or run differs from the plan" in result.stderr
        assert not (workdir / "executed").exists()
        assert not reports.exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert (workdir / "executed").read_text() == "checked"
        report = json.loads((reports / "groups.json").read_text())
        assert report["context"] == context
        assert report["groups"][0]["status"] == "passed"

    # The exception must not persist beyond the runner's single Git invocation.
    assert global_config.read_text() == ""
    rejected = subprocess.run(
        git_head, env=environment, capture_output=True, text=True, timeout=15
    )
    assert rejected.returncode == 128
    assert "dubious ownership" in rejected.stderr


def test_per_test_environment_is_expanded_and_scoped(monkeypatch, tmp_path):
    tests = [
        {
            "name": "profiled",
            "environment": {"LD_PRELOAD": "${ASCEND_MSPTI_PRELOAD}"},
            "command": (
                "printf '%s' \"${LD_PRELOAD-<unset>}\" > profiled.txt; "
                "printf '%s' \"$SHARED\" > shared.txt"
            ),
        },
        {
            "name": "ordinary",
            "command": "printf '%s' \"${LD_PRELOAD-<unset>}\" > ordinary.txt",
        },
    ]
    monkeypatch.setenv("INTEGRATION_TESTS", json.dumps(tests))
    monkeypatch.setenv("INTEGRATION_ENVIRONMENT", json.dumps({"SHARED": "value"}))
    monkeypatch.setenv("INTEGRATION_WORKDIR", str(tmp_path))
    monkeypatch.setenv("ASCEND_MSPTI_PRELOAD", "/opt/cann/libmspti.so:/opt/base.so")
    monkeypatch.delenv("LD_PRELOAD", raising=False)

    class Args:
        validate_only = False
        allow_empty = False

    monkeypatch.setattr(_RUNNER, "parse_args", lambda: Args())

    assert _RUNNER.main() == 0
    assert (tmp_path / "profiled.txt").read_text() == (
        "/opt/cann/libmspti.so:/opt/base.so"
    )
    assert (tmp_path / "ordinary.txt").read_text() == "<unset>"
    assert (tmp_path / "shared.txt").read_text() == "value"


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ([], "must be an object"),
        ({"NOT-VALID": "value"}, "invalid environment variable name"),
        ({"VALID": "line one\nline two"}, "must be a single-line string"),
    ],
)
def test_per_test_environment_validation(monkeypatch, environment, message):
    tests = [{"name": "test", "command": "true", "environment": environment}]
    monkeypatch.setenv("INTEGRATION_TESTS", json.dumps(tests))
    monkeypatch.setenv("INTEGRATION_ENVIRONMENT", "{}")

    with pytest.raises(SystemExit, match=message):
        _RUNNER.load_configuration(allow_empty=False)


def _run_main(monkeypatch, tmp_path, tests):
    monkeypatch.setenv("INTEGRATION_TESTS", json.dumps(tests))
    monkeypatch.setenv("INTEGRATION_ENVIRONMENT", "{}")
    monkeypatch.setenv("INTEGRATION_WORKDIR", str(tmp_path))

    class Args:
        validate_only = False
        allow_empty = False

    monkeypatch.setattr(_RUNNER, "parse_args", lambda: Args())
    return _RUNNER.main()


def test_cache_only_group_environment_preserves_device_visibility(
    monkeypatch, tmp_path
):
    reports = tmp_path / "reports"
    cache = tmp_path / "triton"
    monkeypatch.setenv("FLAGCICD_REPORT_DIR", str(reports))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,5")
    monkeypatch.delenv("CI_PLAN_CONTEXT", raising=False)

    def run_groups(records, environment, run_group, workdir=None):
        run_group(0, extra_environment={"TRITON_CACHE_DIR": str(cache)})

    monkeypatch.setattr(_RUNNER, "run_groups", run_groups)
    command = 'printf "%s" "$TRITON_CACHE_DIR|$HIP_VISIBLE_DEVICES" > environment.txt'
    assert (
        _run_main(monkeypatch, tmp_path, [{"name": "startup", "command": command}]) == 0
    )
    assert (tmp_path / "environment.txt").read_text() == f"{cache}|2,5"
    (record,) = json.loads((reports / "groups.json").read_text())["groups"]
    assert record["status"] == "passed"
    assert "hip_visible_devices" not in record


def test_unset_variable_is_named_instead_of_bash_unbound(monkeypatch, tmp_path):
    """A group whose command expands an unset variable says so, and stops.

    thead's Qwen3 groups run ``--model "$MODEL_PATH"`` while its
    integration_environment is empty. Under ``set -u`` that used to surface as
    ``bash: line 2: MODEL_PATH: unbound variable`` with no mention of the group
    or the configuration, which reads as a test failure.
    """
    tests = [
        {
            "name": "Run inference tests",
            "command": ('printf "$MODEL_PATH" > model.txt && touch should_not_run'),
        }
    ]
    monkeypatch.delenv("MODEL_PATH", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, tmp_path, tests)

    assert exit_info.value.code != 0
    assert not (tmp_path / "model.txt").exists()
    assert not (tmp_path / "should_not_run").exists()


def test_unset_variable_detection_ignores_supplied_and_builtin_parameters():
    assert _RUNNER._unset_variables(
        'python -m pytest x.py --model "$MODEL_PATH" -v', {}
    ) == ["MODEL_PATH"]
    assert _RUNNER._unset_variables(
        'cd "$GITHUB_WORKSPACE" && python ${HOME}/a.py $$ $?',
        {"GITHUB_WORKSPACE": "/w"},
    ) == ["HOME"]


CLEAN_SUMMARY_COMMAND = "printf '2 passed in 0.01s\\n'; kill -SEGV $$"
BANNERED_CLEAN_SUMMARY_COMMAND = (
    "printf '===== 2 passed, 1 skipped in 0.01s =====\\n'; kill -SEGV $$"
)
OPT_IN = {"INTEGRATION_ALLOW_TEARDOWN_CRASH": "1"}


def test_summary_line_is_recognised_with_a_banner_and_without_one():
    assert _RUNNER.clean_summary("2 passed in 0.01s") == "2 passed in 0.01s"
    assert (
        _RUNNER.clean_summary("===== 2 passed, 1 skipped in 0.01s =====")
        == "2 passed, 1 skipped in 0.01s"
    )
    assert _RUNNER.clean_summary("2 passed, 1 xfailed in 0.01s") is None


def test_missing_mpirun_is_caught_before_the_group_starts(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    tests = [
        {"name": "mpi", "command": "mpirun -np 2 python -m pytest"},
        {"name": "next", "command": "touch should_not_run"},
    ]

    with pytest.raises(SystemExit, match="mpirun is required"):
        _run_main(monkeypatch, tmp_path, tests)

    assert not (tmp_path / "should_not_run").exists()


def test_teardown_crash_after_clean_summary_is_tolerated_when_opted_in(
    monkeypatch, tmp_path
):
    """A fatal signal after pytest's clean summary passes with the opt-in.

    Mirrors the Ascend profiler group: the suite reports green, then a vendor
    destructor faults during interpreter teardown.
    """
    tests = [
        {
            "name": "teardown-crash",
            "command": CLEAN_SUMMARY_COMMAND,
            "environment": dict(OPT_IN),
        }
    ]
    assert _run_main(monkeypatch, tmp_path, tests) == 0


def test_teardown_crash_after_a_bannered_summary_is_tolerated(monkeypatch, tmp_path):
    tests = [
        {
            "name": "bannered-teardown-crash",
            "command": BANNERED_CLEAN_SUMMARY_COMMAND,
            "environment": dict(OPT_IN),
        }
    ]
    assert _run_main(monkeypatch, tmp_path, tests) == 0


def test_teardown_crash_without_opt_in_still_fails(monkeypatch, tmp_path):
    tests = [{"name": "teardown-crash", "command": CLEAN_SUMMARY_COMMAND}]
    with pytest.raises(SystemExit) as error:
        _run_main(monkeypatch, tmp_path, tests)
    assert error.value.code == -signal.SIGSEGV


def test_ordinary_failure_stops_the_run(monkeypatch, tmp_path):
    tests = [
        {"name": "first", "command": "exit 5"},
        {"name": "second", "command": "touch should_not_run"},
    ]

    with pytest.raises(SystemExit) as error:
        _run_main(monkeypatch, tmp_path, tests)

    assert error.value.code == 5
    assert not (tmp_path / "should_not_run").exists()


def _hygon_job(tmp_path, ordinary, build, build_timeout="10"):
    groups = [
        ("flaggems_python_override", "touch anchor"),
        ("ordinary", ordinary),
        ("native_host_build", build),
        ("consumer", "test -e ordinary.done && test -e verified && touch consumed"),
    ]
    tests = [
        {"name": group, "group_id": group, "command": command}
        for group, command in groups
    ]
    tests[2]["environment"] = {"FLAGCICD_CASE_TIMEOUT": build_timeout}
    return subprocess.Popen(
        [sys.executable, str(_RUNNER_PATH)],
        cwd=tmp_path,
        env={
            **os.environ,
            "CI_PLAN_CONTEXT": "",
            "INTEGRATION_TESTS": json.dumps(tests),
            "INTEGRATION_ENVIRONMENT": "{}",
            "INTEGRATION_WORKDIR": str(tmp_path),
            "FLAGCICD_REPORT_DIR": str(tmp_path / "reports"),
            "REPORT_PLATFORM": "hygon",
            "FLAGCICD_HYGON_FLAGGEMS_WORKERS": "1",
            "FLAGCICD_HYGON_OVERLAP_NATIVE_HOST": "1",
            "FLAGCICD_CASE_TIMEOUT": "10",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _groups(tmp_path):
    return json.loads((tmp_path / "reports/groups.json").read_text())["groups"]


def test_hygon_overlaps_one_build_and_joins_at_the_wheel_consumer(tmp_path):
    with _hygon_job(
        tmp_path,
        "test -e anchor && touch ordinary.started && "
        "until test -s builds; do sleep .02; done && touch ordinary.done",
        'test -e anchor && echo "$FLAGCICD_GROUP_ID" >> builds && '
        "until test -e ordinary.started; do sleep .02; done && touch verified",
    ) as job:
        output, _ = job.communicate(timeout=15)
    assert job.returncode == 0, output
    assert (tmp_path / "builds").read_text().splitlines() == ["native_host_build"]
    assert (tmp_path / "consumed").is_file()
    anchor, ordinary, build, consumer = _groups(tmp_path)
    assert [g["group_id"] for g in (anchor, ordinary, build, consumer)] == [
        "flaggems_python_override",
        "ordinary",
        "native_host_build",
        "consumer",
    ]
    assert all(g["status"] == "passed" for g in (anchor, ordinary, build, consumer))
    assert anchor["finished_at"] <= min(ordinary["started_at"], build["started_at"])
    assert max(ordinary["started_at"], build["started_at"]) < min(
        ordinary["finished_at"], build["finished_at"]
    )
    assert max(ordinary["finished_at"], build["finished_at"]) <= consumer["started_at"]


@pytest.mark.parametrize(
    ("fails", "timeout"),
    [("ordinary", False), ("native_host_build", False), ("native_host_build", True)],
)
@pytest.mark.skipif(sys.platform != "linux", reason="requires the Linux subreaper")
def test_hygon_failure_reaps_concurrent_group_and_keeps_original_exit(
    tmp_path, fails, timeout
):
    # This child leaves its session and closes the output pipe before sleeping.
    waiting = """setsid bash -c 'echo $$ > peer.pid; exec sleep 45' >/dev/null 2>&1 &"""
    failure = "until test -s peer.pid; do sleep .02; done; exit 9"
    if timeout:
        failure = "exec >/dev/null 2>&1; exec sleep 45"
    ordinary, build = (failure, waiting) if fails == "ordinary" else (waiting, failure)
    with _hygon_job(tmp_path, ordinary, build, "2" if timeout else "10") as job:
        output, _ = job.communicate(timeout=15)
    expected = 124 if timeout else 9
    assert job.returncode == expected, output
    groups = {g["group_id"]: g for g in _groups(tmp_path)}
    assert groups[fails]["status"] == "failed"
    assert groups[fails]["returncode"] == expected
    peer = "ordinary" if fails == "native_host_build" else "native_host_build"
    assert groups[peer]["status"] == "cancelled"
    assert groups["consumer"]["status"] == "not_run"
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "peer.pid").read_text()), 0)


@pytest.mark.skipif(sys.platform != "linux", reason="requires the Linux subreaper")
def test_hygon_cancel_reaps_both_running_groups(tmp_path):
    with _hygon_job(
        tmp_path,
        "echo $$ > ordinary.pid; exec sleep 45",
        "echo $$ > build.pid; exec sleep 45",
    ) as job:
        deadline = time.monotonic() + 6
        while not all(
            (tmp_path / name).exists() for name in ("ordinary.pid", "build.pid")
        ):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        job.terminate()
        output, _ = job.communicate(timeout=5)
    assert job.returncode != 0, output
    assert [g["status"] for g in _groups(tmp_path)] == [
        "passed",
        "cancelled",
        "cancelled",
        "not_run",
    ]
    for name in ("ordinary.pid", "build.pid"):
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / name).read_text()), 0)


@pytest.mark.parametrize(
    ("platform", "enabled", "ids"),
    [
        ("hygon", "0", ["flaggems_python_override", "ordinary", "native_host_build"]),
        ("nvidia", "1", ["flaggems_python_override", "ordinary", "native_host_build"]),
        ("hygon", "1", ["ordinary", "native_host_build"]),
        ("hygon", "1", ["flaggems_python_override", "ordinary"]),
        ("hygon", "1", ["native_host_build", "ordinary", "flaggems_python_override"]),
        ("hygon", "1", ["flaggems_python_override", "native_host_build"]),
    ],
)
def test_integration_runner_preserves_serial_plans(platform, enabled, ids):
    seen = []
    _RUNNER.run_groups(
        [{"group_id": group} for group in ids],
        {"REPORT_PLATFORM": platform, "FLAGCICD_HYGON_OVERLAP_NATIVE_HOST": enabled},
        seen.append,
    )
    assert seen == list(range(len(ids)))


@pytest.mark.parametrize(
    ("device_count", "allocation_error"),
    [(1, 0), (16, 0), (16, 2)],
)
def test_thead_runner_probes_the_required_devices(
    monkeypatch, capsys, device_count, allocation_error
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_thead_integration_groups")
    selected = []
    released = []

    class Runtime:
        def cudaGetDeviceCount(self, output):
            ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = device_count
            return 0

        def cudaDeviceGetPCIBusId(self, output, length, device):
            output.value = f"0000:0{device + 5}:00.0".encode()
            return 0

        def cudaSetDevice(self, device):
            selected.append(device)
            return 0

        def cudaMalloc(self, output, size):
            assert size.value == 2 * 1024 * 1024
            if selected[-1] == 1 and allocation_error:
                return allocation_error
            ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = selected[-1] + 1
            return 0

        def cudaFree(self, pointer):
            released.append(pointer.value)
            return 0

    monkeypatch.setattr(scheduler, "_ppu_runtime", Runtime)
    if device_count == 1:
        with pytest.raises(RuntimeError, match="needs 2 visible devices"):
            scheduler._probe_runner_devices(2)
        assert selected == released == []
        return
    report = scheduler._probe_runner_devices(2)
    assert report["count"] == device_count
    assert report["buses"] == ["0000:05:00.0", "0000:06:00.0"]
    assert selected == [0, 1]
    if allocation_error:
        assert report["failures"] == [None, ("cudaMalloc", allocation_error)]
        assert released == [1]
    else:
        assert report["failures"] == [None, None]
        assert released == [1, 2]
        assert (
            "Allocation and free succeeded on T-Head device 1"
            in capsys.readouterr().out
        )


@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("healthy", None),
        ("recovered", None),
        ("other_error", "cudaMalloc returned 2"),
        ("explicit_mask", "cudaMalloc returned 46"),
        ("ignored_mask", "did not apply CUDA_VISIBLE_DEVICES=2"),
        ("ignored_count", "did not apply CUDA_VISIBLE_DEVICES=2"),
        ("all_unavailable", "fewer than two usable devices"),
        ("pair_failed", "Could not verify T-Head devices"),
    ],
)
def test_thead_runner_recovery_verifies_the_replacement_pair(
    monkeypatch, tmp_path, capsys, scenario, error
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_thead_integration_groups")
    buses = ["0000:05:00.0", "0000:06:00.0", "0000:07:00.0", "0000:08:00.0"]
    environment_file = tmp_path / "github-env"
    environment = {"GITHUB_ENV": str(environment_file)}
    mask_variable = scheduler.DEVICE_MASK
    if scenario == "explicit_mask":
        environment[mask_variable] = "0,1"
    calls = []

    def probe(output, env, required):
        mask = env.get(mask_variable)
        calls.append((mask, required))
        if required == 0:
            return {"count": len(buses), "buses": buses, "failures": []}
        if mask in (None, "0,1"):
            failure = ("cudaMalloc", 2 if scenario == "other_error" else 46)
            return {
                "count": len(buses),
                "buses": buses[:2],
                "failures": [None, None if scenario == "healthy" else failure],
            }
        if mask == "2":
            bus = buses[0] if scenario == "ignored_mask" else buses[2]
            count = len(buses) if scenario == "ignored_count" else 1
            return {"count": count, "buses": [bus], "failures": [("cudaMalloc", 46)]}
        if mask == "3":
            failure = ("cudaSetDevice", 46) if scenario == "all_unavailable" else None
            return {"count": 1, "buses": [buses[3]], "failures": [failure]}
        assert mask == "0,3"
        return {
            "count": 2,
            "buses": [buses[0], buses[3]],
            "failures": [
                None,
                ("cudaMalloc", 46) if scenario == "pair_failed" else None,
            ],
        }

    monkeypatch.setattr(scheduler, "_runner_probe", probe)
    if error:
        with pytest.raises(RuntimeError, match=error):
            scheduler._check_runner_devices(tmp_path / "devices.json", environment)
    else:
        scheduler._check_runner_devices(tmp_path / "devices.json", environment)
    if scenario == "recovered":
        assert calls == [(None, 2), (None, 0), ("2", 1), ("3", 1), ("0,3", 2)]
        assert environment_file.read_text() == f"{mask_variable}=0,3\n"
        assert (
            f"device 1 ({buses[1]}): cudaMalloc returned 46" in capsys.readouterr().out
        )
    else:
        assert not environment_file.exists()


@pytest.mark.parametrize("variant", ["isolated", "ignored", "aliased", "existing"])
def test_thead_masks_match_the_sdk_devices(monkeypatch, variant):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_thead_integration_groups")
    mask = scheduler.DEVICE_MASK
    buses = ["0000:05:00.0", "0000:06:00.0", "0000:15:00.0"]
    calls = []

    def probe(command, *, env, text, timeout):
        assert command[-1] == scheduler.__file__ and text and timeout > 0
        visibility = env.get(mask)
        calls.append(visibility)
        if variant == "aliased":
            return json.dumps([buses[0], buses[1], buses[0]])
        if visibility is None or variant == "ignored":
            return json.dumps(buses)
        return json.dumps([buses[int(device)] for device in visibility.split(",")])

    monkeypatch.setattr(scheduler.subprocess, "check_output", probe)
    environment = {mask: "0,2"} if variant == "existing" else {}
    actual = scheduler.verified_masks(environment)
    if variant == "isolated":
        assert actual == ("0,1", "2")
        assert calls == [None, "0,1", "2"]
    else:
        assert actual is None
        if variant == "existing":
            assert not calls


@pytest.mark.parametrize("parallel", [False, True])
def test_thead_runner_keeps_all_groups_with_verified_masks(
    monkeypatch, tmp_path, parallel
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_thead_integration_groups")
    monkeypatch.setattr(
        scheduler, "verified_masks", lambda _: ("0,1", "2") if parallel else None
    )
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "installed-wheel-tests").touch()
    tests = [
        {"name": group, "command": group, "group_id": group}
        for group in scheduler.GROUPS
    ]
    reports = tmp_path / "reports"
    monkeypatch.setenv("INTEGRATION_TESTS", json.dumps(tests))
    monkeypatch.setenv("INTEGRATION_ENVIRONMENT", "{}")
    monkeypatch.setenv("INTEGRATION_WORKDIR", str(workdir))
    monkeypatch.setenv("FLAGCICD_REPORT_DIR", str(reports))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("REPORT_PLATFORM", "thead")
    monkeypatch.setenv("FLAGCICD_NATIVE_HOST_DEFAULT", "1")
    monkeypatch.setenv("FLAGCICD_THEAD_OVERLAP_PROFILER", "1")
    both_running = threading.Barrier(2)
    invocations = []
    precompile_paths = []

    def run(command, env, cwd, cancel):
        if "precompile_thead_profiler.py" in command:
            assert env["FLAGCICD_CASE_TIMEOUT"] == "960"
            if parallel:
                assert env[scheduler.DEVICE_MASK] == "2"
            precompile_paths.append(env["TRITON_CACHE_DIR"])
            # A timeout must still run the profiler and report its own result.
            return 124, ""
        invocations.append(command)
        if command == scheduler.PROFILER:
            assert (Path(cwd) / "installed-wheel-tests").is_file()
            assert precompile_paths == [env["TRITON_CACHE_DIR"]]
            if parallel:
                assert Path(cwd) != workdir
                assert env["TRITON_CACHE_DIR"] == str(
                    Path(cwd).parent / "runtime/triton"
                )
                both_running.wait(5)
            else:
                assert Path(cwd) == workdir
        elif parallel and command == "portable_top_level_contracts":
            assert Path(cwd) == workdir
            both_running.wait(5)
        return 0, ""

    monkeypatch.setattr(_RUNNER, "run_command", run)
    monkeypatch.setattr(sys, "argv", [_RUNNER_PATH.name])
    assert _RUNNER.main() == 0
    assert sorted(invocations) == sorted(scheduler.GROUPS)
    groups = json.loads((reports / "groups.json").read_text())["groups"]
    assert [row["group_id"] for row in groups] == list(scheduler.GROUPS)
    assert {row["status"] for row in groups} == {"passed"}
    startup = (*scheduler.STARTUP, scheduler.WHEEL_RECEIPT)
    if parallel:
        assert invocations[: len(startup)] == list(startup)
        expected_masks = dict.fromkeys(scheduler.GROUPS, "0,1")
        expected_masks.update(dict.fromkeys(startup))
        expected_masks[scheduler.PROFILER] = "2"
        assert {
            row["group_id"]: row.get("cuda_visible_devices") for row in groups
        } == expected_masks
    else:
        assert invocations == list(scheduler.GROUPS)
        assert all("cuda_visible_devices" not in row for row in groups)


def test_thead_profiler_failure_cancels_the_regression_process(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_thead_integration_groups")
    monkeypatch.setattr(scheduler, "verified_masks", lambda _: ("0,1", "2"))
    records = [{"group_id": group, "environment": {}} for group in scheduler.GROUPS]
    workdir = tmp_path / "work"
    workdir.mkdir()
    both_running = threading.Barrier(2)

    def precompile(*_):
        return 0, ""

    def run_group(index, cancel=None, **_):
        group = scheduler.GROUPS[index]
        if group in (*scheduler.STARTUP, scheduler.WHEEL_RECEIPT):
            return
        both_running.wait(5)
        if group == scheduler.PROFILER:
            raise SystemExit(13)
        assert cancel.wait(5)
        raise scheduler.CancelledError()

    with pytest.raises(SystemExit) as error:
        scheduler.run_thead_groups(
            records,
            {
                "FLAGCICD_REPORT_DIR": str(tmp_path),
                "FLAGCICD_THEAD_OVERLAP_PROFILER": "1",
            },
            workdir,
            run_group,
            precompile,
        )
    assert error.value.code == 13


@pytest.mark.parametrize("execution", ["parallel", "serial", "explicit-device"])
def test_thead_profiler_restores_kernels_and_tuning_after_job_directory_is_removed(
    monkeypatch, tmp_path, execution
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_thead_integration_groups")

    def masks(_):
        assert execution != "explicit-device"
        return ("0,1", "2") if execution == "parallel" else None

    monkeypatch.setattr(scheduler, "verified_masks", masks)
    tools = {"TRITON_PPU_LLC_PATH": "/proof/ppu-llc"}
    monkeypatch.setattr(scheduler, "compiler_environment", lambda *_: tools)
    workdir = tmp_path / "work"
    suite = workdir / "tests/integration"
    suite.mkdir(parents=True)
    for name in ("profiler_support.py", "test_profiler_contract.py"):
        (suite / name).touch()
    (suite / "profiler_support.py").write_text("PROFILER_MM_SIZE = 8\n")
    compiler_cache = tmp_path / "native-host"
    compiler_cache.mkdir()
    environment = {
        "FLAGCICD_REPORT_DIR": str(tmp_path),
        "FLAGCICD_THEAD_OVERLAP_PROFILER": "1",
        "RUNNER_TEMP": str(tmp_path),
        "TORCH_FL_THEAD_PROFILER_CACHE_DIR": str(compiler_cache),
    }
    identity = {
        "target": ["cuda", 80, 32],
        "compiler": "test-compiler",
        "dependencies": {"flagtree": "test-version"},
    }

    def probe(command, *, env, text, timeout):
        assert command[-1] == "--profiler-cache-identity"
        assert (
            env.get(scheduler.DEVICE_MASK)
            == {
                "parallel": "2",
                "serial": None,
                "explicit-device": "1",
            }[execution]
        )
        assert env["TRITON_PPU_LLC_PATH"] == tools["TRITON_PPU_LLC_PATH"]
        assert text and timeout > 0
        return json.dumps(identity)

    monkeypatch.setattr(scheduler.subprocess, "check_output", probe)
    profiler_paths = []
    source = "cold"
    cold_precompiles = []

    def precompile(command, env, cwd, cancel):
        assert source == "cold"
        assert "precompile_thead_profiler.py" in command
        cold_precompiles.append(env["TRITON_CACHE_DIR"])
        return 0, ""

    def run_group(index, cancel=None, *, extra_environment=None, group_workdir=None):
        row = records[index]
        if row["group_id"] == scheduler.PROFILER:
            assert (group_workdir != workdir) == (execution == "parallel")
            if execution != "parallel":
                assert scheduler.DEVICE_MASK not in extra_environment
            triton = Path(extra_environment["TRITON_CACHE_DIR"])
            flaggems = Path(extra_environment["FLAGGEMS_CACHE_DIR"])
            key = triton / "TRITONKEY"
            group = key / "__grp__kernel.json"
            assets = ("kernel.hgbin", "kernel.json", "kernel.ttir")
            database = flaggems / "config_cache" / "TunedConfig_thead.db"
            profiler_paths.append(triton)
            assert (
                extra_environment["TRITON_PPU_LLC_PATH"] == tools["TRITON_PPU_LLC_PATH"]
            )
            if source != "cold":
                paths = json.loads(group.read_text())["child_paths"]
                assert paths == {asset: str(key / asset) for asset in assets[:2]}
                assert (key / "kernel.hgbin").read_bytes() == b"compiled kernel"
            if source == "device":
                with closing(sqlite3.connect(database)) as reader:
                    assert reader.execute("SELECT value FROM tuned").fetchone() == (7,)
            else:
                assert not database.exists()
                if source == "cold":
                    assert not triton.exists()
                    key.mkdir(parents=True)
                    for asset in assets:
                        (key / asset).write_bytes(b"compiled kernel")
                    group.write_text(
                        json.dumps({"child_paths": {n: str(key / n) for n in assets}})
                    )
                database.parent.mkdir(parents=True)
                writer = connections.enter_context(
                    closing(sqlite3.connect(database, check_same_thread=False))
                )
                assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
                writer.execute("CREATE TABLE tuned (value INTEGER)")
                writer.execute("INSERT INTO tuned VALUES (7)")
                writer.commit()
                assert database.with_suffix(".db-wal").stat().st_size > 0
        row["status"] = "passed"

    def run_all():
        nonlocal connections
        with ExitStack() as connections:
            assert scheduler.run_thead_groups(
                records, environment, workdir, run_group, precompile
            )
        assert all(row.get("status") == "passed" for row in records)
        assert not profiler_paths[-1].exists()

    def plan():
        records = [{"group_id": group, "environment": {}} for group in scheduler.GROUPS]
        if execution == "explicit-device":
            records[scheduler.GROUPS.index(scheduler.PROFILER)]["environment"] = {
                scheduler.DEVICE_MASK: "1"
            }
        return records

    connections = None
    records = plan()
    run_all()
    records = plan()
    source = "device"
    run_all()
    assert profiler_paths[0] != profiler_paths[1]

    device = compiler_cache / "thead-profiler"
    cpu = device.rename(compiler_cache / "thead-profiler-cpu")
    marker = cpu / "cohort.json"
    payload = json.loads(marker.read_text())
    payload["cohort"] = {
        "compiler": identity["compiler"],
        "target": identity["target"],
        "versions": identity["dependencies"],
        "size": 8,
    }
    marker.write_text(json.dumps(payload))
    records = plan()
    source = "CPU"
    run_all()
    assert (device / "flaggems/config_cache/TunedConfig_thead.db").is_file()
    assert (compiler_cache / "publish").is_file()

    records = plan()
    source = "cold"
    identity["target"][1] = 90
    run_all()
    assert cold_precompiles == [str(profiler_paths[0]), str(profiler_paths[3])]


def test_thead_profiler_compiler_identity_ignores_only_host_cpu(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    cache = importlib.import_module("thead_profiler_cache")
    tools = tmp_path / "verified tools" / "bin"
    tools.mkdir(parents=True)
    compiler = tools / "ppu-llc"
    compiler.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        '    printf "PPU version test\\n  Host CPU: %s\\n" "$HOST_CPU"\n'
        "else\n"
        '    printf "%s\\n" "$@"\n'
        "fi\n"
    )
    compiler.chmod(0o700)
    formatter = tools / "llvm-irformatter"
    formatter.write_bytes(b"formatter")

    def wrapper(cpu):
        variables = cache.compiler_environment(
            tmp_path, {"PPU_SDK": str(tools.parent), "HOST_CPU": cpu}
        )
        return variables["TRITON_PPU_LLC_PATH"]

    first = subprocess.check_output([wrapper("znver3"), "--version"])
    second = subprocess.check_output([wrapper("broadwell"), "--version"])
    assert first == second and b"Host CPU:" not in first
    assert subprocess.check_output([wrapper("broadwell"), "test argument"]) == (
        b"test argument\n"
    )
    formatter.write_bytes(b"changed formatter")
    assert subprocess.check_output([wrapper("broadwell"), "--version"]) != first


def test_thead_profiler_cache_rejects_missing_binary_without_partial_restore(
    monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    cache = importlib.import_module("thead_profiler_cache")
    seed = tmp_path / "seed"
    key = seed / "triton" / "TRITONKEY"
    key.mkdir(parents=True)
    cohort = {"target": ["cuda", 80, 32]}
    (key / "__grp__kernel.json").write_text(
        json.dumps(
            {
                "child_paths": {
                    "kernel.json": "kernel.json",
                    "kernel.hgbin": "kernel.hgbin",
                }
            }
        )
    )
    (key / "kernel.json").write_text("{}")
    binary = key / "kernel.hgbin"
    binary.write_bytes(b"compiled")
    (seed / "cohort.json").write_text(
        json.dumps({"cohort": cohort, "files": cache._cache_files(seed)})
    )
    binary.unlink()
    runtime = tmp_path / "runtime"
    with pytest.raises(ValueError, match="manifest"):
        cache.restore_profiler_cache(seed, runtime, cohort)
    assert not runtime.exists()


def test_thead_profiler_seed_requires_a_matching_push_on_main(monkeypatch):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent / "ci"))
    lookup = importlib.import_module("find_thead_cache_seed")
    main = {
        "id": 21,
        "head_sha": "main-commit",
        "head_branch": "main",
        "event": "push",
        "path": ".github/workflows/ci.yml",
        "repository": {"id": 42},
        "head_repository": {"id": 42},
    }
    artifact = {
        "name": lookup.ARTIFACT,
        "id": 110,
        "created_at": "2026-12-01T08:00:00Z",
        "expired": False,
        "digest": "sha256:" + "0" * 64,
        "workflow_run": {
            "id": 21,
            "head_sha": "main-commit",
            "repository_id": 42,
            "head_repository_id": 42,
        },
    }
    different_sha = {
        **artifact,
        "id": 111,
        "workflow_run": {**artifact["workflow_run"], "head_sha": "other-commit"},
    }
    fork = {
        **artifact,
        "id": 112,
        "workflow_run": {**artifact["workflow_run"], "head_repository_id": 99},
    }
    expired = {**artifact, "id": 113, "expired": True}
    response = {"workflow_runs": [main], "artifacts": [fork, different_sha, expired]}

    def get(_):
        return response

    def seed(current, name=lookup.ARTIFACT, **kwargs):
        return lookup.latest_seed(
            get, lookup.trusted_main_runs(get, 42), 42, current, name, **kwargs
        )

    assert seed(20) is None
    response["artifacts"].append({**artifact, "digest": None})
    assert seed(20) is None
    response["artifacts"].append(artifact)
    assert seed(20) == 21
    assert seed(21) is None
    response["artifacts"].append({**artifact, "name": lookup.CPU_ARTIFACT})
    assert seed(21, lookup.CPU_ARTIFACT, allow_current=True) == 21
    response["workflow_runs"] = [{**main, "event": "pull_request"}]
    assert seed(20) is None
    assert seed(21, lookup.CPU_ARTIFACT, allow_current=True) is None


@pytest.mark.parametrize("kind", ["profiler", "native-host"])
@pytest.mark.parametrize("mismatch", [None, "name", "head", "run", "repo", "digest"])
def test_thead_prefers_the_current_pr_compiler_snapshot(
    monkeypatch, tmp_path, kind, mismatch
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent / "ci"))
    lookup = importlib.import_module("find_thead_cache_seed")
    merge_sha, head_sha = "a" * 40, "b" * 40
    artifact_name = (
        lookup.NATIVE_HOST_ARTIFACT if kind == "native-host" else lookup.CPU_ARTIFACT
    )
    name = f"{artifact_name}-{merge_sha}"
    current = {
        "name": name,
        "expired": False,
        "digest": "sha256:" + "d" * 64,
        "workflow_run": {"id": 32, "repository_id": 42, "head_sha": head_sha},
    }
    if mismatch == "name":
        current["name"] = f"{artifact_name}-{head_sha}"
    elif mismatch == "head":
        current["workflow_run"]["head_sha"] = merge_sha
    elif mismatch == "run":
        current["workflow_run"]["id"] = 31
    elif mismatch == "repo":
        current["workflow_run"]["repository_id"] = 99
    elif mismatch == "digest":
        current["digest"] = None
    main = {
        "name": artifact_name,
        "id": 90,
        "expired": False,
        "created_at": "2026-12-01T08:00:00Z",
        "digest": "sha256:" + "e" * 64,
        "workflow_run": {
            "id": 21,
            "repository_id": 42,
            "head_repository_id": 42,
            "head_sha": "c" * 40,
        },
    }
    calls = []

    def api(path):
        calls.append(path)
        if path.startswith("actions/runs/32/artifacts?"):
            assert f"name={name}" in path
            return {"artifacts": [current]}
        assert path.startswith("actions/artifacts?")
        return {"artifacts": [main]}

    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "42")
    monkeypatch.setenv("GITHUB_RUN_ID", "32")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("PR_MERGE_SHA", merge_sha)
    monkeypatch.setenv("PR_HEAD_SHA", head_sha)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(lookup, "repo_api", api)
    monkeypatch.setattr(lookup, "trusted_main_runs", lambda *_: {21: "c" * 40})
    arguments = ["--native-host"] if kind == "native-host" else []
    monkeypatch.setattr(sys, "argv", [lookup.__file__, *arguments])
    lookup.main()
    if mismatch is None:
        assert output.read_text() == f"compiler_run=32\ncompiler_name={name}\n"
        assert len(calls) == 1
    else:
        assert output.read_text() == f"compiler_run=21\ncompiler_name={artifact_name}\n"
        assert len(calls) == 2


@pytest.mark.parametrize("native_default", [False, True])
@pytest.mark.parametrize("flaggems_workers", ["4", "8"])
def test_hygon_parallel_schedule_starts_build_and_partitions_devices(
    monkeypatch, tmp_path, native_default, flaggems_workers
):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_hygon_integration_groups")
    monkeypatch.setattr(
        scheduler, "verified_devices", lambda env, limit, **kw: list(range(limit))
    )
    groups = sorted(scheduler.GROUP_IDS)
    records = [{"group_id": group, "environment": {}} for group in groups]
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "sentinel").touch()
    build_started = threading.Event()
    flaggems_done = threading.Event()
    main_flaggems_started = threading.Event()
    wheel_ready = threading.Event()
    ordinary = threading.Barrier(6)
    flaggems = threading.Barrier(2)
    native = threading.Barrier(3)
    ordinary_first = {names[0] for _, names in scheduler.ORDINARY}
    flaggems_first = {names[0] for _, names in scheduler.FLAGGEMS}
    native_first = {names[0] for _, names in scheduler.NATIVE}
    ordinary_masks = set()
    flaggems_masks = set()
    native_masks = set()
    triton_caches = set()
    observed = []
    lock = threading.Lock()

    def run_group(index, cancel, *, extra_environment=None, group_workdir=None):
        group = groups[index]
        with lock:
            observed.append(group)
            if extra_environment:
                triton_caches.add(extra_environment["TRITON_CACHE_DIR"])
        if group == "native_host_build":
            assert extra_environment is None
            build_started.set()
            if not native_default:
                assert flaggems_done.wait(5)
            wheel_ready.set()
        elif group in scheduler.STARTUP:
            assert set(extra_environment) == {"TRITON_CACHE_DIR"}
            assert build_started.wait(5)
            assert wheel_ready.is_set() == native_default
        elif group in flaggems_first and flaggems_workers != "8":
            assert set(extra_environment) == {"TRITON_CACHE_DIR"}
            assert wheel_ready.is_set() == native_default
            if group == "flaggems_python_override":
                flaggems_done.set()
        else:
            assert group_workdir != workdir
            assert (group_workdir / "sentinel").is_file()
            mask = extra_environment["HIP_VISIBLE_DEVICES"]
            assert extra_environment["FLAGGEMS_CACHE_DIR"] == str(
                group_workdir.parent / "flaggems"
            )
            assert extra_environment["TORCHINDUCTOR_CACHE_DIR"] == str(
                group_workdir.parent / "inductor"
            )
            if group in ordinary_first:
                with lock:
                    assert set(scheduler.STARTUP) <= set(observed)
                    ordinary_masks.add(mask)
                ordinary.wait(5)
            if group == "runtime_conformance" and flaggems_workers == "8":
                assert main_flaggems_started.wait(5)
            if group in flaggems_first:
                assert wheel_ready.is_set() == native_default
                if group == "flaggems_ops":
                    main_flaggems_started.set()
                with lock:
                    flaggems_masks.add(mask)
                flaggems.wait(5)
                flaggems_done.set()
            if group in native_first:
                assert wheel_ready.is_set()
                with lock:
                    native_masks.add(mask)
                native.wait(5)

    _RUNNER.run_groups(
        records,
        {
            "FLAGCICD_REPORT_DIR": str(tmp_path / "reports"),
            "FLAGCICD_HYGON_OVERLAP_NATIVE_HOST": "1",
            "FLAGCICD_HYGON_PARALLEL_GROUPS": "1",
            "FLAGCICD_NATIVE_HOST_DEFAULT": str(int(native_default)),
            "FLAGCICD_HYGON_FLAGGEMS_WORKERS": flaggems_workers,
            "REPORT_PLATFORM": "hygon",
            "RUNNER_TEMP": str(tmp_path),
        },
        run_group,
        workdir=workdir,
    )
    assert sorted(observed) == groups
    (cache,) = triton_caches
    assert Path(cache).parent.parent == tmp_path
    if native_default:
        assert observed[0] == "native_host_build"
    assert ordinary_masks == {"0,1", "2,3", "4", "5", "6", "7"}
    assert flaggems_masks == (
        {"0,1,2,3", "4,5,6,7"} if flaggems_workers == "8" else set()
    )
    assert native_masks == {"0,1,2,3,4", "5,6", "7"}


def test_hygon_parallel_schedule_falls_back_on_fewer_devices(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(_RUNNER_PATH.parent))
    scheduler = importlib.import_module("run_hygon_integration_groups")
    monkeypatch.setattr(
        scheduler, "verified_devices", lambda *args, **kw: list(range(7))
    )
    assert not scheduler.run_hygon_groups(
        [{"group_id": group, "environment": {}} for group in scheduler.GROUP_IDS],
        {"FLAGCICD_REPORT_DIR": str(tmp_path)},
        tmp_path,
        lambda *args, **kw: pytest.fail("unverified plan ran in parallel"),
    )


def test_failure_summary_is_not_tolerated_even_when_opted_in(monkeypatch, tmp_path):
    """A summary reporting failures fails with or without the opt-in: only a
    *clean* summary proves the tests passed before the signal."""
    tests = [
        {
            "name": "failed-suite",
            "command": "printf '1 failed, 1 passed in 0.02s\\n'; exit 1",
            "environment": dict(OPT_IN),
        }
    ]
    with pytest.raises(SystemExit) as error:
        _run_main(monkeypatch, tmp_path, tests)
    assert error.value.code == 1


@pytest.mark.parametrize(
    ("returncode", "output", "allow", "expected"),
    [
        (0, "", False, (True, False)),
        (-signal.SIGSEGV, "2 passed in 0.01s\n", True, (True, True)),
        (-signal.SIGSEGV, "2 passed in 0.01s\n", False, (False, False)),
        # Signal before any summary: nothing proved the tests passed.
        (-signal.SIGSEGV, "some traceback\n", True, (False, False)),
        # Plain nonzero exit, even with a clean summary, is a failure: only
        # fatal *signals* are tolerable, never exit statuses.
        (1, "2 passed in 0.01s\n", True, (False, False)),
        # A runner kill (SIGKILL, e.g. OOM or job timeout) must never be
        # forgiven: it is not a teardown destructor fault.
        (-signal.SIGKILL, "2 passed in 0.01s\n", True, (False, False)),
        # Shell-encoded signal (128+N) reads the same as negative-N.
        (128 + signal.SIGSEGV, "2 passed in 0.01s\n", True, (True, True)),
    ],
)
def test_classify_command_result(returncode, output, allow, expected):
    assert _RUNNER.classify_command_result(returncode, output, allow) == expected
