# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the T-Head profiler alongside regression groups on disjoint devices."""

import ctypes
import hashlib
import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path

from thead_profiler_cache import (
    compiler_cohort,
    compiler_environment,
    restore_profiler_cache,
    save_profiler_cache,
)


STARTUP = ("environment", "autoload_contract", "multi_device_contracts")
PROFILER = "profiler_contract"
WHEEL_RECEIPT = "native_host_build"
GROUPS = (
    *STARTUP,
    "portable_top_level_contracts",
    "vendor_ops",
    "reference_ops",
    "flaggems_ops",
    "flaggems_python_override",
    "factory_ops",
    "math_bits_contract",
    PROFILER,
    "runtime_conformance",
    "flaggems_conformance",
    WHEEL_RECEIPT,
    "common_regression",
    "eager_ops_regression",
)
DEVICE_MASK = "CUDA_VISIBLE_DEVICES"
# The PPU SDK uses the CUDA status for devices that are unavailable.
DEVICES_UNAVAILABLE = 46


def _ppu_runtime():
    return ctypes.CDLL(str(Path(os.environ["CUDA_HOME"], "lib64", "libcudart.so")))


def _ppu_device_count(runtime):
    count = ctypes.c_int()
    status = runtime.cudaGetDeviceCount(ctypes.byref(count))
    if status != 0:
        raise RuntimeError(f"cudaGetDeviceCount returned {status}")
    return count.value


def _ppu_bus(runtime, device):
    bus = ctypes.create_string_buffer(64)
    status = runtime.cudaDeviceGetPCIBusId(bus, len(bus), device)
    if status != 0 or not bus.value:
        raise RuntimeError(f"Could not identify T-Head device {device} ({status})")
    return bus.value.decode("ascii")


def visible_ppu_buses():
    runtime = _ppu_runtime()
    count = _ppu_device_count(runtime)

    from torch_fl import flagos

    if flagos.device_count() != count:
        raise RuntimeError("Torch-FL and the PPU runtime disagree on device visibility")

    return [_ppu_bus(runtime, device) for device in range(count)]


def _probe_device(runtime, device, bus):
    identity = f"T-Head device {device} ({bus})"
    print(f"Checking allocation on {identity}", flush=True)
    pointer = ctypes.c_void_p()
    # Probe a full small-pool segment, as allocated by Torch-FL.
    for operation, arguments in (
        ("cudaSetDevice", (device,)),
        ("cudaMalloc", (ctypes.byref(pointer), ctypes.c_size_t(2 << 20))),
        ("cudaFree", (pointer,)),
    ):
        status = getattr(runtime, operation)(*arguments)
        if status != 0:
            return operation, status
    print(f"Allocation and free succeeded on {identity}", flush=True)
    return None


def _probe_runner_devices(required):
    runtime = _ppu_runtime()
    count = _ppu_device_count(runtime)
    print(f"T-Head runtime reports {count} visible devices", flush=True)
    if count < required:
        raise RuntimeError(f"T-Head device probe needs {required} visible devices")
    buses = [_ppu_bus(runtime, device) for device in range(required or count)]
    failures = [
        _probe_device(runtime, device, buses[device]) for device in range(required)
    ]
    return {"count": count, "buses": buses, "failures": failures}


def _runner_probe(output, environment, required):
    output.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable,
            __file__,
            "--probe-runner-devices",
            str(required),
            str(output),
        ],
        env=environment,
        check=True,
        timeout=6,
    )
    return json.loads(output.read_text())


def _probe_error(device, bus, failure):
    operation, status = failure
    return f"T-Head device {device} ({bus}): {operation} returned {status}"


def check_runner_devices():
    """Keep the multi-device suite on two distinct, usable PPU devices."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as directory:
        output = Path(directory, "devices.json")
        _check_runner_devices(output, os.environ)


def _check_runner_devices(output, environment):
    original = _runner_probe(output, environment, 2)
    failures = original["failures"]
    buses = original["buses"]
    if buses[0] == buses[1]:
        raise RuntimeError("T-Head logical devices 0 and 1 share a PCI address")
    if not any(failures):
        return

    errors = [
        _probe_error(device, buses[device], failure)
        for device, failure in enumerate(failures)
        if failure
    ]
    github_env = environment.get("GITHUB_ENV")
    if (
        not github_env
        or DEVICE_MASK in environment
        or any(failure and failure[1] != DEVICES_UNAVAILABLE for failure in failures)
    ):
        raise RuntimeError("\n".join(errors))

    for error in errors:
        print(f"::warning::{error}", flush=True)
    visible = _runner_probe(output, environment, 0)["buses"]
    if visible[:2] != buses:
        raise RuntimeError("T-Head PCI mapping changed between device probes")
    selected = [device for device, failure in enumerate(failures) if not failure]
    for device in range(2, len(visible)):
        masked = {**environment, DEVICE_MASK: str(device)}
        try:
            replacement = _runner_probe(output, masked, 1)
        except subprocess.SubprocessError as error:
            print(
                f"::warning::T-Head device {device} ({visible[device]}) probe failed: {error}",
                flush=True,
            )
            continue
        if replacement["count"] != 1 or replacement["buses"] != [visible[device]]:
            raise RuntimeError(f"T-Head SDK did not apply {DEVICE_MASK}={device}")
        if replacement["failures"][0]:
            error = _probe_error(device, visible[device], replacement["failures"][0])
            print(f"::warning::{error}", flush=True)
            continue
        if visible[device] in {visible[index] for index in selected}:
            continue
        selected.append(device)
        if len(selected) == 2:
            break

    if len(selected) < 2:
        raise RuntimeError("T-Head runner has fewer than two usable devices")
    mask = ",".join(map(str, selected))
    expected = [visible[index] for index in selected]
    final = _runner_probe(output, {**environment, DEVICE_MASK: mask}, 2)
    if final["count"] != 2 or final["buses"] != expected or any(final["failures"]):
        raise RuntimeError(
            f"Could not verify T-Head devices {expected} with {DEVICE_MASK}={mask}"
        )
    with Path(github_env).open("a") as env_file:
        env_file.write(f"{DEVICE_MASK}={mask}\n")
    print(
        f"::warning::Using healthy T-Head devices {expected} with {DEVICE_MASK}={mask}",
        flush=True,
    )


def _profiler_device_identity():
    from torch_fl import _build_config
    from triton.compiler.compiler import make_backend
    from triton.runtime import driver

    version = ctypes.c_int()
    if _ppu_runtime().cudaDriverGetVersion(ctypes.byref(version)) != 0:
        raise RuntimeError("Could not read the PPU driver version")
    active = driver.active
    target = active.get_current_target()
    properties = active.utils.get_device_properties(active.get_current_device())
    return {
        "driver_version": version.value,
        "device": {
            key: properties[key]
            for key in (
                "max_shared_mem",
                "max_num_regs",
                "multiprocessor_count",
                "warpSize",
                "mem_bus_width",
            )
        },
        "target": [target.backend, target.arch, target.warp_size],
        "compiler": make_backend(target).hash(),
        "wheel_kernels": sorted(_build_config.KERNELS),
        "native_hosts": _build_config.NATIVE_HOSTS,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("torch", "flagtree", "flag-gems")
        },
    }


def _profiler_cache_context(environment, root, workdir):
    directory = environment.get("TORCH_FL_THEAD_PROFILER_CACHE_DIR")
    if (
        environment.get("FLAGGEMS_DB_URL")
        or not directory
        or not Path(directory).is_dir()
    ):
        return None
    try:
        tools = compiler_environment(root, environment)
        probe_env = {
            **environment,
            **tools,
            "XDG_CACHE_HOME": str(root / "probe"),
            "FLAGGEMS_CACHE_DIR": str(root / "probe/flaggems"),
            "TRITON_CACHE_DIR": str(root / "probe/triton"),
        }
        identity = json.loads(
            subprocess.check_output(
                [sys.executable, __file__, "--profiler-cache-identity"],
                env=probe_env,
                text=True,
                timeout=15,
            )
        )
        if not isinstance(identity, dict) or not identity.get("target"):
            raise ValueError("PPU cache identity has no target")
        suite = Path(workdir) / "tests" / "integration"
        sources = ("profiler_support.py", "test_profiler_contract.py")
        cohort = {
            "schema": 1,
            "runtime": identity,
            "sources": {
                name: hashlib.sha256((suite / name).read_bytes()).hexdigest()
                for name in sources
            },
            "settings": {
                key: environment.get(key, "")
                for key in (
                    "FLAGOS_BACKEND_CONFIG",
                    "FLAGTREE_BACKEND",
                    "FLAGTUNE_INCLUDE",
                    "GEMS_VENDOR",
                    "TORCH_FL_CI_IMAGE",
                    "TRITON_OVERRIDE_ARCH",
                    "USE_FLAGTUNE",
                    "USE_FLAGTUNE_COST_MODEL",
                )
            },
        }
        return Path(directory), cohort, tools
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"T-Head profiler cache identity unavailable ({error})", flush=True)
        return None


def _restore_cache(directory, destination, cohort, *, include_tuning=True):
    source = "device" if include_tuning else "CPU"
    try:
        count = restore_profiler_cache(
            directory, destination, cohort, include_tuning=include_tuning
        )
        print(f"T-Head profiler {source} cache restored {count} kernels", flush=True)
        return count
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Could not restore T-Head profiler {source} cache ({error})", flush=True)
        return 0


def _restore_cpu_cache(directory, runtime, workdir, hardware):
    if not directory.is_dir():
        return 0
    try:
        cohort = compiler_cohort(
            Path(workdir) / "tests" / "integration",
            hardware["compiler"],
            hardware["target"],
            hardware["dependencies"],
        )
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        print(f"T-Head profiler CPU cache identity unavailable ({error})", flush=True)
        return 0
    return _restore_cache(directory, runtime, cohort, include_tuning=False)


def verified_masks(environment):
    def probe(env):
        output = subprocess.check_output(
            [sys.executable, __file__], env=env, text=True, timeout=15
        )
        return json.loads(output)

    if DEVICE_MASK in environment:
        return None
    try:
        buses = probe(environment)
        # Some regression tests exercise flagos:1. Reserve one separate device
        # while keeping logical devices 0 and 1 available to those tests.
        if len(buses) < 3 or len(buses) != len(set(buses)):
            return None
        regression = ",".join(map(str, range(len(buses) - 1)))
        profiler = str(len(buses) - 1)
        if probe({**environment, DEVICE_MASK: regression}) != buses[:-1]:
            return None
        if probe({**environment, DEVICE_MASK: profiler}) != buses[-1:]:
            return None
        return regression, profiler
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Could not verify T-Head device isolation ({error})", flush=True)
        return None


def run_thead_groups(records, environment, workdir, run_group, run_command):
    """Use the profiler cache in either serial or verified parallel execution."""
    if not workdir or not environment.get("FLAGCICD_REPORT_DIR"):
        return False
    group_ids = tuple(record["group_id"] for record in records)
    if group_ids.count(PROFILER) != 1:
        return False
    # Keep unknown plans and explicit device selections in their original order.
    masks = None
    if (
        environment.get("FLAGCICD_THEAD_OVERLAP_PROFILER") == "1"
        and group_ids == GROUPS
        and not any(DEVICE_MASK in record["environment"] for record in records)
    ):
        masks = verified_masks(environment)
    if masks is None:
        print(
            "Running T-Head integration serially without verified device masks",
            flush=True,
        )
    else:
        receipt = GROUPS.index(WHEEL_RECEIPT)
        for index in range(len(STARTUP)):
            run_group(index)
        run_group(receipt)

    profiler = group_ids.index(PROFILER)
    case_environment = {
        **environment,
        **{
            name: os.path.expandvars(value)
            for name, value in records[profiler]["environment"].items()
        },
    }
    cancel = threading.Event()
    with tempfile.TemporaryDirectory(
        prefix="flagcicd-thead-profiler-", dir=environment.get("RUNNER_TEMP")
    ) as scratch:
        root = Path(scratch)
        profile_workdir = workdir
        runtime = root / "runtime"
        profiler_env = {
            "FLAGGEMS_CACHE_DIR": str(runtime / "flaggems"),
            "TRITON_CACHE_DIR": str(runtime / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "TRITON_PRINT_AUTOTUNING": "1",
            "PYTEST_ADDOPTS": (
                f"{case_environment.get('PYTEST_ADDOPTS', '')} -o log_cli=true --log-cli-level=INFO"
            ).strip(),
        }
        if masks is not None:
            profile_workdir = shutil.copytree(workdir, root / "work", symlinks=True)
            profiler_env[DEVICE_MASK] = masks[1]

        def run_profiler():
            try:
                cache = _profiler_cache_context(
                    {**case_environment, **profiler_env}, root, workdir
                )
                device_restored = 0
                restored = 0
                if cache is not None:
                    directory, cohort, tools = cache
                    archive = directory / "thead-profiler"
                    profiler_env.update(tools)
                    device_restored = _restore_cache(archive, runtime, cohort)
                    restored = device_restored or _restore_cpu_cache(
                        directory / "thead-profiler-cpu",
                        runtime,
                        workdir,
                        cohort["runtime"],
                    )
                if not restored:
                    precompile = Path(__file__).with_name(
                        "precompile_thead_profiler.py"
                    )
                    status, _ = run_command(
                        shlex.join((sys.executable, str(precompile))),
                        {
                            **case_environment,
                            **profiler_env,
                            "FLAGCICD_CASE_TIMEOUT": "960",
                        },
                        profile_workdir,
                        cancel,
                    )
                    if status != 0:
                        print(
                            f"T-Head profiler precompile ended with status {status}. "
                            "The profiler will compile any missing variants.",
                            flush=True,
                        )
                run_group(
                    profiler,
                    cancel,
                    extra_environment=profiler_env,
                    group_workdir=profile_workdir,
                )
                if (
                    cache is not None
                    and records[profiler].get("status") == "passed"
                    and not records[profiler].get("teardown_tolerated")
                ):
                    try:
                        if not device_restored:
                            restored = save_profiler_cache(runtime, archive, cohort)
                            print(
                                f"T-Head profiler cache saved {restored} kernels",
                                flush=True,
                            )
                        if restored:
                            (archive.parent / "publish").touch()
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        print(
                            f"Could not save T-Head profiler cache ({error})",
                            flush=True,
                        )
            except BaseException:
                cancel.set()
                raise

        if masks is None:
            for index in range(len(records)):
                if index == profiler:
                    run_profiler()
                else:
                    run_group(index)
            return True

        with ThreadPoolExecutor(max_workers=1) as pool:
            profile = pool.submit(run_profiler)
            try:
                for index in range(len(STARTUP), len(GROUPS)):
                    if index in (receipt, profiler):
                        continue
                    if cancel.is_set():
                        profile.result()
                    run_group(index, cancel, extra_environment={DEVICE_MASK: masks[0]})
                profile.result()
            except CancelledError:
                profile.result()
                raise
            finally:
                cancel.set()
    return True


if __name__ == "__main__":
    if sys.argv[1:] == ["--profiler-cache-identity"]:
        print(json.dumps(_profiler_device_identity()))
    elif sys.argv[1:] == ["--check-runner-devices"]:
        try:
            check_runner_devices()
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            sys.exit(f"::error::{error}")
    elif len(sys.argv) == 4 and sys.argv[1] == "--probe-runner-devices":
        Path(sys.argv[3]).write_text(
            json.dumps(_probe_runner_devices(int(sys.argv[2])))
        )
    else:
        print(json.dumps(visible_ppu_buses()))
