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

import sys
from importlib.machinery import PathFinder
from importlib.util import find_spec

import pytest

from tests.integration.skip_policy import register_skip_policy_markers

pytest_plugins = ("profiler_support", "amp_support")


def pytest_collectstart(collector):
    if not isinstance(collector, pytest.Module) or "torch_fl" in sys.modules:
        return

    # Some wheels substitute vendor libtorch before the first import of torch.
    # Preserve that ordering for test modules without starting the device here.
    # Look up the extension without importing an unbuilt source checkout.
    package = find_spec("torch_fl")
    if (
        package is not None
        and package.submodule_search_locations is not None
        and PathFinder.find_spec("torch_fl._C", package.submodule_search_locations)
        is not None
    ):
        import torch_fl  # noqa: F401


@pytest.fixture(scope="session", autouse=True)
def _initialize_flagos_device():
    """Prepare flagos:0 on the first test that reaches fixture setup."""
    try:
        import torch_fl

        if torch_fl.flagos.is_available():
            torch_fl.flagos.init()
            return
    except Exception as exc:  # noqa: BLE001 -- report all runtime setup failures
        message = (
            f"flagos integration setup failed for flagos:0: {type(exc).__name__}: {exc}"
        )
    else:
        message = "flagos device is not available for flagos:0."

    # Abort the session with an explicit failure even if its first case is xfailed.
    pytest.exit(message, returncode=pytest.ExitCode.USAGE_ERROR)


# Backend config selection moved fully into torch_fl._select_backend_config(),
# which reads the build record (the recorded accelerator + the lib/flagos_platform
# marker) and picks backends_<platform>.conf. conftest no longer pre-empts it: a MetaX
# wheel is boxing-only, so torch_fl already resolves backends_metax.conf, and
# hard-coding the file here only duplicated -- and could contradict -- that.


def pytest_addoption(parser):
    parser.addoption("--model", default="Qwen/Qwen3-0.6B", help="Path to Qwen3 model")
    parser.addoption(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max new tokens for inference tests",
    )
    parser.addoption("--steps", type=int, default=10, help="Training steps")
    parser.addoption(
        "--batch-size", type=int, default=2, help="Batch size for training"
    )
    parser.addoption(
        "--seq-len", type=int, default=1024, help="Sequence length for training"
    )
    parser.addoption(
        "--lr", type=float, default=1e-5, help="Learning rate for training"
    )


def pytest_configure(config):
    register_skip_policy_markers(config)
    # `main_ops` is CI's selection hook (`-m main_ops`). It was registered only in
    # tests/integration/ops/conftest.py, so tests using it directly under
    # tests/integration/ raised PytestUnknownMarkWarning -- and would hard-error
    # under --strict-markers. Registering it here covers the whole directory.
    config.addinivalue_line(
        "markers", "anyplatform: runs on every supported hardware platform"
    )
    config.addinivalue_line(
        "markers",
        "main_ops: representative test in the CI smoke subset "
        "(select with -m main_ops)",
    )
    config.addinivalue_line("markers", "ascend: requires Ascend NPU hardware")
    config.addinivalue_line("markers", "musa: requires Moore Threads MUSA hardware")
    config.addinivalue_line("markers", "gcu: requires Enflame GCU hardware")
    config.addinivalue_line("markers", "mps: requires Apple Silicon (Metal) hardware")
    config.addinivalue_line("markers", "tsingmicro: requires TsingMicro TX8 hardware")
    # `dcu` is registered in ops/conftest.py too, where the per-platform skip
    # table reads it. A DCU-only contract at the top level of tests/integration/
    # (test_comm_native_bridge.py) needs it registered here as well: ops/conftest
    # is loaded only when something under ops/ is collected.
    config.addinivalue_line("markers", "dcu: requires Hygon DCU hardware")
    config.addinivalue_line(
        "markers",
        "flaggems_python: requires the FlagGems Python wrapper backend",
    )
    # The multi-device contract files sit at the top level of tests/integration/,
    # where nothing sweeps by default: every manifest names what it runs, so a
    # file added there is picked up by no CI job (issue #391). They are selected
    # by this marker instead of by filename, so one identical manifest step works
    # on every platform and the 2+-device guard stays inside the test.
    config.addinivalue_line(
        "markers",
        "multi_device: asserts a multi-device (2+ devices) contract "
        "(select with -m multi_device)",
    )
    config.addinivalue_line(
        "markers", "profiler: shared public torch.profiler contract"
    )
    config.addinivalue_line(
        "markers", "profiler_device: requires device activity from the profiler"
    )
    config.addinivalue_line(
        "markers", "profiler_kernel: requires profiler kernel activities"
    )
    config.addinivalue_line(
        "markers", "profiler_runtime: requires profiler runtime activities"
    )
    config.addinivalue_line(
        "markers", "profiler_memcpy: requires profiler memcpy activities"
    )
    config.addinivalue_line(
        "markers", "profiler_memset: requires profiler memset activities"
    )
    config.addinivalue_line(
        "markers", "profiler_flow: requires CPU-to-device profiler flows"
    )
    config.addinivalue_line(
        "markers", "profiler_linkage: requires profiler device-time linkage"
    )
    config.addinivalue_line(
        "markers", "profiler_metadata: requires profiler device metadata"
    )
    config.addinivalue_line(
        "markers",
        "math_bits: shared contract for PyTorch's lazy Conjugate/Negative bits",
    )
    config.addinivalue_line("markers", "amp: shared public torch.amp contract")
    config.addinivalue_line(
        "markers", "amp_device: requires AMP compute on the flagos device"
    )
    config.addinivalue_line(
        "markers", "amp_grad_scaler: requires the GradScaler unscale/update routes"
    )
