# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the MUSA scratch ABI at the installed Native Host boundary."""

from types import SimpleNamespace

import pytest

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_musa_scratch():
    host = torch_fl.native_host
    runtime = host._model_runtime()
    host.require_native_enqueues()
    before = host.enqueue_origins()
    source = SimpleNamespace(signature={})
    metadata = SimpleNamespace(
        name="musa_scratch_probe",
        num_warps=1,
        warp_size=32,
        shared=0,
        global_scratch_size=128,
        global_scratch_align=64,
        profile_scratch_size=0,
        profile_scratch_align=16,
    )
    # Direct construction bypasses the published driver's metadata adapter.
    launcher = runtime.Launcher(source, metadata)
    with pytest.raises(RuntimeError, match="Python-argument enqueue blocked"):
        launcher(0, 1, 1, 0, 0, None, None, None, None)
    metadata.profile_scratch_size = 64
    with pytest.raises(ValueError, match="MUSA.*profile scratch"):
        runtime.Launcher(source, metadata)
    assert host.enqueue_origins() == before


@pytest.mark.anyplatform
def test_mthreads_native_scratch(pytestconfig):
    if detect_platform() == "musa" and build_info().native_hosts:
        run_native_host_case(_check_musa_scratch, pytestconfig)
