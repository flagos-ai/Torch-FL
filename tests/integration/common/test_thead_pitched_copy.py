# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import torch_fl
from torch_fl._platform import detect_platform


def _check_eager_pitched_copy():
    torch_fl.native_host.require_native_enqueues()
    device = torch.device("flagos", torch.flagos.current_device())
    cpu_source = torch.arange(8 * 96).reshape(8, 96).bfloat16()
    cpu_target = torch.full((8, 128), -1, dtype=torch.bfloat16)
    source = cpu_source.to(device)
    target = cpu_target.to(device)
    side = torch.Stream(device=device)
    side.wait_stream(torch.accelerator.current_stream(device))
    with side:
        target[:, 32:64].copy_(source[:, 16:48])
        del source
    side.synchronize()
    cpu_target[:, 32:64].copy_(cpu_source[:, 16:48])
    torch.testing.assert_close(target.cpu(), cpu_target, rtol=0, atol=0)


def _check_pitched_graph_copy():
    torch_fl.native_host.require_native_enqueues()
    device = torch.device("flagos", torch.flagos.current_device())
    for width in (4, 1):
        cpu_source = torch.arange(3 * 11).reshape(3, 1, 11)
        cpu_target = torch.full((3, 1, 13), -1, dtype=torch.int64)
        buffers = [cpu_source.to(device), cpu_target.to(device)]
        updated = cpu_source[..., 2 : 2 + width] + 5
        replacement = updated.to(device)
        output = torch.empty_like(buffers[1])
        capture_stream = torch.Stream(device=device)
        capture_stream.wait_stream(torch.accelerator.current_stream(device))
        graph = torch.flagos.CUDAGraph()
        storage_refs = [tensor.untyped_storage()._weak_ref() for tensor in buffers]

        def copy_positions():
            source, target = buffers
            target[..., 3 : 3 + width].copy_(source[..., 2 : 2 + width])
            output.copy_(target)

        try:
            with capture_stream:
                copy_positions()
                capture_stream.synchronize()
                graph.capture(copy_positions)
                buffers[0][..., 2 : 2 + width].copy_(replacement)
            buffers.clear()
            torch.flagos.empty_cache()
            assert all(not torch.UntypedStorage._expired(ref) for ref in storage_refs)
            with capture_stream:
                graph.replay()
            graph.reset()
            cpu_target[..., 3 : 3 + width].copy_(updated)
            torch.testing.assert_close(output.cpu(), cpu_target, rtol=0, atol=0)
            assert all(torch.UntypedStorage._expired(ref) for ref in storage_refs)
        finally:
            for ref in storage_refs:
                torch.UntypedStorage._free_weak_ref(ref)


@pytest.mark.anyplatform
@pytest.mark.parametrize("case", [_check_eager_pitched_copy, _check_pitched_graph_copy])
def test_thead_pitched_copy(case, pytestconfig):
    if detect_platform() != "ppu":
        return
    from ._native_host import run_native_host_case

    run_native_host_case(case, pytestconfig)
