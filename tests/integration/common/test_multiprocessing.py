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

"""FlagOS and CPU tensor-transfer contracts for multiprocessing."""

from multiprocessing.reduction import ForkingPickler

import pytest

import torch_fl  # noqa: F401  # Load the vendor runtime before importing torch.
import torch
import torch.multiprocessing as mp
from torch_fl import _platform

_FLAGOS_ERROR = "torch.multiprocessing cannot share FlagOS storage"


def _increment(tensor):
    tensor.add_(1)


def _mutate_flagos(tensor, expected, expected_stride, expected_offset):
    assert tensor.device == torch.device("flagos:0")
    assert tensor.stride() == expected_stride
    assert tensor.storage_offset() == expected_offset
    torch.testing.assert_close(tensor.cpu(), torch.tensor(expected))
    tensor.add_(1)
    torch.flagos.synchronize(tensor.device)


@pytest.mark.anyplatform
@pytest.mark.parametrize("case", ["empty", "contiguous", "strided"])
def test_spawn_flagos_tensor(case):
    if case == "empty":
        initial = []
        backing = torch.empty(0, device="flagos:0")
        tensor = backing
    elif case == "contiguous":
        initial = [1.0, 2.0]
        backing = torch.tensor(initial, device="flagos:0")
        tensor = backing
    else:
        initial = [2.0, 4.0]
        backing = torch.tensor([1.0, 2.0, 3.0, 4.0], device="flagos:0")
        tensor = backing[1::2]
    process = mp.get_context("spawn").Process(
        target=_mutate_flagos,
        args=(tensor, initial, tensor.stride(), tensor.storage_offset()),
    )
    try:
        if _platform.build_info().platform == "dcu":
            process.start()
            process.join(timeout=120)
            assert process.exitcode == 0
            expected = (
                [1.0, 3.0, 3.0, 5.0] if case == "strided" else [x + 1 for x in initial]
            )
            torch.testing.assert_close(backing.cpu(), torch.tensor(expected))
        else:
            with pytest.raises(RuntimeError, match=_FLAGOS_ERROR):
                process.start()
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=30)
        process.close()


def _check_retained_storage(tensor, release_sender):
    assert release_sender.wait(timeout=90)
    torch.testing.assert_close(tensor.cpu(), torch.tensor([1.0, 2.0]))


@pytest.mark.anyplatform
def test_spawn_keeps_exported_storage_alive():
    ctx = mp.get_context("spawn")
    gate = ctx.Event()
    tensor = torch.tensor([1.0, 2.0], device="flagos:0")
    process = ctx.Process(target=_check_retained_storage, args=(tensor, gate))
    try:
        if _platform.build_info().platform == "dcu":
            process.start()
            del tensor
            reuse = torch.full((2,), 30.0, device="flagos:0")
            torch.flagos.synchronize(0)
            gate.set()
            process.join(timeout=120)
            assert process.exitcode == 0
            torch.testing.assert_close(reuse.cpu(), torch.full((2,), 30.0))
        else:
            with pytest.raises(RuntimeError, match=_FLAGOS_ERROR):
                process.start()
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=30)
        process.close()


@pytest.mark.anyplatform
def test_forking_pickler_rejects_flagos_storage():
    tensor = torch.tensor([1.0, 2.0], device="flagos:0")
    with pytest.raises(RuntimeError, match=_FLAGOS_ERROR):
        ForkingPickler.dumps(tensor.untyped_storage())


@pytest.mark.anyplatform
def test_spawn_preserves_cpu_tensor_sharing():
    tensor = torch.tensor([1.0, 2.0], device="cpu")
    process = mp.get_context("spawn").Process(target=_increment, args=(tensor,))
    process.start()
    try:
        process.join(timeout=60)
        assert process.exitcode == 0
        torch.testing.assert_close(tensor, torch.tensor([2.0, 3.0], device="cpu"))
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=30)
        process.close()
