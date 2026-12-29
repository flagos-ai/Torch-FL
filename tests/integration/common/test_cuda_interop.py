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

"""CUDA interoperability and graph capture on Native Host wheels."""

import ctypes

import pytest
import torch

from torch_fl._platform import build_info, detect_platform


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("dtype", ctypes.c_uint32),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


@pytest.fixture
def native_device():
    if detect_platform() == "cuda" and build_info().native_hosts:
        return torch.device("flagos", torch.flagos.current_device())
    return None


@pytest.mark.anyplatform
def test_cuda_dlpack_storage_and_metadata(native_device):
    if native_device is None:
        with pytest.raises(NotImplementedError, match="NVIDIA Native Host"):
            torch.flagos.to_cuda_dlpack(torch.empty(1))
        return

    with pytest.raises(TypeError, match="FlagOS tensor"):
        torch.flagos.to_cuda_dlpack(torch.empty(1))
    with pytest.raises(ValueError, match="detached"):
        torch.flagos.to_cuda_dlpack(
            torch.empty(1, device=native_device, requires_grad=True)
        )

    tensor = torch.empty((4, 6), device=native_device)
    view = tensor[1:, ::2].transpose(0, 1).detach()
    capsule = torch.flagos.to_cuda_dlpack(view)
    get_pointer = ctypes.PYFUNCTYPE(
        ctypes.POINTER(_DLTensor), ctypes.py_object, ctypes.c_char_p
    )(("PyCapsule_GetPointer", ctypes.pythonapi))
    exported = get_pointer(capsule, b"dltensor").contents
    assert (exported.device_type, exported.device_id) == (2, native_device.index)
    assert exported.data + exported.byte_offset == view.data_ptr()
    assert tuple(exported.shape[: exported.ndim]) == tuple(view.shape)
    assert tuple(exported.strides[: exported.ndim]) == view.stride()

    storage_ref = tensor.untyped_storage()._weak_ref()
    try:
        del tensor
        view.set_(torch.empty_like(view))
        assert exported.data + exported.byte_offset != view.data_ptr()
        del view, exported
        assert not torch.UntypedStorage._expired(storage_ref)
        del capsule
        assert torch.UntypedStorage._expired(storage_ref)
    finally:
        torch.UntypedStorage._free_weak_ref(storage_ref)


@pytest.mark.anyplatform
def test_cuda_capture_status_and_raw_stream():
    platform = detect_platform()
    if platform not in {"dcu", "metax"} and (
        platform not in {"cuda", "ppu"} or not build_info().native_hosts
    ):
        with pytest.raises(
            NotImplementedError, match="NVIDIA Native Host or T-Head Native Host"
        ):
            torch.flagos.is_current_stream_capturing()
        return

    native_device = torch.device("flagos", torch.flagos.current_device())
    check_cuda_alias = platform == "cuda" and torch.version.cuda is None
    graph = torch.flagos.CUDAGraph()
    capture_stream = torch.Stream(device=native_device)
    original_stream = torch.flagos.get_raw_stream(native_device)
    assert torch.flagos.is_current_stream_capturing() is False
    with capture_stream:
        x = torch.ones(8, device=native_device)
        x.add_(1)
        capture_stream.synchronize()
        raw = torch.flagos.get_raw_stream(native_device)
        assert raw != original_stream
        if platform == "cuda":
            assert raw == torch.cuda.current_stream().cuda_stream
        assert torch.flagos.is_current_stream_capturing() is False

        def work():
            assert torch.flagos.get_raw_stream(native_device) == raw
            assert torch.flagos.is_current_stream_capturing() is True
            if check_cuda_alias:
                assert torch.cuda.is_current_stream_capturing() is True
            x.add_(1)

        graph.capture(work)
        assert torch.flagos.is_current_stream_capturing() is False
        if check_cuda_alias:
            assert torch.cuda.is_current_stream_capturing() is False
        graph.replay()
        graph.reset()
    assert torch.flagos.get_raw_stream(native_device) == original_stream
    torch.testing.assert_close(x.cpu(), torch.full((8,), 3.0))
