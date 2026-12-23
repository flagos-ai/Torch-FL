# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise device collective dispatch without an accelerator or vendor Torch."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def sdk(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "sdk", Path(__file__).resolve().parents[2] / "torch_fl/comm/_flagcx.py"
    )
    module = importlib.util.module_from_spec(spec)
    torch = SimpleNamespace(
        flagos=SimpleNamespace(device=lambda _: nullcontext(), synchronize=Mock()),
        no_grad=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec.loader.exec_module(module)
    return module


def test_load_skips_extension(sdk, tmp_path, monkeypatch):
    package = tmp_path / "flagcx"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('vendor extension')")
    (package / "api.py").write_text("ABI = 42")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        sdk.importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(locate_file=lambda path: tmp_path / path),
    )
    monkeypatch.setitem(sys.modules, "_torch_fl_flagcx_api", None)
    api, library = sdk.load_api()
    assert api.ABI == 42
    assert library == str(package / "lib/libflagcx.so")


def buffer(size, ptr=12):
    result = SimpleNamespace(
        device="flagos:0",
        dtype="float",
        numel=lambda: size,
        is_contiguous=lambda: True,
        data_ptr=lambda: ptr,
    )
    result.contiguous = lambda: result
    return result


@pytest.mark.parametrize(
    ("op", "counts", "extra"),
    [
        ("AllReduce", (4, 4), (3,)),
        ("Reduce", (4, 4), (3, 0)),
        ("Broadcast", (4, 4), (0,)),
        ("AllGather", (4, 8), ()),
        ("ReduceScatter", (8, 4), (3,)),
    ],
)
def test_collective_arguments_and_sync(sdk, monkeypatch, op, counts, extra):
    api = Mock()
    lib = api.FLAGCXLibrary.return_value
    lib.flagcxGetUniqueId.return_value = b"abc"
    api.flagcxDataTypeEnum.from_torch.return_value = 7
    api.flagcxRedOpTypeEnum.from_torch.return_value = 3
    monkeypatch.setattr(sdk, "load_api", lambda: (api, "libflagcx.so"))
    store = Mock()
    store.get.return_value = b"abc"
    comm = sdk.DeviceCollectives(store, 0, 2)
    opts = SimpleNamespace(rootRank=0, rootTensor=0, reduceOp="min")
    comm.run(op, buffer(counts[0]), buffer(counts[1], 16), opts)
    getattr(lib, "flagcx" + op).assert_called_once_with(
        12, 16, 4, 7, *extra, comm.comm, comm.stream
    )
    lib.sync_stream.assert_called_once_with(comm.stream)
    sdk.torch.flagos.synchronize.assert_called_once_with("flagos:0")
    with pytest.raises(ValueError, match="size mismatch"):
        comm.run(op, buffer(4), buffer(9), opts)
    assert lib.flagcxCommInitRank.call_count == 1
