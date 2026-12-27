# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""ACL's event query APIs disagree on the integer that means complete."""

import ctypes
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize(
    "name,complete", [("aclrtQueryEventStatus", 1), ("aclrtQueryEventWaitStatus", 0)]
)
def test_acl_event_query_uses_matching_enum(monkeypatch, extended, name, complete):
    path = (
        Path(__file__).resolve().parents[2]
        / "torch_fl/accelerator/ascend/acl_stream.py"
    )
    spec = importlib.util.spec_from_file_location("acl_stream", path)
    module = importlib.util.module_from_spec(spec)
    acl = Mock()
    if not extended:
        del acl.aclrtCreateEventExWithFlag
    if name == "aclrtQueryEventWaitStatus":
        del acl.aclrtQueryEventStatus
    create = (
        acl.aclrtCreateEventExWithFlag if extended else acl.aclrtCreateEventWithFlag
    )
    create.__name__ = "create"
    create.return_value = 0

    def query(handle, status):
        ctypes.cast(status, ctypes.POINTER(ctypes.c_int))[0] = result
        return error

    query.__name__ = name
    setattr(acl, name, query)
    # The platform-agnostic job has neither Torch nor the Ascend runtime.
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "torch", ModuleType("torch"))
        imports.setattr(ctypes, "CDLL", lambda _: acl)
        spec.loader.exec_module(module)
    event = module.AclEvent()
    assert create.call_args.args[1] == 1
    module.AclEvent(enable_timing=True)
    assert create.call_args.args[1] == (9 if extended else 0)
    error = 0
    for result in (0, 1, 0xFFFF):
        assert event.query() is (result == complete)
    error = 123
    with pytest.raises(RuntimeError, match=f"{name} failed with code 123"):
        event.query()
