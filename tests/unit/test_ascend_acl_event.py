# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""ACL's event query APIs disagree on the integer that means complete."""

import ctypes
import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "name,complete", [("aclrtQueryEventStatus", 1), ("aclrtQueryEventWaitStatus", 0)]
)
def test_acl_event_query_uses_matching_enum(name, complete):
    path = (
        Path(__file__).resolve().parents[2]
        / "torch_fl/accelerator/ascend/acl_stream.py"
    )
    spec = importlib.util.spec_from_file_location("acl_stream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    acl = Mock()
    if name == "aclrtQueryEventWaitStatus":
        del acl.aclrtQueryEventStatus
    acl.aclrtCreateEventWithFlag.return_value = 0

    def query(handle, status):
        ctypes.cast(status, ctypes.POINTER(ctypes.c_int))[0] = result
        return error

    query.__name__ = name
    setattr(acl, name, query)
    module._acl = acl
    module._configure_acl()
    event = module.AclEvent()
    error = 0
    for result in (0, 1):
        assert event.query() is (result == complete)
    error = 123
    with pytest.raises(RuntimeError, match=f"{name} failed with code 123"):
        event.query()
