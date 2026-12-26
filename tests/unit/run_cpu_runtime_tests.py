# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run Python runtime contracts in a dedicated CPU-only pytest process."""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys
from types import ModuleType

import pytest


def main():
    # Import the Python sources without starting the hardware runtime from
    # torch_fl/__init__.py. The suites mock the native calls they exercise.
    source = Path(__file__).resolve().parents[2] / "torch_fl"
    spec = ModuleSpec("torch_fl", loader=None, is_package=True)
    spec.submodule_search_locations = [str(source)]
    package = module_from_spec(spec)
    package.__file__ = str(source / "__init__.py")
    package._C = ModuleType("torch_fl._C")
    sys.modules["torch_fl"] = package
    sys.modules["torch_fl._C"] = package._C
    return pytest.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
