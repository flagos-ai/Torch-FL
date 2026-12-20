# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Locate and import test modules without starting the torch_fl runtime."""

import importlib
import importlib.util
from pathlib import Path
import sys


def torch_fl_source(relative):
    checkout = Path(__file__).resolve().parents[2] / "torch_fl"
    if checkout.is_dir():
        return checkout / relative
    spec = importlib.util.find_spec("torch_fl")
    if spec is None or spec.origin is None:
        raise ImportError("Expected a torch_fl checkout or installed wheel")
    return Path(spec.origin).resolve().parent / relative


def import_native_host(name):
    package = "_native_host_unit_test"
    if package not in sys.modules:
        root = torch_fl_source("native_host")
        spec = importlib.util.spec_from_file_location(package, root / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
    return importlib.import_module(f"{package}.{name}")
