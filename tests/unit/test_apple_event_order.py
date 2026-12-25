# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise Metal event ordering with explicitly completed host command buffers."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS Metal headers")
def test_apple_event_rerecord_across_queues(tmp_path):
    if not shutil.which("xcrun"):
        pytest.skip("Apple command line tools unavailable")
    root = Path(__file__).resolve().parents[2]
    runtime = root / "csrc/runtime/accelerator/apple"
    executable = tmp_path / "event_order"
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-std=c++17",
            "-fno-objc-arc",
            "-I",
            root / "csrc/include",
            "-I",
            runtime,
            runtime / "stream.mm",
            runtime / "mps_runtime.mm",
            Path(__file__).with_name("apple_event_order.mm"),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            executable,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([executable], check=True, timeout=10)
