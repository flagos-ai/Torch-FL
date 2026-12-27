# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, call


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".github/scripts/prepare_ascend_native_host_toolchain.py"
)
download_layer = runpy.run_path(str(SCRIPT))["download_layer"]
DIGEST = "sha256:" + hashlib.sha256(b"verified").hexdigest()


class TestLayerDownload(unittest.TestCase):
    def test_retry_same_pin_after_bad_response(self):
        for first in (BytesIO(b"truncated"), IncompleteRead(b"partial")):
            with self.subTest(first=first), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                get = Mock(side_effect=[first, BytesIO(b"verified")])
                download_layer(get, root, 2, DIGEST)
                self.assertEqual(get.call_args_list, [call(f"blobs/{DIGEST}")] * 2)
                self.assertEqual((root / "layer-2.tar.gz").read_bytes(), b"verified")
                self.assertEqual(len(list(root.iterdir())), 1)

    def test_second_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            get = Mock(side_effect=[BytesIO(b"bad"), BytesIO(b"still bad")])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_layer(get, root, 2, DIGEST)
            self.assertEqual(list(root.iterdir()), [])
            self.assertEqual(get.call_count, 2)
