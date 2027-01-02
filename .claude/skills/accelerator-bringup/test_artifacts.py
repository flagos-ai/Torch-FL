"""Tests for check.py route summaries, wheel artifacts, and evidence rows."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from check import parse_routes, summarize_routes

ROOT = Path(__file__).resolve().parents[3]
CHECK = Path(__file__).with_name("check.py")
SOURCE_CONF = ROOT / "torch_fl/configs/backends_biren.conf"

SHARED_CASE = (
    "tests/integration/common/test_stream.py::"
    "test_record_stream_covers_later_consumer_work"
)
EAGER_CASE = "tests/integration/test_eager_ops.py::test_matrix_product"


class CheckArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.source = SOURCE_CONF.read_text()
        self.disabled = "".join(f"{op} = none\n" for op in parse_routes(self.source))

    def run_check(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(CHECK), *(str(arg) for arg in args)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def make_wheel(
        self, name, *, platform="biren", kernels=("vendor",), conf_text=None
    ):
        path = self.tmp / name
        compatibility = {"platform": platform, "build": {"kernels": list(kernels)}}
        conf = self.source if conf_text is None else conf_text
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("torch_fl/compatibility.json", json.dumps(compatibility))
            archive.writestr("torch_fl/configs/backends_biren.conf", conf)
        return path

    def make_row(self, wheel, **changes):
        dtype = "Half"
        row = {
            "platform": "biren",
            "vendor": "biren",
            "revision": "1" * 40,
            "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "operator": "mm",
            "dtype": dtype,
            "compute_dtype": "Float",
            "input_dtype": dtype,
            "output_dtype": dtype,
            "accumulation_dtype": "Float",
            "precision_path": "promoted",
            "configured_route": "biren",
            "observed_route": "biren",
            "device": "flagos:0",
            "cpu_fallback": False,
            "shared_case": SHARED_CASE,
            "eager_case": EAGER_CASE,
            "command": (
                "python3 -m pytest "
                "tests/integration/test_eager_ops.py::test_matrix_product -q"
            ),
            "expected": "matches the reference within rtol=1e-3 and atol=1e-3",
            "observed": "maximum absolute error 0.0; output device flagos:0",
            "run_url": "https://example.invalid/runs/biren-matmul-1",
            "status": "passed",
        }
        row.update(changes)
        return row

    def run_evidence(self, row, wheel, name="row.json"):
        path = self.tmp / name
        path.write_text(json.dumps(row))
        return self.run_check("biren", "--evidence", path, "--wheel", wheel)

    def test_counts_distinguish_overloads_and_dtypes(self):
        table = parse_routes(
            "mm = none; Float,Half,BFloat16:biren\nneg = none; Float:biren\nadd.Tensor = none"
        )
        self.assertEqual(
            summarize_routes(table),
            {
                "operators": 3,
                "accelerated_operators": 2,
                "base_targets": {"none": 3},
                "dtype_targets": {"biren": 4},
            },
        )
        proc = self.run_check("biren", "--summary")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertGreaterEqual(summary["accelerated_operators"], 3)
        self.assertGreaterEqual(summary["dtype_targets"]["biren"], 9)
        self.assertFalse(summary["hardware_verified"])

    def test_wheel_variants(self):
        wheel = self.make_wheel("on.whl")
        row = self.make_row(wheel)
        proc = self.run_evidence(row, wheel)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        output = json.loads(proc.stdout)
        self.assertEqual(output["validation"], "fields_and_artifact")
        self.assertIs(output["hardware_verified"], False)
        off = self.make_wheel("off.whl", kernels=(), conf_text=self.disabled)
        proc = self.run_check("biren", "--wheel", off, "--summary")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["accelerated_operators"], 0)
        # Even a matching digest cannot authorize a disabled route.
        self.assertIn("routes", self.run_evidence(self.make_row(off), off).stderr)
        self.assertNotEqual(
            self.run_check("biren", "--wheel", off, "--inventory-only").returncode, 0
        )

    def test_mismatched_wheels(self):
        for overrides in (
            {"platform": "other"},
            {"kernels": ["biren"]},
            {"kernels": []},
            {"conf_text": self.disabled},
            {"conf_text": "mm = biren"},
            {"conf_text": self.source.replace("BFloat16:biren", "BFloat16:cuda")},
        ):
            wheel = self.make_wheel("bad.whl", **overrides)
            self.assertNotEqual(self.run_check("biren", "--wheel", wheel).returncode, 0)

    def test_evidence_rejects_contradictions(self):
        wheel = self.make_wheel("on.whl")
        for field, value in (
            ("wheel_sha256", "a" * 64),
            ("compute_dtype", "Undefined"),
            ("input_dtype", "BFloat16"),
            ("output_dtype", ""),
            ("accumulation_dtype", "none"),
            ("precision_path", "native"),
            ("precision_path", "pending"),
            ("shared_case", "tests/integration/common/test_missing.py::test_mm"),
            ("eager_case", "tests/integration/test_eager_ops.py::test_missing"),
            (
                "eager_case",
                "tests/integration/../test_eager_ops.py::test_matrix_product",
            ),
        ):
            with self.subTest(field=field):
                row = self.make_row(wheel, **{field: value})
                self.assertNotEqual(self.run_evidence(row, wheel).returncode, 0)


if __name__ == "__main__":
    unittest.main()
