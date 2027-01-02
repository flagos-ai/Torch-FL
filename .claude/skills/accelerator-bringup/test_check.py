"""Run directly from this directory or via unittest discovery."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from check import parse_routes, read_config, targets, validate_evidence

HERE = Path(__file__).resolve().parent


def cli(*arguments):
    return subprocess.run(
        [sys.executable, "-B", HERE / "check.py", *arguments],
        text=True,
        capture_output=True,
        check=False,
    )


class CheckTests(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(
            targets(
                parse_routes(
                    "# cuda\nmm = flaggems; BFloat16:nvidia # boxing\nabs = none"
                )
            ),
            {"flaggems": 1, "none": 1, "nvidia": 1},
        )

    def test_invalid(self):
        for rhs in (
            "cuda",
            "BOXING",
            "none; Float:cuda",
            "none; Half:boxing",
            "flaggems; Float:none",
            "flaggems; Undefined:nvidia",
            "none; unknown:flaggems",
            "none; Half,half:flaggems",
            "none; Float,:flaggems",
            "",
            "x;",
        ):
            with self.subTest(rhs=rhs), self.assertRaises(ValueError):
                parse_routes("mm = " + rhs)
        with self.assertRaises(ValueError):
            parse_routes("# empty")

    def test_unknown(self):
        with self.assertRaisesRegex(ValueError, "unknown platform"):
            read_config("missing-platform")

    def test_synthetic_policy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {
                "vendor": "example",
                "runtime_dir": "demo",
                "registration": {"base": "claim.inc"},
            }
            (root / "cmake").mkdir()
            (root / "cmake/flagos_platforms.json").write_text(
                json.dumps({"accelerators": {"demo": row}})
            )
            (root / "csrc/runtime/accelerator/demo").mkdir(parents=True)
            claim = root / "csrc/aten/claim.inc"
            claim.parent.mkdir()
            claim.write_text('m.impl("mm", WrapperMm);')
            conf = root / "torch_fl/configs/backends_example.conf"
            conf.parent.mkdir(parents=True)
            conf.write_text("mm = flagos_python")
            with self.assertRaisesRegex(ValueError, "flagos_python"):
                read_config("demo", root)
            _, table = read_config("demo", root, inventory_only=True)
            self.assertEqual(targets(table), {"flagos_python": 1})
            for rhs in ("boxing", "cuda", "flaggems; Float:cuda", "none; Half:boxing"):
                conf.write_text("mm = " + rhs)
                for inventory_only in (True, False):
                    with self.subTest(
                        rhs=rhs, inventory_only=inventory_only
                    ), self.assertRaisesRegex(ValueError, "forbidden"):
                        read_config("demo", root, inventory_only=inventory_only)
            claim.unlink()
            with self.assertRaisesRegex(ValueError, "missing fragment"):
                read_config("demo", root)

    def test_tsingmicro_inventory(self):
        vendor, table = read_config("tsingmicro", inventory_only=True)
        self.assertEqual(vendor, "tsingmicro")
        self.assertEqual(table["mm"][""], "flaggems")
        result = cli("tsingmicro", "--inventory-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"Inventory only {targets(table)}")
        if "flagos_python" in targets(table):
            result = cli("tsingmicro")
            self.assertEqual(result.returncode, 1)
            self.assertIn("flagos_python", result.stderr)
            self.assertFalse(result.stdout)

    def test_bpu_strict(self):
        vendor, table = read_config("bpu")
        self.assertEqual(vendor, "drobotics")
        self.assertEqual(table["abs"][""], vendor)
        self.assertIn("none", targets(table))
        result = cli("bpu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Static routes only", result.stdout)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.vendor, self.table = read_config("bpu")
        # Synthetic fields exercise validation only. No run is asserted.
        self.row = {
            "platform": "bpu",
            "vendor": "drobotics",
            "operator": "abs",
            "revision": "a" * 40,
            "wheel_sha256": "b" * 64,
            "dtype": "Float",
            "configured_route": "drobotics",
            "observed_route": "drobotics",
            "cpu_fallback": False,
            "device": "flagos:0",
            "status": "passed",
            "shared_case": "tests/integration/common/test_example.py::test_abs",
            "command": "pytest tests/integration/common/test_example.py::test_abs",
            "expected": "torch.abs([-1.0]) == [1.0]",
            "observed": "max error 0",
            "run_url": "https://ci.example.invalid/runs/1",
        }

    def validate(self, row):
        validate_evidence(row, "bpu", self.vendor, self.table)

    def test_required_fields(self):
        for field in self.row:
            row = self.row.copy()
            del row[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                self.validate(row)
            for value in ("", "   ", None, "pending", "<fill>"):
                with self.subTest(field=field, value=value), self.assertRaises(
                    ValueError
                ):
                    self.validate({**self.row, field: value})

    def test_mismatched_evidence(self):
        for field, value in (
            ("revision", "main"),
            ("wheel_sha256", "wrong"),
            ("platform", "cuda"),
            ("vendor", "bpu"),
            ("operator", "abs.missing"),
            ("configured_route", "none"),
            ("observed_route", "cuda"),
            ("cpu_fallback", True),
            ("cpu_fallback", 0),
            ("device", "cpu:0"),
            ("device", "meta"),
            ("hardware_verified", True),
            ("run_url", "not-a-run"),
            ("shared_case", "test_abs"),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.validate({**self.row, field: value})

    def test_dtype_and_fallback(self):
        self.table = parse_routes("abs = none; Float,Half:drobotics")
        self.validate(self.row)
        with self.assertRaisesRegex(ValueError, "routes"):
            self.validate(
                {
                    **self.row,
                    "dtype": "Double",
                    "configured_route": "none",
                    "observed_route": "none",
                }
            )

    def test_device_and_dtype_fields(self):
        for value in ("flagos", "flagos:1", "privateuseone", "privateuseone:0"):
            self.validate({**self.row, "device": value})
        for value in ("meta:0", "unknown", "unknown:0", "null", "flagos:-1", "cuda:0"):
            with self.subTest(device=value), self.assertRaisesRegex(
                ValueError, "device"
            ):
                self.validate({**self.row, "device": value})
        for value in ("Undefined", "UNKNOWN", "unknown", "null", "None", "NumOptions"):
            with self.subTest(dtype=value), self.assertRaisesRegex(ValueError, "dtype"):
                self.validate({**self.row, "dtype": value})

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "row.json"
            path.write_text(json.dumps(self.row))
            result = cli("bpu", "--evidence", path)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = json.loads(result.stdout)
            self.assertEqual(output["row"], self.row)
            self.assertEqual(output["validation"], "fields_only")
            self.assertIs(output["hardware_verified"], False)
            self.assertEqual(
                cli("bpu", "--inventory-only", "--evidence", path).returncode, 2
            )
            path.write_text(json.dumps({**self.row, "observed": " "}))
            result = cli("bpu", "--evidence", path)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(result.stdout)
            self.assertIn("unfinished observed", result.stderr)
            path.write_text(
                (HERE / "template.md").read_text().split("```json\n")[1].split("```")[0]
            )
            self.assertEqual(set(json.loads(path.read_text())), set(self.row))
            result = cli("bpu", "--evidence", path)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(result.stdout)
            self.assertIn("status passed", result.stderr)


if __name__ == "__main__":
    unittest.main()
