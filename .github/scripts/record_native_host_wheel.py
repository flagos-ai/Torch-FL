# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Record the verified native host wheel and its installed package."""

import argparse
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import zipfile


def installed_wheel():
    installed = distribution("torch_fl")
    direct_url = json.loads(installed.read_text("direct_url.json") or "{}")
    archive = direct_url.get("archive_info", {})
    expected = archive.get("hashes", {}).get("sha256")
    if expected is None:
        expected = archive.get("hash", "").removeprefix("sha256=")
    return str(Path(installed.locate_file("torch_fl")).resolve()), expected


def verify_install(evidence: Path):
    record = json.loads((evidence / "wheel.json").read_text())
    plan = json.loads(os.environ.get("CI_PLAN_CONTEXT") or "{}")
    if record["plan"] != plan:
        raise ValueError("the installed native host wheel belongs to a different plan")
    package, sha256 = installed_wheel()
    if not sha256 or (package, sha256) != (record["package"], record["sha256"]):
        raise ValueError(
            "the installed torch_fl package does not match the verified wheel"
        )


def record_wheel(wheel: Path, evidence: Path):
    digest = hashlib.sha256()
    with wheel.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    sha256 = digest.hexdigest()

    package, expected = installed_wheel()
    if sha256 != expected:
        raise ValueError(
            "the installed torch_fl archive does not match the tested wheel"
        )

    # Read the wheel without importing the package or its native libraries.
    with zipfile.ZipFile(wheel) as bundle:
        names = ["torch_fl/_build_config.py", "torch_fl/compatibility.json"]
        names.extend(
            name
            for name in bundle.namelist()
            if name.startswith("torch_fl/native_host/_generated/")
            and name.endswith(("manifest.json", "coverage.json", "diagnostics.json"))
        )
        for name in names:
            path = evidence / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.read(name))

    record = {
        "wheel": wheel.name,
        "sha256": sha256,
        "package": package,
        "plan": json.loads(os.environ.get("CI_PLAN_CONTEXT") or "{}"),
    }
    (evidence / "wheel.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--wheel", type=Path)
    action.add_argument("--verify-installed", action="store_true")
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    if args.verify_installed:
        verify_install(args.evidence)
    else:
        record_wheel(args.wheel, args.evidence)
