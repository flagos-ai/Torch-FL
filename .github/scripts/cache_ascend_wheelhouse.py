# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage one verified Ascend wheel cohort on a persistent runner."""

import argparse
import fcntl
import hashlib
import json
import shutil
from pathlib import Path

from prepare_cpu_torch import digest


def copy_cohort(source, destination, expected_digest):
    manifest = source / "cohort.json"
    if source.is_symlink() or manifest.is_symlink():
        raise ValueError("wheelhouse and manifest must be regular paths")
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise ValueError("manifest differs from the hosted wheel cohort")
    record = json.loads(content)
    wheels = record["files"]
    if record["schema_version"] != 1 or not wheels:
        raise ValueError("invalid wheelhouse manifest")
    if {entry.name for entry in source.iterdir()} != {"cohort.json", *wheels}:
        raise ValueError("wheelhouse files differ from the hosted manifest")

    destination.mkdir()
    (destination / manifest.name).write_bytes(content)
    for name, checksum in wheels.items():
        wheel = source / name
        if (
            Path(name).name != name
            or not name.endswith(".whl")
            or wheel.is_symlink()
            or not wheel.is_file()
        ):
            raise ValueError(f"invalid wheel path: {name}")
        staged = destination / name
        shutil.copyfile(wheel, staged)
        if digest(staged) != checksum:
            raise ValueError(f"wheel checksum differs: {name}")


def remove_slot(directory):
    if not directory.is_symlink() and directory.is_dir():
        shutil.rmtree(directory)
    else:
        directory.unlink(missing_ok=True)


def stage(action, directory, cache_root, expected_digest):
    if cache_root.is_symlink():
        raise ValueError("wheelhouse cache root must be a directory")
    cache_root.mkdir(parents=True, exist_ok=True)
    cache = cache_root / "cohort"
    source, destination = (
        (cache, directory) if action == "restore" else (directory, cache)
    )
    pending = destination.with_name(f".{destination.name}.pending")
    with (cache_root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remove_slot(pending)
        try:
            copy_cohort(source, pending, expected_digest)
            # Publish only a complete copy. Readers take the same lock and
            # install from their own job-local snapshot after it is released.
            if action == "store":
                remove_slot(destination)
            pending.rename(destination)
        finally:
            remove_slot(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("restore", "store"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    args = parser.parse_args()
    try:
        stage(args.action, args.directory, args.cache_root, args.cohort_sha256)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Ascend wheelhouse cache {args.action} unavailable ({error})")
        return 1
    print(f"Ascend wheelhouse cache {args.action} complete ({args.cohort_sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
