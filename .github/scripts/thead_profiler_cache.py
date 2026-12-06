# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Snapshot the T-Head profiler's compiled kernels and tuning results."""

import ast
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import subprocess
from contextlib import closing
from tempfile import TemporaryDirectory


_GROUP = "__grp__"
_NAMES = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
# Keep the profiler's addition to the existing compiler artifact bounded.
_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
_MANIFEST = "cohort.json"


def compiler_environment(directory, environment):
    """Keep the PPU compiler identity stable across host CPU types."""
    tools = Path(environment["PPU_SDK"]) / "bin"
    compiler = Path(environment.get("TRITON_PPU_LLC_PATH") or tools / "ppu-llc")
    formatter = Path(
        environment.get("TRITON_IR_FORMATTER_PATH") or tools / "llvm-irformatter"
    )
    compiler, formatter = compiler.resolve(strict=True), formatter.resolve(strict=True)
    version = subprocess.check_output(
        [str(compiler), "--version"], env=environment, text=True, timeout=5
    )
    if not version.strip():
        raise ValueError("The PPU compiler reported an empty version")
    # FlagTree includes this text in its key. The diagnostic host CPU name
    # changes across CPU and hardware runners even with identical PPU tools.
    lines = [
        line
        for line in version.splitlines()
        if not line.lstrip().startswith("Host CPU:")
    ]
    for path in (compiler, formatter):
        with path.open("rb") as tool:
            lines.append(hashlib.file_digest(tool, "sha256").hexdigest())
    identity = "\n".join(lines) + "\n"
    wrapper = directory / "ppu-llc"
    wrapper.write_text(
        "#!/bin/sh\n"
        'if [ "$#" -eq 1 ] && [ "$1" = "--version" ]; then\n'
        f"    printf '%s' {shlex.quote(identity)}\n"
        "else\n"
        f'    exec {shlex.quote(str(compiler))} "$@"\n'
        "fi\n"
    )
    wrapper.chmod(0o700)
    return {
        "TRITON_PPU_LLC_PATH": str(wrapper),
        "TRITON_IR_FORMATTER_PATH": str(formatter),
    }


def compiler_cohort(suite, compiler, target, versions):
    """Use the exact profiler shape without loading Torch or the wheel here."""
    source = suite / "profiler_support.py"
    for node in ast.parse(source.read_bytes(), filename=str(source)).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(name, ast.Name) and name.id == "PROFILER_MM_SIZE"
            for name in node.targets
        ):
            size = ast.literal_eval(node.value)
            if type(size) is int and size > 0:
                return {
                    "compiler": compiler,
                    "size": size,
                    "target": target,
                    "versions": versions,
                }
    raise ValueError("Could not read the T-Head profiler matrix size")


def _cache_files(directory):
    hashes = {}
    size = 0
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in T-Head profiler cache")
        if path.is_dir() or path == directory / _MANIFEST:
            continue
        if not path.is_file():
            raise ValueError("Unexpected file type in T-Head profiler cache")
        size += path.stat().st_size
        if size > _MAX_PAYLOAD_BYTES:
            raise ValueError("T-Head profiler cache exceeds the artifact budget")
        hashes[path.relative_to(directory).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return hashes


def _snapshot_database(source, destination):
    # FlagGems uses WAL mode and completed writes can still be in the journal
    # after pytest exits. SQLite's backup includes them in one standalone file.
    try:
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as reader:
            with closing(sqlite3.connect(destination)) as writer:
                reader.backup(writer)
    except sqlite3.Error as error:
        raise ValueError(f"Invalid FlagGems tuning cache {source.name}") from error


def _copy_cache(source, stage, installed=None, *, include_tuning=True):
    if source.is_symlink() or any(
        (source / path).is_symlink()
        for path in ("triton", "flaggems", "flaggems/config_cache")
    ):
        raise ValueError("Invalid T-Head profiler cache directory")
    size = 0

    def copy(source_file, relative, *, snapshot_database=False):
        nonlocal size
        if source_file.is_symlink() or not source_file.is_file():
            raise ValueError(f"Invalid T-Head profiler cache member {relative}")
        member_size = source_file.stat().st_size
        if snapshot_database:
            journal = source_file.with_name(source_file.name + "-wal")
            if journal.is_symlink():
                raise ValueError(f"Invalid FlagGems tuning journal {journal.name}")
            if journal.exists():
                member_size += journal.stat().st_size
        if size + member_size > _MAX_PAYLOAD_BYTES:
            raise ValueError("T-Head profiler cache exceeds the artifact budget")
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if snapshot_database:
            _snapshot_database(source_file, target)
        else:
            shutil.copyfile(source_file, target)
        size += target.stat().st_size

    kernels = 0
    for group in sorted(source.glob(f"triton/*/{_GROUP}*.json")):
        relative = group.relative_to(source)
        metadata = group.name.removeprefix(_GROUP)
        binary = metadata.removesuffix(".json") + ".hgbin"
        if (
            group.is_symlink()
            or group.parent.is_symlink()
            or not _NAMES.fullmatch(group.parent.name)
            or not _NAMES.fullmatch(metadata)
        ):
            raise ValueError(f"Invalid T-Head profiler cache group {relative}")
        children = json.loads(group.read_text())["child_paths"]
        if not isinstance(children, dict):
            raise ValueError(f"Invalid T-Head profiler cache index {relative}")
        members = (metadata, binary)
        if not all(name in children for name in members):
            continue
        # Triton writes absolute paths in this index. Use only the two known
        # siblings and construct fresh paths when installing the snapshot.
        for name in members:
            copy(group.parent / name, relative.parent / name)
        parent = installed / relative.parent if installed is not None else Path()
        (stage / relative).write_text(
            json.dumps({"child_paths": {name: str(parent / name) for name in members}})
        )
        kernels += 1

    if not include_tuning:
        return kernels
    for database in sorted(source.glob("flaggems/config_cache/TunedConfig_*.db")):
        if database.parent.is_symlink() or not _NAMES.fullmatch(database.name):
            raise ValueError("Invalid FlagGems tuning cache path")
        copy(
            database, database.relative_to(source), snapshot_database=installed is None
        )
    return kernels


def restore_profiler_cache(source, destination, cohort, *, include_tuning=True):
    marker = source / _MANIFEST
    if source.is_symlink() or marker.is_symlink() or not marker.is_file():
        return 0
    payload = json.loads(marker.read_text())
    if not isinstance(payload, dict) or payload.get("cohort") != cohort:
        return 0
    if payload.get("files") != _cache_files(source):
        raise ValueError("T-Head profiler cache files differ from their manifest")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "cache"
        stage.mkdir()
        kernels = _copy_cache(
            source, stage, installed=destination, include_tuning=include_tuning
        )
        if kernels:
            stage.rename(destination)
    return kernels


def save_profiler_cache(source, destination, cohort, *, include_tuning=True):
    if destination.is_symlink():
        raise ValueError("Invalid T-Head profiler cache destination")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "cache"
        stage.mkdir()
        kernels = _copy_cache(source, stage, include_tuning=include_tuning)
        if kernels:
            manifest = {"cohort": cohort, "files": _cache_files(stage)}
            (stage / _MANIFEST).write_text(json.dumps(manifest, sort_keys=True))
            if destination.exists():
                shutil.rmtree(destination)
            stage.rename(destination)
    return kernels
