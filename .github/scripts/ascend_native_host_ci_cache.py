#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the Ascend Native Host wheel or prepare its optional compiler cache."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time


CCACHE_VERSION = "4.14.3"
CCACHE_SHA256 = "4b0ecece7929cbaf548ff1ab9a24074b240132ab8176bc3865a27d88c457a0d8"
MANIFEST_NAME = "cache-manifest.json"


def cache_namespace(source):
    scope = [
        os.environ.get("GITHUB_REPOSITORY", ""),
        "ascend-native-host-cache-v2",
        CCACHE_VERSION,
    ]
    for distribution in ("torch", "flag-gems", "flagtree", "setuptools", "packaging"):
        try:
            scope.append(importlib.metadata.version(distribution))
        except importlib.metadata.PackageNotFoundError:
            scope.append(None)
    scope.extend(
        (
            os.environ.get("TORCH_FL_CI_IMAGE", ""),
            platform.machine(),
            sysconfig.get_config_var("SOABI"),
            hashlib.sha256(
                (source / ".github/version-pins.env").read_bytes()
            ).hexdigest(),
        )
    )
    return hashlib.sha256(json.dumps(scope).encode()).hexdigest()


def snapshot_files(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Native Host cache directory is missing or invalid")
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in Native Host cache: {relative}")
        # upload-artifact's default excludes hidden paths such as the Cython lock.
        if relative.as_posix() == MANIFEST_NAME or any(
            part.startswith(".") for part in relative.parts
        ):
            continue
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[relative.as_posix()] = digest.hexdigest()
    if not any(name.startswith(("cython/compiler/", "objects/")) for name in files):
        raise ValueError("Native Host cache has no compiler entries")
    return files


def seal_snapshot(directory, source):
    path = directory / MANIFEST_NAME
    if path.is_symlink():
        raise ValueError("Native Host cache manifest is a symlink")
    manifest = {
        "namespace": cache_namespace(source),
        "files": snapshot_files(directory),
    }
    path.write_text(json.dumps(manifest, sort_keys=True) + "\n")


def verify_snapshot(directory, source):
    path = directory / MANIFEST_NAME
    if path.is_symlink():
        raise ValueError("Native Host cache manifest is a symlink")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("namespace") != cache_namespace(
        source
    ):
        raise ValueError("Native Host cache build cohort differs")
    files = snapshot_files(directory)
    if manifest.get("files") != files:
        raise ValueError("Native Host cache contents differ from their manifest")
    print(f"Verified {len(files)} Native Host cache files.", flush=True)


def prepare_ccache(cache_root, temporary):
    """Use the image's pinned ccache or a verified copy of the upstream release."""
    installed = shutil.which("ccache")
    if installed:
        info = subprocess.run(
            [installed, "--version"], capture_output=True, text=True, timeout=5
        )
        if info.returncode == 0 and info.stdout.startswith(
            f"ccache version {CCACHE_VERSION}\n"
        ):
            return Path(installed)

    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise ValueError("the pinned Ascend ccache requires Linux AArch64")
    release = f"ccache-{CCACHE_VERSION}-linux-aarch64-musl-static"
    name = f"{release}.tar.gz"
    url = f"https://github.com/ccache/ccache/releases/download/v{CCACHE_VERSION}/{name}"
    saved_archive = cache_root / name
    data = saved_archive.read_bytes() if saved_archive.is_file() else b""
    if hashlib.sha256(data).hexdigest() != CCACHE_SHA256:
        with tempfile.TemporaryDirectory(dir=cache_root) as staging:
            archive = Path(staging) / name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--connect-timeout",
                    "5",
                    "--max-time",
                    "20",
                    "--output",
                    str(archive),
                    url,
                ],
                check=True,
                timeout=25,
            )
            data = archive.read_bytes()
            if hashlib.sha256(data).hexdigest() != CCACHE_SHA256:
                raise ValueError("ccache archive SHA256 differs from its release pin")
            archive.replace(saved_archive)

    binary = temporary / "ccache"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        with bundle.extractfile(f"{release}/ccache") as source, binary.open(
            "wb"
        ) as out:
            shutil.copyfileobj(source, out)
    binary.chmod(0o755)
    return binary


def cache_environment(source, temporary, resources, root):
    objects = root / "objects"
    cython = root / "cython"
    environment = os.environ.copy()
    environment.pop("CYTHON_CACHE_DIR", None)
    environment.pop("_TORCH_FL_NATIVE_HOST_CCACHE", None)
    environment["_TORCH_FL_CI_STRIP_CYTHON_DEBUG"] = "1"
    try:
        cython.mkdir(parents=True, exist_ok=True)
        # Cython writes each entry through a fixed temporary filename.
        lock = resources.enter_context((cython / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (cython / "compiler").mkdir(exist_ok=True)
        with tempfile.TemporaryFile(dir=cython / "compiler"):
            pass
        environment["CYTHON_CACHE_DIR"] = str(cython)
    except OSError as error:
        print(f"::warning::Ascend Cython cache unavailable ({error}).", flush=True)

    try:
        objects.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=objects):
            pass
        binary = prepare_ccache(root, temporary)
        config = temporary / "ccache.conf"
        config.touch()
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        print(f"::warning::Native Host ccache unavailable ({error}).", flush=True)
        return environment

    # setup.py configures CMake in a fresh build directory before it compiles
    # the generated Native Host extensions.
    for language in ("C", "CXX"):
        environment.setdefault(f"CMAKE_{language}_COMPILER_LAUNCHER", str(binary))
    environment["_TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS"] = sysconfig.get_config_var(
        "INCLUDEPY"
    )
    return {
        **environment,
        "_TORCH_FL_NATIVE_HOST_CCACHE": str(binary),
        "CCACHE_BASEDIR": str(source),
        "CCACHE_COMPILERCHECK": "content",
        "CCACHE_CONFIGPATH": str(config),
        "CCACHE_DIR": str(objects),
        "CCACHE_MAXSIZE": "4G",
        "CCACHE_NAMESPACE": cache_namespace(source),
        "CCACHE_STATSLOG": str(temporary / "ccache.stats"),
    }


def cache_stats(environment):
    if not Path(environment["CCACHE_STATSLOG"]).is_file():
        return {}
    result = subprocess.run(
        [environment["_TORCH_FL_NATIVE_HOST_CCACHE"], "--print-log-stats"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return {
        name: int(value)
        for name, value in (line.split() for line in result.stdout.splitlines())
    }


def build(evidence, wheel_directory):
    start = time.monotonic()
    stats = {}
    with tempfile.TemporaryDirectory(
        prefix="torch-fl-ccache.", dir=os.environ.get("RUNNER_TEMP")
    ) as temporary, ExitStack() as resources:
        directory = Path(os.environ["TORCH_FL_CI_NATIVE_HOST_CACHE_DIR"]).resolve()
        environment = cache_environment(
            Path.cwd(), Path(temporary), resources, directory
        )
        build_start = time.monotonic()
        result = subprocess.run(
            [
                sys.executable,
                "setup.py",
                "bdist_wheel",
                "--dist-dir",
                str(wheel_directory),
            ],
            env=environment,
        )
        duration = time.monotonic() - build_start
        ccache_enabled = "_TORCH_FL_NATIVE_HOST_CCACHE" in environment
        if ccache_enabled:
            try:
                stats = cache_stats(environment)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"::warning::Could not read ccache statistics ({error}).")
    report = {
        "ccache_enabled": ccache_enabled,
        "cython_enabled": bool(environment.get("CYTHON_CACHE_DIR")),
        "prepare_seconds": round(build_start - start, 2),
        "build_seconds": round(duration, 2),
        "source": os.environ.get("TORCH_FL_CI_NATIVE_HOST_CACHE_SOURCE", "local"),
        "ccache": stats,
    }
    message = json.dumps(report)
    print(f"Native Host build cache: {message}")
    (evidence / "native-host-cache.json").write_text(message + "\n")
    return result.returncode


def prebuild_cpython(directory):
    directory = directory.resolve()
    source = Path.cwd()
    with tempfile.TemporaryDirectory(
        prefix="torch-fl-ascend-cpython.", dir=os.environ.get("RUNNER_TEMP")
    ) as temporary, ExitStack() as resources:
        environment = cache_environment(source, Path(temporary), resources, directory)
        compiler_cache = environment.get("_TORCH_FL_NATIVE_HOST_CCACHE")
        if not compiler_cache or not environment.get("CYTHON_CACHE_DIR"):
            raise ValueError(
                "The Ascend CPython prebuild requires both compiler caches"
            )
        environment.update(
            CCACHE_BASEDIR=temporary,
            GEMS_VENDOR="ascend",
            FLAGTREE_BACKEND="ascend",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            PYTHONDONTWRITEBYTECODE="1",
        )
        compiler = shlex.quote(compiler_cache)
        prefix_map = shlex.quote(f"-ffile-prefix-map={temporary}=.")
        for language in ("CC", "CXX"):
            if command := environment.get(language) or sysconfig.get_config_var(
                language
            ):
                environment[language] = f"{compiler} {command} {prefix_map}"
        subprocess.run(
            [
                sys.executable,
                str(source / ".github/scripts/prebuild_ascend_native_hosts.py"),
                temporary,
            ],
            env=environment,
            check=True,
        )
        print(f"Ascend CPython prebuild ccache: {json.dumps(cache_stats(environment))}")
    seal_snapshot(directory, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--prebuild-cpython", action="store_true")
    parser.add_argument("--wheel-dir", type=Path)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if not (args.seal or args.verify or args.prebuild_cpython):
        return build(args.path, args.wheel_dir or args.path)
    try:
        if args.prebuild_cpython:
            prebuild_cpython(args.path)
        elif args.seal:
            seal_snapshot(args.path, Path.cwd())
        else:
            verify_snapshot(args.path, Path.cwd())
    except (OSError, TypeError, ValueError, subprocess.SubprocessError) as error:
        print(f"::warning::Native Host cache snapshot unavailable ({error}).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
