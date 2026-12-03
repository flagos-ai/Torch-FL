# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Populate and consume portable Native Host compiler caches."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time


CACHE_VERSION = "thead-native-host-cpu-cache-v3"
METAX_CACHE_VERSION = "metax-native-host-cache-v1"
CCACHE_RELEASE = "ccache-4.14.3-linux-x86_64-musl-static"
CCACHE_ARCHIVE = f"{CCACHE_RELEASE}.tar.gz"
CCACHE_SHA256 = "e4583fd653b794a480b9915358679a75cdd7a7010dd865eaf4cbdc61e665a3f0"
MANIFEST_NAME = "cache-manifest.json"
CACHE_ERRORS = (
    KeyError,
    OSError,
    ValueError,
    importlib.metadata.PackageNotFoundError,
    tarfile.TarError,
    subprocess.SubprocessError,
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_namespace(source, platform="thead"):
    cohort = {
        "cache": METAX_CACHE_VERSION if platform == "metax" else CACHE_VERSION,
        "repository": os.environ["GITHUB_REPOSITORY"],
        "image": os.environ["TORCH_FL_CI_IMAGE"],
        "python": tuple(sys.version_info[:3]),
        "abi": sysconfig.get_config_var("SOABI"),
        "pins": sha256(source / ".github/version-pins.env"),
        "distributions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "flag-gems", "flagtree", "Cython")
        },
    }
    return hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest()


def snapshot_files(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Native Host cache directory is missing or invalid")
    files = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in Native Host cache: {relative}")
        # Artifact upload excludes ccache bookkeeping under hidden paths.
        if relative.as_posix() == MANIFEST_NAME or any(
            part.startswith(".") for part in relative.parts
        ):
            continue
        if path.is_file():
            files[relative.as_posix()] = sha256(path)
        elif not path.is_dir():
            raise ValueError(f"Unexpected file type in Native Host cache: {relative}")
    if not all(
        any(name.startswith(prefix) for name in files)
        for prefix in ("cython/compiler/", "objects/")
    ):
        raise ValueError("Native Host cache is missing compiler entries")
    if files.get(CCACHE_ARCHIVE) != CCACHE_SHA256:
        raise ValueError("Native Host ccache executable archive differs from its pin")
    return files


def seal_snapshot(directory, source, platform="thead"):
    manifest = directory / MANIFEST_NAME
    if manifest.is_symlink():
        raise ValueError("Native Host cache manifest is a symlink")
    payload = {
        "namespace": cache_namespace(source, platform),
        "files": snapshot_files(directory),
    }
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=".cache-manifest.", dir=directory, delete=False
    ) as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    Path(handle.name).replace(manifest)


def verify_snapshot(directory, source, platform="thead"):
    path = directory / MANIFEST_NAME
    if path.is_symlink() or not path.is_file():
        raise ValueError("Native Host cache manifest is missing or invalid")
    manifest = json.loads(path.read_text())
    namespace = cache_namespace(source, platform)
    if not isinstance(manifest, dict) or manifest.get("namespace") != namespace:
        raise ValueError("Native Host cache build cohort differs")
    files = snapshot_files(directory)
    if manifest.get("files") != files:
        raise ValueError("Native Host cache contents differ from their manifest")
    print(f"Verified {len(files)} Native Host cache files.", flush=True)
    return namespace


@contextmanager
def compiler_cache(directory, base, namespace, platform="thead"):
    """Keep the pinned compiler wrapper and build statistics private to this process."""
    with tempfile.TemporaryDirectory(
        prefix="torch-fl-ccache.", dir=os.environ.get("RUNNER_TEMP")
    ) as temporary:
        temporary = Path(temporary)
        archive = directory / CCACHE_ARCHIVE
        if sha256(archive) != CCACHE_SHA256:
            raise ValueError("ccache archive SHA256 differs from its release pin")
        binary = temporary / "ccache"
        with tarfile.open(archive, "r:gz") as bundle:
            with bundle.extractfile(f"{CCACHE_RELEASE}/ccache") as member, binary.open(
                "wb"
            ) as output:
                shutil.copyfileobj(member, output)
        binary.chmod(0o755)
        config = temporary / "ccache.conf"
        config.touch()
        environment = os.environ.copy()
        for category in ("LC_CTYPE", "LC_MESSAGES", "LANGUAGE"):
            environment.pop(category, None)
        # ccache includes the diagnostic locale in its compiler key.
        environment.update(LANG="C.UTF-8", LC_ALL="C.UTF-8")
        if platform == "metax":
            for variable, compiler in (("CC", "gcc"), ("CXX", "g++")):
                executable = shutil.which(compiler)
                if executable is None:
                    raise FileNotFoundError(compiler)
                environment[variable] = executable
        else:
            environment["_TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS"] = (
                sysconfig.get_config_var("INCLUDEPY")
            )
        yield {
            **environment,
            "CYTHON_CACHE_DIR": str(directory / "cython"),
            "_TORCH_FL_CI_STRIP_CYTHON_DEBUG": "1",
            "_TORCH_FL_NATIVE_HOST_CCACHE": str(binary),
            "CCACHE_BASEDIR": str(base),
            "CCACHE_COMPILERCHECK": "content",
            "CCACHE_CONFIGPATH": str(config),
            "CCACHE_DIR": str(directory / "objects"),
            "CCACHE_MAXSIZE": "160M",
            "CCACHE_NAMESPACE": namespace,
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


def fetch_ccache(destination):
    url = f"https://github.com/ccache/ccache/releases/download/v4.14.3/{CCACHE_ARCHIVE}"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])",
            url,
            str(destination),
        ],
        timeout=15,
        check=True,
    )
    if sha256(destination) != CCACHE_SHA256:
        raise ValueError("Downloaded ccache archive differs from its release pin")


def build_wheel(
    directory, dist, evidence, *, platform="thead", publish=None, ccache_archive=None
):
    source = Path.cwd()
    command = [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(dist)]
    start = time.monotonic()
    stats = {}
    cache_source = "local"
    environment = None
    with ExitStack() as resources:
        namespace = None
        if directory is not None:
            try:
                namespace = verify_snapshot(directory, source, platform)
            except CACHE_ERRORS as error:
                print(f"::warning::Native Host cache ignored ({error}).", flush=True)
        if publish is not None and namespace is None and ccache_archive is not None:
            try:
                publish.mkdir()
                shutil.copyfile(ccache_archive, publish / CCACHE_ARCHIVE)
                namespace = cache_namespace(source, platform)
                directory = publish
                cache_source = "cold"
            except CACHE_ERRORS as error:
                print(
                    f"::warning::Could not start a Native Host cache ({error}).",
                    flush=True,
                )
        if namespace is not None:
            try:
                if publish is not None and directory != publish:
                    shutil.copytree(
                        directory, publish, ignore=shutil.ignore_patterns(MANIFEST_NAME)
                    )
                    directory = publish
                environment = resources.enter_context(
                    compiler_cache(directory, source, namespace, platform)
                )
            except CACHE_ERRORS as error:
                cache_source = "local"
                print(
                    f"::warning::Using a local Native Host build ({error}).", flush=True
                )
        build_start = time.monotonic()
        result = subprocess.run(command, env=environment)
        duration = time.monotonic() - build_start
        if environment is not None:
            if cache_source != "cold":
                cache_source = os.environ.get(
                    "TORCH_FL_NATIVE_HOST_CACHE_SOURCE", "cpu"
                )
            try:
                stats = cache_stats(environment)
            except CACHE_ERRORS as error:
                print(f"::warning::Could not read ccache statistics ({error}).")
            if result.returncode == 0 and publish is not None:
                try:
                    seal_snapshot(publish, source, platform)
                except CACHE_ERRORS as error:
                    print(f"::warning::Native Host cache was not published ({error}).")
    report = json.dumps(
        {
            "source": cache_source,
            "prepare_seconds": round(build_start - start, 2),
            "build_seconds": round(duration, 2),
            "ccache": stats,
        }
    )
    print(f"Native Host build cache: {report}")
    (evidence / "native-host-cache.json").write_text(report + "\n")
    return result.returncode


def prebuild_cpython(directory, source, platform="thead"):
    with tempfile.TemporaryDirectory(
        prefix=f"torch-fl-{platform}-cpython.", dir=os.environ.get("RUNNER_TEMP")
    ) as temporary, compiler_cache(
        directory, Path(temporary), cache_namespace(source, platform), platform
    ) as environment:
        environment.update(
            GEMS_VENDOR=platform,
            FLAGTREE_BACKEND="ppu" if platform == "thead" else platform,
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            PYTHONDONTWRITEBYTECODE="1",
        )
        if platform == "thead":
            headers = Path(os.environ["TORCH_FL_THEAD_CPYTHON_HEADERS"])
            if not headers.is_dir():
                raise ValueError("The verified T-Head Python headers are missing")
            environment.update(
                _TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS=str(headers.resolve()),
                CC="gcc",
                CXX="g++",
                CFLAGS="-fno-strict-overflow -Wsign-compare -DNDEBUG -g -O3 -Wall",
                LDSHARED="gcc -shared",
            )
        compiler = shlex.quote(environment["_TORCH_FL_NATIVE_HOST_CCACHE"])
        prefix_map = shlex.quote(f"-ffile-prefix-map={temporary}=.")
        for language in ("CC", "CXX"):
            if command := environment.get(language) or sysconfig.get_config_var(
                language
            ):
                environment[language] = f"{compiler} {command} {prefix_map}"
        subprocess.run(
            [
                sys.executable,
                ".github/scripts/precompile_native_hosts.py",
                temporary,
                platform,
            ],
            env=environment,
            check=True,
        )
        print(f"CPython prebuild ccache: {json.dumps(cache_stats(environment))}")
    seal_snapshot(directory, source, platform)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("verify", "prebuild", "build-wheel", "download-ccache")
    )
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--platform", choices=("thead", "metax"), default="thead")
    parser.add_argument("--dist", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--publish", type=Path)
    parser.add_argument("--ccache-archive", type=Path)
    args = parser.parse_args()
    if args.mode == "build-wheel":
        if args.dist is None or args.evidence is None:
            parser.error("build-wheel requires --dist and --evidence")
        return build_wheel(
            args.directory,
            args.dist,
            args.evidence,
            platform=args.platform,
            publish=args.publish,
            ccache_archive=args.ccache_archive,
        )
    if args.directory is None:
        parser.error(f"{args.mode} requires a path")
    try:
        if args.mode == "download-ccache":
            fetch_ccache(args.directory)
        elif args.mode == "prebuild":
            prebuild_cpython(args.directory, Path.cwd(), args.platform)
        else:
            verify_snapshot(args.directory, Path.cwd(), args.platform)
    except CACHE_ERRORS as error:
        print(f"::warning::Native Host cache snapshot unavailable ({error}).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
