# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Receive pinned Ascend build artifacts with bounded HTTP range retries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile


RANGE_SIZE = 8 * 1024 * 1024
RANGE_ATTEMPTS = 4


class DeliveryError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A GitHub API credential must never follow the signed blob redirect.
        return None


def open_url(url, headers):
    return build_opener(NoRedirect).open(Request(url, headers=headers), timeout=30)


def transfer_error(error):
    if isinstance(error, HTTPError):
        return f"HTTP {error.code}"
    if isinstance(error, DeliveryError):
        return str(error)
    return type(error).__name__


def artifact_source(repository, artifact_id, run_id, name, digest, token):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise DeliveryError("Invalid artifact repository")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DeliveryError("Missing or invalid producer artifact SHA-256")
    url = f"https://api.github.com/repos/{repository}/actions/artifacts/{artifact_id}"
    api_headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    try:
        with open_url(url, api_headers) as response:
            artifact = json.load(response)
    except (OSError, HTTPException, ValueError) as error:
        raise DeliveryError(
            f"Cannot read artifact metadata ({transfer_error(error)})"
        ) from None

    size = artifact.get("size_in_bytes")
    if (
        artifact.get("id") != artifact_id
        or (artifact.get("workflow_run") or {}).get("id") != run_id
        or artifact.get("name") != name
        or artifact.get("digest") != f"sha256:{digest}"
        or artifact.get("expired") is not False
        or type(size) is not int
        or size <= 0
    ):
        raise DeliveryError("Artifact metadata differs from the producer's record")

    lock = Lock()
    signed_url = None
    renew_at = 0

    def blob_url(previous):
        nonlocal signed_url, renew_at
        with lock:
            now = time.monotonic()
            # GitHub documents a one-minute lifetime. Refresh earlier so the
            # next request has time to connect, or on a retry using this URL.
            if signed_url is None or now >= renew_at or signed_url == previous:
                try:
                    with open_url(f"{url}/zip", api_headers):
                        raise DeliveryError("Artifact API did not redirect to a blob")
                except HTTPError as error:
                    with error:
                        if error.code != 302:
                            raise
                        location = error.headers.get("Location", "")
                try:
                    parsed = urlsplit(location)
                except ValueError:
                    raise DeliveryError("Invalid signed artifact URL") from None
                if (
                    parsed.scheme != "https"
                    or not parsed.hostname
                    or parsed.username is not None
                ):
                    raise DeliveryError("Invalid signed artifact URL")
                signed_url = location
                renew_at = now + 45
            return signed_url

    return size, blob_url


def fetch_range(archive, blob_url, start, size):
    length = min(RANGE_SIZE, size - start)
    end = start + length - 1
    expected_range = f"bytes {start}-{end}/{size}"
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    url = None
    for attempt in range(1, RANGE_ATTEMPTS + 1):
        try:
            url = blob_url(url)
            with open_url(url, headers) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != expected_range
                ):
                    raise DeliveryError("Unexpected HTTP range response")
                data = response.read(length + 1)
            if len(data) != length:
                raise DeliveryError("Incomplete HTTP range response")
        except (OSError, HTTPException, DeliveryError) as error:
            print(
                f"Artifact range {start}-{end}, attempt {attempt}: {transfer_error(error)}",
                flush=True,
            )
            if attempt == RANGE_ATTEMPTS:
                raise DeliveryError(
                    f"Artifact range {start}-{end} did not complete"
                ) from None
            time.sleep(attempt)
        else:
            # Each worker writes a disjoint range only after receiving it in full.
            with archive.open("r+b") as output:
                output.seek(start)
                output.write(data)
            return


def unpack(archive, directory, *, compiler_cache=False):
    if compiler_cache:
        manifest = "cache-manifest.json"
        component = r"[A-Za-z0-9_-][A-Za-z0-9_.-]*"
        member_pattern = (
            r"cache-manifest[.]json|ccache-[0-9.]+-linux-aarch64-musl-static[.]tar[.]gz"
            rf"|cython/compiler/{component}|objects/(?:{component}/)*{component}"
        )
        layout = "an Ascend compiler cache"
    else:
        manifest = "cohort.json"
        member_pattern = r"[A-Za-z0-9_.+-]+[.]whl|cohort[.]json"
        layout = "a flat wheelhouse"
    with zipfile.ZipFile(archive) as package:
        entries = package.infolist()
        names = {entry.filename for entry in entries}
        if (
            manifest not in names
            or len(names) <= 1
            or len(names) != len(entries)
            or any(
                not re.fullmatch(member_pattern, entry.filename)
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                for entry in entries
            )
        ):
            raise DeliveryError(f"Artifact ZIP does not contain {layout}")
        for entry in entries:
            destination = directory / entry.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with package.open(entry) as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def copy_verified_cohort(source, destination, expected_digest):
    manifest = source / "cohort.json"
    if source.is_symlink() or manifest.is_symlink():
        raise DeliveryError("Wheelhouse cache paths must be regular")
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise DeliveryError("Cached manifest differs from the published cohort")
    record = json.loads(content)
    wheels = record["files"]
    if record["schema_version"] != 1 or not wheels:
        raise DeliveryError("Invalid cached wheelhouse manifest")
    if {entry.name for entry in source.iterdir()} != {manifest.name, *wheels}:
        raise DeliveryError("Cached wheelhouse files differ from the manifest")
    destination.mkdir()
    (destination / manifest.name).write_bytes(content)
    for name, digest in wheels.items():
        wheel = source / name
        if (
            not re.fullmatch(r"[A-Za-z0-9_.+-]+[.]whl", name)
            or wheel.is_symlink()
            or not wheel.is_file()
        ):
            raise DeliveryError(f"Invalid cached wheel path: {name}")
        staged = destination / name
        shutil.copyfile(wheel, staged)
        if checksum(staged) != digest:
            raise DeliveryError(f"Cached wheel checksum differs: {name}")


def stage_cached_cohort(directory, cache_root, expected_digest, *, store=False):
    operation = "store" if store else "restore"
    try:
        if cache_root.is_symlink():
            raise DeliveryError("The cache root must be a directory")
        cache_root.mkdir(parents=True, exist_ok=True)
        cache = cache_root / "cohort"
        source, destination = (directory, cache) if store else (cache, directory)
        lock = os.open(
            cache_root / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(lock, "rb+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
                pending = Path(scratch) / "cohort"
                copy_verified_cohort(source, pending, expected_digest)
                if store:
                    if destination.is_dir() and not destination.is_symlink():
                        shutil.rmtree(destination)
                    else:
                        destination.unlink(missing_ok=True)
                pending.replace(destination)
    except (DeliveryError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"Ascend wheelhouse cache {operation} unavailable ({error})", flush=True)
        return False
    print(
        f"Ascend wheelhouse cache {operation} complete ({expected_digest})", flush=True
    )
    return True


def receive(
    directory,
    repository,
    artifact_id,
    run_id,
    name,
    digest,
    token,
    *,
    compiler_cache=False,
):
    if directory.is_symlink() or any(directory.iterdir()):
        raise DeliveryError("Expected an empty artifact directory")
    size, blob_url = artifact_source(
        repository, artifact_id, run_id, name, digest, token
    )
    # Give the much larger dependency wheelhouse more independent HTTP streams.
    workers = 4 if compiler_cache else 8
    print(
        f"Receiving artifact {artifact_id} ({size:,} bytes) in HTTP ranges with {workers} workers",
        flush=True,
    )
    with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
        archive = Path(scratch) / "artifact.zip"
        archive.touch()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(
                lambda start: fetch_range(archive, blob_url, start, size),
                range(0, size, RANGE_SIZE),
            ):
                pass
        if checksum(archive) != digest:
            raise DeliveryError(
                "Received artifact ZIP SHA-256 differs from the producer's digest"
            )
        extracted = Path(scratch) / "extracted"
        extracted.mkdir(mode=0o700)
        unpack(archive, extracted, compiler_cache=compiler_cache)
        extracted.replace(directory)
    print(
        f"Received and verified artifact {artifact_id} (SHA-256 {digest})", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--artifact-id", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--compiler-cache", action="store_true")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--cohort-sha256")
    parser.add_argument("--seed-cache", action="store_true")
    args = parser.parse_args()
    if args.compiler_cache and (
        args.cache_root or args.cohort_sha256 or args.seed_cache
    ):
        parser.error("choose compiler cache delivery or wheelhouse cohort storage")
    if args.cache_root and not re.fullmatch(r"[0-9a-f]{64}", args.cohort_sha256 or ""):
        parser.error("the cache requires the published wheelhouse manifest SHA-256")
    if args.cache_root and stage_cached_cohort(
        args.directory, args.cache_root, args.cohort_sha256
    ):
        return
    token = os.environ.get("TORCH_FL_ARTIFACT_TOKEN")
    if not token:
        parser.exit(1, "::error::Missing token for Ascend artifact download\n")
    try:
        receive(
            args.directory,
            args.repository,
            args.artifact_id,
            args.run_id,
            args.name,
            args.sha256,
            token,
            compiler_cache=args.compiler_cache,
        )
        if args.cache_root and args.seed_cache:
            stage_cached_cohort(
                args.directory, args.cache_root, args.cohort_sha256, store=True
            )
    except DeliveryError as error:
        parser.exit(1, f"::error::{error}\n")
    except (OSError, zipfile.BadZipFile) as error:
        parser.exit(
            1,
            f"::error::Cannot materialize Ascend build artifact ({type(error).__name__})\n",
        )


if __name__ == "__main__":
    main()
