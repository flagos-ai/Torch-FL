# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Receive the pinned wheelhouse without restarting a stalled ZIP download."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
RANGE_WORKERS = 8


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
        raise DeliveryError("Artifact metadata differs from the producer's wheelhouse")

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


def unpack(archive, directory):
    with zipfile.ZipFile(archive) as package:
        entries = package.infolist()
        names = {entry.filename for entry in entries}
        if (
            "cohort.json" not in names
            or len(names) <= 1
            or len(names) != len(entries)
            or any(
                not re.fullmatch(
                    r"[A-Za-z0-9_.+-]+[.]whl|cohort[.]json", entry.filename
                )
                or stat.S_ISLNK(entry.external_attr >> 16)
                for entry in entries
            )
        ):
            raise DeliveryError("Artifact ZIP does not contain a flat wheelhouse")
        for entry in entries:
            with package.open(entry) as source, (directory / entry.filename).open(
                "xb"
            ) as target:
                shutil.copyfileobj(source, target)


def receive(directory, repository, artifact_id, run_id, name, digest, token):
    if any(directory.iterdir()):
        raise DeliveryError("Expected an empty wheelhouse directory")
    size, blob_url = artifact_source(
        repository, artifact_id, run_id, name, digest, token
    )
    print(
        f"Receiving artifact {artifact_id} ({size:,} bytes) in HTTP ranges with {RANGE_WORKERS} workers",
        flush=True,
    )
    with tempfile.TemporaryDirectory(dir=directory.parent) as scratch:
        archive = Path(scratch) / "wheelhouse.zip"
        archive.touch()
        with ThreadPoolExecutor(max_workers=RANGE_WORKERS) as pool:
            for _ in pool.map(
                lambda start: fetch_range(archive, blob_url, start, size),
                range(0, size, RANGE_SIZE),
            ):
                pass
        checksum = hashlib.sha256()
        with archive.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != digest:
            raise DeliveryError(
                "Received artifact ZIP SHA-256 differs from the producer's digest"
            )
        extracted = Path(scratch) / "extracted"
        extracted.mkdir(mode=0o700)
        unpack(archive, extracted)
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
    args = parser.parse_args()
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
        )
    except DeliveryError as error:
        parser.exit(1, f"::error::{error}\n")
    except (OSError, zipfile.BadZipFile) as error:
        parser.exit(
            1,
            f"::error::Cannot materialize Ascend wheelhouse ({type(error).__name__})\n",
        )


if __name__ == "__main__":
    main()
