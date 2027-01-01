# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resolve (and, if needed, download) the stripped libs600ops SDK.

Resolution order:
  1. ``S600OPS_LIB``  -- explicit path to libs600ops.so (legacy override).
  2. ``S600OPS_ROOT`` -- directory containing libs600ops.so (legacy override).
  3. ``~/.cache/torch_fl/s600ops/<ver>/libs600ops.so`` (installed cache).
  4. Download ``S600OPS_SDK_URL`` (file:// or http(s)) with urllib, verify the
     pinned sha256 from ``S600OPS_SDK_SHA256``, atomically unpack into the
     cache under a file lock, then dlopen.

``S600OPS_SDK_OFFLINE=1`` disables step 4.  ``S600OPS_SDK_VER`` selects the
cache version.  After resolving, the shared object is checked for
``s600_abi_version()`` / ``s600_version()`` when those symbols exist (older
private builds simply skip the check).  The resolved path is exported through
``S600OPS_LIB`` before the C++ runtime lazy-loads the library.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

# Keep these three constants in sync with the published s600-ops SDK release.
DEFAULT_SDK_VERSION = "0.3.0"
DEFAULT_SDK_ABI = 0x000300
DEFAULT_SDK_URL = "https://github.com/lvyufeng/s600-ops/releases/download/v0.3.0/s600ops-sdk-0.3.0-aarch64.tar.gz"
DEFAULT_SDK_SHA256 = "01f55363b311d2d9f26e68965f6edc9ef0a0aed6a8f9436416fa03f594fcd992"  # s600-ops v0.3.0 (368 symbols)

_LOCK_FILE = ".lock"
_CACHE_DIR = os.path.join("~", ".cache", "torch_fl", "s600ops")


def _verbose(msg: str) -> None:
    if os.environ.get("S600OPS_SDK_VERBOSE", "0") == "1":
        print(f"[s600ops-sdk] {msg}", file=sys.stderr, flush=True)


def _cache_root() -> str:
    return os.path.expanduser(os.environ.get("S600OPS_SDK_CACHE", _CACHE_DIR))


def _sdk_version() -> str:
    return os.environ.get("S600OPS_SDK_VER") or DEFAULT_SDK_VERSION


def _parse_sha(value: str) -> str:
    token = value.strip().split()[0].lower()
    if len(token) != 64 or any(c not in "0123456789abcdef" for c in token):
        raise RuntimeError(f"S600OPS_SDK_SHA256 is not a 64-hex sha256: {value!r}")
    return token


def _validate_so(
    path: str, expected_version: str, expected_abi: int, source: str
) -> None:
    """Best-effort ABI/version check when the library exports the symbols."""
    try:
        lib = ctypes.CDLL(path)
    except OSError as exc:
        raise RuntimeError(f"cannot dlopen {path} (source={source}): {exc}") from exc
    abi_fn = getattr(lib, "s600_abi_version", None)
    if abi_fn is not None:
        abi_fn.restype = ctypes.c_uint32
        actual = int(abi_fn())
        if actual != expected_abi:
            raise RuntimeError(
                f"s600ops ABI mismatch for {path} (source={source}): "
                f"actual=0x{actual:08x} expected=0x{expected_abi:08x} "
                f"version={expected_version}"
            )
    ver_fn = getattr(lib, "s600_version", None)
    if ver_fn is not None:
        ver_fn.restype = ctypes.c_char_p
        raw = ver_fn()
        actual_ver = raw.decode("utf-8", "replace") if raw else ""
        if actual_ver and actual_ver != expected_version:
            raise RuntimeError(
                f"s600ops version mismatch for {path} (source={source}): "
                f"actual={actual_ver!r} expected={expected_version!r}; "
                f"set S600OPS_SDK_VER or S600OPS_LIB to select another build"
            )
    _verbose(
        f"validated {path} (source={source}, version={expected_version}, "
        f"abi=0x{expected_abi:08x})"
    )


def _download(url: str, dest: str) -> None:
    _verbose(f"downloading {url} -> {dest}")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
    except Exception as exc:  # noqa: BLE001 - message is part of the contract
        raise RuntimeError(f"failed to download s600ops SDK from {url}: {exc}") from exc


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(tar_path: str, dest: str) -> None:
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            parts = name.replace("\\", "/").split("/")
            if name.startswith("/") or ".." in parts:
                raise RuntimeError(f"unsafe member path in {tar_path}: {name!r}")
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise RuntimeError(f"unsafe member type in {tar_path}: {name!r}")
            if not (member.isfile() or member.isdir()):
                raise RuntimeError(f"unsupported member in {tar_path}: {name!r}")
        tf.extractall(dest)


def _install_from_tarball(tar_path: str, dest_ver_dir: str, url: str) -> str:
    """Extract into a temp dir and atomically publish dest_ver_dir."""
    parent = os.path.dirname(dest_ver_dir)
    tmp_root = tempfile.mkdtemp(prefix=".extract-", dir=parent)
    try:
        _safe_extract(tar_path, tmp_root)
        candidate = None
        for root, _dirs, files in os.walk(tmp_root):
            if "libs600ops.so" in files:
                candidate = os.path.join(root, "libs600ops.so")
                break
        if candidate is None:
            raise RuntimeError(f"SDK tarball from {url} contains no libs600ops.so")
        src_dir = os.path.dirname(candidate)
        stage = tempfile.mkdtemp(prefix=".stage-", dir=parent)
        for name in os.listdir(src_dir):
            src = os.path.join(src_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(stage, name))
        os.chmod(os.path.join(stage, "libs600ops.so"), 0o755)
        try:
            os.replace(stage, dest_ver_dir)
        except OSError:
            # Another process installed it while we held the same lock; keep it.
            shutil.rmtree(stage, ignore_errors=True)
        _verbose(f"installed SDK from {url} into {dest_ver_dir}")
        return os.path.join(dest_ver_dir, "libs600ops.so")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _ensure_cache(version: str) -> str:
    root = _cache_root()
    ver_dir = os.path.join(root, version)
    lib_path = os.path.join(ver_dir, "libs600ops.so")
    if os.path.isfile(lib_path):
        return lib_path
    offline = os.environ.get("S600OPS_SDK_OFFLINE", "0") == "1"
    searched = [
        "S600OPS_LIB (unset)",
        "S600OPS_ROOT (unset)",
        lib_path,
    ]
    if offline:
        raise RuntimeError(
            "torch_fl: s600ops SDK not found and S600OPS_SDK_OFFLINE=1 "
            "(network download disabled). Searched: "
            + ", ".join(searched)
            + f". Put libs600ops.so at {lib_path} or unset S600OPS_SDK_OFFLINE."
        )
    url = os.environ.get("S600OPS_SDK_URL") or DEFAULT_SDK_URL
    sha_raw = os.environ.get("S600OPS_SDK_SHA256") or DEFAULT_SDK_SHA256
    if not url:
        raise RuntimeError(
            "torch_fl: s600ops SDK not found and no download URL is configured. "
            "Searched: "
            + ", ".join(searched)
            + ". Set S600OPS_LIB/S600OPS_ROOT, or S600OPS_SDK_URL and "
            "S600OPS_SDK_SHA256."
        )
    if not sha_raw:
        raise RuntimeError(
            f"torch_fl: S600OPS_SDK_SHA256 is required to verify {url!r} "
            "(pinned sha256 must not be skipped)"
        )
    expected = _parse_sha(sha_raw)
    os.makedirs(root, exist_ok=True)
    try:
        import fcntl

        lock_fh = open(os.path.join(root, _LOCK_FILE), "a+")
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    except ImportError:  # pragma: no cover - non-POSIX
        lock_fh = None
        fcntl = None
    try:
        if os.path.isfile(lib_path):
            return lib_path
        fd, tar_path = tempfile.mkstemp(prefix=".download-", suffix=".tar.gz", dir=root)
        os.close(fd)
        try:
            _download(url, tar_path)
            actual = _sha256_file(tar_path)
            if actual != expected:
                raise RuntimeError(
                    f"s600ops SDK sha256 mismatch for {url}: "
                    f"actual={actual} expected={expected}"
                )
            _install_from_tarball(tar_path, ver_dir, url)
        finally:
            try:
                os.unlink(tar_path)
            except OSError:
                pass
        return lib_path
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()


def resolve_s600_lib() -> str:
    """Resolve the s600ops shared object and export S600OPS_LIB."""
    explicit = os.environ.get("S600OPS_LIB", "")
    if explicit:
        path = os.path.abspath(explicit)
        if not os.path.isfile(path):
            raise RuntimeError(f"torch_fl: S600OPS_LIB={explicit!r} does not exist")
        _validate_so(path, _sdk_version(), DEFAULT_SDK_ABI, "S600OPS_LIB")
        os.environ["S600OPS_LIB"] = path
        return path
    root = os.environ.get("S600OPS_ROOT", "")
    if root:
        path = os.path.abspath(os.path.join(root, "libs600ops.so"))
        if not os.path.isfile(path):
            raise RuntimeError(
                f"torch_fl: S600OPS_ROOT={root!r} has no libs600ops.so at {path}"
            )
        _validate_so(path, _sdk_version(), DEFAULT_SDK_ABI, "S600OPS_ROOT")
        os.environ["S600OPS_LIB"] = path
        return path
    version = _sdk_version()
    path = _ensure_cache(version)
    _validate_so(path, version, DEFAULT_SDK_ABI, "cache/download")
    os.environ["S600OPS_LIB"] = path
    _verbose(f"resolved libs600ops at {path} (version={version})")
    return path


def ensure_s600_sdk() -> str:
    """Idempotent entry point called when torch_fl initializes on BPU."""
    return resolve_s600_lib()
