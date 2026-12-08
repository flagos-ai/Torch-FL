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

"""Assert the wheel landed in the environment its platform config describes.

This was eight hand-written heredocs, one per platform, each re-stating the
same handful of facts about the environment and drifting from the others in
which of them it stated. The facts are the platform's -- a stock +cpu torch,
the vendor bundle in place of the CUDA one, so many devices -- so they live in
that platform's `environment_check` block and this script reads them from the
`FLAGOS_ENVIRONMENT_CHECK` variable the manifest step is handed.

One step for every platform, and every assertion is stated once. What the
platform config supplies is a value; there is no per-platform code path here
to hide a check that only one image happens to run.

The assertions are deliberately about the *shape* of the environment and not
about what the tests then find: this is the check that names a broken image
once, instead of ninety errors into the FlagGems group. Keep the messages
specific enough to say which expectation failed.
"""

import importlib.metadata
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


ENVIRONMENT_VARIABLE = "FLAGOS_ENVIRONMENT_CHECK"

_BOUNDS = ("at_least", "more_than", "exactly")

# Mach-O cputype -> the name distutils tags a wheel with. Only the two this
# project can produce are named; anything else is reported by number, because a
# wrong name would read as a matched architecture.
_CPU_TYPES = {7: "x86_64", 16777223: "x86_64", 12: "arm64", 16777228: "arm64"}

# A fat file states its own entry count, which is read from the file and then
# used to size the read that follows. Bounded so a corrupt or hostile header
# cannot ask for an unbounded one.
FAT_ARCH_LIMIT = 64

# Every key a platform may state. The list is closed on purpose: a misspelled
# key reads as an expectation that was never checked, and the platform would
# pass this step while asserting nothing about the fact it meant to assert.
# tests/unit/test_integration_manifest.py holds the eight configs to this.
SUPPORTED_KEYS = frozenset(
    {
        "torch_version_prefix",
        "torch_version_base",
        "torch_version_exact",
        "torch_distribution_version",
        "cuda_version",
        "torch_path_prefix",
        "torch_path_forbidden",
        "require_package_files",
        "forbid_package_files",
        "require_build_kernels",
        "forbid_build_kernels",
        "flagos_devices",
        "cuda_available",
        "cuda_devices",
        "triton_backend",
        "flaggems_vendor",
        "require_imports",
        "native_extensions_arch",
        "torch_musa_shim_only",
        "flagtree",
        "model_dir",
        "require_torch_backends_hook",
        "venv_isolation",
        "torch_first",
        "torch_cxx11_abi",
        "loaded_torch_libraries",
        "forbidden_loaded_library_prefixes",
        "elf_dependencies",
        "triton_target",
    }
)


def load_spec():
    """The platform's expectations, as the manifest step passed them.

    A missing or unreadable block is fatal rather than an empty check: a
    default that asserts nothing would turn every platform whose data never
    arrived into a green run.
    """
    raw = os.environ.get(ENVIRONMENT_VARIABLE)
    if not raw:
        raise SystemExit(
            f"{ENVIRONMENT_VARIABLE} is not set; this step must be run from the "
            "integration manifest, which passes the platform's environment_check "
            "block through it"
        )
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"{ENVIRONMENT_VARIABLE} is not valid JSON: {error}"
        ) from error
    if not isinstance(spec, dict):
        raise SystemExit(f"{ENVIRONMENT_VARIABLE} must be a JSON object")
    unknown = sorted(set(spec) - SUPPORTED_KEYS)
    if unknown:
        raise SystemExit(
            f"{ENVIRONMENT_VARIABLE} states {', '.join(unknown)}, which this "
            f"script does not read; supported keys are "
            f"{', '.join(sorted(SUPPORTED_KEYS))}"
        )
    validate_spec(spec)
    return spec


def validate_spec(spec):
    """Reject malformed optional policies before importing accelerator packages."""
    unknown = set(spec) - SUPPORTED_KEYS
    if unknown:
        raise ValueError(f"Unsupported environment expectations: {sorted(unknown)}")
    for key in ("venv_isolation", "torch_first", "torch_cxx11_abi"):
        if key in spec and type(spec[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    libraries = spec.get("loaded_torch_libraries")
    prefixes = spec.get("forbidden_loaded_library_prefixes")
    for key, value in (
        ("loaded_torch_libraries", libraries),
        ("forbidden_loaded_library_prefixes", prefixes),
    ):
        if value is not None and (
            not isinstance(value, list)
            or not value
            or any(
                not isinstance(name, str) or not name or "/" in name for name in value
            )
        ):
            raise ValueError(
                f"{key} must be a non-empty list of library names/prefixes"
            )
    elf = spec.get("elf_dependencies")
    if elf is not None:
        if not isinstance(elf, dict) or set(elf) != {"files", "forbidden"}:
            raise ValueError("elf_dependencies must contain files and forbidden")
        for key in ("files", "forbidden"):
            if (
                not isinstance(elf[key], list)
                or not elf[key]
                or not all(isinstance(value, str) and value for value in elf[key])
            ):
                raise ValueError(
                    f"elf_dependencies.{key} must be a non-empty string list"
                )
        if any(
            Path(value).is_absolute() or ".." in Path(value).parts
            for value in elf["files"]
        ):
            raise ValueError("ELF files must be relative paths inside torch_fl")
    target = spec.get("triton_target")
    if target is not None:
        keys = {"backend", "arch", "warp_size", "device_capability"}
        if not isinstance(target, dict) or set(target) != keys:
            raise ValueError(f"triton_target must contain {sorted(keys)}")
        if not isinstance(target["backend"], str) or not target["backend"]:
            raise ValueError("triton_target.backend must be a non-empty string")
        if (
            type(target["arch"]) not in (str, int)
            or type(target["warp_size"]) is not int
            or target["warp_size"] <= 0
        ):
            raise ValueError(
                "triton_target must state an architecture and positive warp_size"
            )
        capability = target["device_capability"]
        if (
            not isinstance(capability, list)
            or len(capability) != 2
            or any(type(value) is not int for value in capability)
        ):
            raise ValueError(
                "triton_target.device_capability must contain two integers"
            )


def import_dependencies(spec):
    """Import the stack this platform's expectations are stated against.

    `torch_fl` precedes `flag_gems` for every platform, and that order is the
    one thing this step cannot get wrong: FlagGems 5.x resolves its vendor from
    the torch_fl device surface, so importing it against stock CPU PyTorch
    raises "No device were detected on your machine !" and this check would die
    with a message about the environment it was written to certify.

    Triton and FlagGems are imported only when the spec has something to say
    about them. A platform whose image carries neither still gets its wheel and
    device assertions, rather than an ImportError standing in for them.
    """
    if spec.get("torch_first"):
        import torch
        import torch_fl
    else:
        import torch_fl
        import torch

    # Anything else the platform needs present before its tests can run. The
    # import is the whole check: a platform that lists `flag_gems` here has
    # said the package has to resolve, and an ImportError naming it is a better
    # failure than the first test that reaches for it.
    for module_name in spec.get("require_imports") or []:
        importlib.import_module(module_name)

    dependencies = SimpleNamespace(
        torch=torch,
        torch_fl=torch_fl,
        triton=None,
        flag_gems=None,
        flagtree_is_active=None,
    )
    if spec.get("triton_backend") or spec.get("flagtree") or spec.get("triton_target"):
        import triton

        dependencies.triton = triton
    if spec.get("flaggems_vendor") or spec.get("flagtree"):
        import flag_gems

        dependencies.flag_gems = flag_gems
    if spec.get("flagtree"):
        from torch_fl.compile.flagtree_shim import is_flagtree_active

        dependencies.flagtree_is_active = is_flagtree_active
    return dependencies


def isolated_venv_root(interpreter=None):
    """The CI interpreter must own its packages and exclude runtime site-packages."""
    interpreter = interpreter or sys
    root = Path(interpreter.prefix).resolve()
    expected = os.environ.get("VIRTUAL_ENV")
    assert expected and root == Path(expected).resolve(), (root, expected)
    assert interpreter.prefix != interpreter.base_prefix, (
        "CI must use an independent venv"
    )
    assert not root.is_relative_to("/flagos"), root
    settings = {}
    for line in (root / "pyvenv.cfg").read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator:
            settings[key.strip().lower()] = value.strip().lower()
    assert settings.get("include-system-site-packages") == "false", settings
    return root


def assert_venv_package(root, path):
    resolved = Path(path).resolve()
    assert resolved.is_relative_to(root), f"Package outside CI venv: {resolved}"


def assert_import_isolation(root, paths=None):
    for value in sys.path if paths is None else paths:
        path = Path(value).resolve()
        assert not (
            str(path).startswith(("/flagos/", "/opt/flagtree", "/opt/triton"))
            or (
                ("site-packages" in path.parts or "dist-packages" in path.parts)
                and not path.is_relative_to(root)
            )
        ), f"Runtime Python import path leaked: {path}"


def native_host_install_root():
    """The wheel path when the default Native Host install is tested outside the venv."""
    if os.environ.get("FLAGCICD_NATIVE_HOST_DEFAULT") != "1":
        return None
    runner_temp = os.environ.get("RUNNER_TEMP")
    if not runner_temp:
        return None
    return Path(runner_temp) / "torch-fl-native-host-install"


def assert_venv_isolation(dependencies):
    root = isolated_venv_root()
    assert_import_isolation(root)
    native_host_root = native_host_install_root()
    torch_fl_roots = [root]
    if native_host_root is not None:
        torch_fl_roots.append(native_host_root.resolve())
    locations = {}
    for name in ("torch", "torch_fl", "triton", "flag_gems"):
        module = getattr(dependencies, name, None)
        if module is not None:
            resolved = Path(module.__file__).resolve()
            # The default Native Host lane installs the built wheel outside the
            # provisioning venv on purpose; every other package stays inside.
            allowed = torch_fl_roots if name == "torch_fl" else [root]
            assert any(resolved.is_relative_to(item) for item in allowed), (
                f"Package outside CI venv: {resolved}"
            )
            locations[name] = str(resolved)
    result = {"venv": str(root), "packages": locations}
    if native_host_root is not None:
        result["native_host_install"] = str(native_host_root.resolve())
    return result


def assert_loaded_torch_libraries(torch_root, names, forbidden=(), mappings=None):
    """Audit actual loaded core libraries; Python package versions are insufficient."""
    mappings = Path("/proc/self/maps").read_text() if mappings is None else mappings
    paths = {
        Path(fields[5]).resolve()
        for line in mappings.splitlines()
        if len(fields := line.split(None, 5)) == 6 and fields[5].startswith("/")
    }
    actual = {}
    for name in names:
        expected = (torch_root / "lib" / name).resolve()
        loaded = sorted(str(path) for path in paths if path.name == name)
        assert expected in paths, (
            f"{name} did not load from expected torch/lib: {expected}; loaded {loaded}"
        )
        assert loaded == [str(expected)], (
            f"A second {name} was loaded outside expected torch/lib: {loaded}"
        )
        actual[name] = loaded
    bad = (
        sorted(str(path) for path in paths if path.name.startswith(tuple(forbidden)))
        if forbidden
        else []
    )
    assert not bad, f"Forbidden vendor Torch libraries loaded: {bad}"
    return actual


def assert_elf_dependencies(package_root, policy):
    actual = {}
    for relative in policy["files"]:
        path = (package_root / relative).resolve()
        assert path.is_relative_to(package_root.resolve()), path
        dynamic = subprocess.check_output(
            ["readelf", "-d", str(path)], text=True, timeout=60
        )
        for forbidden in policy["forbidden"]:
            assert forbidden not in dynamic, (
                f"{path} contains forbidden dependency {forbidden}: {dynamic}"
            )
        actual[relative] = dynamic
    return actual


def assert_triton_target(dependencies, expected):
    capability = list(dependencies.torch.cuda.get_device_capability())
    assert capability == expected["device_capability"], capability
    target = dependencies.triton.runtime.driver.active.get_current_target()
    actual = {
        "backend": target.backend,
        "arch": target.arch,
        "warp_size": target.warp_size,
        "device_capability": capability,
    }
    assert actual == expected, f"Expected compiler target {expected}; found {actual}"
    return actual


def assert_bound(bound, value, what):
    """Check one device count against the bound the config states."""
    if bound is None:
        return
    if not isinstance(bound, dict):
        raise SystemExit(f"{what} expectations must be a mapping, found {bound!r}")
    given = [key for key in _BOUNDS if key in bound]
    if len(given) != 1:
        raise SystemExit(
            f"{what} expectations must state exactly one of "
            f"{', '.join(_BOUNDS)}, found {given or 'none'}"
        )
    key = given[0]
    expected = bound[key]
    if key == "at_least":
        ok = value >= expected
    elif key == "more_than":
        ok = value > expected
    else:
        ok = value == expected
    assert ok, f"expected {what} {key} {expected}, found {value}"


def assert_torch_version(dependencies, spec):
    if spec.get("torch_version_exact"):
        assert dependencies.torch.__version__ == spec["torch_version_exact"], (
            dependencies.torch.__version__
        )
    if spec.get("torch_distribution_version"):
        actual = importlib.metadata.version("torch")
        assert actual == spec["torch_distribution_version"], actual
    prefix = spec.get("torch_version_prefix")
    if prefix:
        assert dependencies.torch.__version__.startswith(prefix), (
            dependencies.torch.__version__
        )
    base = spec.get("torch_version_base")
    if base:
        assert dependencies.torch.__version__.split("+", 1)[0] == base, (
            dependencies.torch.__version__
        )

    return {
        "module": dependencies.torch.__version__,
        "distribution": importlib.metadata.version("torch")
        if spec.get("torch_distribution_version")
        else None,
    }


def assert_torch_path(spec, torch_path):
    expected_prefix = spec.get("torch_path_prefix")
    if expected_prefix:
        assert str(torch_path).startswith(expected_prefix), torch_path
    for forbidden in spec.get("torch_path_forbidden") or []:
        assert forbidden not in str(torch_path), f"{forbidden} in {torch_path}"

    return str(torch_path)


def assert_build_kernels(spec, torch_fl):
    """The kernel sets the wheel was built with, from the build record.

    `require_package_files` says what the wheel ships, which is one step removed
    from what it dispatches to: a platform whose accelerator kernels are opt-in
    builds the same wheel name either way. This reads `torch_fl/_build_config.py`
    through `torch_fl._env.build_kernels()`, so a lane that means to test the
    default wheel can say so as an expectation and fail naming the kernel set it
    found rather than as an op that reached no kernel.

    A checkout that was never built records no kernel set at all, so a platform
    requiring one fails here instead of passing on an empty tuple.
    """
    required = spec.get("require_build_kernels") or []
    forbidden = spec.get("forbid_build_kernels") or []
    if not required and not forbidden:
        return None
    kernels = torch_fl._env.build_kernels()
    for name in required:
        assert name in kernels, (
            f"expected the {name!r} kernel set, found {sorted(kernels)}"
        )
    for name in forbidden:
        assert name not in kernels, (
            f"the {name!r} kernel set is built into this wheel: {sorted(kernels)}"
        )
    return kernels


def assert_package_files(spec, package_root):
    """The vendor libraries the wheel is expected to ship, and not to ship."""
    for relative in spec.get("require_package_files") or []:
        assert (package_root / relative).is_file(), package_root / relative
    for relative in spec.get("forbid_package_files") or []:
        assert not (package_root / relative).is_file(), package_root / relative

    return {
        relative: (package_root / relative).exists()
        for relative in [
            *spec.get("require_package_files", []),
            *spec.get("forbid_package_files", []),
        ]
    }


def assert_torch_backends_hook():
    """The wheel registers the `torch.backends` autoload hook it was built with.

    A fresh interpreter, because a distribution installed after this one
    started is invisible to the parent's importlib.metadata cache. It is the
    wheel's own metadata that has to carry it: setuptools drops an entry-points
    table that exists only in setup(), and a wheel without it does not activate
    on `import torch`.
    """
    probe = (
        "from importlib.metadata import entry_points; "
        "raise SystemExit(0 if any(ep.name == 'torch_fl' "
        "for ep in entry_points(group='torch.backends')) else 1)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        "the wheel declares no torch.backends entry point, so `import torch` "
        f"activates no backend; entry_points.txt is what has to carry it:\n"
        f"{result.stderr}"
    )


def assert_cuda_version(dependencies, spec):
    if "cuda_version" not in spec:
        return
    expected = spec["cuda_version"]
    if expected is None:
        assert dependencies.torch.version.cuda is None, dependencies.torch.version.cuda
    else:
        assert dependencies.torch.version.cuda == expected, (
            dependencies.torch.version.cuda
        )

    return dependencies.torch.version.cuda


def assert_torch_musa_shim():
    """MUSA: the vendor package must not have leaked into the isolated venv.

    torch_fl installs a shim named ``torch_musa`` with ``origin ==
    "torch_fl_shim"``; the real vendor package in the same interpreter means
    an ABI mismatch, which is worth failing on here rather than as a device
    error later.
    """
    print("=== sys.path ===")
    for entry in sys.path:
        print(f"  {entry}")
    spec = importlib.util.find_spec("torch_musa")
    if spec is None:
        return
    print("=== torch_musa found ===")
    print(f"  Location: {spec.origin}")
    print(f"  Submodule search locations: {spec.submodule_search_locations}")
    if spec.origin != "torch_fl_shim":
        raise AssertionError(
            f"vendor torch_musa leaked into the isolated venv (ABI mismatch): {spec.origin}"
        )
    print("  OK: this is torch_fl's shim, not the vendor package")


def assert_triton_backend(dependencies, backend):
    """The Triton in the image has to be the one carrying this backend."""
    available = sorted(dependencies.triton.backends.backends)
    assert backend in available, available
    return available


def assert_flaggems_vendor(dependencies, vendor):
    assert dependencies.flag_gems.vendor_name == vendor, (
        dependencies.flag_gems.vendor_name
    )

    return dependencies.flag_gems.vendor_name


def assert_flagtree(dependencies, flagtree):
    """CUDA: the FlagTree build is the one the wheel's Triton routes need.

    The FlagTree wheel is source-free: it ships its own Triton, and the
    expected version comes from the setup script so the two stay in step.
    """
    expected = os.environ.get(flagtree["version_env"], flagtree["version_default"])
    distribution = importlib.metadata.distribution("flagtree")
    assert distribution.version == expected, distribution.version
    assert dependencies.flagtree_is_active(), dependencies.triton.__file__

    triton_root = Path(dependencies.triton.__file__).resolve().parent
    assert Path(distribution.locate_file("triton")).resolve() == triton_root, (
        triton_root
    )
    assert dependencies.triton.__version__.startswith(flagtree["triton_prefix"]), (
        dependencies.triton.__version__
    )
    return expected


def assert_model_dir():
    model_path = os.environ.get("MODEL_PATH", "")
    model_root = Path(model_path) if model_path else None
    assert model_root and model_root.is_dir(), model_path
    config_path = model_root / "config.json"
    assert config_path.is_file(), config_path
    try:
        config = json.loads(config_path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"{config_path} is not valid JSON: {error}") from error
    assert isinstance(config, dict), config_path
    assert isinstance(config.get("model_type"), str) and config["model_type"], (
        f"{config_path} has no model_type"
    )


def macho_architectures(path):
    """The architectures one Mach-O file carries, or None if it is not one.

    Read from the file itself rather than asked of `lipo` or `file`: this step
    runs in the venv and the format is two fixed headers wide, so the only
    dependency a subprocess would add is a tool that might be spelled
    differently on the next runner image. `torch_fl._C` is already imported by
    the time this is called, so its own `__file__` is the artifact to inspect --
    a wheel built for the wrong architecture on a host that can still dlopen it
    is the case the caller exists to catch, and its tag cannot be trusted for
    that.
    """
    with open(path, "rb") as handle:
        header = handle.read(8)
    if len(header) < 8:
        return None
    magic = struct.unpack(">I", header[:4])[0]

    # One architecture is a thin file: the load-bearing fact is the cputype
    # that follows the magic, in the header's own byte order.
    mentally_thin = {
        0xFEEDFACE: ">",
        0xCEFAEDFE: "<",
        0xFEEDFACF: ">",
        0xCFFAEDFE: "<",
    }
    if magic in mentally_thin:
        cputype = struct.unpack(mentally_thin[magic] + "i", header[4:8])[0]
        return [_CPU_TYPES.get(cputype, str(cputype))]

    # Both architectures is a fat file, and this is the case the check exists
    # for: "universal2" is two entries, and the quiet failure is a wheel that
    # lists two and contains one. 0xCAFEBABE is the big-endian table, its
    # byte-swapped self the little-endian one; the "fat64" pair carries 32-byte
    # entries and a 64-bit offset the entries beyond the first are useless
    # without. Two architectures fit in 20 bytes either way, so the count and
    # the cputypes are all that is read.
    fat = {0xCAFEBABE: (">", 20), 0xBEBAFECA: ("<", 20)}
    fat |= {0xCAFEBABF: (">", 32), 0xBFBAFECA: ("<", 32)}
    if magic not in fat:
        return None
    endian, entry_size = fat[magic]
    with open(path, "rb") as handle:
        blob = handle.read(8 + entry_size * FAT_ARCH_LIMIT)
    count = struct.unpack(endian + "I", blob[4:8])[0]
    if not 0 < count <= FAT_ARCH_LIMIT:
        return None
    arches = []
    for index in range(count):
        entry = blob[8 + entry_size * index : 8 + entry_size * (index + 1)]
        if len(entry) < 4:
            break
        cputype = struct.unpack(endian + "i", entry[:4])[0]
        arches.append(_CPU_TYPES.get(cputype, str(cputype)))
    return arches or None


def assert_native_extensions_arch(dependencies, expected):
    """The compiled extension is built for the architecture it claims.

    The macOS lane found this the expensive way: a universal2 interpreter makes
    distutils tag the wheel `macosx-10.13-universal2` and compile with `-arch
    arm64 -arch x86_64` while CMake builds the host's architecture alone, so
    `ld` drops the dylib it cannot match and `_C.so` is left without the link
    its platform needs -- a wheel that installs on both architectures and works
    on one. Asserting the architecture of the loaded extension is what makes
    the wheel's tag describe the artifact instead of the interpreter that
    produced it.
    """
    extension = getattr(dependencies.torch_fl, "_C", None)
    assert extension is not None, "torch_fl._C was not imported"
    path = Path(extension.__file__).resolve()
    arches = macho_architectures(path)
    assert arches is not None, f"{path} is not a Mach-O file"
    assert expected in arches, f"{path} is built for {arches}, expected {expected}"
    print(f"native extension: {path} built for {arches}")


def retain_validation(spec, checks):
    """Keep hardware evidence in the existing report directory and pytest artifact."""
    record = {
        "schema_version": "torch-fl.ci-hardware-environment/v1",
        "phase": "hardware-environment",
        "expected": spec,
        "checks": checks,
        "valid": bool(checks) and all(item["status"] == "passed" for item in checks),
    }
    print("Hardware environment validation: " + json.dumps(record, default=str))
    directory = os.environ.get("FLAGCICD_REPORT_DIR")
    platform = os.environ.get("REPORT_PLATFORM")
    if not directory or not platform:
        return
    path = Path(directory) / f"hardware-environment-{platform}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(record, stream, indent=2, default=str)
                stream.write("\n")
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError) as error:
        print(f"::warning::Cannot retain hardware environment validation: {error}")


def validate_environment(spec=None):
    checks = []

    def checked(name, expected, operation):
        record = {"name": name, "expected": expected, "status": "failed"}
        checks.append(record)
        try:
            actual = operation()
        except (Exception, SystemExit) as error:
            record["error"] = str(error)
            raise
        record["status"] = "passed"
        # Namespace/module objects are runtime handles, not report data.
        record["actual"] = actual if not isinstance(actual, SimpleNamespace) else None
        return actual

    try:

        def resolve_spec():
            if spec is None:
                return load_spec()
            validate_spec(spec)
            return spec

        spec = checked(
            "policy",
            spec if spec is not None else os.environ.get(ENVIRONMENT_VARIABLE),
            resolve_spec,
        )
        dependencies = checked(
            "imports",
            {"torch_first": spec.get("torch_first", False)},
            lambda: import_dependencies(spec),
        )
        torch, torch_fl = dependencies.torch, dependencies.torch_fl
        torch_path = Path(torch.__file__).resolve()
        package_root = Path(torch_fl.__file__).resolve().parent
        checked(
            "torch-version",
            {
                key: value
                for key, value in spec.items()
                if key.startswith("torch_version")
                or key == "torch_distribution_version"
            },
            lambda: assert_torch_version(dependencies, spec),
        )
        checked(
            "cuda-version",
            spec.get("cuda_version"),
            lambda: assert_cuda_version(dependencies, spec),
        )
        checked(
            "torch-path",
            {
                "prefix": spec.get("torch_path_prefix"),
                "forbidden": spec.get("torch_path_forbidden", []),
            },
            lambda: assert_torch_path(spec, torch_path),
        )
        checked(
            "package-files",
            {
                key: spec.get(key, [])
                for key in ("require_package_files", "forbid_package_files")
            },
            lambda: assert_package_files(spec, package_root),
        )
        checked(
            "build-kernels",
            {
                key: spec.get(key, [])
                for key in ("require_build_kernels", "forbid_build_kernels")
            },
            lambda: assert_build_kernels(spec, torch_fl),
        )
        if spec.get("venv_isolation"):
            checked("venv-isolation", True, lambda: assert_venv_isolation(dependencies))
        if "torch_cxx11_abi" in spec:

            def check_abi():
                actual = torch._C._GLIBCXX_USE_CXX11_ABI
                assert actual == spec["torch_cxx11_abi"], actual
                return actual

            checked("torch-cxx11-abi", spec["torch_cxx11_abi"], check_abi)
        if spec.get("loaded_torch_libraries") or spec.get(
            "forbidden_loaded_library_prefixes"
        ):
            checked(
                "loaded-torch-libraries",
                {
                    "names": spec.get("loaded_torch_libraries", []),
                    "forbidden": spec.get("forbidden_loaded_library_prefixes", []),
                },
                lambda: assert_loaded_torch_libraries(
                    torch_path.parent,
                    spec.get("loaded_torch_libraries", []),
                    spec.get("forbidden_loaded_library_prefixes", []),
                ),
            )
        if spec.get("elf_dependencies"):
            checked(
                "extension-dependencies",
                spec["elf_dependencies"],
                lambda: assert_elf_dependencies(package_root, spec["elf_dependencies"]),
            )
        if spec.get("torch_musa_shim_only"):
            checked("torch-musa-isolation", True, assert_torch_musa_shim)

        def check_devices():
            assert torch_fl.flagos.is_available(), "flagos device is unavailable"
            actual = {"flagos": torch_fl.flagos.device_count()}
            assert_bound(
                spec.get("flagos_devices"), actual["flagos"], "flagos device count"
            )
            if spec.get("cuda_available"):
                assert torch.cuda.is_available(), "torch.cuda reports no device"
            if spec.get("cuda_devices") is not None:
                actual["cuda"] = torch.cuda.device_count()
                assert_bound(
                    spec["cuda_devices"], actual["cuda"], "torch.cuda device count"
                )
            return actual

        checked(
            "devices",
            {
                key: spec[key]
                for key in ("flagos_devices", "cuda_available", "cuda_devices")
                if key in spec
            },
            check_devices,
        )
        if spec.get("triton_backend"):
            checked(
                "triton-backend",
                spec["triton_backend"],
                lambda: assert_triton_backend(dependencies, spec["triton_backend"]),
            )
        if spec.get("flaggems_vendor"):
            checked(
                "flaggems-vendor",
                spec["flaggems_vendor"],
                lambda: assert_flaggems_vendor(dependencies, spec["flaggems_vendor"]),
            )
        if spec.get("flagtree"):
            checked(
                "flagtree",
                spec["flagtree"],
                lambda: assert_flagtree(dependencies, spec["flagtree"]),
            )
        if spec.get("triton_target"):
            checked(
                "triton-target",
                spec["triton_target"],
                lambda: assert_triton_target(dependencies, spec["triton_target"]),
            )
        if spec.get("model_dir"):
            checked("model-directory", os.environ.get("MODEL_PATH"), assert_model_dir)
        if spec.get("require_torch_backends_hook"):
            checked("autoload-hook", True, assert_torch_backends_hook)
        if spec.get("native_extensions_arch"):
            checked(
                "extension-architecture",
                spec["native_extensions_arch"],
                lambda: assert_native_extensions_arch(
                    dependencies, spec["native_extensions_arch"]
                ),
            )
        print(f"CPU PyTorch: {torch.__version__}; torch path: {torch_path}")
        return 0
    finally:
        retain_validation(spec, checks)


def main():
    return validate_environment()


if __name__ == "__main__":
    raise SystemExit(main())
