"""Check accelerator sources and support row fields without probing hardware."""

import argparse
import ast
import hashlib
import zipfile
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]


def valid_dtype(name):
    # Check spelling and sentinels only. ATen and the device decide support.
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)) and name.lower() not in {
        "undefined",
        "numoptions",
        "unknown",
        "none",
        "null",
        "invalid",
        "unspecified",
    }


def parse_routes(text):
    """Keep the base route and per-dtype overrides for each operator."""
    table = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.partition("#")[0].strip()
        if not line:
            continue
        op, sep, rhs = line.partition("=")
        op = op.strip()
        if not sep or not op or op in table:
            raise ValueError(f"line {number} missing or duplicate operator {op!r}")
        table[op] = {}
        for index, item in enumerate(rhs.split(";")):
            dtype, sep, target = item.rpartition(":")
            key = target.strip().lower()
            if (
                bool(index) != bool(sep)
                or (index and key == "none")
                or not key.isidentifier()
                or key in {"boxing", "cuda"}
            ):
                raise ValueError(f"line {number} invalid or forbidden route {item!r}")
            for name in dtype.lower().split(","):
                name = name.strip()
                if (index and not valid_dtype(name)) or name in table[op]:
                    raise ValueError(
                        f"line {number} invalid or duplicate dtype {name!r}"
                    )
                table[op][name] = key
    if not table:
        raise ValueError("empty routing table")
    return table


def targets(table):
    counts = Counter(key for choices in table.values() for key in choices.values())
    return dict(sorted(counts.items()))


def summarize_routes(table):
    """Summarize base routes once per operator and explicit dtype clauses."""
    base = Counter()
    dtype = Counter()
    accelerated = 0
    for choices in table.values():
        if any(target != "none" for target in choices.values()):
            accelerated += 1
        for name, target in choices.items():
            if name:
                dtype[target] += 1
            else:
                base[target] += 1
    return {
        "operators": len(table),
        "accelerated_operators": accelerated,
        "base_targets": dict(sorted(base.items())),
        "dtype_targets": dict(sorted(dtype.items())),
    }


def read_wheel(path, platform, vendor, source):
    """Read the packaged routes without executing code from the wheel."""
    conf = f"torch_fl/configs/backends_{vendor}.conf"
    metadata = "torch_fl/compatibility.json"
    with zipfile.ZipFile(path) as archive:
        for name in (metadata, conf):
            if archive.namelist().count(name) != 1:
                raise ValueError(f"expected a single {name} in wheel")
        manifest = json.loads(archive.read(metadata))
        table = parse_routes(archive.read(conf).decode())
    if not isinstance(manifest, dict) or manifest.get("platform") not in (
        platform,
        vendor,
    ):
        raise ValueError("wheel platform mismatch")
    build = manifest.get("build")
    kernels = build.get("kernels") if isinstance(build, dict) else None
    if not isinstance(kernels, list) or not all(isinstance(k, str) for k in kernels):
        raise ValueError("invalid build.kernels")
    if source.keys() != table.keys():
        raise ValueError("wheel and source operator inventories differ")
    if vendor == "biren":
        if kernels not in (["vendor"], []):
            raise ValueError("unexpected Biren kernel set")
        if kernels and table != source:
            raise ValueError("vendor wheel differs from Biren source routes")
        if not kernels and set(targets(table)) != {"none"}:
            raise ValueError("runtime-only wheel must have only none routes")
    check_targets(table, vendor, platform, conf)
    return table


def check_targets(table, vendor, platform, name):
    allowed = {"flaggems", "flaggems_cpp", "tileops", "none", vendor, platform}
    unknown = sorted(targets(table).keys() - allowed)
    if unknown:
        raise ValueError(f"{name} unexpected targets {unknown}")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_node(node):
    """Verify the test declaration. Runtime parameters require pytest collection."""
    path, *parts = node.split("::")
    source = (ROOT / path).resolve()
    if not source.is_relative_to(ROOT) or not source.is_file():
        raise ValueError(f"unknown test file {path}")
    scope = ast.parse(source.read_text(encoding="utf-8"))
    for i, part in enumerate(parts):
        name = part.partition("[")[0]
        kind = (
            (ast.FunctionDef, ast.AsyncFunctionDef)
            if i == len(parts) - 1
            else ast.ClassDef
        )
        scope = next(
            (x for x in scope.body if isinstance(x, kind) and x.name == name), None
        )
        if scope is None:
            raise ValueError(f"unknown test declaration {node}")


def read_config(platform, root=ROOT, *, inventory_only=False):
    matrix = json.loads((root / "cmake/flagos_platforms.json").read_text())
    rows = matrix["accelerators"]
    if platform not in rows:
        raise ValueError(f"unknown platform id {platform}")
    row = rows[platform]
    vendor = row["vendor"]
    runtime = root / "csrc/runtime/accelerator" / row["runtime_dir"]
    if not runtime.is_dir():
        raise ValueError(f"missing runtime {runtime}")
    registration = row["registration"]
    if not registration:
        raise ValueError("missing registration")
    for group in registration.values():
        for fragment in group.split(";"):
            path = root / "csrc/aten" / fragment
            if not path.is_file():
                raise ValueError(f"missing fragment {path}")
    conf = root / f"torch_fl/configs/backends_{vendor}.conf"
    table = parse_routes(conf.read_text())
    if not inventory_only:
        check_targets(table, vendor, platform, conf.name)
    return vendor, table


def validate_evidence(row, platform, vendor, table):
    """Validate one claimed pass. An independent reviewer must inspect the logs."""
    if not isinstance(row, dict) or row.get("status") != "passed":
        raise ValueError("expected a completed row with status passed")
    fields = (
        "platform vendor revision wheel_sha256 operator dtype configured_route "
        "observed_route device shared_case command expected observed run_url"
    ).split()
    precision = {"compute_dtype", "input_dtype", "output_dtype", "accumulation_dtype"}
    optional = precision | {"precision_path", "eager_case"}
    extra = row.keys() - {*fields, "status", "cpu_fallback", *optional}
    if extra:
        raise ValueError(f"unknown evidence fields {sorted(extra)}")
    for field in [*fields, *sorted(row.keys() & optional)]:
        value = row.get(field)
        if (
            not isinstance(value, str)
            or not value.strip()
            or value.strip().lower() in {"pending", "tbd", "todo", "n/a", "...", "-"}
            or re.fullmatch(r"<.*>", value.strip())
        ):
            raise ValueError(f"missing or unfinished {field}")
    for field in row.keys() & precision:
        if not valid_dtype(row[field]):
            raise ValueError(f"invalid {field}")
    if row.get("input_dtype", row["dtype"]) != row["dtype"]:
        raise ValueError("input_dtype must match the route dtype")
    if "precision_path" in row:
        if (
            row["precision_path"] not in {"native", "promoted"}
            or "compute_dtype" not in row
        ):
            raise ValueError("expected native or promoted and a compute_dtype")
        promoted = row["compute_dtype"].lower() != row["dtype"].lower()
        if (row["precision_path"] == "promoted") != promoted:
            raise ValueError("precision_path conflicts with compute_dtype")
    if "eager_case" in row and not re.fullmatch(
        r"tests/integration/test_eager_ops\.py::test_\w+(?:\[.+\])?", row["eager_case"]
    ):
        raise ValueError("expected an eager_case pytest node id")
    if row["platform"] != platform or row["vendor"] != vendor:
        raise ValueError("platform or vendor mismatch")
    for field, size in (("revision", 40), ("wheel_sha256", 64)):
        if not re.fullmatch(r"[0-9a-fA-F]{%d}" % size, row[field]):
            raise ValueError(f"invalid {field}")
    url = urlsplit(row["run_url"])
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or not url.path.strip("/")
    ):
        raise ValueError("expected an HTTPS run_url with a path")
    if not re.fullmatch(
        r"tests/integration/common/test_\w+\.py::(?:\w+::)*test_\S+", row["shared_case"]
    ):
        raise ValueError("expected a shared_case pytest node id")
    if not re.fullmatch(r"(?:flagos|privateuseone)(?::[0-9]+)?", row["device"]):
        raise ValueError("expected a Torch-FL PrivateUse1 device")
    if row.get("cpu_fallback") is not False:
        raise ValueError("CPU execution cannot substantiate accelerator support")
    if row["operator"] not in table or not valid_dtype(row["dtype"]):
        raise ValueError("unknown operator or invalid dtype")
    choices = table[row["operator"]]
    route = choices.get(row["dtype"].lower(), choices[""])
    if (
        route == "none"
        or row["configured_route"] != route
        or row["observed_route"] != route
    ):
        raise ValueError("expected matching configured and observed accelerator routes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--inventory-only",
        action="store_true",
        help="List historical targets without enforcing the allowlist. Still reject boxing and cuda.",
    )
    mode.add_argument(
        "--evidence",
        type=Path,
        help="Validate one JSON support row against strict routes.",
    )
    parser.add_argument(
        "--wheel", type=Path, help="Check packaged metadata and use the wheel's routes"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Separate operator counts from dtype targets",
    )
    parser.add_argument(
        "platform", help="accelerator id in cmake/flagos_platforms.json"
    )
    args = parser.parse_args()
    if args.wheel and args.inventory_only:
        parser.error("--wheel requires strict checks")
    try:
        vendor, table = read_config(args.platform, inventory_only=args.inventory_only)
        output = {"hardware_verified": False}
        if args.wheel:
            table = read_wheel(args.wheel, args.platform, vendor, table)
            output.update(
                validation="artifact_only", wheel_sha256=sha256_file(args.wheel)
            )
        if args.evidence:
            row = json.loads(args.evidence.read_text())
            validate_evidence(row, args.platform, vendor, table)
            if args.wheel:
                if row["wheel_sha256"].lower() != output["wheel_sha256"]:
                    raise ValueError("wheel SHA256 mismatch")
                check_node(row["shared_case"])
                if "eager_case" in row:
                    check_node(row["eager_case"])
            output.update(
                validation="fields_and_artifact" if args.wheel else "fields_only",
                row=row,
            )
        if args.summary or (args.wheel and not args.evidence):
            output.update(summarize_routes(table))
        if args.summary or args.evidence or args.wheel:
            print(json.dumps(output, sort_keys=True))
        else:
            label = "Inventory only" if args.inventory_only else "Static routes only"
            print(label, targets(table))
    except (ValueError, KeyError, OSError, SyntaxError, zipfile.BadZipFile) as error:
        parser.exit(1, f"{error}\n")
