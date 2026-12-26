"""Check accelerator sources and support row fields without probing hardware."""

import argparse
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
    allowed = {"flaggems", "flaggems_cpp", "tileops", "none", vendor, platform}
    unknown = sorted(targets(table).keys() - allowed)
    if unknown and not inventory_only:
        raise ValueError(f"{conf.name} unexpected targets {unknown}")
    return vendor, table


def validate_evidence(row, platform, vendor, table):
    """Validate one claimed pass. An independent reviewer must inspect the logs."""
    if not isinstance(row, dict) or row.get("status") != "passed":
        raise ValueError("expected a completed row with status passed")
    fields = (
        "platform vendor revision wheel_sha256 operator dtype configured_route "
        "observed_route device shared_case command expected observed run_url"
    ).split()
    extra = row.keys() - {*fields, "status", "cpu_fallback"}
    if extra:
        raise ValueError(f"unknown evidence fields {sorted(extra)}")
    for field in fields:
        value = row.get(field)
        if (
            not isinstance(value, str)
            or not value.strip()
            or value.strip().lower() in {"pending", "tbd", "todo", "n/a", "...", "-"}
            or re.fullmatch(r"<.*>", value.strip())
        ):
            raise ValueError(f"missing or unfinished {field}")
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
        "platform", help="accelerator id in cmake/flagos_platforms.json"
    )
    args = parser.parse_args()
    try:
        vendor, table = read_config(args.platform, inventory_only=args.inventory_only)
        if args.evidence:
            row = json.loads(args.evidence.read_text())
            validate_evidence(row, args.platform, vendor, table)
            output = {
                "validation": "fields_only",
                "hardware_verified": False,
                "row": row,
            }
            print(json.dumps(output))
        else:
            label = "Inventory only" if args.inventory_only else "Static routes only"
            print(label, targets(table))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"{error}\n")
