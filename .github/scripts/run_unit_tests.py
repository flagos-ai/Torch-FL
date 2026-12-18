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

"""Run tests/unit one file per interpreter and report per-file results.

Why not a single ``pytest tests/unit`` call: a unit test file on an accelerator
platform can take the whole process down without unwinding -- a bad device
address is reported by the driver as VMFault, and the process dies before
pytest can print which test was running. In one shared interpreter that costs
every result collected after it, including in files that had already passed.
One process per file bounds the blast radius to that file and keeps the failure
attributable to it.

The exit status alone is not enough to judge a file, because a crash can also
happen *after* pytest has finished. Some DCU containers tear their RDMA stack
down during ``exit()``: libibverbs' ELF destructor calls into libnl-route-3's
``rtnl_tc_unregister``, which faults, so the interpreter dies with SIGSEGV
although every test ran and reported. Set ``UNIT_TESTS_ALLOW_TEARDOWN_CRASH=1``
to read that case -- a complete, clean pytest summary followed by a fatal
signal -- as a pass and print it as a warning. Whether a given container has the
fault is not something this script can assume either way, which is why the
tolerance is opt-in. Without the variable the crash is a failure, which is the
right reading for a signal that arrives before the summary: nothing proved the
tests themselves were fine.

Usage:
    python .github/scripts/run_unit_tests.py [--test-dir tests/unit] [--timeout 300]
                                             [--jobs N]

``--jobs`` runs N files concurrently. It defaults to 1 because the files are not
uniformly pure Python: 64 of the 117 in ``tests/unit`` reference an accelerator,
and several concurrent interpreters that each initialize the same device compete
for its memory rather than for CPU. One process per file still holds under
parallelism -- the blast-radius argument above is about a file taking its own
interpreter down, which concurrency does not change -- so what the flag trades
is throughput against device pressure. Raise it only with a lane's device count
in mind; a failure introduced this way shows up as an out-of-memory or a driver
fault in an unrelated file, not as a clean error.
"""

import argparse
import concurrent.futures
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# pytest prints its counts on the last line that mentions a duration, e.g.
# "24 passed in 19.28s" (with a banner when not run under -q). Matching on the
# duration is what distinguishes the summary from the per-test progress output.
_SUMMARY_RE = re.compile(r"\bin \d+(?:\.\d+)?s\b")
_SUMMARY_FAILURE_RE = re.compile(r"\b(failed|error|errors|no tests ran)\b")

# Signals that mean the interpreter died rather than exited: SIGABRT from an
# uncaught C++ exception in a static initializer, SIGSEGV from a bad address.
_FATAL_SIGNALS = {signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGILL}

_ALLOW_TEARDOWN_CRASH = os.environ.get(
    "UNIT_TESTS_ALLOW_TEARDOWN_CRASH", ""
).lower() not in (
    "",
    "0",
    "off",
    "false",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default="tests/unit")
    parser.add_argument("--pattern", default="test_*.py")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--exclude-shared-cpu",
        action="store_true",
        help="Leave complete CPU-owned files to the shared workflow checks",
    )
    parser.add_argument(
        "--retain",
        action="append",
        default=[],
        help="Retain a CPU-owned file that also contains installed-wheel checks",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    return args


def shared_cpu_files(root):
    """Read existing workflow commands; filtered pytest calls own no whole file."""
    import yaml

    owned = set()
    for name in ("agnostic-checks.yml", "codegen-checks.yml"):
        workflow = yaml.safe_load((root / ".github/workflows" / name).read_text())
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                run = step.get("run", "")
                arrays = {}
                current_array = None
                for raw_line in run.splitlines():
                    line = raw_line.strip()
                    if current_array is not None:
                        if line == ")":
                            current_array = None
                        else:
                            arrays[current_array].extend(
                                shlex.split(line, comments=True)
                            )
                        continue
                    match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)(\+?=)\(", line)
                    if match:
                        current_array = match.group(1)
                        if match.group(2) == "=" or current_array not in arrays:
                            arrays[current_array] = []

                for line in run.replace("\\\n", " ").splitlines():
                    args = shlex.split(line, comments=True)
                    expanded = []
                    for arg in args:
                        match = re.fullmatch(
                            r"\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\}", arg
                        )
                        if match and match.group(1) in arrays:
                            expanded.extend(arrays[match.group(1)])
                        else:
                            expanded.append(arg)
                    args = expanded
                    if not args or args[0] not in ("python", "python3"):
                        continue
                    if args[1:4] == ["-m", "coverage", "run"]:
                        index = 4
                        while index < len(args):
                            option = args[index]
                            if option == "--append" or option.startswith(
                                ("--rcfile=", "--include=")
                            ):
                                index += 1
                            elif option in ("--rcfile", "--include"):
                                index += 2
                            else:
                                break
                        args = args[:1] + args[index:]
                    if args[1:3] == ["-m", "pytest"]:
                        index = 3
                    elif args[1:2] == ["tests/unit/run_cpu_runtime_tests.py"]:
                        index = 2
                    else:
                        continue
                    paths = set()
                    while index < len(args):
                        arg = args[index]
                        if arg.startswith("tests/unit/") and arg.endswith(".py"):
                            path = (root / arg).resolve()
                            if "::" in arg or not path.is_relative_to(root.resolve()):
                                break
                            paths.add(path)
                        elif arg in ("-v", "-vv", "-q", "-s", "--disable-warnings"):
                            pass
                        elif arg.startswith("--tb="):
                            pass
                        elif arg == "-p" and index + 1 < len(args):
                            index += 1
                        else:
                            break
                        index += 1
                    else:
                        owned.update(paths)
    return owned


def clean_summary(output):
    """Return pytest's summary line when it shows a completed, clean run.

    ``None`` means no such line exists, so the file never reached the end of its
    test session and its result is unknown.
    """
    for line in reversed(output.splitlines()):
        if _SUMMARY_RE.search(line):
            if _SUMMARY_FAILURE_RE.search(line):
                return None
            return line.strip("= ")
    return None


def classify(returncode, output):
    """Map one pytest run onto (status, tolerated) for a single test file."""
    if returncode == 0:
        return "PASS", False
    if returncode == 124:
        # ``timeout`` uses GNU coreutils' convention; the runner kills the
        # process group on its own timeout and reports that separately.
        return "TIMEOUT", False
    if returncode < 0:
        fatal = -returncode in _FATAL_SIGNALS
        if fatal and _ALLOW_TEARDOWN_CRASH and clean_summary(output):
            return "PASS (crash after summary)", True
        return ("CRASH" if fatal else f"SIGNAL {-returncode}"), False
    if returncode > 128 and (returncode - 128) in _FATAL_SIGNALS:
        if _ALLOW_TEARDOWN_CRASH and clean_summary(output):
            return "PASS (crash after summary)", True
        return "CRASH", False
    return "FAIL", False


def run_file(python, test_file, timeout, *, cwd=None):
    """Run one test file; return (returncode, output, timed_out)."""
    test_path = test_file if cwd is None else test_file.absolute().relative_to(ROOT)
    command = [python, "-m", "pytest", str(test_path), "-q", "-p", "no:cacheprovider"]
    environment = None
    if cwd is not None:
        # Rewritten pytest bytecode records the current view's source path.
        # Keep it with that view so later runs start in their own cache.
        environment = {
            **os.environ,
            "PYTHONPYCACHEPREFIX": str(Path(cwd).resolve() / ".pycache"),
        }
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # Own process group so a runaway test cannot outlive the timeout.
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
        return process.returncode, output, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        output, _ = process.communicate()
        return 124, output, True


def report(test_file, returncode, output, timed_out, timeout):
    """Emit one file's log block and return its result tuple.

    The block is rendered into a single string and printed once, because under
    ``--jobs`` N blocks are interleaved from N threads and a ``::group::`` that
    lands between another file's lines makes the CI log unreadable. The result
    carries the file's position so the summary can be put back in file order.
    """
    status, tolerated = classify(returncode, output)
    body = output if output.endswith("\n") else output + "\n"
    lines = [f"::group::{test_file}", body.rstrip("\n")]
    if timed_out:
        lines.append(f"::error::{test_file} did not finish within {timeout}s")
    elif tolerated:
        lines.append(
            f"::warning::{test_file} passed, then the interpreter died with "
            f"signal {-returncode} during teardown (see this script's docstring)"
        )
    elif status != "PASS":
        lines.append(f"::error::{test_file} failed ({status}, exit {returncode})")
    lines.append("::endgroup::")
    print("\n".join(lines), flush=True)
    return (test_file, status, returncode, tolerated)


def run_all(files, python, timeout, jobs, *, cwd=None):
    """Run every file, at most ``jobs`` at a time; return results in file order."""
    if jobs == 1:
        results = [
            report(test_file, *run_file(python, test_file, timeout, cwd=cwd), timeout)
            for test_file in files
        ]
    else:
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(run_file, python, test_file, timeout, cwd=cwd): test_file
                for test_file in files
            }
            for future in concurrent.futures.as_completed(futures):
                test_file = futures[future]
                results.append(report(test_file, *future.result(), timeout))
        # Files finish out of order; the summary must not depend on which did.
        order = {test_file: index for index, test_file in enumerate(files)}
        results.sort(key=lambda result: order[result[0]])
    return results


def run_all_on_installed_wheel(files, python, timeout, jobs):
    runner_temp = Path(os.environ["RUNNER_TEMP"])
    package = runner_temp / "torch-fl-native-host-install" / "torch_fl"
    if not (package / "__init__.py").is_file():
        raise SystemExit(f"Native Host wheel installation is missing: {package}")

    with tempfile.TemporaryDirectory(
        prefix="torch-fl-unit-tests.", dir=runner_temp
    ) as workdir:
        view = Path(workdir)
        # Keep source paths available to static checks. Both pytest's
        # pythonpath setting and nested Python interpreters see the wheel
        # package first, including when a test adds the checkout to PYTHONPATH.
        for entry in ROOT.iterdir():
            if entry.name not in {".git", "torch_fl"} and entry.suffix not in {
                ".egg-info",
                ".dist-info",
            }:
                (view / entry.name).symlink_to(entry)
        (view / "torch_fl").symlink_to(package.resolve())
        return run_all(files, python, timeout, jobs, cwd=view)


def main():
    args = parse_args()
    test_dir = Path(args.test_dir)
    if not test_dir.is_dir():
        raise SystemExit(f"test directory does not exist: {test_dir}")

    files = sorted(test_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"no test files matched {test_dir}/{args.pattern}")
    if args.retain and not args.exclude_shared_cpu:
        raise SystemExit("--retain requires --exclude-shared-cpu")
    if args.exclude_shared_cpu:
        owned = shared_cpu_files(ROOT)
        retained = {(ROOT / path).resolve() for path in args.retain}
        if not retained <= owned:
            raise SystemExit("--retain must name complete CPU-owned test files")
        selected = [path for path in files if path.resolve() not in owned - retained]
        print(f"Shared CPU workflows own {len(files) - len(selected)} test files")
        files = selected
        if not files:
            raise SystemExit("no hardware unit test files remain after CPU ownership")

    if os.environ.get("FLAGCICD_NATIVE_HOST_DEFAULT") == "1":
        results = run_all_on_installed_wheel(
            files, args.python, args.timeout, args.jobs
        )
    else:
        results = run_all(files, args.python, args.timeout, args.jobs)

    # A tolerated teardown crash counted as a pass above, so it must not count as
    # a failure here either -- otherwise `UNIT_TESTS_ALLOW_TEARDOWN_CRASH=1`
    # reports every affected file as a warning and then still exits 1.
    failed = [r for r in results if r[1] != "PASS" and not r[3]]
    width = max(len(str(r[0])) for r in results)
    print("===== unit test summary =====")
    for test_file, status, returncode, _ in results:
        print(f"{status:<28} exit={returncode:<5} {str(test_file):<{width}}")
    print(f"{len(results) - len(failed)}/{len(results)} test files passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
