# Functional CI profiles

This CI verifies installed Torch-FL wheels using the platform configs and
integration manifest.

| Profile | Hardware selection | Tests |
| --- | --- | --- |
| PR | Every configured platform, including the ten required lanes | A common regression suite plus each platform's applicable groups |
| Nightly | Every configured platform, regardless of the diff | All existing applicable groups plus CUDA transfer regressions |
| Weekly | Reserved | Rejected before hardware dispatch until a workload is defined |

The daily nightly runs at 02:00 China Standard Time. A manually requested
nightly requires `platforms=all`. Ordinary push events run the full matrix.
PR acceptance requires the common suite to pass on all ten lanes for the
same revision. Shared lint, source and codegen checks are also required.

The GitHub workflow summary and the run summary artifact record hardware
timing when GitHub job timestamps are available. Runner wait covers job
creation through runner allocation. Runner execution covers setup through
the runner's final cleanup step. Completion delay measures when GitHub records
the result after cleanup. Unassigned jobs show the age of the queue entry.
The Native Host interval comes from the integration report and can overlap
other integration groups.

To check an active workflow or inspect a past attempt, run
`python .github/scripts/hardware_timing.py --repo flagos-ai/Torch-FL --run RUN_ID`
with an authenticated GitHub CLI. Add `--attempt ATTEMPT` for a specific attempt
or `--json` for elapsed seconds and individual job IDs. `job_elapsed_seconds`
in the JSON covers allocation through the GitHub completion record. When the
API does not expose a runner's final step, download the completed job's raw
log with `gh api repos/flagos-ai/Torch-FL/actions/jobs/JOB_ID/logs > logs/JOB_ID.log`
and pass `--runner-logs logs` to measure the interval from that log.

`profiles: [nightly]` on a manifest group keeps optional CUDA profiling out of
ordinary PR checks. Groups without that field run in both profiles. The CUDA
FlagGems route regression runs on the NVIDIA vendor lane and requires five
passing cases, including the measured route and correctness cases; its optional
FlagGems device-name probe may skip on versions without that constant.
The ordinary NVIDIA wheel runs portable copy correctness checks. Transfer-free
dtype casts and strided copies are outside the scheduled coverage. The FlagGems
route regression counts `gpu_memcpy` activities independently of display names
and requires a known host-transfer positive control. Runtime platform guards
use build-table IDs such as `cuda`. CI configs use vendor names such as
`nvidia`. Source-only contracts run in the agnostic and codegen checks.

The Hygon per-file unit runner reads those workflows' explicit, unfiltered
pytest file lists with `--exclude-shared-cpu`, so CPU-owned checks are not
repeated on hardware. The manifest retains `test_startup_subprocess.py` and
`test_vendor_libtorch_overlay.py`: they also contain installed-wheel checks
that the CPU environment cannot execute. Filtered pytest selections do not
claim a whole file. Test directories and device-dependent unit files stay in
place; direct invocations without the option still run every matching file.

The Hygon integration lane saves CMake and Native Host compiler objects
alongside Cython output as an Actions artifact after the Native Host build
and preflight pass.
On a first attempt, CI can restore a seed from an earlier push to main.
GitHub-hosted CI selects that producer before dispatching the hardware matrix.
Retries prefer their own run's artifact and try the selected main seed when
the first snapshot is unavailable or fails verification. Fork pull requests
publish snapshots for retries of the same run.

Every restore checks the image, interpreter ABI, installed dependency versions,
version pins, and the digest of every cached file. Each job builds in a fresh
source tree, and an unavailable or rejected cache leaves the build with an
empty cache directory. Artifacts expire after 14 days.

The build records cache hits and wheel build time in `native-host-cache.json`.
The fresh wheel still goes through preflight, installation, and hardware tests.
For manual cold and warm measurements, set `TORCH_FL_CI_NATIVE_HOST_CACHE=1` when
running `build_native_hosts_ci.sh --test-install`. Use a fresh directory in
`TORCH_FL_CI_NATIVE_HOST_CACHE_DIR` initially and reuse it for the warm build.
Set `TORCH_FL_CI_NATIVE_HOST_CACHE=0` to measure the regular build path.

Hygon enables `FLAGCICD_NATIVE_HOST_DEFAULT` in its integration configuration.
Environment setup provisions the compiler and dependencies. The job checks
device visibility, restores the compiler cache, and builds one Native Host
wheel. The decoupled runtime smoke checks the installed wheel. The full-core
rollback smoke rebundles a private package copy and exercises its ordinary
routing. The runner exposes the verified Native Host installation to
every test group, and the Native Host preparation group checks the installed
wheel against the current plan's receipt. The per-file unit runner links the
source inputs into a working directory where pytest and child interpreters
import the installed package. Build timing is recorded in the
`Build wheel` step and cache report. Apple uses the Metal runtime shipped in
its wheel.

CPU Torch installation may choose a faster mirror. If that installation fails,
the existing retry helper falls back to the pinned primary index with the same
version and options. An explicitly empty `TORCH_FL_CPU_TORCH_MIRROR_INDEX_URL`
disables mirror selection; a failed primary install remains a failure.

Ascend checks an optional runner-local copy of the published wheelhouse
against the hosted manifest checksum and every wheel hash. Each job installs
from its own verified copy. An absent or invalid copy uses the range download.
A successful main push can seed the runner cache for later jobs.

On a main push or ready PR, Ascend prepares its Cython and ccache snapshot on
a hosted ARM64 job while hardware is queued. Both jobs use the pinned image's
compiler and CPython. Hardware checks for a published snapshot without waiting
for the producer. It verifies the build cohort and file digests, then builds
the wheel against a private copy. A missing or invalid snapshot uses a cold
build. The hardware job can publish its wheel compiler cache for the next
attempt of the same run.

Ascend builds and preflights one default Native Host wheel before starting its
integration groups. The job checks the installed package against the wheel
receipt. The environment and startup checks see the full device topology.
When AscendCL and Torch-FL confirm four disjoint pairs, the vendor selection
splits whole pytest files across those pairs and checks that every selected
test ID appears exactly once. The portable, FlagGems, common and native-source
groups also run on disjoint pairs within one job. Each worker uses a private
working directory and the job's shared CANN compiler cache. Plans with explicit
device affinity or insufficient verified devices keep the serial schedule.

Platform jobs run in parallel. Within each job, groups run in manifest order
by default. Hygon uses an audited schedule when the runner verifies eight
distinct devices and the configured groups match the plan. Startup contracts
that need the device topology keep full visibility. The first regression
groups use separate masks with up to two devices per worker. The two FlagGems
groups then run together on disjoint masks when eight FlagGems workers are
configured. The main operator group uses three devices and the Python
override group uses five. The SDPA route checks and its independent off-switch
case run on separate devices. The multinomial case retains visibility of
the main group's assigned devices so it can exercise the second device.

Once wheel preflight, the isolated install, installed-package preflight and
the wheel record complete, the common, eager and native host regression groups
run on disjoint masks. Common splits transfer, reductions and the remaining
files into three workers. The sharded runs verify the complete collection
against the worker reports. A worker failure stops concurrent groups.
Group records retain manifest order, actual start and end times, and the
assigned masks. Update the audited schedule when a new case requires more
devices or changes a group's topology assumptions.

When the Hygon plan or runner cannot use this schedule, groups run in
manifest order on the installed Native Host wheel. FlagGems sharding can use
up to eight verified devices. Hygon diagnostics using the ordinary wheel can
overlap the separate Native Host build with their integration groups.

T-Head checks its device nodes, builds one Native Host wheel and installs it
before any test group starts. The wheel uses compiled hosts for the configured
FlagGems routes and preserves the platform's CPU fallback for uncovered
operations. The eager regression suite explicitly checks strict execution with
this wheel. A hosted CPU job starts compiling the generated
CPython sources once a main push or ready PR resolves its revision. It uses
verified GCC binaries and reconstructed CPython headers. The wheel build can
restore a matching compiler snapshot from the same PR run or trusted main CI.
The optional transfer has a two-minute limit, and the wheel builds locally if
the snapshot is missing or fails verification. Step durations and
`native-host-cache.json` record transfer, verification and compilation timing.

The startup groups retain the full topology.
When the PPU runtime confirms separate PCI addresses, one device runs the
profiler and the remaining devices run the other groups. A main push or ready
PR starts a hosted job to precompile the profiler matmul variants in parallel
with the hardware pipeline. The hardware job can restore a ready snapshot from
the exact PR run or a trusted main push. It checks the compiler and formatter
SHA-256 digests, its actual target, and the published package versions.
Serial execution uses the same cache and retains the configured device mask and
group order. On a cold cache, up to four CPU workers compile the variants before
the profiler starts. FlagGems performs its normal autotuning inside the contract.
Successful sessions can publish the compiled kernels and tuning database.
Retries can reuse that artifact within the same run. A first attempt can
restore a verified artifact from a main push with the same runtime cohort.

Commands have a 30-minute default deadline, overridable with
`FLAGCICD_CASE_TIMEOUT`. Timeout and cancellation kill the command's process
group. A dedicated Linux child subreaper also retains workers that detach and
outlive their launcher, so they remain reachable for cleanup. Other POSIX hosts
retain process-group cleanup. The output reader shares the command deadline
instead of blocking on an inherited pipe. `groups.json` retains failed and
unstarted groups. Pytest reports retain
selected node ids, skips and failures. Missing sessions, missing selected test
results, incomplete execution or an entirely skipped run cannot pass the
functional evidence check. Existing documented vendor teardown handling stays
explicit in the runner and does not excuse failed assertions.

Hardware identity is retained with the test artifacts for diagnosis. An unknown
SDK label alone does not reject functional tests. The existing platform
preflight still checks the actual device and runtime requirements.

T-Head checks that logical devices 0 and 1 can allocate and free device memory
with the PPU SDK before the wheel build. When the SDK reports a required device
as unavailable, CI warns with its PCI address and can use a pair of independently
verified healthy devices. A replacement pair runs the same test groups serially.

Kunlunxin gives the portable top-level group five minutes to complete. Its
hardware record maps exposed XPU device nodes to their PCI addresses. On a
test failure, the report also records matching XPU kernel faults logged during
the job when the kernel log is available.

CUDA functional CI keeps FlagCX communication optional through `cuda-comm`.
It does not run a global `pip check` or claim collective-communication support.
Other platforms retain their existing dependency setup.

The wheel-build and publishing workflows use the same platform names as
functional CI.
