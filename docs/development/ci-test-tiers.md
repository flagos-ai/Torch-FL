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
by default. On Hygon, the native wheel build starts alongside the integration
environment check when the runner verifies eight distinct devices and the
configured groups match the audited plan. Startup contracts that need the
device topology keep full visibility. Ordinary regression groups run on
separate device masks with up to two devices per worker. The two FlagGems
groups then shard their single-device files across all eight devices and run
files that require multiple devices with full visibility. The SDPA route
checks and its independent off-switch case run on separate devices.

Once wheel preflight, the isolated install, installed-package preflight and
the wheel record complete, the common, eager and native host regression groups
run on disjoint masks. Common splits transfer, reductions and the remaining
files into three workers. The sharded runs verify the complete collection
against the worker reports. A worker failure stops concurrent groups.
Group records retain manifest order, actual start and end times, and the
assigned masks. Update the audited schedule when a new case requires more
devices or changes a group's topology assumptions.

When the Hygon plan or runner cannot use this schedule, the existing overlap
starts the native build after the FlagGems Python override group, alongside
ordinary wheel tests. FlagGems sharding then uses up to eight verified devices.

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

CUDA functional CI keeps FlagCX communication optional through `cuda-comm`.
It does not run a global `pip check` or claim collective-communication support.
Other platforms retain their existing dependency setup.

The wheel-build and publishing workflows use the same platform names as
functional CI.
