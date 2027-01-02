---
name: accelerator-bringup
description: Use when adding a new Torch-FL accelerator vendor or chip, planning PrivateUse1 enablement, or auditing support from runtime through wheel CI and hardware evidence.
---

# Bring up an accelerator

Copy the [intake and evidence templates](template.md) into the work record.
Run source checks from the repository root on an authorized test host.
Record the first failing gate and resume there after fixing it. Apply AGENTS.md whenever linked recipes differ.
Never follow historical boxing or CUDA redispatch instructions.
For a SUPA runtime with vendor-only kernels use the [Biren replay](biren.md).

1. **Identify the target.** Look up `accelerators` in
   `cmake/flagos_platforms.json`. For a new chip of an existing vendor,
   keep the wheel, vendor conf and lane. Detect capabilities in source after
   device initialization. For a new platform declare vendor, platform id,
   runtime directory, registration groups, SDK variant and build switches.
   Use [CUDA compatibility](../cuda-compat-vendor/SKILL.md) only for a
   verified ABI match. Record the SDK and library evidence for that choice.
2. **Prove runtime basics.** Follow [runtime bring-up](../runtime-bringup/SKILL.md).
   Build on an authorized target. Probe runtime and math libraries with small
   known inputs on a real device. Check import, device count, device guard
   restoration, allocation/free, CPU round trip, non-default stream ordering,
   events and synchronization. Test an invalid device. Stop on corruption,
   hangs or wrong device placement.
3. **Generate claims.** Follow [native operators](../native-op-backend/SKILL.md)
   for vendor APIs and [CUDA operators](../cuda-op-integration/SKILL.md)
   where the ABI permits shared generation. On non-CUDA platforms extend the
   generator registry, category and template. A handwritten exception requires
   a documented generator limitation and prior explicit human approval.
   Wire generated fragments through the platform registration table.
   Identify which file is the input first. For generated vendor confs, run
   the platform generator and `scripts/codegen/gen_vendor_confs.py`. For
   sparse TsingMicro, the conf drives registration. Check both directions
   with the commands in the [replay](tsingmicro.md). Include generated outputs. Compare
   file hashes after two runs, including new files. Require identical results.
4. **Verify routing.** Only when the platform supports it, follow [FlagGems](../flaggems-integration/SKILL.md)
   using published wheels pinned by `.github/version-pins.env`. Use only
   flaggems, flaggems_cpp, tileops, a registered vendor kernel or none.
   Missing coverage goes to none and CPU fallback. Reject boxing and cuda
   even in dtype clauses. Inspect dispatch traces against the installed
   wheel and separate fallback from accelerated results.
   For optional Native Host, pair the adapter under `torch_fl/native_host/backends`
   with `csrc/native_host/backends/<vendor>/launch.cc`. Verify ABI fingerprints,
   current stream and PrivateUse1 storage. Require paired vendor accuracy and
   performance measurements, failing baseline and removal condition before
   generating dtype exceptions from `scripts/codegen/native_host_policy.py`.
   Reject numerical CPU fallback in native activation.
5. **Check static compliance.** Substitute the platform id below. The default
   command checks the runtime directory, declared fragments, nonempty conf
   and route names against shared keys and the platform's vendor and id.
   Inspect every target against step 4. The checker cannot establish kernel
   availability or parse the entire runtime grammar. Investigate missing
   build-generated files. See the [BPU strict replay](bpu.md).

   Use `--inventory-only` solely to count historical targets when strict
   mode fails. This skips the allowlist and cannot produce evidence. Both
   modes reject boxing and cuda, including dtype overrides. See the
   [TsingMicro negative replay](tsingmicro.md).

   ```sh
   python3 -B .claude/skills/accelerator-bringup/check.py PLATFORM_ID
   python3 -B .claude/skills/accelerator-bringup/check.py PLATFORM_ID --summary
   python3 -B -m unittest discover -s .claude/skills/accelerator-bringup
   ```

6. **Qualify the wheel.** Follow [dependency checks](../test-dependencies/SKILL.md)
   and [pre-PR checks](../pre-pr-checks/SKILL.md). Use published FlagTree,
   FlagGems and FlagCX wheels for enabled dependencies. Record verified SDK and vendor torch versions.
   Inspect the generated compatibility manifest. Before installation run
   `python scripts/tools/torch-fl-preflight --wheel "$WHEEL" --check-build-env`.
   For publication also check with `--release --sdk-version "$SDK_VERSION"`.
   Test outside the source tree. Select shared cases in
   `.github/integration-manifest.yml` and run optional Native Host checks on
   the same vendor lane. Require final-SHA PR hardware parity across all ten
   lanes in AGENTS.md with identical common inventory and no missing, skipped,
   cancelled or xfailed cases. Record new hardware separately if outside CI.
   Keep unverified capabilities pending. When runtime-only builds are
   supported, use clean, separate build and wheel directories for both
   variants. Compare their manifests and packaged routes using
   `check.py PLATFORM_ID --summary --wheel "$WHEEL"`. The two wheels may
   have identical filenames. Verify that disabled routes are absent.
7. **Submit evidence for review.** After measuring a case, fill one
   [JSON row](template.md) per operator and dtype and run the command
   below. It runs the strict check first and emits a JSON record on success.
   A pending template, a mismatched route or CPU fallback must fail.
   Without a wheel this validates fields only. With a wheel it checks the
   artifact digest, packaged routes and test declarations. Neither mode
   verifies hardware execution. An independent reviewer must match the
   wheel, source revision, device, execution trace, numerical comparison
   and full CI run before marking hardware support verified.

   ```sh
   python3 -B .claude/skills/accelerator-bringup/check.py PLATFORM_ID --wheel "$WHEEL" --evidence row.json
   ```

## Measure coverage and choose the next operator

Use the same model inputs and wheel environment throughout each comparison.
Count distinct ATen overloads separately from dtype choices. An entry with
a base of `none` can still have eligible dtype routes. Test negative controls
for unsupported inputs and for disabled kernel sets.

On a device supporting the three basic operations, run [probe.py](probe.py)
from outside the checkout. Use `--dtype Half`, `Float` or `BFloat16` as
appropriate. Run `--transformer` separately to collect fallback counts on
a fixed synthetic workload. Rank repeated fallbacks and transfers, extend
the generator for a measured gap, and rerun the same workload. For each
claim, run isolated strict eager tests and compare with PyTorch. Test the
declared dtypes independently of what the installed routes cause pytest to
skip. Preserve failures, missing cases and regression evidence.

For isolated dispatcher events, use `scripts/tools/route_support.py` with
its cohort and case schema. Set `FLAGOS_ROUTE_STATS=1` before import, clear
counters after setup, synchronize before reading them and run the CPU
comparison outside that interval. Keep raw trace keys, including nested
fallback events. Confirm actual completion and numerical results separately.

## Optional OpenI MCP

Check live creation options and compatible images for the requested resource.
Use the authorized repository revision and only the resources needed. Bound
queue, startup, execution and cleanup waits. If creation is uncertain, look
up the original task before retrying. Run builds and tests on the remote
worker. Keep credentials, private paths and notebook URLs out of reports.
Save sanitized logs, hashes and the first failure before stopping the task.
Confirm the terminal state. Preserve existing user jobs.
