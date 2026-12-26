---
name: accelerator-bringup
description: Use when adding a new Torch-FL accelerator vendor or chip, planning PrivateUse1 enablement, or auditing support from runtime through wheel CI and hardware evidence.
---

# Bring up an accelerator

Copy the [intake and evidence templates](template.md) into the work record.
Run source checks from the repository root on an authorized test host.
Record the first failing gate and
resume there after fixing it. Apply AGENTS.md whenever linked recipes differ.
Never follow historical boxing or CUDA redispatch instructions.

1. **Identify the target.** Look up `accelerators` in
   `cmake/flagos_platforms.json`. For a new chip of an existing vendor,
   keep the wheel, vendor conf and lane. Detect capabilities in source after
   device initialization. For a new platform declare vendor, platform id,
   runtime directory, registration groups, SDK variant and build switches.
   Use [CUDA compatibility](../cuda-compat-vendor/SKILL.md) only for a
   verified ABI match. Record the SDK and library evidence for that choice.
2. **Prove runtime basics.** Follow [runtime bring-up](../runtime-bringup/SKILL.md).
   Build on an authorized target. Check import, device count, device guard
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
4. **Verify routing.** Follow [FlagGems](../flaggems-integration/SKILL.md)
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
   python3 -B .claude/skills/accelerator-bringup/test_check.py
   ```

6. **Qualify the wheel.** Follow [dependency checks](../test-dependencies/SKILL.md)
   and [pre-PR checks](../pre-pr-checks/SKILL.md). Use published FlagTree,
   FlagGems and FlagCX wheels. Record verified SDK and vendor torch versions.
   Inspect the generated compatibility manifest. Before installation run
   `python scripts/tools/torch-fl-preflight --wheel "$WHEEL" --check-build-env`.
   For publication also check with `--release --sdk-version "$SDK_VERSION"`.
   Test outside the source tree. Select shared cases in
   `.github/integration-manifest.yml` and run optional Native Host checks on
   the same vendor lane. Require final-SHA PR hardware parity across all ten
   lanes in AGENTS.md with identical common inventory and no missing, skipped,
   cancelled or xfailed cases. Record new hardware separately if outside CI.
   Keep unverified capabilities pending.
7. **Submit evidence for review.** After measuring a case, fill one
   [JSON row](template.md) per operator and dtype and run the command
   below. It runs the strict check first and emits a JSON record on success.
   A pending template, a mismatched route or CPU fallback must fail.
   The command checks fields only. A reviewer must independently match the
   wheel, source revision, device, execution trace, numerical comparison
   and full CI run before marking hardware support verified.

   ```sh
   python3 -B .claude/skills/accelerator-bringup/check.py PLATFORM_ID --evidence row.json
   ```
