# TsingMicro source replay

From the repository root run the default gate first. At revisions
`a7c2b90affb2` and `60277bea7248` it
exits 1 with `backends_tsingmicro.conf unexpected targets ['flagos_python']`.
Then inventory the historical targets without approving them.

```sh
python3 -B .claude/skills/accelerator-bringup/check.py tsingmicro
python3 -B .claude/skills/accelerator-bringup/check.py --inventory-only tsingmicro
```

The inventory command should reproduce the initial counts

```text
Inventory only {'flaggems': 63, 'flagos_python': 2, 'none': 2, 'tsingmicro': 14}
```

1. Inspect the tsingmicro row in `cmake/flagos_platforms.json`. The runtime
   lives in `csrc/runtime/accelerator/tsingmicro`. Vendor compilation is
   pinned on for RNG linkage. FlagGems Python is enabled and C++ is off.
2. Check `register_tsingmicro.inc` and `register_flaggems_tsingmicro.inc`
   under `csrc/aten/generated`. In `torch_fl/configs/backends_tsingmicro.conf`
   trace mm to flaggems. Review abs and acos separately. Their historical
   flagos_python targets fall outside the new-platform allowlist. Do not
   copy them. Resolve the discrepancy before claiming policy compliance.
3. Inspect `torch_fl/native_host/backends/tsingmicro.py` and
   `csrc/native_host/backends/tsingmicro/launch.cc` for the optional ABI.
   The empty pypi_lane leaves publication unconfirmed. Runtime execution,
   numerical coverage, wheel preflight and hardware parity remain pending.
   Reconcile count changes with the current conf before reusing this record.

## Why regeneration leaves the two entries in place

[The original TsingMicro change](https://github.com/flagos-ai/Torch-FL/commit/35ce161554f776389705240ad948ade61a94692c)
added both assignments in `torch_fl/backends_tsingmicro.conf`. Follow
the file move with `git log --follow -S 'abs = flagos_python' -- torch_fl/configs/backends_tsingmicro.conf`.
The [upstream snapshot](https://github.com/flagos-ai/Torch-FL/blob/60277bea7248558c77b3b6e016562cb945eff950/torch_fl/configs/backends_tsingmicro.conf#L60-L61)
retains both lines.

- `scripts/codegen/gen_vendor_confs.py` excludes TsingMicro from `VENDORS`.
  Its `build_all` does not write this sparse conf.
- `scripts/codegen/codegen_flaggems_register.py` reads it in `conf_routes`.
  `target_ops` recognizes the legacy spelling and intersects the routed
  operators with wrappers and kernels. Both entries become claims in
  `csrc/aten/generated/register_flaggems_tsingmicro.inc`.
- In `csrc/aten/route.cc`, `ParseBackendName` maps the legacy log name
  `flagos_python` to `Backend::kFlagGems`. This explains runtime compatibility.
  Keep the strict allowlist unchanged.

Both commands below should exit 0 on the snapshots. They check generator
consistency. The strict route check above must still fail.

```sh
python3 -B scripts/codegen/gen_vendor_confs.py --check
python3 -B scripts/codegen/codegen_flaggems_register.py --check
```
