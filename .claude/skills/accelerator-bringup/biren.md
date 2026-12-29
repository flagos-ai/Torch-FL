# Biren SUPA replay

Revision `5bc2cf3a8` used one BIREN106M with stock `torch 2.10.0+cpu`
and SUPA SDK `1.9.0.0.rc1`. See the [installation guide](../../../docs/vendors/biren/installation.md)
for build requirements. Confirm the current driver, SDK symlink, BRCC,
suBLAS, CPU torch and a free PrivateUse1 slot on the target. Inspect
available libraries before choosing the next category. Record failures
from direct precision probes with shapes, strides and SDK status codes.

## Build the two variants

Use separate clean source trees and output directories. Repeat with
`FLAGOS_BUILD_VENDOR=1` and `0`. FlagGems and TileOps are pinned off for
this baseline. Set the SDK variable only from the installed SDK.

```sh
export FLAGOS_ACCELERATOR=biren
python -B scripts/codegen/codegen_biren.py --check
python -B scripts/codegen/gen_vendor_confs.py --check
python -m pip wheel --no-deps --no-build-isolation . -w "$WHEEL_DIR"
set -- "$WHEEL_DIR"/torch_fl-*.whl
test "$#" = 1 && test -f "$1" || exit 1
WHEEL=$1
python scripts/tools/torch-fl-preflight --wheel "$WHEEL" --platform biren \
  --sdk-version "$FLAGOS_SDK_VERSION" --check-build-env
python -B .claude/skills/accelerator-bringup/check.py biren --summary --wheel "$WHEEL"
```

Both variants can have identical filenames. Check the installed package
path, manifest and configuration after installing in separate environments.

| Baseline | Base entries routed to none | Eligible overloads | Eligible dtype pairs |
| --- | ---: | ---: | ---: |
| Vendor | 2045 | 3 | 9 |
| Runtime only | 2045 | 0 | 0 |

The vendor wheel registers `neg`, `mm` and `bmm`. Each accepts `Float`,
`Half` and `BFloat16`. Low-precision inputs use device conversion and FP32
suBLAS arithmetic. Record `precision_path=promoted` and `compute_dtype=Float`.
Do not infer native half throughput from output dtype. Compare later counts
with their generated registration fragments and per-overload policies.

## Test from outside the checkout

Use the runtime-only wheel for import, allocation, copy, stream and event
tests. A strict numerical probe must reject disabled kernels. Then use the
vendor wheel with `SKILL` pointing at the absolute skill directory.

```sh
python -B "$SKILL/probe.py" --dtype Half
python -B "$SKILL/probe.py" --dtype Float
python -B "$SKILL/probe.py" --dtype BFloat16
python -B "$SKILL/probe.py" --dtype Half --transformer
```

Run the strict eager suite and shared allocator, device, stream and transfer
cases on the installed wheel. Include transposes, empty dimensions, gradients,
broadcast copies, pool wraparound and both orders of storage release.
Report the applicable inventory and exclusions. Keep single-device runs
separate from multi-device and ten-lane CI evidence. On OpenI follow the
[task lifecycle](SKILL.md#optional-openi-mcp).
