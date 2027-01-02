# Accelerator intake

- Revision, vendor, platform id, chip and existing platform match
- Runtime directory, ABI probe and SDK evidence
- Torch, vendor torch, Python, published dependency pins and wheel lane
- Required operations, dtypes, layouts, model scope and unsupported cases
- Runtime owner, generator entry points, registration groups and CI runner

# Support evidence

Use one row per capability and dtype. Start pending. Attach commands, actual
output and durable log links for the same revision. Mark failures blocked
with an owner and retest criteria. Explain any inapplicable optional gate.

| Gate | Command and environment | Expected and observed | Evidence | Status |
| --- | --- | --- | --- | --- |
| Runtime and error paths | | | | pending |
| Codegen hashes and route inventory | | | | pending |
| FlagGems or vendor dispatch trace | | | | pending |
| Native Host ABI and precision | | | | pending |
| Wheel SHA256, preflight and clean import | | | | pending |
| Shared regression and hardware parity URL | | | | pending |

For each case record input shape, layout, dtype, seed, PyTorch reference,
tolerances, maximum error, output device, mutation, gradients and expected
errors where applicable. Record CPU fallback separately. Link the shared
test under `tests/integration/common/`, wheel identity, run SHA and lane
counts. List unsupported cases and the next failing command.

Record the actual installed wheel configuration and the build's kernel
sets. Keep distinct ON and OFF wheel hashes. Add these optional fields
to the row when measured.

| Field | Meaning |
| --- | --- |
| `input_dtype` | Must agree with `dtype`, the input used for route lookup |
| `compute_dtype`, `accumulation_dtype`, `output_dtype` | Use ATen names. Omit unverified details |
| `precision_path` | `native` for matching input and compute types or `promoted` for upcast computation. Requires `compute_dtype` |
| `eager_case` | A corresponding node under `tests/integration/test_eager_ops.py` in addition to the shared case |

## Machine-readable support row

Copy just this JSON object into `row.json`. It intentionally fails validation
until all fields describe a measured pass. Keep pending, blocked and fallback
cases in the table above.

```json
{
  "platform": "",
  "vendor": "",
  "revision": "",
  "wheel_sha256": "",
  "operator": "",
  "dtype": "",
  "configured_route": "",
  "observed_route": "",
  "device": "",
  "cpu_fallback": null,
  "shared_case": "",
  "command": "",
  "expected": "",
  "observed": "",
  "run_url": "",
  "status": "pending"
}
```

Use the platform id and vendor from the matrix, the 40-digit Git SHA and
the wheel's 64-digit SHA-256 in hex. Use the exact operator key and ATen
dtype spelling (for example `Float`). Record the configured target for that
dtype and the canonical route observed in the trace. They must agree.
For a default-wheel pass, record the output tensor's PrivateUse1 device,
such as `flagos:0` in `tests/integration/common/test_device.py`.
`torch_fl/__init__.py` renames `privateuseone` to `flagos`. Either spelling
can carry a nonnegative index. A native CUDA reference tensor does not
establish a Torch-FL route. The dtype check rejects placeholders such as
`Undefined` and `unknown` before looking up a route. It cannot determine
which types a particular runtime or device supports. Set
`cpu_fallback` to the JSON boolean `false` only after checking for host work.

Supply the pytest node id under `tests/integration/common/`, the command
run on the installed wheel, reference and tolerance in `expected`, actual
error and output checks in `observed`, and a durable HTTPS run link.
Use `status` of `passed` only for that measured case. Redact secrets.
Without a wheel the result uses `validation=fields_only`. Pass `--wheel` to
check its digest, active route and test declarations (`fields_and_artifact`).
Both results set `hardware_verified=false`. Match pytest parameters and log
contents independently. Neither mode establishes execution or CI parity.
