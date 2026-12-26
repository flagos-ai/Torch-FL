# Native Host release review, 2026-12-26 UTC

**Hold release qualification.** This review covers the Native Host workstream
of [Q4 #488](https://github.com/flagos-ai/Torch-FL/issues/488) at
`a7c2b90affb256064745c0b22179b99b320b999b`. Issues #829, #830, #832, #833
and #834 remain open. GitHub marks #842 completed on December 24. Its outcome
retains the six measured exceptions on the tested cohort. No current
candidate has a complete evidence set in this review. No new accelerator
measurements were made.

## Why later evidence matters

The November experiments used different binaries and workloads.
[PR #1124](https://github.com/flagos-ai/Torch-FL/pull/1124) changed the Linux
cohort to FlagGems 5.5.0rc1.post20261218 and FlagTree 0.8.0rc1.post20261217
with per-vendor variants. [PR #1129](https://github.com/flagos-ai/Torch-FL/pull/1129)
removed vendor Torch dependencies from builds. The vendor timing reference
runs separately. An earlier optional numerical bundle, a successful prebuild
or an artifact name cannot qualify a new wheel. Check the actual release
manifest against [the pins](../../.github/version-pins.env).

[PR #917](https://github.com/flagos-ai/Torch-FL/pull/917) reports earlier
installed-wheel Qwen3-0.6B BF16 training and greedy generation pairs with
128 input and 64 generated tokens. Its performance targets were 1.00× for
training and 0.95× for inference. These results predate removal of workload-
specific paths. They cannot replace the per-phase acceptance below. Counts
refer to old default FlagGems routes. For executed coverage and hits, require
the tested overlay, signature outcomes and a correlated trace.

| Vendor | Earlier configured routes | Train / inference vs vendor | Earlier precision | Later CI observation |
|---|---:|---|---|---|
| NVIDIA A100 | 557 | 1.026× / 1.018× | Pass | [#1159](https://github.com/flagos-ai/Torch-FL/actions/runs/51401581726/job/158825140021) failed fresh-view and recorded-call tests |
| Hygon BW1101 | 468 | 1.015× / 0.997× | Pass | [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127/job/160178073927) failed random factory routing and bmm source admission |
| Moore Threads S5000 | 468 | 1.109× / 1.328× | Pass | [#1159](https://github.com/flagos-ai/Torch-FL/actions/runs/51401581726/job/158825313889) failed empty reductions and sort, #1173 cancelled |
| Ascend 910C | 217 | 1.015× / 1.249× | Pass | [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127/job/160178852265) packaged coverage, integration exited 245 |
| Enflame S60 | 253 | 1.370× / 1.171× | Pass | #1173 lane succeeded, [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127/job/160178003838) failed embedding backward dispatch |
| MetaX MXC550 | 588 | 1.092× / 0.972× | Pass | [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127/job/160178089576) failed stream event ordering |
| Iluvatar BI-V150 | 589 | 1.034× / 1.027× | Pass | #1173 cancelled, #1181 queued at inspection |
| Kunlunxin P800 | 259 | 1.171× / 2.225× | Pass | [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127/job/160178011936) failed compiled addmm |
| T-Head ZW810E | 596 | 1.012× / 0.994× | Pass | [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127/job/160178018106) failed PPU integration |
| Cambricon MLU590 | 588 | 1.021× / 0.969× | Pass | Outside the ten parity lanes |
| Apple M5 | 0 | Exempt | Earlier MPS comparison passed | #1173 failed, #1181 cancelled |
| TsingMicro TX8110 | 63 | Paused | Pending | Outside the ten parity lanes |
| D-Robotics | — | — | — | [#1170](https://github.com/flagos-ai/Torch-FL/pull/1170) reports a separate S600 FP16 native probe outside this baseline |

The Ascend training ratio changes to about 0.97× against a separate older
reference. PPU pooled three training pairs of 1.005×, 0.961× and 1.018×.
Keep individual pairs. The separate [survey in #1162](https://github.com/flagos-ai/Torch-FL/pull/1162)
also distinguishes configured and executed counts. No common per-vendor
breakdown of warm hits and fallbacks was recovered for the #917 table.

The ten-lane parity jobs failed on [#1159](https://github.com/flagos-ai/Torch-FL/actions/runs/51401581726/job/160028311523),
[#1161](https://github.com/flagos-ai/Torch-FL/actions/runs/51506893837/job/160151981387)
and [#1173](https://github.com/flagos-ai/Torch-FL/actions/runs/51748704111/job/160384564239).
At inspection, [#1181](https://github.com/flagos-ai/Torch-FL/actions/runs/51811256127)
already had six failed lanes, a cancellation and three queued lanes.
The [#1183 follow-up](https://github.com/flagos-ai/Torch-FL/actions/runs/51876979954)
had no complete parity result. These observations concern different revisions.
Integration failures block their respective runs. They do not establish a
Native Host root cause or qualify this checkout.

## Historical phase and traversal evidence

The [platform registry](../../cmake/flagos_platforms.json) defines the inventory.
Rows describe the measured cohort only. A dash means no qualifying evidence
identified for this protocol, including where an operator test exists. Hit counts have different
sampling windows. None supplies registry-wide coverage. Model results refer to
ordinary eager Qwen3-0.6B BF16. Performance pairs are prefill/decode in that
order. Every row still needs a candidate-specific wheel audit.

| Vendor and source | Scope and hits | Fallback and precision | Model and performance | Wheel evidence and decision |
|---|---|---|---|---|
| [NVIDIA H100](https://github.com/flagos-ai/Torch-FL/issues/842#issuecomment-6911888563) | 2,602 FlagGems + 1,296 approved vendor launches, 0 unmatched | Six dtype exceptions, zero warm Python and capture, zero max error | 572/572 positions, 29.1835/27.0522 and 28.7028/26.7945 ms vs 25.0635/23.1558. Second decode p99 40.3823 ms | 775 unchanged host hashes on runtime 702de44b. Historical medians pass |
| [MetaX C550](flaggems-build-time-hosts.md#metax-native-host-precision-cohort) | Two forwards, 3,030 FlagGems + 872 approved vendor, 0 unmatched | CPU rejected, no legacy plans or capture. BF16 mm/bmm/SiLU and FP32 softmax/mean exceptions | 572/572, zero error. Three traversals, median 14,066.858 vs 11,771.663 ms, 83.68% | Optional MACA 3.8.1.3 cohort with hashed numerical bundle. Historical traversal passes |
| [Hygon BW1101](hygon-native-host-validation.md) | Installed operator and stream checks, model launch split — | CPU and boxing forbidden, DTK matrix and normalization/softmax exceptions, bitwise match | Eight pairs. Both 512-step pairs pass. Short s03 and s05 fail, worst 1.264/1.260× | Unpublished DTK 2604 wheel at 200d0798. Repeat gate fails |
| [Enflame](../vendors/gcu/flaggems-native-host-validation.md) | Nine direct operators, 87,032 submissions over 19 kernels across the original process | Int32 add guard, sliced Float32 remains open. Exact logits | 23+8 positions. Original 82.63/80.69%. Rebased 69.43/67.01%, reverse 81.85/79.40%, pooled decode 78.60% | Both configs passed 67 conformance cases each. Repeat gate fails |
| [Ascend](../../README.md#huawei-ascend) | CANN loader and packed ABI pilot, hits — | Non-boxing design, model audit — | — | Separate CI wheel path. Need installed chip, workspace, descriptors, stream lifetime and paired torch-npu results |
| [Moore Threads](https://github.com/flagos-ai/Torch-FL/pull/1090) | S5000 L2, three native enqueues | CPU reference matched, zero Python enqueues for this probe | — | Rebuilt adapter only. Need wheel and model |
| [T-Head](https://github.com/flagos-ai/Torch-FL/pull/1110) | any.out test contract, model hits — | Typed hit and fallback checks scoped to reductions | — | Need installed PPU model audit |
| [Iluvatar](https://github.com/flagos-ai/Torch-FL/pull/1106) | index_select typed entry, measured count — | Strict enqueue checks specified, result — | — | Need CoreX wheel trace |
| [Kunlunxin](https://github.com/flagos-ai/Torch-FL/pull/1112) | XRE graph interface, eager hits — | — | — | Header checks insufficient. Need XPU wheel and device audit |
| [TsingMicro](https://github.com/flagos-ai/Torch-FL/pull/1113) | Graph replay work, eager hits — | — | — | Need Kuiper eager wheel and device audit |
| [Apple](../../README.md#apple-silicon) | Compiled inference hosts, eager FlagGems hits — | — | — | Establish compatible published backend and eager path separately from Metal graph execution |
| [Cambricon](../../README.md#hardware-support) | CNNL routing, Native Host hits — | — | — | Establish published backend and installed MLU conformance |
| [D-Robotics](../../README.md#hardware-support) | Graph only | — | Eager unavailable | Blocked by missing eager path |

## Issue decisions and remaining gates

- [#829](https://github.com/flagos-ai/Torch-FL/issues/829) needs a pinned registry and transitive helper denominator per vendor. Separate compilation, correctness and warm native hits. Classify object paths, compiler gaps and missing vendor implementations separately. Exercise unseen ranks, mutable aliases, out variants, exceptions, RNG, descriptor hooks, streams, backward and saved tensor versions.
- [#830](https://github.com/flagos-ai/Torch-FL/issues/830) requires both H100 medians at most 30 ms. For domestic cards compare identical fixed work on the same device against its own vendor Torch, latency at most 1.25× or throughput at least 80%. Keep every independent pair, warmup policy, tails, raw timings and provenance. Exclude graph capture, Inductor and handwritten replacements. Do not promote the earlier Enflame vendor-only result.
- [#832](https://github.com/flagos-ai/Torch-FL/issues/832) has later C550 evidence beyond the initial build comment. Repeat the optional cohort with the candidate and archive layout, rank, live output and stream tests. [#833](https://github.com/flagos-ai/Torch-FL/issues/833) still needs a full Ascend comparison with matching math flags and HF32 disabled.
- [#834](https://github.com/flagos-ai/Torch-FL/issues/834) requires pinned published dependencies, exact SDK and vendor Torch, wheel digest and installation receipt, build and release preflight, source/ABI hashes, repeated codegen with no drift, unchanged prebuilt hosts and zero runtime host builds. Attach current hardware parity separately. A configured route cannot establish execution.
- [#842](https://github.com/flagos-ai/Torch-FL/issues/842#issuecomment-6911739047) closed with all six exceptions retained for the measured policy. Restoring `_softmax`, `bmm`, `mean.dim`, `mm`, `pow.Tensor_Scalar` and `rsqrt` individually yielded 562, 564, 563, 562, 564 and 559 correct top-1 positions out of 572. `mm` and `rsqrt` also exceeded 2% prefill relative L2. Require the complete bf16-v2 numerical policy and exact top-1 everywhere. [Upstream reports](https://github.com/flagos-ai/FlagGems/issues/9230) and the [issue index](https://github.com/flagos-ai/Torch-FL/issues/842#issuecomment-6912274029) track the kernels.

## Historical replay

Run `python3 scripts/tools/native_host_release.py --replay` from the checkout. The
historical replay reads the [Hygon summary](../../benchmarks/host_compiler/results/hygon_native_host_pr_validation.json)
and uses frozen medians from the NVIDIA, MetaX and Enflame links above.
Exit 1 is expected with two historical passes, two failures and nine missing
comparisons. Missing includes the graph-only platform. The MetaX figure is
whole-traversal evidence only.

## Candidate check

Use the [offline checker](../../scripts/tools/native_host_release.py) only
with an independently prepared release manifest and reviewed evidence.
The old evidence-only form fails. Keep the manifest under release-owner
control. Deriving it from the rows being checked defeats the comparison.

```bash
python3 scripts/tools/native_host_release.py --candidate candidate.json --evidence reviewed.json
```

The current weekly review uses a rolling **seven-day** window for measurements,
vendor references and completed parity runs. Each timestamp must use UTC,
for example `2026-12-25T12:00:00Z`. The checker rejects future results and
candidate measurements before their wheel build. An older build may be
retested with fresh measurements. There is no clock override on the CLI.

### Independent candidate manifest

The JSON object contains the following exact fields. Use lowercase full digests
and exact version strings. Keep private device identifiers out of reports by
using the same stable pseudonym in both processes.

| Field | Required value |
|---|---|
| `revision`, `version` | Full 40-hex candidate source commit and common Torch-FL release version without the SDK suffix |
| `model_id`, `checkpoint_sha256`, `workload_sha256` | Model identity, checkpoint digest and frozen workload digest including inputs, settings, precision, attention, shapes and CPU placement |
| `positions` | Positive integer counts for `prefill` and `decode`. For the #842 workload these are 60 and 512 |
| `parity_run_id` | Positive integer GitHub Actions run ID for the candidate |
| `vendors` | Nonempty object keyed by each intended Native Host vendor in the platform registry. D-Robotics is graph-only at this revision |

Each vendor object pins `build_id`, `built_at`, `wheel_sha256`, `wheel_version`
(including any SDK suffix), `sdk_version`, `torch_version`, `vendor_torch_version`,
`flaggems_version`, `flagtree_version`, `hardware`, `device_id` and the planned
positive integer `pair_count`. Record the installed wheel's SHA-256 using
[the wheel receipt](../../.github/scripts/record_native_host_wheel.py).
Use a device model and a distinct physical-device identifier. SDK and package
versions start with a digit.

### Reviewed evidence

The second JSON object contains `parity` and `rows`. Use the synthetic
[test fixture](../../tests/unit/test_native_host_release.py) for the complete
field layout. Never submit its sample identities as measurements.

1. `parity` contains the matching `revision` and `run_id`, `completed_at`,
   `conclusion` and `lanes`. Require `success` for the PR hardware parity job
   and each of `apple`, `ascend`, `enflame`, `hygon`, `iluvatar`, `kunlunxin`,
   `metax`, `mthreads`, `nvidia` and `thead`. A successful subset cannot pass.
2. `rows` contains exactly one object per declared vendor. Include `vendor`,
   the five common source and model identity fields, all vendor build fields
   except `pair_count`, `measured_at` and `installed_wheel_sha256`. The
   `reference` object carries its own `measured_at` and matching `hardware`,
   `device_id`, `vendor_torch_version`, `sdk_version`, `model_id`,
   `checkpoint_sha256` and `workload_sha256` from stock vendor Torch.
3. Require boolean true for `hardware_verified`, `coverage`, `precision`,
   `model`, `wheel`, `eager` and `vendor_audit`. The reviewer verifies the
   issue requirements above against source records, including broad eager
   semantics, build provenance, installed conformance and approved exceptions.
4. Copy `unique_signatures`, `lowered_signatures`, `pending_signatures` and
   `fallback_signatures` from the [coverage summary](../../torch_fl/native_host/compiler/coverage.py)
   into `signatures`. Require complete lowering of a nonempty inventory.
   Record positive `warm_native_hits` and `flaggems_launches`. The latter plus
   audited `vendor_launches` must equal `total_launches`. Require integer
   zeros for `unmatched`, `cpu_fallback`, `boxing`, `warm_python`,
   `object_fallback`, `runtime_host_builds` and `capture_calls`.
5. Normalize [the BF16 summary](../../benchmarks/host_compiler/logits_validation.py)
   into `logits` with `policy` set to `bf16-v2`, `comparisons` and
   `passed_comparisons` both equal to one plus the decode count, and
   `prefill` and `decode` copied from `phases`. Each phase requires true
   `passed`, finite `relative_l2` between 0 and 0.02 inclusive, and
   `positions`, `passed_positions` and `top1_matches` equal to the plan.
6. Include every planned comparison in `pairs`. Each object reports the
   synchronized medians in milliseconds as `prefill`, `decode`,
   `vendor_prefill` and `vendor_decode`, plus integer `traversals` and
   `vendor_traversals` of at least two each. Preserve tails, original
   traversals and trace records separately. One failed pair blocks the row.

Exit 0 means the declared scope passed the offline comparison. Exit 1
reports failed checks. Exit 2 covers invalid inputs, including missing
fields, duplicate keys and non-finite JSON numbers. The checker does not
authenticate either input, inspect raw device traces, recompute logits,
query CI or publish wheels. A reviewer must confirm the manifest scope,
the underlying artifacts and all planned runs. CI integration is unchanged.

## Remote verification

An isolated CPU-only scratch directory on an authorized C550 host held
the source snapshots and just the two fields consumed from the Hygon report.
Python 3.10.12 and pytest 8.4.1 ran with plugin autoload and caches disabled.
Ruff 0.15.12 checked the two Python changes. The unit suites included the new
candidate checks, native host wheel receipt and coverage. No models, accelerator
jobs or release builds were involved.

```text
All checks passed!
2 files already formatted
119 passed in 0.17s
```

The 119 tests cover `test_native_host_release.py` (90 cases),
`test_native_host_wheel_evidence.py` and `test_native_host_coverage.py`.
Twelve separate CLI executions used synthetic inputs. A matching fixture
returned 0. Wrong build, wrong wheel version, stale time, failed model,
one top-1 mismatch, a cancelled lane, a different reference device and
a missing pair each returned 1. Missing hardware, an empty model ID and
an infinite timing each returned 2. Historical replay returned 1 and the
legacy evidence-only invocation returned 2.
