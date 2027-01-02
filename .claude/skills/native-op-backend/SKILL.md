---
name: native-op-backend
description: >
  Extend a native accelerator library through category-based code generation.
  Use after runtime validation to generate PrivateUse1 registrations and
  route individual ATen overloads by dtype.
---

# Native operator backend (torch_fl, non-CUDA-compatible chip)

## Choose this path

Use [accelerator bring-up](../accelerator-bringup/SKILL.md) to confirm the
runtime and vendor API. A CUDA-shaped SDK can expose a different ABI. SUPA
uses stock CPU torch, BRCC for generated device code and suBLAS for matrix
products. Check for PrivateUse1 conflicts before importing vendor plugins.

A generated wrapper must check the schema, shape, devices and supported
dtypes, allocate output, respect the current stream, and map vendor errors.
Some libraries need a workspace query. BLAS-style APIs may instead take
raw pointers, leading dimensions and transpose flags.

`docs/vendors/ascend/aclnn-codegen.md` is the reference write-up for this whole
approach — read it before starting. It also documents two dead ends that were
measured and closed off (boxing into torch_npu's key, and intercept-based
routing), so you do not need to re-explore them.

## Group operators by calling convention

Hand-writing 138 kernels is intractable; generating 138 kernels from 63
**categories** is not. The vendor calling convention is highly uniform, and the
real variation — how arguments are marshalled and how the output is allocated —
is **completely consistent within a category**.

Ascend reached 138 operators from 63 categories. Adding a category costs one
template; adding an operator to an existing category costs **one line** in a
mapping table.

Representative categories (see the Ascend doc for the full table):

| category | Criterion | Output shape / dtype | Body shape |
|---|---|---|---|
| `unary` | 1 Tensor in, Tensor out | = input | `vendorOp(self, out)` |
| `unary_bool` | 1 Tensor in, predicate | input shape, **bool** out | `vendorOp(self, out)` |
| `binary` | 2 Tensors, broadcasting | `at::infer_size` | `vendorOp(self, other, out)` |
| `binary_scalar` | Tensor + Scalar | = input | scalar wrapper + `vendorOp` |
| `reduce` | dim list + keepdim | reduced shape | int-array wrapper + `vendorOp` |
| `gemm` | matmul family | contracted shape | often needs transpose flags |

**Do not start by picking your favourite operators.** Start with `unary`, get one
operator through the entire pipeline to a passing CPU-comparison test, and only
then widen. The first operator pays all the infrastructure cost; the second
should cost minutes.

## Step 1 — SDK reconnaissance

Answer these five questions from the headers before writing any code. Each one
determines a template decision, and guessing any of them means rewriting every
category later.

```bash
find /opt/<vendor> -name '*.h' | xargs grep -l 'Tensor\|tensor' | head
nm -D --defined-only /opt/<vendor>/lib/lib<vendorops>.so | grep ' T ' | head -40
```

1. **Tensor descriptor type** — what struct describes a tensor (shape, strides,
   dtype, data pointer)? This becomes your `<Vendor>TensorWrapper`.
2. **Call convention** — single call, or two-stage
   `GetWorkspaceSize` + `Execute`? Two-stage needs a workspace allocation in the
   macro.
3. **dtype enum mapping** — `torch.float32` → which vendor enum? Enumerate all
   dtypes you intend to support; a missing mapping must raise, not silently pick a
   default.
4. **Output ownership** — does the vendor allocate the output, or does the caller?
   (Caller, almost always — hence `op_preparation`.)
5. **Stream/context argument** — what does the op take, and how do you get it
   from the flagos stream? This is where [[runtime-bringup]]'s
   `GetCurrentStreamForDevice` accessor gets used.

Record the answers in `docs/vendors/<vendor>/` as you go. Reconstructing them
later from generated code is far harder than writing them down now.

## Step 2 — the vendor support layer (hand-written, once)

For descriptor-based libraries, the Ascend layout provides a starting point.

```
csrc/aten/backends/<vendor>/
├── op_api_common.h      # <Vendor>TensorWrapper / ScalarWrapper /
│                        # IntArrayWrapper + the EXEC_<VENDOR>_CMD macro
├── op_preparation.h     # apply_tensor_without_format(): allocate an output
│                        # tensor with a given shape/dtype on the flagos device
└── generated/
    └── <vendor>_kernels.cc   # emitted by the generator, never hand-edited
```

Keep workspace allocation and error checking in common helpers. For the
BLAS pattern, see `csrc/aten/backends/biren/op_api_common.h` and
`scripts/codegen/codegen_biren.py`.

Error handling: convert every vendor status into a `TORCH_CHECK` with the
operator name and the vendor error string. A native backend without this is
extremely unpleasant to debug, because failures surface as wrong numbers rather
than exceptions.

## Step 3 — the generator

Create `scripts/codegen/codegen_<vendor>.py` modelled on `scripts/codegen/codegen_ascend.py`,
which has four parts:

- A per-overload registry maps schemas to categories and vendor functions.
- Category templates express layout, dtype, output and launch semantics.
- Use `schema_to_cpp_name` from `scripts/codegen/codegen_ops.py` for dispatcher
  names. Avoid duplicate claims across handwritten and generated registrations.
- Emit the registration fragment declared in `cmake/flagos_platforms.json`.
  Add a handwritten operator only with a documented generator limitation
  and explicit human approval.

### Reuse the shared dispatcher

Use the existing function type and dispatcher in `csrc/aten/generated/ops.h`.
Register the vendor implementation with `REGISTER_IMPL_TO_DISPATCHER` and
emit its PrivateUse1 claim once. Check the selected fragments for duplicates.

## Step 4 — backend slot and routing

1. Declare the backend slot and route metadata in `csrc/aten/route.h` and
   `route.cc`. Use the shared dispatcher for selection. Gate device sources
   on the platform and `FLAGOS_BUILD_VENDOR`.
2. Regenerate the vendor fragments and run `scripts/codegen/gen_vendor_confs.py`
   for generated configurations. Preserve the ownership of sparse configurations.
   Record supported dtypes by overload. Use `none` for unsupported combinations.
   Rerun both generators and compare all outputs, including new files.
3. Compare the installed configuration, compiled kernel sets and actual
   dispatch for the same test. A registered kernel can still be unreachable.

## Step 5 — verify each operator against CPU

Follow [wheel qualification](../accelerator-bringup/SKILL.md). Add cases to
`tests/integration/test_eager_ops.py` with its strict fixture. Keep shared
runtime regressions in `tests/integration/common/`. Record input, compute,
accumulation and output dtypes separately. Test an unsupported dtype as a
negative control. Compare with the PyTorch reference using tolerances
appropriate for the operation and dtype. Include explicit gradients,
mutations and error cases where applicable.

Cover per operator: several shapes (including empty and 1-element), every dtype
you claim, non-contiguous inputs (a wrapper that ignores strides passes contiguous
tests and fails here), and broadcasting for binaries.

## Growth strategy

Use target-model route statistics to choose the next category. Prioritize
repeated host transfers and high-cost fallback operations. Rerun isolated
strict tests and the same model after each change. Record failures and
untested cases separately. Keep measurements with the PR and update
`docs/reference/operator-support.md` only on explicit request.

## Related

[[runtime-bringup]] · [[accelerator-bringup]] · [[torch-version-port]] ·
[[pre-pr-checks]] (before opening the PR)
