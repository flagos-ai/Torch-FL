# S600 A3 decode pipeline (Qwen3-0.6B)

The A3 path is an opt-in, single-token decode pipeline for **Qwen3-0.6B** on the
D-Robotics RDK BPU, built on top of `libs600ops` (v0.3.0, ABI `0x000300`) and the
native BPU eager runtime. It replaces the layer sequence of the legacy FD path
with five prebuilt supertasks per layer and an int8 QK4 attention path:

```
P' (a3qkv8s_k)  int8 A3 QKV matmuls + k qknorm      -> q0, q1, k, v, kn
A1 (a1q4b)      qknorm + rope + online amax + repack -> qk_a, scales (inv)
host QK4 writer qk_b / pv_b / sm_param / params_qk   (qk_b from P'.kn, pv_b from P'.v)
A2 (a2qk4a)     QK4 3-term attention                 -> shared ATT (heads 0..15, 4 KB)
T1 (a3_t1)      o-proj + residual                    -> X1, AOUT
T2 (a3_t2)      gate/up + SiLU                       -> ACT[0..2]
T3 (a3_t3)      down + residual + next input norm    -> X2 (next layer), HN
```

The pipeline is enabled with `FLAGOS_S600_A3=1`; with the default `0` the
existing FD decode path is untouched.

## Results (Qwen3-0.6B, board load ~6–9, 28 layers)

Acceptance protocol (`benchmarks/s600_a3_decode.py`, same as the earlier
`dec_tok_a3.py`): 8 warmup steps with token 576, then 24 greedy decode steps;
the produced tokens must match the reference sequence ending in token 389.

| path | ms/token | 24 tokens |
|---|---|---|
| legacy FD (A3 off) | ~91.8 | reference |
| Task-A' fused (pre-A3 split) | ~83.2 | reference |
| A3 synchronous (`FLAGOS_S600_A3_ASYNC=0`) | 68.9 (old models) / 70.0 (new models) | 24/24 |
| **A3 async (default)** | **50.9–51.0** | **24/24, tok 389** |

Per-phase timing in async mode (`FLAGOS_S600_A3_STATS=1`, ms per 28-layer step,
board load ~8):

| phase | ms/step |
|---|---|
| P' (+ table copy, wait P') + A1 + params_qk | 11.8–12.3 |
| host KV write (qk_b/pv_b/sm, overlapped with A1) | 3.8–4.5 (hidden) |
| A2 enqueue | ~1.05 |
| A2 execution + T1 + T2 + T3 (one async batch) | 28.7–29.3 |
| embed + 28× hidden quant + lm_head + argmax | 3.3 |
| **total** | **50.5–51.0** |

Memory: 28-layer A3 arenas are 868 MB (P'/T1/T2/T3/A1/A2, task-internal scratch
shared across layers), plus 7.3 MB of rope/qknorm tables (`qktab.bin`). The A3
path therefore drops the Python-side f16 weights and the f16 KV cache
(`FLAGOS_S600_A3_FREE_F16`, default on while A3 is on) before allocating the
arenas.

Numerical checks against the HF Qwen3-0.6B fixtures (real weights):

* A2 attention vs f16 reference at layer 0: relative L2 **1.242e-3**; vs the
  QK4 reference pipeline 2.20e-4.
* A1 (a1q4b) `qk_a` bit-exact (0/4096) and `params_qk` fq relative error
  1.6e-7.
* Host writer at layer 0: `qk_b` bit-exact (0/163840 bytes), `sm_param`
  bit-exact, `pv_b` 8/196608 bytes differ (1-ulp reciprocal rounding); A2
  output is bit-identical to the reference-fixture run.
* 28-layer chain vs HF fixtures: hidden state relative L2 max 5.16e-3
  (layer 27 last 3.27e-3), HN max 4.73e-3 — the accumulation of the per-layer
  A3 + QK4 error; greedy tokens match for all 24 steps.

## Installing the model package

The model package contains only the prebuilt supertask directories and three
small tables; the model weights are **not** shipped.

```sh
# default location; override with FLAGOS_S600_A3_MODELS
MODELS=~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0
URL=https://github.com/lvyufeng/s600-ops/releases/download/v0.3.0/s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz
SHA=f20495ba6e04a3b0117177e2df49eb1fc6958f0eab97454791abb391f5d55744
mkdir -p "$(dirname "$MODELS")"
curl -L -o /tmp/s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz "$URL"
echo "$SHA  /tmp/s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz" | sha256sum -c -
rm -rf "$MODELS" && mkdir -p "$MODELS"
tar -xzf /tmp/s600ops-models-qwen3-0.6b-a3-0.3.0.tar.gz -C "$MODELS" --strip-components=2
```

Expected layout:

```
qwen3-0.6b-a3-0.3.0/
  a3qkv8s_k/     P'  (17 segs, 19 bufs, 225,280 B image): Aq3, Wq0/q1/k/v, ro_*, q0/q1/k/v, ktab, kn
  a1q4b/         A1  (7 segs, 10 bufs, 159,744 B image): q0, q1, qtab -> qn0/qn1/qn, scales, TH/TL, qk_a
  a2qk4a/        A2  (8 segs, 15 bufs, 122,880 B image): qk_a, qk_b, pv_b, params_qk, sm_param, sv -> attn
  a3_t1/         T1  (o-proj + residual)
  a3_t2/         T2  (gate/up + SiLU)
  a3_t3/         T3  (down + residual + next input norm)
  qktab.bin      rope/qknorm tables: [28 layers][64 positions][qtab 2048 B | ktab 2048 B]
  a3_sK.bin      per-layer per-group K amax/32512 calibration (28 x 8 f32)
  a3_sV.bin      per-layer per-group V amax/32512 calibration (28 x 8 f32)
```

Each supertask directory contains `meta.txt`, `image.bin`, `blob.bin` and
`bufroles.txt` (`alias.txt` where applicable). The C++ loader binds buffers by
name from `bufroles.txt`, so a regenerated model may reorder indices freely as
long as the names match. `qktab.bin` is generated from the HF
`q_norm`/`k_norm`/rotary tables; `a3_sK.bin`/`a3_sV.bin` are fixed
real-activation calibration files (`amax / 32512`). Both are produced/copied by
the weights export tooling (`tools/qwen3/export_a3_weights.py` in s600-ops
v0.3.0).

## Weights (exported locally, not shipped)

The weights are derived from the public HuggingFace `Qwen3-0.6B` checkpoint
with the self-contained exporter shipped in s600-ops v0.3.0
(`tools/qwen3/export_a3_weights.py`); this repository only consumes its output.

```sh
# default location; override with FLAGOS_S600_A3_WEIGHTS
WEIGHTS=~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0
mkdir -p "$(dirname "$WEIGHTS")"
git clone --depth 1 --branch v0.3.0 https://github.com/lvyufeng/s600-ops.git /tmp/s600-ops-v0.3.0
python3 /tmp/s600-ops-v0.3.0/tools/qwen3/export_a3_weights.py \
    --hf-model /path/to/Qwen3-0.6B --out "$WEIGHTS"
```

Expected layout:

```
qwen3-0.6b-a3-0.3.0/
  w2/    layXX_{q,k,v,o,gate,up,down}_{bcat,scale}.bin  (T1/T2/T3 use o/gate/up/down)
  qkv/   layXX_{q0,q1,k,v}_{Whi,Wlo,scale,ro_sA1,ro_div4096}.bin  (A3 QKV slices, P')
  norm/  layXX_postnorm.bin, layXX_inputnorm.bin (lay01..27), final_norm.bin
```

`FLAGOS_S600_A3_W2_DIR`, `FLAGOS_S600_A3_QKV_WEIGHTS` and
`FLAGOS_S600_A3_NORM_WEIGHTS` override the three subdirectories individually.
If any required file is missing, the loader prints an explicit list of the
missing paths together with the env var that moves each of them, and disables
the A3 path.

## Environment variables

Production and override variables (also in
[the environment reference](../../reference/environment-variables.md)):

| variable | default | meaning |
|---|---|---|
| `FLAGOS_S600_A3` | `0` (off) | enable the A3 decode path |
| `FLAGOS_S600_A3_MODELS` | `~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0` | model package root |
| `FLAGOS_S600_A3_WEIGHTS` | `~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0` | weights root (`w2/ qkv/ norm/`) |
| `FLAGOS_S600_A3_ASYNC` | `1` (on) | async stream/event pipeline; `0` = synchronous fallback |
| `FLAGOS_S600_A3_FREE_F16` | `1` when A3 on, `0` when off | drop f16 layer weights + f16 KV before A3 arenas; set `0` only for small/debug runs |
| `FLAGOS_S600_A3_CACHE` | `1` (on) | allocate task-internal scratch BPU-cacheable |
| `FLAGOS_S600_A3_STATS` | `0` (off) | print one `FD_A3_DECODE` phase-breakdown line per token |
| `FLAGOS_S600_A3_P_DIR` | `<MODELS>/a3qkv8s_k` | override P' dir |
| `FLAGOS_S600_A3_A1_DIR` | `<MODELS>/a1q4b` | override A1 dir |
| `FLAGOS_S600_A3_A2_DIR` | `<MODELS>/a2qk4a` | override A2 dir |
| `FLAGOS_S600_A3_T1_DIR` / `_T2_DIR` / `_T3_DIR` | `<MODELS>/a3_t1` / `a3_t2` / `a3_t3` | override T1/T2/T3 dirs |
| `FLAGOS_S600_A3_QKTAB` / `_SK` / `_SV` | `<MODELS>/qktab.bin` / `a3_sK.bin` / `a3_sV.bin` | override tables |
| `FLAGOS_S600_A3_W2_DIR` | `<WEIGHTS>/w2` | override W2 dir |
| `FLAGOS_S600_A3_QKV_WEIGHTS` | `<WEIGHTS>/qkv` | override A3 QKV dir |
| `FLAGOS_S600_A3_NORM_WEIGHTS` | `<WEIGHTS>/norm` | override norm dir |

Debug-only variables (never needed for a normal run; kept for board bring-up
and the smoke tests embedded in `s600_full_device.cc`):

| variable | default | meaning |
|---|---|---|
| `FLAGOS_S600_A3_DEBUG_DIR` | `~/.cache/torch_fl/s600ops/a3_debug` | root for debug smoke fixtures/oracles |
| `FLAGOS_S600_A3_NLAYERS` | all layers | limit the layer count (debug) |
| `FLAGOS_S600_A3_LOAD` | `real` | `fixture` loads T1–T3 fixture inputs instead of W2 (`debug`) |
| `FLAGOS_S600_A3_FIX` | `<DEBUG_DIR>/fix` | fixture directory for `_LOAD=fixture` |
| `FLAGOS_S600_A3_RO` | `auto` | force P' r/o mode `static`/`dynamic` |
| `FLAGOS_S600_A3_A1A2` | `1` | `0` disables the A1/A2 split (P'/T only skeleton) |
| `FLAGOS_S600_A3_CACHE_A2IN` | `0` | `1` allocates A2 host-written inputs cacheable (+ explicit invalidate) |
| `FLAGOS_S600_A3_SMOKE`, `_SMOKE4`, `_SMOKE5`, `_SMOKE6` | `0` | run the debug smoke checks (S1–S6) at load time |
| `FLAGOS_S600_A3_SMOKE_DIR`, `_SMOKE28_DIR`, `_A2FIX` | under `_DEBUG_DIR` | smoke output/fixture dirs |
| `FLAGOS_S600_A3_A_DIR` | unset | placeholder legacy A' dir |
| `FLAGOS_S600_A3_MEMPROBE` | `0` | probe the largest single BPU allocation at FdInitA3 entry |

`FLAGOS_S600_A3_SMOKE*` is never triggered by default; the smoke code lives in
one debug-only function (`A3Smoke`) and is not part of the decode path.

## Running the benchmark

```sh
export FLAGOS_ACCELERATOR=bpu FLAGOS_DISABLE_CUDA_SHIM=1 \
       TORCH_DEVICE_BACKEND_AUTOLOAD=0
export S600OPS_LIB=~/s600ops_bcat/libs600ops.so        # or S600OPS_ROOT
export LD_LIBRARY_PATH=$S600OPS_LIB_DIR:...            # board torch libs as usual
export FLAGOS_S600_A3=1

python benchmarks/s600_a3_decode.py --model ~/models/Qwen3-0.6B
# optional: --stats (per-token FD_A3_DECODE breakdown), --steps N, --warmup N
```

For the default protocol, require `tokens (24/24)` and `PASS` (last token 389).
Missing prerequisites print `SKIP` and exit `0`; a skip is not a validation.
The benchmark rejects `--warmup + --steps > 64`. The native guard also rejects
position 64 before touching any layer buffers, even with `max_seq=320`.

Incomplete task tables, missing or short layer weights, and failed submissions
or waits stop decode. A failed A3 plan cannot continue into the legacy path or
advance the position; correct the error and rebuild the plan. The 16-token FD
prefill entry is not compatible with A3's separate KV layout. Feed prompt
tokens through the single-token entry instead. `FLAGOS_S600_A3_FREE_F16` has
no effect when A3 is off.

## How the async pipeline works

The `s600ops` synchronous `s600_run_ext_ex` path pays a host wait on every
kernel call (~70–80 µs each; 6 tasks × 28 layers = 168 waits per token ≈ 13 ms).
The A3 path submits the layer's supertasks on one `s600_stream` and waits only
where the host really needs data (`P'` for the KV writer, `A1` for
`params_qk`, `T3` for the next hidden-state quant):

1. host copies the current `(layer, pos)` `ktab` into P' and `qtab` into A1
   (fixed per-layer buffers — see the binding note below);
2. enqueue **P'**, record event `ev_p`, enqueue **A1**, wait only `ev_p`;
3. host writes `qk_b` (from P'.kn), `pv_b` (from P'.v) and `sm_param` while
   A1 is running;
4. wait A1, read `scales`, write `params_qk` (4 KB);
5. enqueue **A2** (it writes `attn` = `[heads 0..7 | heads 8..15]` directly
   into the shared ATT slot), then **T1 → T2 → T3** back-to-back, one wait;
6. host quantizes T3's `HN` (A3) for the next layer.

That is **3 waits per layer** (`ev_p`, A1, T3). With `FLAGOS_S600_A3_ASYNC=0`
the same sequence runs synchronously (6 waits per layer, ~69–70 ms).

Two `s600ops` behaviours shaped the design:

* **EXT binding cache keyed by exact pointer set.** `s600ops` caches task
  bindings per pointer tuple; changing a buffer pointer per token (e.g. pointing
  A1's `qtab` directly into a `[layer][pos]` table) makes every call a binding
  miss (~+60–120 µs/call). The pipeline therefore keeps all device pointers
  constant per layer and copies the 2 KB tables into them.
* **Async stream ordering.** Tasks on one stream execute in order, so P' → A1
  and A2 → T1 → T2 → T3 need no explicit waits between them. Synchronous
  `s600_run_ext_ex` calls drain pending async work and are not mixed into the
  loop (the embed/lm_head/argmax calls run outside the stream with no pending
  work).

## Limitations

* **Context length ≤ 64.** A2's `qk_b` (20-slot, 64 columns) and `pv_b`
  (24-slot, 64 rows) encode at most 64 token positions. There is no fallback
  for longer contexts yet; the benchmark uses ≤ 32.
* **Decode only, one token per step.** There is no prefill path: prompt tokens
  are fed through the same single-token step. Batch size is 1.
* **Single BPU core** (`batch_cores=1` for the A3 supertasks).
* **Qwen3-0.6B only** (28 layers, hidden 1024, 16 q-heads / 8 kv-heads, head
  dim 128, vocab 151,936). The model package bytes are tied to this shape.
* **W2 + A3 weights only.** The path reads int8 W2 bcat/scale and A3 QKV
  slices from the weights root; the f16 layer weights are not used and are
  dropped under `FLAGOS_S600_A3_FREE_F16=1`. Without free16 the 28-layer
  arenas plus f16 weights do not fit the BPU heap.
* **Numerics.** QK4 attention is int8 with per-head scales (layer-0 attention
  relative L2 1.24e-3 vs the f16 reference); the 28-layer chain drifts ~5e-3
  vs HF hidden states but greedy tokens match for the acceptance sequence.
* **Legacy model directories** (`a3qkv8s`/`a1q4`/`a2qk4`) are still accepted
  via the override env vars for comparison; they run the older 4-wait
  (A1 produces `kn`) path.

## Implementation

| path | role |
|---|---|
| `csrc/aten/backends/bpu/s600_full_device.cc` | A3 section: task loading/allocation, QK4 host writer, A1/A2 binding, async pipeline, `FdDecodeA3`, debug smoke |
| `csrc/aten/backends/bpu/s600_full_device.h` | `FdPlan` A3 state, `FdA3Task` layout |
| `csrc/aten/backends/bpu/s600_super.{h,cc}` / `s600_runtime.cc` | generic supertask loader/runner + `SuperStream*`/`SuperRunAsync`/`SuperEvent*` wrappers around the s600ops async API |
| `torch_fl/accelerator/bpu/s600_exec.py` | `Qwen3DecodeExecutor.build_full_device()` A3/free16 handling (drops f16 weights + KV before `_s600_fd_create`) |
| `benchmarks/s600_a3_decode.py` | acceptance benchmark |
