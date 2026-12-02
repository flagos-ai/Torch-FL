# BGE-M3 NVIDIA Native Host training

This benchmark compares a full, single-GPU BGE-M3 fine-tuning step against
CUDA PyTorch on the same H100. It runs the FlagEmbedding Dense, Sparse, and
ColBERT heads and self-distillation, then backpropagates, clips gradients, and
performs a non-foreach, non-fused AdamW update. Each repetition restores the
original parameters and starts with empty optimizer state. Model loading,
tokenization, and state restoration happen outside the timed interval.

The candidate uses NVIDIA Native Host with CPU PyTorch. The optional CUDA
extensions operate on FlagOS tensors and launch on the current FlagOS stream.
Their ATen registrations are scoped to the benchmark process and cover its
fixed FP32 workload. Load them only in dedicated benchmark processes.
The Sparse head kernel replaces the training-only ReLU, scatter, and max
over token positions with one winner per batch row and vocabulary entry.
It preserves the first sequence position on ties and retains the original
special-token mask. Backward uses the winners saved by the forward pass.

## Run the paired benchmark

Use separate environments on one idle H100 with CUDA 13.1. Set
`cuda_python` to the Python executable with `torch==2.10.0+cu130` and
`flagos_python` to the one with `torch==2.10.0+cpu` and the
[NVIDIA Native Host build](../../docs/design/flaggems-build-time-hosts.md#build-and-loading).
The measured Native Host build used FlagGems 5.4.0 and FlagTree 0.7.0.
Install the same [FlagEmbedding revision][flagembedding] and model dependencies
in both environments. Set `model` to the local [BGE-M3 checkpoint][model] and
`data` to `dureader_len-3000-4000.jsonl` from [the fine-tuning archive][data].
The scripts select the first two queries, one positive and seven negatives each.

Run from the Torch-FL checkout with the same physical GPU visible to both
processes. Set `work` to a directory for the extensions and reports. The
build derives an adapted LayerNorm from the original PyTorch 2.10.0 source.

```bash
bench=benchmarks/bge_m3
mkdir -p "$work"
curl -fL https://raw.githubusercontent.com/pytorch/pytorch/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/layer_norm_kernel.cu \
  -o "$work/layer_norm_kernel.cu"
"$flagos_python" "$bench/build_cuda_extensions.py" \
  --output-dir "$work/extensions" --layer-norm-source "$work/layer_norm_kernel.cu"

export CUDA_VISIBLE_DEVICES="$h100_uuid"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
common=(--model-dir "$model" --data "$data")
candidate=(--device flagos:0 --require-native-host --colbert-passage-cuda-layout)
for route in experiment_layer_norm experiment_gemm_fixed experiment_persistent_softmax \
             experiment_gelu experiment_adamw_step reductions_cuda embedding_backward_cuda \
             scatter_cuda divide_cuda gather_cuda; do
  candidate+=(--operator-library "$work/extensions/lib${route}.so")
done
sparse=(--sparse-training-library "$work/extensions/libsparse_training_cuda.so")

"$cuda_python" "$bench/benchmark_h100.py" "${common[@]}" --device cuda:0 \
  --warmup 2 --repeats 7 --output "$work/cuda.json"
"$flagos_python" "$bench/benchmark_h100.py" "${common[@]}" "${candidate[@]}" \
  --warmup 2 --repeats 7 --output "$work/flagos.json"
"$flagos_python" "$bench/benchmark_h100.py" "${common[@]}" "${candidate[@]}" "${sparse[@]}" \
  --warmup 2 --repeats 7 --output "$work/flagos-sparse.json"
```

Use `precision_check.py probe --precision fp32 --sdpa math --deterministic
--exact` with the same model, data, device, and library options to capture
the intermediate tensors, gradients, and parameters before and after AdamW.
Then run the comparison in the CPU PyTorch environment.

```bash
probe=(probe --precision fp32 --sdpa math --deterministic --exact)
"$cuda_python" "$bench/precision_check.py" "${probe[@]}" "${common[@]}" \
  --device cuda:0 --output "$work/cuda.pt"
"$flagos_python" "$bench/precision_check.py" "${probe[@]}" "${common[@]}" \
  "${candidate[@]}" "${sparse[@]}" --output "$work/flagos-sparse.pt"
"$flagos_python" "$bench/precision_check.py" compare \
  --reference "$work/cuda.pt" --candidate "$work/flagos-sparse.pt" --exact
```

## H100 experiment

The original experiment used Torch-FL revision `bd70e55c3`, one H100 80 GB,
two warmups, and seven unprofiled steps per configuration. The tokenized
query and passage shapes were `[2, 16]` and `[16, 512]`, respectively.
The batch fingerprint was
`0da5ee11705aa7058ffd693f70ba1b7ad8e6777bf31cc4a59a480e32f49d6ab1`.

| Configuration | Median full step |
| --- | ---: |
| CUDA PyTorch 2.10.0+cu130 | 498.40 ms |
| Torch-FL Native Host with CPU PyTorch 2.10.0+cpu | 496.83 ms |
| Torch-FL Native Host with Sparse head fusion | 484.76 ms |
| CUDA PyTorch recheck | 500.38 ms |

The measured Torch-FL process ran with numerical CPU fallback disabled and
loaded zero CUDA PyTorch libraries. The fused run recorded 36,871 Native Host
launches and two Python FlagGems launches across nine steps. The original
runner also installed temporary scatter and gather registrations before the
listed CUDA libraries replaced them. A paired H100 run of the packaged
command sequence is pending.

Sparse fusion reduced the median by 2.43% relative to the unfused Torch-FL
run. All six embeddings and the loss matched CUDA PyTorch bitwise. The
strict comparison reported 2 of 393 raw gradient tensors, 0 of 393 clipped
gradient tensors, and 83 of 395 updated parameter tensors bitwise equal.
It exited nonzero. The first traced gradient difference was in the passage
ColBERT normalization backward.

[flagembedding]: https://github.com/FlagOpen/FlagEmbedding/tree/897baa67c0ffddbfccf4e6776ff55310d67809d4
[model]: https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181
[data]: https://huggingface.co/datasets/Shitao/bge-m3-data
