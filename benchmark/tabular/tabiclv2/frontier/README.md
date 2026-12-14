# Additional TabICLv2 eager optimization

The first-pass measurements below compare their recorded candidate with **15eae6279**, the already optimized starting commit. They do not reuse the much slower original SDM implementation as the baseline. The measured target of another 1.5–2× improvement is reached for small raw model calls, but not across all scales or for the full public call.

See the [follow-up investigation](followup/README.md) for updated profiling and a further small projection-tile improvement. The tables below retain the original measured candidate.

See the [large-table follow-up](large/README.md) for the latest results, including the fused column-output block and paired comparisons against the already optimized branch.

See the [external FA4 and FlashInfer benchmarks](external/README.md) for warm runtimes and kernel reuse across unseen sequence lengths.

## Measurement scope

NVIDIA GB10, PyTorch 2.14.0+cu130, Python 3.14.7, four CPU threads; December 14, 2026. FP32 weights and preprocessing with FP16 CUDA autocast. One estimator, binary classification, 75% context and 25% query rows. Inputs and weights are already resident on CUDA. Checkpoint loading, input tensorization, and cold kernel assembly are excluded.

Every model timing uses ordinary eager execution. No model compilation, graph capture/replay, FP8, or frozen weight copies are used. Custom Triton kernels are assembled during warmup. Timing uses two warmups followed by synchronized wall-clock samples. Candidate and small-table baseline timings use seven samples; the 50k/100k baseline uses three. JSON retains every sample, environment details, and the candidate production diff. Differences of a few percent should not be treated as significant.

**Public** timings include the default feature/target recipe, fitting on context rows, query transformation, model execution, and output processing from CUDA `TableTensor` inputs. **Raw** timings measure the neural model with prepared floating-point inputs. The two boundaries are measured separately, rather than estimating preprocessing by subtraction.

## Numerical-feature timings

All times are milliseconds; each row is a separately measured median.

| Rows × columns | Baseline raw | Candidate raw | Raw speedup | Baseline public | Candidate public | Public speedup |
| -------------- | -----------: | ------------: | ----------: | --------------: | ---------------: | -------------: |
| 128 × 16       |         5.85 |          3.67 |       1.60× |           11.50 |             8.43 |          1.36× |
| 512 × 16       |         6.01 |          3.95 |       1.52× |           11.15 |             9.05 |          1.23× |
| 2,048 × 64     |        28.48 |         21.88 |       1.30× |           33.82 |            26.71 |          1.27× |
| 2,048 × 256    |        97.52 |         77.94 |       1.25× |          103.91 |            83.61 |          1.24× |
| 8,192 × 64     |       128.51 |         99.72 |       1.29× |          136.23 |           104.73 |          1.30× |
| 50,000 × 64    |      1175.28 |       1022.35 |       1.15× |         1186.13 |          1029.10 |          1.15× |
| 100,000 × 64   |      3321.94 |       3023.80 |       1.10× |         3319.50 |          3040.39 |          1.09× |

## Public calls with categorical features

Sixteen source categories per categorical column. Mixed tables contain equal numbers of numerical and categorical columns. The full raw/public measurements for every representation are in [comparison.json](results/comparison.json).

| Rows × columns | Categorical baseline → candidate ms | Mixed baseline → candidate ms |
| -------------- | ----------------------------------: | ----------------------------: |
| 128 × 16       |                       13.06 → 10.07 |                  14.27 → 9.89 |
| 512 × 16       |                       13.36 → 10.26 |                 12.91 → 10.49 |
| 2,048 × 64     |                       40.09 → 29.01 |                 38.01 → 28.54 |
| 2,048 × 256    |                      122.98 → 90.29 |                113.73 → 86.68 |
| 8,192 × 64     |                     137.29 → 107.48 |               135.60 → 107.34 |
| 50,000 × 64    |                   1190.06 → 1036.05 |             1194.47 → 1036.15 |
| 100,000 × 64   |                   3334.59 → 3033.72 |             3347.66 → 3038.64 |

A separate sweep uses 4,096 source categories per column. The fitted vocabulary can shrink because it is learned from context rows only.

| Rows × columns | Features    | Baseline public ms | Candidate public ms | Speedup |
| -------------- | ----------- | -----------------: | ------------------: | ------: |
| 2,048 × 64     | categorical |              40.92 |               33.58 |   1.22× |
| 2,048 × 64     | mixed       |              38.76 |               30.76 |   1.26× |
| 2,048 × 256    | categorical |             126.12 |              109.12 |   1.16× |
| 2,048 × 256    | mixed       |             115.50 |               98.17 |   1.18× |

## Allocation

Incremental peak PyTorch allocation for raw numerical execution. Resident inputs and weights are excluded; this is not process RSS or total GPU memory. Temporary normalized inputs and packed projections are released before the residual/MLP work, avoiding the allocation regression found during development.

| Rows × columns | Baseline MiB | Candidate MiB |
| -------------- | -----------: | ------------: |
| 128 × 16       |         5.71 |          4.67 |
| 512 × 16       |        23.72 |         13.69 |
| 2,048 × 64     |        78.78 |         77.25 |
| 2,048 × 256    |       199.04 |        178.76 |
| 8,192 × 64     |       228.28 |        227.50 |
| 50,000 × 64    |      1375.95 |       1375.17 |
| 100,000 × 64   |      2751.37 |       2749.22 |

## Changes

- Fuse LayerNorm, packed QKV projection, and split-half RoPE for the 128-channel row blocks. Reuse the existing rotation tables, including prefixes of larger cached tables, and preserve FP16 rounding of the trigonometric values and rotation products.
- Fuse attention output projection, residual addition, and the following LayerNorm; fuse the MLP's final projection with its residual addition. Restrict the 512-channel projection fusion to small token counts, where it measured faster.
- Fuse both QASS MLPs and query scaling into one kernel on smaller workloads. Larger workloads use the scalar-MLP fusion followed by the existing gate kernel. Each call reads current parameters; there are no cached or frozen parameter copies. Replace repeated `Sequential` indexing and recursive parameter traversal with local layer references and direct checks.
- Use a specialized narrow-head attention kernel for measured short-key shapes. Accumulation and softmax remain FP32. Keep PyTorch FlashAttention for wide full-row attention and long ICL attention; the specialized kernel regressed wide full-row attention in ablation.
- Avoid broadcast/chunk-dispatch bookkeeping when the common attention layout already matches. Skip redundant CUDA device guards on the current device while preserving device switching and the bounded compiled-kernel launcher cache.
- Batch equal-shape numeric vocabulary sorting and lookups in `AlignCategories`. Shared vocabulary objects can bypass value matching after code bounds are checked. Fit still counts observations, applies `min_frequency`, and performs requested ordering; negative missing codes remain canonicalized. No persistent lookup cache or additional fitted state is introduced.

The inference shortcuts fall back for gradients, model compilation, caches requiring the generic path, masks, hooks, and unsupported layouts/dtypes. Module hooks and in-place parameter updates have dedicated observable-behavior checks. Checkpoint parameter names remain unchanged.

[Integrated ablations](results/ablation.json) remove one optimization at a time from the candidate. Their effects overlap and must not be added together. The ablation disabling QASS fusion also disables the scalar-only variant.

## Numerical validation

[Accuracy results](results/accuracy.json) compare independent executions in the starting checkout and candidate checkout, with a separate FP32 reference. Breast cancer, wine, and digits classification plus diabetes regression each use numerical, categorical, and mixed features, one fixed 75/25 split, and one estimator. Categorical bin edges and learned preprocessing use context rows only. Run [verify.py](verify.py) in each checkout to reproduce the full output arrays and metrics.

All predicted classes agree in all nine classification cases. Maximum class-probability drift is 0.01931; classification log-loss changes range from −0.000287 to +0.000293. Diabetes median-prediction RMSE changes range from −0.0360 to +0.0033. The implementation is not bitwise identical to the starting FP16 path. These checks cover the stated datasets and split, rather than establishing unchanged accuracy on arbitrary datasets.

The broad focused suite passed 686 tests with four skips. After the final QASS dispatch change, all 149 relevant kernel, scaling, and block tests passed again. Changed-file pre-commit checks, including type checking, pass. A full `pre-commit run --all-files` was also attempted and found existing formatting problems in older benchmark files and generated artifacts; unrelated automatic edits were reverted.

## Bottlenecks and further work

Small tables remain sensitive to Python dispatch and launch overhead. Removing repeated layer lookups and combining the QASS kernels materially improves those cases. Preprocessing is now a substantial part of their public-call latency. Further work should target batching recipe operations and reducing repeated processor/container orchestration, with fit state still confined to context rows. A native eager block operator could remove additional Python dispatch, but is not implemented here.

At 50k/100k rows, long ICL attention limits the overall gain. On the `[1, 100000, 8, 64]` query / `[1, 75000, 8, 64]` key/value fixture, the installed FlashAttention backend measures 165.04 ms, cuDNN attention 168.92 ms, and memory-efficient attention 349.56 ms. Switching installed backends does not solve this bottleneck. See [the backend experiment](attention.py) and [its samples](results/attention-backends.json).

Reaching another 1.5–2× across large tables requires a faster long-context attention kernel, alongside the embedding improvements. A GPU-specific FP16 attention implementation with better tiling and pipelining is a concrete next experiment. No such speedup has been demonstrated here, and performance has only been measured on GB10.

## Reproduction

Run the standard runtime harness in both this checkout and a detached checkout of `15eae6279`:

```sh
python -m benchmark.tabular.tabiclv2.runtime \
  --shapes 128x16 512x16 2048x64 2048x256 8192x64 50000x64 100000x64 \
  --kinds numerical categorical mixed --categories 16 --repeats 7 \
  --processors --output /tmp/tabiclv2-runtime.json

python -m benchmark.tabular.tabiclv2.runtime \
  --shapes 2048x64 2048x256 --kinds categorical mixed \
  --categories 4096 --repeats 7 --output /tmp/tabiclv2-cardinality.json

python -m benchmark.tabular.tabiclv2.frontier.ablate \
  --repeats 5 --output /tmp/tabiclv2-ablation.json

python -m benchmark.tabular.tabiclv2.frontier.verify \
  --output /tmp/tabiclv2-accuracy.json
```

The new verification script can also run against the starting checkout by setting `PYTHONPATH` to that checkout and invoking the candidate script by absolute path. Ablation is specific to the candidate implementation. Processor/stage timings in `candidate.json` come from an additional instrumented pass and include instrumentation overhead; they are not summed to produce public-call latency. All primary speedups are ratios of separately timed eager calls.
