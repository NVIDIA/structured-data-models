# Large-table eager optimization follow-up

This pass compares the optimized branch as it stood at the start of this follow-up with the new fused column-output block. The baseline already includes the earlier [frontier](../README.md) and [projection-tile](../followup/README.md) improvements. These are additional gains, measured on December 14, 2026.

See the [external FA4 and FlashInfer benchmarks](../external/README.md) for warm runtimes and kernel reuse across unseen sequence lengths.

## Scope

NVIDIA GB10, PyTorch 2.14.0+cu130, CUDA 13.0, Python 3.14.7, four CPU threads. One estimator, binary classification, 75% context and 25% query rows. FP32 weights and preprocessing; FP16 CUDA autocast. Inputs and weights are already on CUDA. No model compilation or CUDA graphs are used. Custom Triton assembly happens during warmup.

Raw calls measure prepared neural-model inputs. Public calls include fitting the default recipe on context rows, query transformation, model execution, and output processing from CUDA `TableTensor` inputs. Loading, tensorization and cold-start assembly are excluded. Both boundaries use two warmups and five synchronized wall-clock samples, retained in JSON. Small controls use seven samples. Small differences can be noise; this is one GPU and one measured configuration.

Each runtime JSON records the common base revision `15eae6279` and its own complete tracked `sdm` patch. Candidate files also record untracked kernel source in `sdm_untracked`. Reconstruct the baseline from its recorded patch, rather than checking out the common base revision alone.

## Numerical-feature runtimes

Times are milliseconds; each value is a separately measured median.

| Rows × columns | Baseline raw | New raw | Raw speedup | Baseline public | New public | Public speedup |
| -------------- | -----------: | ------: | ----------: | --------------: | ---------: | -------------: |
| 8,192 × 64     |       100.44 |   83.32 |       1.21× |          106.37 |      88.21 |          1.21× |
| 50,000 × 64    |      1010.12 |  914.12 |       1.11× |         1019.43 |     925.93 |          1.10× |
| 100,000 × 64   |      3011.85 | 2803.35 |       1.07× |         3012.38 |    2810.01 |          1.07× |
| 8,192 × 256    |       342.07 |  272.15 |       1.26× |          349.39 |     283.13 |          1.23× |
| 50,000 × 16    |       700.48 |  672.01 |       1.04× |          707.03 |     679.59 |          1.04× |
| 512 × 16       |         3.76 |    3.79 |       0.99× |            8.72 |       8.84 |          0.99× |
| 2,048 × 64     |        21.83 |   21.84 |       1.00× |           26.65 |      26.71 |          1.00× |

The new kernel is eligible from 8,192 query rows. Small controls retain the existing path and show essentially unchanged runtime. The requested additional 1.5–2× improvement was not reached on large tables.

A separate 50,000 × 64 numerical regression check measures raw 1012.04 → 911.37 ms and public 1020.98 → 922.84 ms. Its paired JSON files use the same timing and precision settings.

## Categorical and mixed public calls

Categorical cardinality is 16. Times include preprocessing. Raw timings and all samples are in the paired JSON files.

| Rows × columns | Categorical baseline → new ms | Mixed baseline → new ms |
| -------------- | ----------------------------: | ----------------------: |
| 8192 × 64      |                108.78 → 90.90 |          109.41 → 90.72 |
| 50000 × 64     |              1025.94 → 933.94 |        1028.08 → 927.60 |
| 100000 × 64    |             3035.94 → 2819.34 |       3037.69 → 2828.60 |
| 8192 × 256     |               353.34 → 288.96 |         354.29 → 285.19 |
| 50000 × 16     |               711.03 → 685.87 |         709.95 → 684.39 |

## Peak allocation

Incremental peak PyTorch allocation for raw numerical calls, in MiB: peak allocated bytes minus bytes already allocated immediately before the call. Resident inputs and weights are excluded. This does not measure process RSS or total GPU memory.

| Rows × columns | Baseline MiB | New MiB | Reduction |
| -------------- | -----------: | ------: | --------: |
| 8192 × 64      |       227.50 |  199.13 |     12.5% |
| 50000 × 64     |      1375.17 | 1203.62 |     12.5% |
| 100000 × 64    |      2749.22 | 2406.36 |     12.5% |
| 8192 × 256     |       627.51 |  599.13 |      4.5% |
| 50000 × 16     |       761.76 |  590.22 |     22.5% |

## What changed

The column embedding output block has 128 inducing keys, eight attention heads of width 16, and 128 channels. A specialized Triton kernel now processes 64 query rows through query normalization, query projection, attention, output projection and residual addition, then normalization and both MLP projections with GELU and the final residual. K/V are projected once outside the kernel.

Keeping these intermediates inside one kernel avoids writing and reading several full-table activations. Existing table chunking still applies; fusion reduces traffic within each chunk. One attention score tile is recomputed to use a common softmax maximum without keeping both score tiles live. Dot products and statistics accumulate in FP32, with FP16 rounding at the model operation boundaries. Weights remain live FP32 parameters; there are no cached reduced-precision weight copies.

The specialization has narrow shape, dtype and layout checks. Unsupported paths keep the existing implementation, including gradients, masks, KV caches, query scaling, active attention dropout and relevant hooks. Tests cover live parameter updates, query chunk equivalence, in-place output, hooks and dropout.

## What still limits large tables

The long in-context attention stage keeps the existing PyTorch FlashAttention implementation. Its work grows approximately quadratically with row count for a fixed context/query ratio, while the optimized embedding stage grows approximately linearly. This explains the smaller end-to-end benefit at 100k rows and for narrow tables.

The [throughput calibration](results/throughput.json) measures about 92–93 TFLOP/s for the long attention fixtures and 92 TFLOP/s for an 8,192-cubed FP16 GEMM with FP32 accumulation. This is an observed comparison on this GPU, not a theoretical upper bound or proof that attention cannot improve. Changing explicit attention split counts and trying alternative row fusions did not justify replacing the existing long-attention kernel. FP16 accumulation was not adopted.

Nsight Compute hardware counters were unavailable (`ERR_NVGPUCTRPERM`). The calibration records static launch resources from PyTorch profiler traces: 255 registers per thread, 49,152 bytes shared memory and 128 threads per block for the observed long-attention kernel. These are not measured occupancy or bandwidth.

The [exploration archive](results/investigation.json) includes chunk sweeps, projection/MLP chunking, attention split probes and kernel prototypes. Some later prototypes used a temporary cache-chunked baseline. Only the paired runtime files above support the final speedup claims.

## Numerical validation

A 10k-row stress test independently bootstraps context and query rows after the original source train/test split, using breast cancer, wine, digits and diabetes in numerical, categorical and mixed forms. Category bin edges come from context rows. This exercises the large-query path; repeated source rows do not constitute an independent large-dataset accuracy benchmark.

All 22,500 predicted classes agree across the nine classification cases. Maximum probability difference is 0.007407. Diabetes RMSE changes by +0.04365, −0.00458 and +0.00528 for numerical, categorical and mixed inputs. FP32-reference errors and full metric comparisons are recorded in [accuracy.json](results/accuracy.json). Floating-point outputs are not bitwise identical to the previous implementation.

The focused kernel, attention, model, categorical processor and processor-contract suite passed: 710 passed, four skipped. The additional active-dropout fallback test also passed. Scoped pre-commit checks pass. The full pre-commit run found existing formatting differences in five earlier benchmark artifacts; unrelated automatic edits were reverted.

## Reproduction

Run the same runtime command from each reconstructed source snapshot:

```bash
python -m benchmark.tabular.tabiclv2.runtime \
  --shapes 8192x64 50000x64 100000x64 8192x256 50000x16 \
  --kinds numerical categorical mixed --categories 16 --repeats 5 \
  --output /tmp/tabicl-runtime.json

python -m benchmark.tabular.tabiclv2.frontier.verify \
  --rows 10000 --output /tmp/tabicl-accuracy.json

python -m benchmark.tabular.tabiclv2.frontier.throughput \
  --output /tmp/tabicl-throughput.json --trace-dir /tmp/tabicl-launches
```
