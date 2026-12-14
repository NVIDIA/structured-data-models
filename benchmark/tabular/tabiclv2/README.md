# TabICLv2 eager runtime and memory

For the latest measurements, see the [large-table eager follow-up](frontier/large/README.md).

For additional improvements relative to `15eae6279`, see the [December 14 eager optimization results](frontier/README.md). The measurements below document the earlier optimization pass.

Normal `TabICLv2` execution now uses optional fused inference kernels and whole-stack chunking, alongside batched categorical alignment and shared self-attention normalization. On the measured GB10, the 2,048 × 64 numerical model falls from approximately 75 to 29 ms and its incremental peak allocation from 375 to 79 MiB. The categorical public call falls from 95.5 to 39.7 ms. These are measured improvements over original SDM, not a claim of a universal fastest implementation.

![Default model latency and incremental allocation](runtime.svg)

## Measurement scope

- NVIDIA GB10 (SM12.1, 24 MiB L2), PyTorch 2.14.0+cu130, Python 3.14.7, four CPU threads; December 10, 2026.
- Original SDM: `b2c4da85e`. Pinned upstream: `5cbfd7911897f727e858bafab0ebc4eca513a97c`, checked out in `/tmp/sdm-tabicl-upstream` during measurement. Both load the February 12 v2 checkpoints.
- One estimator, one table, 75% context and 25% query rows. Numerical, categorical and mixed features; categorical cardinalities 16 and 4,096. Main sweep uses binary classification. Separate three-class parity and regression measurements are provided.
- FP32 weights and preprocessing; FP16 CUDA autocast during model execution. Warm resident weights, two warmups and seven synchronized wall-clock timing samples. Model construction, checkpoint loading and input tensorization are excluded. Both models use PyTorch attention; upstream FA3 is disabled.
- No model compilation or FP8. Custom Triton kernels are JIT assembled on first use; warmup excludes that cost. CUDA graph replay is used only as a diagnostic to estimate host launch overhead, never by the normal model path.
- Incremental peak memory is peak PyTorch allocation minus allocation immediately before execution. Resident inputs and weights are excluded. This is not process RSS or total unified-memory consumption. JSON also retains allocated/reserved peaks and timing samples.
- Raw timings pass the same floating-point inputs and labels into both neural networks. SDM public calls additionally include the default recipe and output processing from CUDA `TableTensor` inputs. Optional upstream sklearn public calls start from CPU dataframes and have a different boundary; use raw timings for network comparisons.

## Default-path results

Raw numerical-feature model execution. The original measurements and current sweep were collected separately; differences of a few percent are not meaningful.

| Rows × columns | Original SDM ms | Upstream ms | Current SDM ms | SDM speedup | Original → current peak MiB |
| -------------- | --------------: | ----------: | -------------: | ----------: | --------------------------: |
| 512 × 16       |             8.2 |        18.3 |            5.8 |       1.41× |                     28 → 23 |
| 512 × 64       |            17.5 |        42.2 |            8.5 |       2.05× |                     97 → 77 |
| 2,048 × 16     |            23.9 |        52.0 |           13.3 |       1.80× |                    111 → 91 |
| 2,048 × 64     |            74.8 |       135.8 |           28.9 |       2.59× |                    375 → 79 |
| 8,192 × 16     |           115.6 |       199.1 |           60.6 |       1.91× |                   443 → 127 |
| 8,192 × 64     |           293.4 |       514.5 |          124.7 |       2.35× |                  1499 → 227 |
| 2,048 × 256    |           263.3 |       470.2 |           97.0 |       2.72× |                  1431 → 199 |

At 2,048 × 64, current public timings are approximately 34.3 ms numerical, 39.7/41.0 ms categorical (16/4,096 categories), and 37.0/38.7 ms mixed. Original numerical and 16-category calls took 80.0 and 95.5 ms respectively. Full results, including the wide case, are in `results/eager-kernels/public-promoted.json`.

Regression at 2,048 × 64 shows the same improvement: numerical public execution falls from 79.1 to 32.8 ms, categorical from 95.2 to 38.7 ms. Quantile sorting and inverse target standardization are included. See `regression-promoted.json`.

## 50k and 100k rows

Measured on December 11, 2026 on the same GB10: 64 numerical columns, one estimator, binary synthetic labels, 75% context and 25% query rows. These are **raw model timings**, excluding recipe preprocessing and output processing, with two warmups and three synchronized samples. The original source runs in the detached `b2c4da85e` worktree. No model compilation or CUDA graph replay is used.

| Total rows | Context / query | Original seconds | Optimized seconds | Speedup | Original → optimized incremental peak GiB |
| ---------- | --------------- | ---------------: | ----------------: | ------: | ----------------------------------------: |
| 50,000     | 37,500 / 12,500 |             2.17 |              1.17 |   1.86× |                               7.52 → 1.34 |
| 100,000    | 75,000 / 25,000 |             5.22 |              3.27 |   1.60× |                               8.35 → 2.69 |

At 50k, the optimized embedding stage takes approximately 0.60 seconds and ICL 0.56 seconds. At 100k they take 1.20 and 2.08 seconds. Doubling rows doubles embedding time but nearly quadruples ICL time, consistent with context attention becoming dominant. The embedding stage remains about 2.5× faster; the total speedup shrinks because most ICL attention work is unchanged. The original path already has automatic batching, so its peak allocation does not scale linearly between these two sizes.

Both runs produce finite outputs. Compared with original FP16 execution, the maximum binary probability difference is 0.00584 at 50k and 0.00977 at 100k; prediction agreement is 98.36% and 97.64%. These synthetic alternating labels are a drift check, not an accuracy evaluation. These measurements do not establish results for 50k/100k context rows plus additional queries, wider tables, categorical preprocessing, or other GPUs.

`results/eager-kernels/large-baseline.json`, `large-promoted.json` and `large-comparison.json` retain samples, peaks, stage diagnostics, source provenance and drift. Reproduce in the current tree, then repeat in the original worktree with the benchmark directory copied in and different output paths:

```bash
python -m benchmark.tabular.tabiclv2.large_tables \
  --rows 50000 100000 --columns 64 --repeats 3 \
  --output /tmp/large-promoted.json --predictions /tmp/large-promoted
```

## Are small tables Python-bound?

Yes, for the measured small shapes. Diagnostic replay captures the same GPU work and asserts exactly equal outputs. Before the new kernels:

| Shape      | Eager ms | Diagnostic replay ms | Speedup |
| ---------- | -------: | -------------------: | ------: |
| 128 × 16   |     6.21 |                 2.98 |   2.08× |
| 512 × 16   |     8.07 |                 5.59 |   1.44× |
| 2,048 × 64 |    70.44 |                67.99 |   1.04× |
| 8,192 × 64 |   281.36 |               278.96 |   1.01× |

After optimization, 128 × 16 launches 562 kernels and measures **5.62 ms eager versus 2.20 ms diagnostic replay**. The remaining small-table gap is substantial. At 2,048 × 64, the optimized model measures **28.06 versus 24.95 ms** (1.12×); chunking increases launch count while reducing GPU working-set cost. These follow-up results are in `launch-promoted.json`.

The original small-table path launches roughly 1,000 GPU kernels. Python/framework dispatch and kernel launch gaps dominate much of its elapsed time. The larger cases are primarily GPU work and memory traffic. CUDA event elapsed time alone includes gaps between launches; profiler kernel activity and unprofiled replay comparisons are both needed to distinguish these causes. Profiling itself inflates host gaps, so its utilization percentages are diagnostic rather than unprofiled utilization claims.

Useful eager techniques are operation fusion, cached rotary tables, fewer dtype/layout copies, shared normalization, batched processors, cached kernel launch metadata and chunk-local execution. Direct dispatch with prepared FP16 weight copies also improves small cases, but remains a benchmark experiment because frozen copies require a proper parameter lifecycle. No frozen weight cache is installed in ordinary model execution.

## Implemented changes

- Category alignment batches counting and code remapping using disjoint vocabulary ranges, transfers ragged sizes together, and avoids repeatedly sorting already value-sorted numeric vocabularies. Context-only fitting, unknown/missing categories, frequency filtering, mixed and unsigned vocabularies and logical ensemble independence are preserved. Bounds checks prevent invalid local codes from mapping into another column.
- The first two row layers use the existing self-attention path, sharing normalization and packed QKV projection. The final row layer still queries readout tokens against all feature tokens.
- Strided LayerNorm combines normalization and the cast required by the following projection, avoiding full contiguous copies and cast temporaries. The final row LayerNorm keeps its original output dtype.
- Split-half rotary embedding uses cached angle tables and a fused application kernel. Cache invalidation follows parameter version, device and dtype; inference tensors without version tracking recompute tables. Explicit positions, partial/interleaved rotation and gradients keep the PyTorch path.
- QASS query scaling fuses the gate MLP and elementwise scaling. The feed-forward MLP fuses its first projection and exact GELU. Kernels preserve FP16 intermediate rounding points; different reduction orders still introduce numerical drift. Modified modules and forward hooks take ordinary paths.
- Whole-stack chunking runs all column layers per column chunk, then all row layers per row chunk. Columns retain all context rows and each row retains all feature tokens. It reduces intermediate working sets; the full cell buffer still exists. Scheduling derives a working-set budget from device L2 cache, activates at 65,536 cells and uses FP16 inference only. Cached inference, masks, key sampling, gradients and hierarchical classification use the existing path. Only GB10 performance is validated here.
- Processor bookkeeping avoids a redundant fitted-state fill and unnecessary logical table views when only the device is needed.

The kernel dispatcher retains ordinary PyTorch fallbacks when Triton, device, dtype or layout support is unavailable. Training and existing model compilation paths keep ordinary operations; model compilation is never enabled by these changes. Custom kernel launcher metadata is bounded and cached without caching tensor values or weights.

## Ablations and remaining work

`results/eager-kernels/ablation.json` isolates normalization, rotary, query scaling and direct dispatch before final integration. At 2,048 × 64, the measured raw baseline is 70.45 ms, normalization alone 48.30 ms, rotary alone 62.21 ms, and the three kernels together 37.03 ms. Combining them with stack chunking and experimental direct dispatch reaches 29.23 ms. Later projection/GELU fusion and GEMM tile tuning improve the prototype further; see `fusion.json` and `gemm-tiles.json`. These prototype results have different source states and are not interchangeable with the final default sweep.

At 128 × 16, experimental direct dispatch with fused operations reaches about 4 ms versus roughly 6.2 ms originally. The normal integrated path retains module dispatch and fallbacks and is slower than this prototype. Further small-table gains likely require reducing wrapper/container and launch overhead. CUDA graph replay is a possible separate execution strategy, but is not part of this eager implementation.

The original instrumented 2,048 × 64 numerical public call spent approximately 34 ms in column layers, 33 ms in row layers, 8 ms in ICL layers and 5 ms in preprocessing. Categorical preprocessing was more expensive (about 19 ms fit plus query); batching alignment reduces it to approximately 10 ms in the initial library pass. Instrumented parent and child timings overlap and should not be summed. Per-layer and processor diagnostics remain in the earlier JSON reports and are available through `--processors` / `--profile`.

### Isolating chunking from fusion

A follow-up ablation measures only the embedding stage on the current model, holding weights, inputs and packed self-attention constant. It separates the existing layer-wise automatic batching, the same schedule with smaller chunks, and the stack schedule/layout with those smaller chunks. “Torch” disables the optional native kernels. These are not end-to-end timings or a remeasurement of the historical model.

| Kernels and schedule             | 50k × 64 ms | 100k × 64 ms |
| -------------------------------- | ----------: | -----------: |
| Torch, existing automatic chunks |        1454 |         2845 |
| Torch, smaller per-layer chunks  |        1235 |         2448 |
| Torch, stack schedule/layout     |        1134 |         2214 |
| Fused, existing automatic chunks |         740 |         1504 |
| Fused, smaller per-layer chunks  |         704 |         1409 |
| Fused, stack schedule/layout     |         604 |         1203 |

Fusion explains most of the embedding runtime reduction. With fused kernels held constant, changing chunk sizes and stack scheduling/layout improves embedding by about 1.23× at 50k and 1.25× at 100k. Smaller per-layer chunks also recover most of the peak-allocation savings: at 50k with fused kernels, automatic batching peaks at 6,461 MiB, smaller per-layer chunks at 1,440 MiB, and the stack path at 1,376 MiB.

Chunking is not intrinsically faster and does not reduce attention arithmetic. Smaller working sets can improve cache locality and change GEMM efficiency. The stack path also uses direct slices and chunk-local layouts, bypassing generic per-layer batch indexing: `_chunk` uses advanced-index gathers for multi-dimensional batches, and non-contiguous outputs may require indexed scatter writes. These are concrete differences in work and layout. The ablation measures their combined effect, not cache hit rates or a causal split between them. Small chunks can regress by increasing launches or making matrix operations too small.

Reproduce with `python -m benchmark.tabular.tabiclv2.chunk_ablation --output /tmp/chunk-ablation.json`. Raw samples and peak allocations are in `results/eager-kernels/chunk-ablation.json`. This follow-up corrects any interpretation that the full runtime gain came from adding chunking: the original implementation already chunks transformer blocks.

## Numerical fidelity

`verify.py` disables the new native kernels and restores the historical alignment class and explicit query/key path for its original reference. It checks pretrained public FP32 parity for both tasks and three feature mixes, records FP16 drift and compares raw SDM/upstream FP32 networks. Chunking and fusion change GEMM shapes/reduction order; FP16 results are not bitwise equivalent.

`accuracy.py` evaluates breast cancer, wine and digits classification and diabetes regression, each with numerical, categorical and mixed features. Categories use eight training-only quantile bins; each dataset uses a fixed stratified 75/25 split where applicable and one estimator. The Torch-only control disables the new kernels/chunking. Across all nine classification cases, promoted-path accuracy is unchanged. The largest probability delta versus the FP16 control is about 0.0157. For diabetes, the largest absolute RMSE change is about 0.0197 (baseline RMSE 51–54). These are limited regression checks, not a broad accuracy guarantee. `accuracy-promoted.json` retains accuracy, log loss, agreement and drift against FP16 and FP32 controls for all 60 evaluations.

An earlier stack prototype accidentally stored the final FP32 row normalization in an FP16 output buffer. This extra cast has been removed from both the library and prototype. Earlier adaptive/prototype reports predate the correction and should be treated as historical experiments; the promoted sweep and promoted accuracy report use the corrected buffer.

Cached/repeated-query latency, hierarchical classification, missing-value density, allocator OOM limits and other GPU architectures are outside the measured speedup claims. No claim of global optimality is made.

## Reproduce

Run from the repository root with runtime dependencies, pandas, and optional Triton for fused kernels. Upstream additionally needs einops, scikit-learn, scipy, psutil and tqdm; accuracy checks need scikit-learn. Plotting uses matplotlib 3.11.2.

```bash
git clone https://github.com/soda-inria/tabicl.git /tmp/sdm-tabicl-upstream
git -C /tmp/sdm-tabicl-upstream checkout 5cbfd7911897f727e858bafab0ebc4eca513a97c
PYTHONPATH=/tmp/sdm-tabicl-upstream/src:. python -m benchmark.tabular.tabiclv2.runtime \
  --shapes 128x16 512x16 512x64 2048x16 2048x64 8192x16 8192x64 2048x256 \
  --kinds numerical categorical mixed --categories 16 4096 --upstream --repeats 7 \
  --output /tmp/tabiclv2-current.json
python -m benchmark.tabular.tabiclv2.launch_overhead --output /tmp/launch.json
python -m benchmark.tabular.tabiclv2.accuracy --output /tmp/accuracy.json
PYTHONPATH=/tmp/sdm-tabicl-upstream/src:. python -m benchmark.tabular.tabiclv2.verify \
  --revision b2c4da85e --output /tmp/parity.json
python -m benchmark.tabular.tabiclv2.plot
pytest -q test/_kernels/test_eager_transformer.py test/models/tabiclv2 test/nn/test_rope.py test/nn/test_scaling.py
```

The runtime command measures the checked-out source with its local modifications; it does not restore an original baseline. Reproduce that baseline in a detached worktree at `b2c4da85e` with this benchmark directory copied in. Reports include revision and source diff metadata. Add `--task regression`, `--processors`, or `--profile /tmp/trace.json` as needed. `ablate.py`, `tune.py`, and `--kernels` select benchmark-only experiments; they are not required to enable the default optimizations.

Checkpoint SHA-256:

- Classifier `tabicl-classifier-v2-20260212.ckpt`: `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`.
- Regressor `tabicl-regressor-v2-20260212.ckpt`: `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`.

## Validation

The final combined kernel, model, ICL, rotary, query scaling, alignment and processor contract/ensemble run passed **516 tests with four skips**. Separate processor bookkeeping checks passed 376 tests with two skips. Pretrained FP32 parity checks passed for both tasks and all three feature mixes; FP16 differences are recorded in `parity-promoted.json`. Kernel comparisons cover strided normalization, rotary, gating, residual normalization and projection/GELU across FP16/FP32 inputs and parameters. The independent kernel tests live under `test/_kernels` and compare against unfused PyTorch operations.

Repository-wide pre-commit code, formatting, type, Markdown and copyright checks pass with `no-commit-to-branch` skipped. The unskipped command rejects the existing protected master branch; no commit or GitHub mutation was attempted.
