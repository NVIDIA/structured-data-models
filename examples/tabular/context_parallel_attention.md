# Context-parallel ICL fit attention

For FP32 inference without autocast, `ContextParallelKumoTabular` fits ICL using MATH scaled dot-product attention over the full local query shard and temporary gathered global K/V. This selects the existing gathered-SDPA path by setting the fit query extent to the local row count and the key extent to the complete context row count. Other dtypes and autocast retain their existing attention settings. Prediction retains the configured tiled/reduction path.

The last ICL fit layer only records K/V and has no attention queries. Every other layer processes each rank's local queries against context K/V assembled in group-rank order. Temporary global K/V never enters the persistent cache: each rank still records and offloads its own cache shard.

## Memory tradeoff

Full-query MATH SDPA can require substantially more temporary GPU memory than tiled attention. For `N` context rows, `P` balanced ranks and `H` attention heads, one FP32 score matrix per estimator has approximately `4 * H * ceil(N / P) * N` bytes. Additional intermediates, model state and cache coexist with this matrix. Temporary gathered K/V adds storage proportional to the global context length on every rank.

At 10,000 context rows, 16 heads and eight ranks, one such score matrix is approximately 0.8 GB per rank. This is a workspace estimate, not a model peak-memory bound. The quadratic dependence on context length means these measurements do not establish larger-context or weak-scaling capacity. A full local query shard is deliberate here; query/key chunk settings still govern prediction.

## Validation scope

The integrated full-query SDPA and full-buffer embedding source was validated on H100s with BeyondArena Santander Customer Satisfaction: 23,000 context rows, 307 numerical features, eight estimators and 512 held-out query rows. Tests used FP32 IEEE, TF32 disabled, MATH SDPA and `offload=None`, with the private fused options documented in [candidate14.md](candidate14.md). The benchmarked production-source manifest is `eb5013b9db09a3f423b35e1c97a26950bbf2be9a860670ac14a2485f1985c3d3`.

Each arm performed a complete fit/preprocessing/prediction warmup on all five different contexts, five fresh-model references, then two five-fit sequences in forward and reversed context order. Fit time uses the maximum rank per call and averages positions 2–4 across both sequences. The denominator is the matched native single-GPU implementation.

| Configuration             | Fit seconds | Speedup vs native | Peak allocated GB per GPU |
| ------------------------- | ----------: | ----------------: | ------------------------: |
| Native, 1 H100            |      68.979 |            1.000× |                    79.876 |
| Context parallel, 2 H100s |      36.434 |            1.893× |                    40.875 |
| Context parallel, 4 H100s |      18.708 |            3.687× |                    21.444 |
| Context parallel, 8 H100s |       9.941 |            6.939× |                    11.729 |

Memory is the largest rank-local PyTorch allocated peak across clean fit/prediction calls, in decimal GB. It excludes allocator-reserved and non-PyTorch allocations. One-H100 context-parallel execution ran out of CUDA memory on its second context; its dependent profile was not run. Native and 2/4/8-rank runs completed, as did their separate warm stage profiles and an eight-rank CUDA/NCCL trace. These results do not establish V100 capacity or larger-context capacity.

The external benchmark runner clears fitted state, collects garbage and releases unused CUDA allocator memory after each context's predictions, retaining weights, compiled kernels and NCCL groups. This cleanup is outside the SDK and is applied equally to native and distributed runs. Its separately measured cost was 0.174 seconds for native and 0.231 seconds on eight H100s. Adding fit and cleanup costs gives 69.153 versus 10.173 seconds, or 6.798× speedup. Predictions occur between those stages, so this is a cost sum rather than a contiguous application timer.

Same-variant rank, fresh-model and repeated-prediction comparisons passed unchanged `atol=1e-6, rtol=1e-5` checks. Cross-native strict checks passed 12/20 comparisons at two ranks and 4/20 at four and eight ranks; maximum absolute differences were 4.590e-6, 4.947e-6 and 5.662e-6 respectively. Predicted classes agreed throughout, which does not establish native probability equivalence.

The integrated implementation reuses the existing distributed attention primitive. Local CPU tests check actual full-query SDPA operands, native ICL cache slices, empty and uneven owners, changed contexts, and first/repeat prediction on one and two ranks. Existing attention, model and sharded-cache tests cover additional layouts through eight CPU ranks. CPU tests complement the separate H100 validation rather than simulating CUDA stream scheduling.

MATH selection here controls ordinary fit SDPA calls. Existing column-summary attention invokes an efficient operator directly and is outside that selector. This change does not newly enable the separately researched static all-gather schedule or efficient ICL backend.
