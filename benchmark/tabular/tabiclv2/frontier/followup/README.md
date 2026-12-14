# Further eager headroom

A follow-up to the [first additional optimization pass](../README.md). The earlier tables and source snapshots are retained. The only additional production change here is tile selection for the fused 512-channel final projection/residual kernel with at most 512 tokens.

## What the profile shows

Separately measured steady raw latency and average CUDA activity from ten profiler iterations:

| Shape      | Steady eager wall ms | Profiled CUDA activity ms per call |
| ---------- | -------------------: | ---------------------------------: |
| 128 × 16   |                 3.70 |                               2.12 |
| 8,192 × 64 |                99.49 |                              97.57 |

Profiling perturbs execution, so these columns are not a precise utilization calculation or a prediction of achievable speedup. They show that the small case has both dispatch and kernel costs, while the 8k case spends nearly all its time on GPU work. Python overhead is not the main remaining bottleneck at that scale. [Profile data](headroom.json) includes kernel counts and the largest contributors. Reproduce with `python -m benchmark.tabular.tabiclv2.frontier.headroom --output /tmp/headroom.json`.

## Additional experiments

- Shared normalization for a full query and its context prefix produced identical logits, but its model speedup was 1.00× at both 50k and 100k. It was not adopted.
- Routing large 512-channel feed-forward projections through ordinary PyTorch linear/GELU instead of the fused kernel was also approximately flat at 50k/100k, and slightly slower at 2k/8k. It was not adopted.
- Narrower output tiles and larger reduction tiles improve the small 512-channel final projection/residual kernel. The paired 512 × 16 model experiment improved from 3.96 to 3.74 ms, about 6%, with identical logits. The 128 × 16 and 2,048 × 64 cases were flat in that experiment. This tile change was adopted.

The subsequent standard runtime sweep measured 512 × 16 numerical raw execution at 3.81 ms and its public call at 8.71 ms. The previous sweep measured 3.95 and 9.05 ms respectively. The observed additional gain is modest and varies between runs. [Current runtime samples](runtime.json) retain the exact updated production diff. No larger-table gain is claimed from this change.

All 137 focused kernel and transformer-block tests passed after the tile change. All logits in the paired tile experiment matched exactly.

[Investigation data](investigation.json) includes samples and source snapshots for the prototypes, measured against the candidate recorded in `../results/candidate.json`. Projection microkernel tuning uses CUDA replay as a diagnostic; every full-model timing remains eager with no capture/replay or model compilation.

## Next substantial opportunities

For small calls, a native eager block operator could reduce Python dispatch while retaining fast matrix-multiplication kernels. More fusion across complete blocks and batching preprocessing operations are further candidates. These require prototypes and accuracy checks; no additional 1.5–2× gain has been demonstrated.

For larger tables, work must improve GPU execution: long-context FP16 attention and the embedding/projection kernels. The tested normalizer reuse and installed GEMM/backend substitutions do not establish that the current implementation is optimal, but they did not provide the desired gains.
