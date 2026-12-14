# Candidate14 distributed inference

This snapshot includes Seunghwa Kang’s [CPU offloading and chunked row-embedding PR #1319](https://github.com/NVIDIA/structured-data-models/pull/1319), through commit `48a2c39a8ad59da56164b3bbc964ec1bb40a01ab`, with context-parallel inference adapted to its token buffers and chunked attention interfaces.

Candidate14 adds typed preprocessing transport and builds on column-owned preprocessing, tiled column execution and sharded cache storage. `ContextParallelKumoTabular` always uses the default recipe on each owner's model device and typed CUDA tensors over the existing NCCL communicator. There is no preprocessing selector. Custom recipes, callbacks, related tables and context-only columns are unsupported; use native `KumoTabular` for custom recipes. CPU/Gloo tests exercise the internal tensor protocol; CUDA sharded execution does not create a companion Gloo group.

## Enabling the full-buffer configuration

Initialize a process group, select the local CUDA device, and construct the model collectively. This configuration uses a pure-row mesh, the default recipe, FP32 inference, eight estimators and these experimental options:

```python
model = ContextParallelKumoTabular(
    task="classification",
    size="large",
    device=device,
    layout="mesh",
    mesh_shape=(dist.get_world_size(), 1),
    query_chunk_size=512,
    key_chunk_size=2048,
    batch_chunk_size=128,
    projection_batch_size="auto",
    sharded_column_offload=True,
)
for module in model.models.values():
    module._fused_pure_row = True
    module._fused_replay_original = True
    module._fused_feature_tile = 64
    module._fused_async = True
    module._fused_column_pipeline = True
```

The private fused flags and sharded cache offload are default-off. Each embedding pass processes the complete local row buffer, matching native execution with `offload=None`; individual operators retain automatic batching. There is no separate row-chunk setting. See `distributed_preprocessing.py` for collective fit/predict and process-group lifecycle, or `distributed_column_shards.py` for preloaded column-owner inputs. All ranks must use the same options and collective call order.

Feature tiles retain a separate CUDA communication stream with explicit events and one outstanding summary-merge ticket. Each completed tile is applied over all local rows. Row attention waits for all feature summaries. Fit records the cache; prediction uses the original embedding replay path. Sharded column offload copies only each rank’s portion of replicated column K/V to CPU and reconstructs it on GPU for replay. This is synchronous cache offload, distinct from PR #1319’s native CPU activation offload. Distributed `fit` accepts only `offload=None`, and fitted sharded caches are session-local.

## Current validation

The full-buffer schedule and full-query FP32 ICL attention were validated on Santander with 23,000 context rows on H100s. Fit speedup versus native single-GPU execution was 1.893× / 3.687× / 6.939× on two / four / eight GPUs. See [context-parallel ICL attention](context_parallel_attention.md) for matched runtimes, per-GPU memory, the external cleanup protocol and numerical limitations. Measurement scripts, cleanup helpers, profiler hooks, traces and result archives remain outside this PR.

## Historical V100 validation

The historical timings below used 512-row chunks. They describe the earlier snapshot rather than the current full-buffer schedule. The benchmarked commit `a8b30b31399268b2c4168c546477f5db256f1def` matched all 211 entries of candidate14’s manifest, SHA256 `98a7202e43766023951f6cccad6df83192d61b51eb5689f9a12de281caf09852`. The subsequent review cleanup shares the row-pass implementation between fused schedules, clarifies ownership/types and removes duplicate code; its separate CPU source-parity checks are described in the review guide.

The accepted DGX19 batch used 10,000 rows, 500 effective features, eight estimators and 512 query rows on eight V100 GPUs. Four balanced fresh-process pairs used equally populated compiled-kernel disk caches without model/KV prefit. Against candidate09, fit improved in all four pairs: median paired reduction 2.465%, with phase medians 25.615s to 24.953s. First and repeat prediction median paired reductions were 10.287% and 7.128%. These are maximum-rank phase timings, not end-to-end runtime or a native-single-GPU scaling result.

All 508 same-world prediction comparisons matched exactly. Historical native comparisons still fail strict equivalence: 43/1024 elements at eight GPUs, maximum absolute difference 8.613e-6, with zero class changes. Two GPUs showed 39/1024 and 6.378e-6. Tolerances remain `atol=1e-6, rtol=1e-5`; class agreement does not replace strict numerical validation.

The newer asynchronous cache-offload experiment is excluded. These historical V100 results are separate from the matched Santander H100 study above.

See [the review guide](candidate14-review.md) for the execution path and invariants.
