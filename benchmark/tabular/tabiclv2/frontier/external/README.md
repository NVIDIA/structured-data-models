# External eager attention on GB10

FA4/CuTe and FlashInfer single-request prefill both run on this machine and reuse their initialized kernel/module across the tested sequence lengths. Neither provides a substantial improvement over the installed PyTorch FlashAttention for long TabICLv2 attention. This experiment adds benchmark tooling and optional dependencies only; it does not change the model backend.

## Scope

December 14, 2026; NVIDIA GB10 (SM121), original PyTorch 2.14.0+cu130, cuDNN 9.24, Python 3.14.7, four CPU threads. External packages are installed in `/tmp/tabicl-attention-backends-torch214`, sharing the original environment through a `.pth` file. The project environment and dependencies are unchanged.

- FA4 `4.0.0b43`, CUTLASS DSL `4.9.0`, FlashInfer `0.7.7`, TVM FFI `0.1.16`. Additional isolated packages are pinned in [requirements.txt](requirements.txt).
- Batch one, eight heads, head dimension 64; FP16 inputs/output, FP32 accumulation, noncausal dense attention. Q/K/V use contiguous token-major storage. No input padding, model compilation, CUDA graphs or quantization.
- Query length is R; key/value length is floor(0.75 R). This matches the long attention geometry from the existing TabICLv2 benchmarks. It is an attention-only fixture, not an end-to-end model speedup measurement.
- Imports and input generation precede timing. First calls include output allocation and kernel/module initialization. Warm timing follows two warmups and uses nine synchronization-aware wall-clock samples. CUDA-event stream times and CPU launch times are also retained.
- Two complete sweeps use opposite backend order for the repeat. A return to 8,192 rows at the end of each sweep checks reuse. GPU clock/thermal and allocation effects cause variation of several percent; the final small-shape revisit is slower for all three backends.

## Warm attention runtimes

Milliseconds; first sweep medians. These small differences do not establish a substantial backend advantage.

| Query rows | KV rows | PyTorch Flash | FA4 default | FlashInfer FA2 | FA4 fixed 128×128 |
| ---------- | ------- | ------------: | ----------: | -------------: | ----------------: |
| 1,024      | 768     |         0.043 |       0.067 |          0.046 |             0.067 |
| 8,192      | 6,144   |         1.137 |       1.118 |          1.154 |             1.109 |
| 50,000     | 37,500  |        42.343 |      41.554 |         43.109 |            41.463 |
| 100,000    | 75,000  |       167.677 |     166.507 |        172.660 |           164.396 |

For the independent reverse-order repeat, the 100k-query medians are:

| Backend    | First sweep ms | Repeat ms |
| ---------- | -------------: | --------: |
| torch      |        167.677 |   171.457 |
| fa4        |        166.507 |   166.785 |
| flashinfer |        172.660 |   173.185 |

Default FA4 selected a 128×64 tile throughout this workload. Passing that initial configuration explicitly (`fa4-fixed`) also works, with similar timings. A 128×128 tile reaches 164.396 ms at 100k queries in its measured sweep, around 2% below the first PyTorch median. It does not approach the requested 1.5–2× gain.

## Unseen lengths and initialization

The sweep begins with 1,024 query rows, then visits 8,192, 8,209, 10,007, 16,387, 50,000, 50,017, 100,000 and 100,019, before returning to 8,192. All inputs have their actual sizes; there is no sequence-length padding.

FA4 calls to `cute.compile` are instrumented. Exactly one compilation occurs at the initial shape in each full FA4 sweep, with zero further calls for every later length, for both default and fixed configurations. Compilation at the first shape takes approximately 0.6 seconds for the default configuration. All tested lengths select the same configuration. This establishes reuse for this shape family, not every possible head dimension, dtype or attention feature.

FlashInfer is explicitly called through `single_prefill_with_kv_cache(..., backend="fa2", use_fp16_qk_reduction=False)`. It avoids the batched wrapper and its `.plan()` API. The cached module has one initial cache miss and zero subsequent misses across all tested lengths. The primary sweeps load a previously built module from the persistent disk cache; their approximately 10 ms first call is not a clean compilation cost. The [separate fresh-module run](results/flashinfer-fresh-module.json) uses `FLASHINFER_WORKSPACE_BASE` to test a new build directory: the initial compile/load takes 8.681 seconds, followed by zero module misses at the two new lengths. Its warm timings follow CPU compilation and are not used in the main runtime comparison.

Representative CPU launch times for the first call at an unseen length, after initial warmup (milliseconds; GPU completion time is separate):

| Query rows | FA4 default host ms | FA4 fixed host ms | FlashInfer host ms |
| ---------- | ------------------: | ----------------: | -----------------: |
| 8,209      |               0.118 |             0.082 |              0.022 |
| 10,007     |               0.107 |             0.079 |              0.026 |
| 50,017     |               0.116 |             0.084 |              0.021 |
| 100,019    |               0.144 |             0.090 |              0.104 |

First calls at larger allocation sizes can still spend a few milliseconds in the CUDA allocator, including in the PyTorch baseline. Avoiding shape-specific planning does not eliminate allocation costs. There are no additional FA4 compile calls or FlashInfer module misses at those points.

## Tile sweep and numerical checks

Fixed FA4 tile sizes were selected before each run, never autotuned in a timed call. The five exploratory files use five samples per shape and are kept separate from the main nine-sample results. At 100k queries:

| Tile M×N | Attention ms |
| -------- | -----------: |
| 128×128  |      162.239 |
| 128×256  |     1761.364 |
| 256×64   |     1142.064 |
| 64×128   |      175.233 |
| 64×256   |      191.408 |

Larger tiles can be dramatically slower on this GPU; no further tile search is part of the production call. The installed FA4 SM120 forward class inherits its implementation from the SM80 forward class, rather than using the B200/SM100 path. The FA4 name alone therefore does not imply the same architecture-specific optimizations on GB10.

Every measured output is checked against PyTorch FlashAttention on the same input tensors (`rtol=atol=0.004`). Across the primary, repeat and tile sweeps, the maximum absolute difference is 0.000244141. This checks kernel outputs on random inputs; it is not a pretrained-model quality evaluation. No backend replacement is adopted from these results.

## Reproduction

The script is [external_attention.py](../external_attention.py). Every JSON includes its exact benchmark source, installed package versions, configuration, first-call and warm samples. A separate process is used for each backend. Starting from an isolated environment with the same PyTorch/CUDA stack, install the pinned optional packages without upgrading the base stack:

```bash
uv pip install --python /tmp/tabicl-attention-backends-torch214/bin/python \
  --no-deps -r benchmark/tabular/tabiclv2/frontier/external/requirements.txt

export PATH=/tmp/tabicl-attention-backends-torch214/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export MAX_JOBS=4

python -m benchmark.tabular.tabiclv2.frontier.external_attention \
  --backend torch --repeats 9 --output /tmp/torch-attention.json
python -m benchmark.tabular.tabiclv2.frontier.external_attention \
  --backend fa4 --repeats 9 --output /tmp/fa4-attention.json
python -m benchmark.tabular.tabiclv2.frontier.external_attention \
  --backend flashinfer --repeats 9 --output /tmp/flashinfer-attention.json
python -m benchmark.tabular.tabiclv2.frontier.external_attention \
  --backend fa4-fixed --tile 128 128 --repeats 9 \
  --output /tmp/fa4-fixed-attention.json
```

`--backend fa4-fixed` without `--tile` freezes the default configuration from the initial shape. `--rows` controls the visit order. Set `FLASHINFER_WORKSPACE_BASE` to a new directory when measuring a fresh module build, rather than loading from the existing persistent cache.

Scoped pre-commit checks pass. No production source or model configuration changed in this experiment.
