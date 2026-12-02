# Benchmarks

This folder contains benchmark integrations for `structured-data-models`:

- [**`tabular/`**](tabular/): Tabular benchmarks
  - [**`tabarena/`**](tabular/): [TabArena](https://tabarena.ai)
  - [**`beyondarena/`**](tabular/): [BeyondArena](https://tabarena.ai)
  - [**`scoringbench/`**](tabular/scoringbench/): [ScoringBench](https://scoringbench.com)
  - [**`talent/`**](tabular/talent/): [TALENT](https://github.com/LAMDA-Tabular/TALENT)
- [**`relational/`**](relational/): Relational benchmarks
  - [**`relarena/`**](relational/relarena): [RelArena](https://github.com/PriorLabs/relarena)
- [**`timeseries/`**](timeseries/): Time series benchmarks
  - [**`gift_eval/`**](timeseries/gift_eval/): [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval)
  - [**`fev_bench/`**](timeseries/fev_bench/): [fev-bench](https://github.com/autogluon/fev)
  - [**`time_bench/`**](timeseries/time_bench/): [TIME](https://github.com/zqiao11/TIME)

## Attention Backends and Key/Value Cache Dtypes

Every benchmark takes an `--attention` flag that sets the attention backend and key/value cache dtype of the model's attention layers through `sdm.models.ICLModel.set_attention` (see [`benchmark/attention.py`](attention.py)).
It accepts a preset or a JSON object of `set_attention` arguments with an optional `name`:

| Preset      | Backend                           | Key/value cache dtype                      |
| ----------- | --------------------------------- | ------------------------------------------ |
| `torch`     | `"torch"` (default)               | Unquantized (default)                      |
| `fa3`       | `"fa3"` (Hopper GPUs)             | Unquantized                                |
| `fp8-cache` | `"torch"`                         | `"fp8_per_head"` on the tabular ICL layers |
| `fp8-icl`   | `"fp8"` on the tabular ICL layers | `"fp8_per_head"` on the tabular ICL layers |

```bash
python -m benchmark.tabular.tabarena.main --model kumo-tabular-large --attention fp8-icl
python -m benchmark.tabular.tabarena.main --model tabiclv2 --attention '{"name": "fp8-icl-1", "backend": {"*icl_block.layers.*": "fp8", "*icl_block.layers.0.*": "torch"}, "kv_cache_dtype": {"*icl_block.layers.*": "fp8_per_head", "*icl_block.layers.0.*": null}}'
```

Runs with another setting than `torch` append its name to the run name (*e.g.*, `KumoTabular-Large-fp8-icl`), so that their results are evaluated as separate methods.
Fine-tuning runs with the default attention, and the setting applies to the fit and prediction afterwards.
The `fp8` presets target the in-context learning layers of the tabular models and fail on time series models, whose layers are named differently.
