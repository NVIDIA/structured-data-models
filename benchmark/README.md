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

Every benchmark script accepts `--attention_backend [PATTERN=]NAME` and `--kv_cache_dtype [PATTERN=]NAME`, which call `sdm.nn.set_attention_backend` and `sdm.nn.set_kv_cache_dtype` on the model.
`PATTERN` is a regular expression searched for in the names of the attention layers, *e.g.*, `models.<task>.icl_block.layers.<i>.attn` in tabular models and `model.icl_block.time_blocks.<i>.attn` in `Chronos2`, and selects all layers if omitted.
Repeat a flag to combine settings; later flags win.
`--kv_cache_dtype none` keeps keys and values unquantized.

For example, to use FP8 keys and values and the FP8 attention backend in the in-context learning layers of `KumoTabular`, except for its first layer:

```bash
python -m benchmark.tabular.tabarena.main \
  --model kumo-tabular-large \
  --kv_cache_dtype icl_block=fp8_per_head \
  --attention_backend icl_block=fp8 \
  --kv_cache_dtype 'icl_block\.layers\.0\.=none' \
  --attention_backend 'icl_block\.layers\.0\.=torch'
```

Or, to use FlashAttention-3 in all layers:

```bash
python -m benchmark.tabular.tabarena.main \
  --model kumo-tabular-large \
  --attention_backend fa3
```

Results of runs with these flags are named after the model, `@`, and the flags, *e.g.*, `KumoTabular-Large@kv-icl_block=fp8_per_head+attn-icl_block=fp8`, and evaluated as separate methods.
The flags also apply to fine-tuning, which the FP8 backend can't run.
A layer whose backend can't run a call raises an error, *e.g.*, FlashAttention-3 in the masked or causal layers of time series models.
