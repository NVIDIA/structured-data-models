# Tabular Benchmarks

This directory contains benchmarks of `structured-data-models` on TabArena/BeyondArena, [ScoringBench](scoringbench/), and [TALENT](talent/).

## TabArena and BeyondArena setup

Run the commands below from the repository root:

```bash
pip install . \
  "autogluon.tabular>=1.6.4b20261203,<=1.7.0" \
  "tabarena[data-foundry,plot,preprocessing]>=0.1.1.dev20261203085235,<=0.2.0"
```

______________________________________________________________________

> [!NOTE]
> Weights of `TabFM` are distributed under the [TabFM Non-Commercial License v1.0](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE).
> Review the license before running the `TabFM` benchmark, which will download its weights noninteractively.

## TabArena

### Run

- **`TabICLv2`:**

  ```bash
  python -m benchmark.tabular.tabarena.main --model tabiclv2
  ```

- **`KumoTabular`:**

  ```bash
  python -m benchmark.tabular.tabarena.main --model kumo-tabular-large
  python -m benchmark.tabular.tabarena.main --model kumo-tabular-medium
  python -m benchmark.tabular.tabarena.main --model kumo-tabular-small
  ```

- **`TabFM`:**

  ```bash
  python -m benchmark.tabular.tabarena.main --model tabfm
  ```

Pass a dataset name to run only that TabArena dataset:

```bash
python -m benchmark.tabular.tabarena.main \
  --model kumo-tabular-large \
  --dataset blood-transfusion-service-center
```

You can also pass `--attention-backend fp8` for FP8 attention or `--attention-backend sage` for SageAttention2++-style INT8 attention on datasets large enough to benefit.

Pass `--compile` to run predictions compiled with `torch.compile` (also for BeyondArena).
TabArena's untimed warm-up compiles them on synthetic data, so that nothing compiles during timed fits and predictions; the run fails if something does.
`TabICLv2` runs more than 10 classes uncompiled.

### Fine-tuning

`--model tabiclv2-ft`, `--model kumo-tabular-large-ft`, `--model kumo-tabular-small-ft`, and `--model tabfm-ft` fine-tune every parameter of the model on each dataset's training split before evaluating (see `benchmark/tabular/finetune.py`):

```bash
python -m benchmark.tabular.tabarena.main \
  --model tabiclv2-ft \
  --finetune_epochs 75 \
  --finetune_lr 1e-6
```

### Evaluate

Evaluate all available model results with:

```bash
python -m benchmark.tabular.tabarena.evaluate
```

______________________________________________________________________

## BeyondArena

### Run

- **`TabICLv2`:**

  ```bash
  python -m benchmark.tabular.beyondarena.main --model tabiclv2
  ```

- **`KumoTabular`:**

  ```bash
  python -m benchmark.tabular.beyondarena.main --model kumo-tabular-large
  python -m benchmark.tabular.beyondarena.main --model kumo-tabular-medium
  python -m benchmark.tabular.beyondarena.main --model kumo-tabular-small
  ```

- **`TabFM`:**

  ```bash
  python -m benchmark.tabular.beyondarena.main --model tabfm
  ```

By default, each command evaluates the recommended `core` subset.
Repeat `--subset` to combine filters:

```bash
python -m benchmark.tabular.beyondarena.main \
  --model tabiclv2 \
  --subset core \
  --subset grouped
```

Pass a dataset name to run only that BeyondArena dataset.
Use `--subset lite` for its first split:

```bash
python -m benchmark.tabular.beyondarena.main \
  --model tabiclv2 \
  --dataset parkinsons_biomedical_voice_measurements \
  --subset lite
```

Available subset filters include problem types (`classification`, `regression`), size buckets (`tiny`, `small`, `medium`, `large`), split regimes (`iid`, `temporal`, `grouped`), feature groups (`low-dim`, `high-dim`, `text`, `high-cardinality`), and split selections (`core`, `lite`, `all`). Prefix a filter with `!` to negate it.

### Fine-tuning

Same `-ft` model variants and `--finetune_*` flags as TabArena above:

```bash
python -m benchmark.tabular.beyondarena.main --model kumo-tabular-small-ft --subset lite
```

### Evaluate

Evaluate all available model results with:

```bash
python -m benchmark.tabular.beyondarena.evaluate
```

______________________________________________________________________

## Tabular-Language Predictor (TLP)

`benchmark/tabular/tlp/main.py` reproduces the TLP paper's context size sweep of `KumoLabsTLP` on its 31 tables from TabArena, BeyondArena and STRABLE.
The tables are selected as those supporting up to 8192 context rows, with a maximum of 8 classes for classification.
The paper evaluates on its own seeded split of each table rather than on the suites' folds, so the script recreates that split, then fits each of seeds 0, 1 and 2 on class-stratified contexts of 2 to 8,192 rows with each table's description and column descriptions from `tlp/descriptions/<suite>/<dataset>.yaml`.

To run evaluations, run the commands below from the repository root:

```bash
pip install . \
  "autogluon.tabular>=1.6.4b20260924,<=1.7.0" \
  "tabarena[data-foundry,plot,preprocessing]>=0.1.1.dev20260924104714,<=0.2.0" \
  "torch<2.15" \
  "transformers>=5.15,<5.16" \
  "accelerate>=0.30"
python -m benchmark.tabular.tlp.main
```

On CUDA-enabled linux systems, additionally install for faster mamba layers in the language model:

```bash
pip install "kernels>=0.16.0,<0.17.0"
```

Pass `--table <suite>/<dataset>` or `--seed` to run a subset; finished cells are skipped. Without these options the full evaluation grid is run
Results are written to `tlp_out/<suite>/<dataset>/predictions.csv`.
