# Tabular Foundation Models on TALENT

This benchmark evaluates `structured-data-models` on the corrected 300-dataset [TALENT](https://github.com/LAMDA-Tabular/TALENT) benchmark.

## Setup

Run the commands below from the repository root:

```bash
pip install . \
  "TALENT @ git+https://github.com/LAMDA-Tabular/TALENT.git@14869a7"
```

Download and extract the datasets from the [official TALENT dataset page](https://huggingface.co/datasets/LAMDA-Tabular/TALENT).

## Run

- **`TabICLv2`:**

  ```bash
  python -m benchmark.tabular.talent.main --model tabiclv2 --dataset-path /path/to/talent/data
  ```

- **`KumoTabular`:**

  ```bash
  python -m benchmark.tabular.talent.main --model kumo-tabular-large --dataset-path /path/to/talent/data
  python -m benchmark.tabular.talent.main --model kumo-tabular-medium --dataset-path /path/to/talent/data
  python -m benchmark.tabular.talent.main --model kumo-tabular-small --dataset-path /path/to/talent/data
  ```

- **`TabFM`:**

  ```bash
  python -m benchmark.tabular.talent.main --model tabfm --dataset-path /path/to/talent/data
  ```

> [!NOTE]
> Weights of `TabFM` are distributed under the [TabFM Non-Commercial License v1.0](https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE).
> Review the license before running the `TabFM` benchmark, which will download its weights noninteractively.

Pass a dataset name to run only that TALENT dataset:

```bash
python -m benchmark.tabular.talent.main \
  --model kumo-tabular-large \
  --dataset-path /path/to/talent/data \
  --dataset Bank_Customer_Churn_Dataset
```

## Compiled predictions

Add `--compile` to run predictions of `KumoTabular`, `TabICLv2` and `TabFM` compiled with `torch.compile`.
TALENT times fits and predictions only, so an untimed warm-up on synthetic data compiles them before the first dataset, and a dataset that would compile fails.
`TabICLv2` runs more than 10 classes uncompiled.
Compiled results use `<model>-compile` as their output folder and model label.

## Fine-tuning

Add `--finetune` to fine-tune every parameter of the selected `--model` on each dataset's training split before evaluating (see `benchmark/tabular/finetune.py`). Unlike TabArena/BeyondArena's dedicated `-ft` model choices, this is a flag applied to whichever model you picked. `--model kumo-tabular-small-ft` is `kumo-tabular-small` capped at 10 classes, for fine-tuning stability on multiclass datasets:

```bash
python -m benchmark.tabular.talent.main \
  --model kumo-tabular-small-ft \
  --dataset-path /path/to/talent/data \
  --finetune \
  --finetune-epochs 75 \
  --finetune-lr 1e-6
```

Fine-tuned results use `<model>-finetuned` as their output folder and model label, keeping them separate from baseline results and the capped `kumo-tabular-small-ft` variant.

## Evaluate

Evaluate all available model results with:

```bash
python -m benchmark.tabular.talent.evaluate
```

Install `matplotlib` and `scikit-posthocs`, then add `--plot-cd` to generate critical-difference diagrams as PNG files.
The evaluator downloads TALENT's published result tables by default; pass their local directory with `--official-results` to run offline.
