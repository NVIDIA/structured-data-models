# Tabular Probabilistic Regression on ScoringBench

This benchmark evaluates `structured-data-models` on the univariate [ScoringBench](https://scoringbench.com) benchmark.

ScoringBench owns the evaluation protocol, including five-fold cross-validation and fold-local feature imputation. Numerical columns are imputed with the training median and categorical columns with the training mode before they reach the model.

## Setup

Run the commands below from the repository root:

```bash
pip install .

git clone https://github.com/jonaslandsgesell/ScoringBench.git
git -C ScoringBench checkout d75bf88cf5eea37f93a064334c8046e3191a1b01
git -C ScoringBench submodule update --init
pip install -r ScoringBench/requirements.txt
```

## Run

- **TabICLv2:**

  ```bash
  python -m benchmark.tabular.scoringbench.main \
    --scoringbench-path /path/to/ScoringBench \
    --model tabiclv2
  ```

- **KumoTabular:**

  ```bash
  python -m benchmark.tabular.scoringbench.main \
    --scoringbench-path /path/to/ScoringBench \
    --model kumo-tabular-large

  python -m benchmark.tabular.scoringbench.main \
    --scoringbench-path /path/to/ScoringBench \
    --model kumo-tabular-medium

  python -m benchmark.tabular.scoringbench.main \
    --scoringbench-path /path/to/ScoringBench \
    --model kumo-tabular-small
  ```

Pass `--dataset cpu_act` to run one dataset, `--dataset-index 0` to select by validated index, or `--lite` to use two folds.
Results are written under `benchmark/tabular/scoringbench_out/univariate/raw/` and completed folds are reused automatically.

## Compiled predictions

Add `--compile` to run predictions with `torch.compile`. Before any dataset, an untimed warm-up fits and predicts on synthetic data through the same wrapper, and compiles the graphs that all datasets then share; the run fails if anything compiles afterwards. All folds share one compiled model, and the results are stored under the method name with a `_compiled` suffix. `--compile` does not support `--finetune`.

## Fine-tuning

Add `--finetune` to fine-tune every parameter of the selected `--model` on each dataset's training split before evaluating (see `benchmark/tabular/finetune.py`). Unlike TabArena/BeyondArena's dedicated `-ft` model choices, this is a flag applied to whichever model you picked:

```bash
python -m benchmark.tabular.scoringbench.main \
  --scoringbench-path /path/to/ScoringBench \
  --model kumo-tabular-small \
  --finetune \
  --finetune-epochs 75 \
  --finetune-lr 1e-6
```

## Evaluate

Aggregate the SDM runs and compare them with the official results:

```bash
python -m benchmark.tabular.scoringbench.evaluate \
  --scoringbench-path /path/to/ScoringBench
```

Combined results and leaderboard artifacts are written under `benchmark/tabular/evals/scoringbench/`.
