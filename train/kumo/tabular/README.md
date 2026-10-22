# KumoTabular training

Run from the repository root with PyTorch >= 2.9. The script currently uses `RandomPrior`, not the final SCM prior; these commands preserve the existing stage settings but do not reproduce the full KumoTabular training methodology yet.

All settings are ordinary CLI arguments. Defaults match small Stage 1. `--size` selects the architecture; `--stage` selects the previous-stage checkpoint to load and the output checkpoint name. Neither changes training hyperparameters automatically. Run stages in order in the same working directory. Commands below use classification; replace `--task classification` with `--task regression` for regression.

For a smoke test, use `python -m train.kumo.tabular.train --max-steps 1`. Inspect options with `python -m train.kumo.tabular.train --help`. For multiple GPUs, replace `python -m train.kumo.tabular.train` with `torchrun --standalone --nproc-per-node=2 -m train.kumo.tabular.train`; the global batch size remains unchanged and must divide evenly across ranks and sampling groups.

## Small

```bash
python -m train.kumo.tabular.train --task classification --size small --stage 1 \
  --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 \
  --min-train-size 0.3 --max-train-size 0.9 \
  --global-batch-size 64 --group-size 8 --mem-preserve-threshold 0 \
  --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size small --stage 2 \
  --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 \
  --min-train-size 0.79 --max-train-size 0.81 \
  --global-batch-size 64 --group-size 8 --mem-preserve-threshold 2048 \
  --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size small --stage 3 \
  --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 \
  --min-train-size 0.79 --max-train-size 0.81 \
  --global-batch-size 64 --group-size 8 --mem-preserve-threshold 512 \
  --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 \
  --replay-small
```

## Medium

```bash
python -m train.kumo.tabular.train --task classification --size medium --stage 1 \
  --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 \
  --min-train-size 0.3 --max-train-size 0.9 \
  --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 \
  --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size medium --stage 2 \
  --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 \
  --min-train-size 0.79 --max-train-size 0.81 \
  --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 \
  --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size medium --stage 3 \
  --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 \
  --min-train-size 0.79 --max-train-size 0.81 \
  --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 \
  --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 \
  --replay-small
```

## Large

```bash
python -m train.kumo.tabular.train --task classification --size large --stage 1 \
  --max-steps 1000000 --lr 3e-4 --min-rows 1024 --max-rows 1024 \
  --min-train-size 0.3 --max-train-size 0.9 \
  --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 \
  --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size large --stage 2 \
  --max-steps 60000 --lr 4e-5 --min-rows 400 --max-rows 10240 \
  --min-train-size 0.79 --max-train-size 0.81 \
  --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 \
  --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size large --stage 3 \
  --max-steps 18000 --lr 1e-5 --min-rows 400 --max-rows 60000 \
  --min-train-size 0.79 --max-train-size 0.81 \
  --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 \
  --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 \
  --replay-small
```
