# KumoTabular training

Use `--precision fp16` for regression Stage 1 and `--precision bf16` for regression Stages 2/3; these choices follow the reported regression reproduction results, not a validated classification policy. FP32 remains the default. FP16 uses gradient scaling; nonfinite updates skip both optimizers and schedulers and do not count toward `--max-steps`. Initialization loads weights only, with a fresh optimizer, schedule and scaler.

## Small

```bash
python -m train.kumo.tabular.train --task classification --size small --output ckpt-kumo-small-classification-stage1.pt --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size small --init-checkpoint ckpt-kumo-small-classification-stage1.pt --output ckpt-kumo-small-classification-stage2.pt --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size small --init-checkpoint ckpt-kumo-small-classification-stage2.pt --output ckpt-kumo-small-classification-stage3.pt --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small
```

## Medium

```bash
python -m train.kumo.tabular.train --task classification --size medium --output ckpt-kumo-medium-classification-stage1.pt --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size medium --init-checkpoint ckpt-kumo-medium-classification-stage1.pt --output ckpt-kumo-medium-classification-stage2.pt --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size medium --init-checkpoint ckpt-kumo-medium-classification-stage2.pt --output ckpt-kumo-medium-classification-stage3.pt --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small
```

## Large

```bash
python -m train.kumo.tabular.train --task classification --size large --output ckpt-kumo-large-classification-stage1.pt --max-steps 1000000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size large --init-checkpoint ckpt-kumo-large-classification-stage1.pt --output ckpt-kumo-large-classification-stage2.pt --max-steps 60000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0

python -m train.kumo.tabular.train --task classification --size large --init-checkpoint ckpt-kumo-large-classification-stage2.pt --output ckpt-kumo-large-classification-stage3.pt --max-steps 18000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small
```
