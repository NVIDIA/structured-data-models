# KumoTabular training

```bash
pip install -e ".[prior]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Classification

### Small

```bash
python -m train.kumo.tabular.train --task classification --size small --output ckpt-kumo-small-classification-stage1.pt --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task classification --size small --init-checkpoint ckpt-kumo-small-classification-stage1.pt --output ckpt-kumo-small-classification-stage2.pt --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task classification --size small --init-checkpoint ckpt-kumo-small-classification-stage2.pt --output ckpt-kumo-small-classification-stage3.pt --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small --precision bf16 --workers -1
```

### Medium

```bash
python -m train.kumo.tabular.train --task classification --size medium --output ckpt-kumo-medium-classification-stage1.pt --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task classification --size medium --init-checkpoint ckpt-kumo-medium-classification-stage1.pt --output ckpt-kumo-medium-classification-stage2.pt --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task classification --size medium --init-checkpoint ckpt-kumo-medium-classification-stage2.pt --output ckpt-kumo-medium-classification-stage3.pt --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small --precision bf16 --workers -1
```

### Large

```bash
python -m train.kumo.tabular.train --task classification --size large --output ckpt-kumo-large-classification-stage1.pt --max-steps 1000000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task classification --size large --init-checkpoint ckpt-kumo-large-classification-stage1.pt --output ckpt-kumo-large-classification-stage2.pt --max-steps 60000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task classification --size large --init-checkpoint ckpt-kumo-large-classification-stage2.pt --output ckpt-kumo-large-classification-stage3.pt --max-steps 18000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small --precision bf16 --workers -1
```

## Regression

### Small

```bash
python -m train.kumo.tabular.train --task regression --size small --output ckpt-kumo-small-regression-stage1.pt --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0 --precision fp16 --workers -1

python -m train.kumo.tabular.train --task regression --size small --init-checkpoint ckpt-kumo-small-regression-stage1.pt --output ckpt-kumo-small-regression-stage2.pt --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task regression --size small --init-checkpoint ckpt-kumo-small-regression-stage2.pt --output ckpt-kumo-small-regression-stage3.pt --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 64 --group-size 8 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small --precision bf16 --workers -1
```

### Medium

```bash
python -m train.kumo.tabular.train --task regression --size medium --output ckpt-kumo-medium-regression-stage1.pt --max-steps 500000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0 --precision fp16 --workers -1

python -m train.kumo.tabular.train --task regression --size medium --init-checkpoint ckpt-kumo-medium-regression-stage1.pt --output ckpt-kumo-medium-regression-stage2.pt --max-steps 40000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task regression --size medium --init-checkpoint ckpt-kumo-medium-regression-stage2.pt --output ckpt-kumo-medium-regression-stage3.pt --max-steps 12000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small --precision bf16 --workers -1
```

### Large

```bash
python -m train.kumo.tabular.train --task regression --size large --output ckpt-kumo-large-regression-stage1.pt --max-steps 1000000 --lr 3e-4 --min-rows 1024 --max-rows 1024 --min-train-size 0.3 --max-train-size 0.9 --global-batch-size 128 --group-size 2 --mem-preserve-threshold 0 --warmup-proportion 0.02 --lr-end-factor 0 --grad-clip 10 --seed 0 --precision fp16 --workers -1

python -m train.kumo.tabular.train --task regression --size large --init-checkpoint ckpt-kumo-large-regression-stage1.pt --output ckpt-kumo-large-regression-stage2.pt --max-steps 60000 --lr 4e-5 --min-rows 400 --max-rows 10240 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 2048 --warmup-proportion 0.01 --lr-end-factor 0.001 --grad-clip 10 --seed 0 --precision bf16 --workers -1

python -m train.kumo.tabular.train --task regression --size large --init-checkpoint ckpt-kumo-large-regression-stage2.pt --output ckpt-kumo-large-regression-stage3.pt --max-steps 18000 --lr 1e-5 --min-rows 400 --max-rows 60000 --min-train-size 0.79 --max-train-size 0.81 --global-batch-size 128 --group-size 1 --mem-preserve-threshold 512 --warmup-proportion 0.01 --lr-end-factor 0.01 --grad-clip 1 --seed 0 --replay-small --precision bf16 --workers -1
```

## S1 compilation

Pass `--compile` for S1 with a fixed sequence length. The training forward and backward use full-graph TorchInductor compilation. Column capacities are multiples of eight from 8 to 96, plus 100; context padding uses capacities of 577 and 921 rows for the default S1 recipe. Padding is applied on the GPU. Tensor masks preserve each dataset's actual context and column count, including context-only imputation and the reduced query heads in medium/large models. Only query rows contribute to the loss.

This bounds compilation to 26 column/context shapes without changing the sampled split. The lower context capacity scales with sequence length and is capped at the upper capacity, which follows the configured maximum train split. Model checkpoint keys stay the same, so compiled checkpoints can initialize eager S2/S3 training.

Set `TORCHINDUCTOR_CACHE_DIR` to a node-local directory to reuse compiled kernels between runs. The first forward/backward includes compilation; measure throughput after warmup. Leave `--compile` off for eager S2/S3.
