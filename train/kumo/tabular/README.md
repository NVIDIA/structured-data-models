# Kumo tabular training backbone

Train the existing small KumoTabular model from scratch on random synthetic tasks. Each task has two standard-normal numerical features, two categorical features with four uniformly sampled categories, and independent binary or standard-normal targets. Random targets exercise training; loss convergence is not expected.

## Run

From the checkout root, use the shared SDM environment and set `PYTHONPATH` to this worktree. No additional dependencies or pretrained checkpoints are needed.

```sh
PYTHONPATH="$PWD" /Users/mjurkovic/work/.venv-sdm/bin/python \
    -m train.kumo.tabular.train \
    --task classification --steps 20 --device cpu --output runs/random-cls

PYTHONPATH="$PWD" /Users/mjurkovic/work/.venv-sdm/bin/python \
    -m train.kumo.tabular.train \
    --task regression --steps 20 --device cpu --output runs/random-reg
```

Use `--device cuda` for a single GPU. Sampling remains on CPU, and accepted tables move to the model device. The output directory must be new.

The script exposes `--steps`, `--lr`, `--context-size`, `--query-size`, `--seed`, `--device`, and `--output`. Defaults are 20 updates, learning rate `1e-4`, 64 context rows, and 32 query rows. One task contributes one AdamW update. Initialization and the sampling stream are seeded separately with the configured seed.

## Data flow and objectives

1. `RandomPrior.sample()` returns unpadded feature and target `TableTensor`s with numerical/categorical semantic types and explicit category vocabularies.
1. `sample_batch()` slices context and query rows. It retries rejected draws and classification tasks with missing labels, fewer than two observed context classes, or query classes absent from context. Retries are bounded; other prior errors propagate.
1. The feature recipe converts category codes to numerical values and standardizes using context statistics. Target and output recipe pipelines are identity.
1. Classification uses raw logits and cross-entropy. Regression explicitly fits target normalization on context, transforms context and query targets, and computes pinball loss over 999 quantiles at levels `0.001` through `0.999`.
1. The generic `train_step()` zeros gradients, evaluates the supplied loss callable, backpropagates, and updates the supplied optimizer. Query targets are used only in the loss.

Public `KumoTabular.forward` runs with `num_estimators=1`; the objective removes the single estimator axis. Cached `fit/predict` and the model's default inference recipe are not used for training.

## Saved model

`model.pt` contains model weights, construction arguments, completed step count, and run settings. It is a model artifact; optimizer recovery is not implemented.

```python
import torch
import sdm

checkpoint = torch.load(
    "runs/random-cls/model.pt", map_location="cpu", weights_only=True
)
model = sdm.models.KumoTabular(**checkpoint["model_kwargs"])
model.load_state_dict(checkpoint["model"])
```

## Extension boundaries

- Prior development belongs in `sdm/prior/`. Implement `Prior.sample(num_rows, *, generator, device)` and return `(x, y)` or `None` for an expected rejected draw. Generation owns schema and target semantics; it does not know the training split or model.
- Sampling and context/query splitting live in `train/data.py`. The training code consumes semantic tables rather than prior internals. Worker streaming and richer acceptance policies can be added here.
- The optimizer step in `train/engine.py` accepts any PyTorch model and batch type through a loss callable. Accumulation and distributed execution can extend this boundary.
- Kumo preprocessing and objectives live in `objective.py`; construction, logging, and saving live in `train.py`. Replacing the random prior changes construction, while richer categorical values or missingness may require an explicit recipe change.

The backbone uses SDM's existing label embeddings. It does not claim parity with SCM's biased one-hot training parameterization. SCM generation, Muon, staged training, mixed precision, padding, compilation, and distributed training are follow-up work.
