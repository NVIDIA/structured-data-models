# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train KumoTabular on synthetic prior data.

TODO: replace random data with prior-generated datasets once sdm_train.prior
is available in this repo.
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from train.optim import BatchedMuon

import sdm
import sdm.processing as sp
from sdm.nn import LogScale


def configure_optimizers(
    model: sdm.models.KumoTabular,
    lr: float,
    stage: int,
    max_steps: int,
) -> tuple[
    list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LambdaLR]
]:
    """Configure Kumo's optimizers and stage learning-rate schedulers.

    Args:
        model: Kumo model to optimize.
        lr: Learning rate shared by both optimizers.
        stage: Training stage, determining warmup and final learning rate.
        max_steps: Number of optimizer updates in this stage.
    """
    # Output heads use AdamW; Muon is not well-suited for small matrices.
    adamw = {
        id(parameter)
        for name, module in model.named_modules()
        if name.endswith((".y_lin", ".head"))
        for parameter in module.parameters()
    }
    # Log-scale parameters are excluded from both Muon and weight decay.
    scales = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, LogScale)
        for parameter in module.parameters()
    }
    # All other Linear weights go to Muon.
    muon_ids = (
        {
            id(module.weight)
            for module in model.modules()
            if isinstance(module, torch.nn.Linear)
        }
        - adamw
        - scales
    )
    muon, decay, no_decay = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in muon_ids:
            muon.append(parameter)
        elif id(parameter) in scales or (
            parameter.ndim >= 2
            and not name.endswith((".num_freq", ".cat_freq"))
        ):
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    optimizers: list[torch.optim.Optimizer] = [
        BatchedMuon(
            muon, lr=lr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"
        ),
        torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
            fused=next(model.parameters()).is_cuda,
        ),
    ]

    warmup_steps = round((0.02 if stage == 1 else 0.01) * max_steps)
    lr_end_factor = {1: 0.0, 2: 0.001, 3: 0.01}[stage]

    def lr_factor(step: int) -> float:
        """Return the stage's warmup and cosine learning-rate multiplier."""
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = min(
            1.0,
            (step - warmup_steps) / max(1, max_steps - warmup_steps),
        )
        return lr_end_factor + (1 - lr_end_factor) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
        for optimizer in optimizers
    ]
    return optimizers, schedulers


# --- Argument parsing ---
parser = argparse.ArgumentParser()
parser.add_argument(
    "--task",
    choices=("classification", "regression"),
    default="classification",
)
parser.add_argument(
    "--size", choices=("small", "medium", "large"), default="small"
)
parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=1)
parser.add_argument("--lr", type=float)
parser.add_argument(
    "--max-steps",
    type=int,
    help="Override the stage's update budget; use 20 for a smoke test",
)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
if args.lr is None:
    args.lr = {1: 3e-4, 2: 4e-5, 3: 1e-5}[args.stage]
if args.max_steps is None:
    args.max_steps = (
        {1: 1_000_000, 2: 60_000, 3: 18_000}
        if args.size == "large"
        else {1: 500_000, 2: 40_000, 3: 12_000}
    )[args.stage]

# --- Setup ---
torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = sdm.models.KumoTabular(
    task=args.task, size=args.size, pretrained=False, device=device
).train()
if args.stage > 1:
    checkpoint = torch.load(
        f"ckpt-kumo-{args.size}-{args.task}-stage{args.stage - 1}.pt",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model"])
recipe = sdm.Recipe(features=sp.Standardize())
optimizers, schedulers = configure_optimizers(
    model=model,
    lr=args.lr,
    stage=args.stage,
    max_steps=args.max_steps,
)
ckpt_path = Path(f"ckpt-kumo-{args.size}-{args.task}-stage{args.stage}.pt")

# --- Training loop ---
for step in range(1, args.max_steps + 1):
    # Sample batch:
    # TODO: replace with prior-generated datasets once sdm_train.prior is available.
    x = sdm.TableTensor.from_tensor(torch.randn(96, 4, device=device))
    if args.task == "classification":
        y = sdm.TableTensor(
            categorical=sdm.CategoricalTensor(
                code=torch.randint(2, (96, 1), device=device),
                categories=(torch.arange(2, device=device),),
            )
        )
    else:
        y = sdm.TableTensor.from_tensor(torch.randn(96, 1, device=device))

    y_context, y_query = y[:64], y[64:]

    # Normalize regression target to context statistics:
    if args.task == "regression":
        # TODO: replace with recipe if the other pr is merged
        # https://github.com/NVIDIA/structured-data-models/pull/1069
        target = sp.Standardize().fit(y_context)
        y_context = target.transform(y_context)
        y_query = target.transform(y_query)

    # Forward pass:
    for optimizer in optimizers:
        optimizer.zero_grad()
    out = model(
        x_context=x[:64],
        y_context=y_context,
        x_query=x[64:],
        recipe=recipe,
        num_estimators=1,
    )[0]

    # Loss:
    if args.task == "classification":
        logits, labels = sdm.evaluation.to_class_indices(
            out, y_query, missing_score=-torch.inf
        )
        loss = F.cross_entropy(logits, labels)
    else:
        diff = y_query.numerical - out.numerical
        levels = torch.linspace(0.001, 0.999, 999, device=device)
        loss = torch.maximum(levels * diff, (levels - 1) * diff).mean()

    # Backward pass:
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0 if args.stage == 3 else 10.0,
        error_if_nonfinite=True,
    )
    for optimizer in optimizers:
        optimizer.step()
    for scheduler in schedulers:
        scheduler.step()
    print(  # noqa: T201
        f"step={step}/{args.max_steps} loss={float(loss.detach()):.6f}"
    )

# --- Checkpoint ---
torch.save(
    {
        "model": model.state_dict(),
        "task": args.task,
        "size": args.size,
        "stage": args.stage,
    },
    ckpt_path,
)
