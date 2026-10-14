# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train KumoTabular on random data."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import sdm
import sdm.processing as sp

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
parser.add_argument("--max-steps", type=int, default=20)
args = parser.parse_args()
if args.lr is None:
    args.lr = {1: 3e-4, 2: 4e-5, 3: 1e-5}[args.stage]
warmup_steps = round((0.02 if args.stage == 1 else 0.01) * args.max_steps)
lr_end_factor = {1: 0.0, 2: 0.001, 3: 0.01}[args.stage]


def lr_factor(step: int) -> float:
    """Return the stage's warmup and cosine learning-rate multiplier."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = min(
        1.0,
        (step - warmup_steps) / max(1, args.max_steps - warmup_steps),
    )
    return lr_end_factor + (1 - lr_end_factor) * 0.5 * (
        1 + math.cos(math.pi * progress)
    )


torch.manual_seed(0)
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
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
ckpt_path = Path(f"ckpt-kumo-{args.size}-{args.task}-stage{args.stage}.pt")

# Random targets exercise the loop; convergence is not expected.
for step in range(1, args.max_steps + 1):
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
    if args.task == "regression":
        target = sp.Standardize().fit(y_context)
        y_context = target.transform(y_context)
        y_query = target.transform(y_query)

    optimizer.zero_grad()
    out = model(
        x_context=x[:64],
        y_context=y_context,
        x_query=x[64:],
        recipe=recipe,
        num_estimators=1,
    )[0]
    if args.task == "classification":
        logits, labels = sdm.evaluation.to_class_indices(
            out, y_query, missing_score=-torch.inf
        )
        loss = F.cross_entropy(logits, labels)
    else:
        diff = y_query.numerical - out.numerical
        levels = torch.linspace(0.001, 0.999, 999, device=device)
        loss = torch.maximum(levels * diff, (levels - 1) * diff).mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    print(  # noqa: T201
        f"step={step}/{args.max_steps} loss={float(loss.detach()):.6f}"
    )

torch.save(
    {
        "model": model.state_dict(),
        "task": args.task,
        "size": args.size,
        "stage": args.stage,
    },
    ckpt_path,
)
