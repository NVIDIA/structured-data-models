# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import torch

import sdm
import sdm.processing as sp
from sdm.prior import RandomPrior
from train.data import sample_batch
from train.engine import train_step
from train.kumo.tabular.objective import loss


def main(argv: list[str] | None = None) -> None:
    """Train KumoTabular on random synthetic tasks.

    Args:
        argv: Command-line arguments, or ``None`` to read process arguments.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        default="classification",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--context-size", type=int, default=64)
    parser.add_argument("--query-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")

    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    device = torch.device(args.device)
    prior = RandomPrior(task=args.task)
    model_kwargs: dict[str, Any] = {
        "task": args.task,
        "size": "small",
        "pretrained": False,
    }
    model = sdm.models.KumoTabular(**model_kwargs, device=device).train()
    recipe = sdm.Recipe(features=[sp.ToNumerical(), sp.Standardize()])
    loss_fn = partial(loss, recipe=recipe)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        batch = sample_batch(
            prior=prior,
            context_size=args.context_size,
            query_size=args.query_size,
            generator=generator,
        ).to(device=device)
        value = train_step(model, batch, loss_fn, optimizer)
        print(f"step={step}/{args.steps} loss={value.item():.6f}")

    torch.save(
        obj={
            "model": model.state_dict(),
            "model_kwargs": model_kwargs,
            "step": args.steps,
            "config": {**vars(args), "output": str(args.output)},
        },
        f=args.output / "model.pt",
    )


if __name__ == "__main__":
    main()
