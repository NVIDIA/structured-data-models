# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import sdm
import sdm.processing as sp


def main(argv: list[str] | None = None) -> None:
    """Train a small KumoTabular model from scratch on random data.

    Args:
        argv: Command-line arguments, or ``None`` for process arguments.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        default="classification",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = sdm.models.KumoTabular(
        task=args.task, size="small", pretrained=False, device=device
    ).train()
    recipe = sdm.Recipe(features=sp.Standardize())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Random targets exercise the loop; convergence is not expected.
    for step in range(1, 21):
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
        print(f"step={step}/20 loss={float(loss.detach()):.6f}")  # noqa: T201

    torch.save(
        {"model": model.state_dict(), "task": args.task},
        args.output / "model.pt",
    )


if __name__ == "__main__":
    main()
