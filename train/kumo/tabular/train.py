# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train KumoTabular on synthetic prior data."""

import argparse
import math
import os
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from train.kumo.tabular.loader import sample_group

import sdm
import sdm.processing as sp
from sdm.nn import LogScale
from sdm.prior import RandomPrior

if not hasattr(torch.optim, "Muon"):
    raise RuntimeError("This training script requires PyTorch >= 2.9.")


class _TrainingModel(torch.nn.Module):
    def __init__(self, model: sdm.models.KumoTabular, task: str) -> None:
        super().__init__()
        self.model = model
        self.task = task

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        categorical_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.models[self.task].forward_train(
            x=x,
            y=y,
            categorical_mask=categorical_mask,
        )


def configure_optimizers(
    model: sdm.models.KumoTabular,
    lr: float,
    stage: int,
    max_steps: int,
) -> tuple[
    list[torch.optim.Optimizer], list[torch.optim.lr_scheduler.LambdaLR]
]:
    # Output heads use AdamW; Muon is not well-suited for small matrices.
    adamw = {
        id(parameter)
        for name, module in model.named_modules()
        if name.endswith((".y_lin", ".head"))
        for parameter in module.parameters()
    }
    # Log-scale modules use AdamW.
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
        torch.optim.Muon(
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
min_rows, max_rows, min_train_size, max_train_size = {
    1: (1024, 1024, 0.3, 0.9),
    2: (400, 10_240, 0.79, 0.81),
    3: (400, 60_000, 0.79, 0.81),
}[args.stage]
global_batch_size = 64 if args.size == "small" else 128
group_size = 8 if args.size == "small" else (2 if args.stage == 1 else 1)
mem_preserve_threshold = {1: 0, 2: 2048, 3: 512}[args.stage]

# Setup:
world_size = int(os.environ.get("WORLD_SIZE", 1))
rank = int(os.environ.get("RANK", 0))
local_rank = int(os.environ.get("LOCAL_RANK", 0))
if torch.cuda.is_available():
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
else:
    device = torch.device("cpu")
if world_size > 1:
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
try:
    if global_batch_size % (world_size * group_size):
        raise ValueError(
            "global_batch_size must be divisible by world_size * group_size"
        )
    batch_size = global_batch_size // world_size
    torch.manual_seed(args.seed + rank)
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
    optimizers, schedulers = configure_optimizers(
        model=model,
        lr=args.lr,
        stage=args.stage,
        max_steps=args.max_steps,
    )
    train_model = _TrainingModel(model=model, task=args.task)
    if world_size > 1:
        train_model = DDP(
            train_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
        )
    ckpt_path = Path(f"ckpt-kumo-{args.size}-{args.task}-stage{args.stage}.pt")
    prior = RandomPrior(
        task=args.task,
        num_numerical=4,
        num_categorical=0,
    )
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)

    # Training loop:
    for step in range(1, args.max_steps + 1):
        # All groups contributing to one update share the row count.
        low, high = min_rows, max_rows
        if args.stage == 3:
            probability = rng.random()
            if probability < 0.05:
                low = high = min(int(rng.integers(200, 1_000)), high)
            elif probability < 0.3:
                low, high = min(1_000, high), min(10_000, high)
        if low == high:
            num_rows = low
        else:
            num_rows = int(np.exp(rng.uniform(np.log(low), np.log(high))))

        microbatch_size = group_size
        if (
            mem_preserve_threshold > 0
            and num_rows >= 2 * mem_preserve_threshold
        ):
            microbatch_size = max(
                1, group_size * mem_preserve_threshold // num_rows
            )
            while group_size % microbatch_size:
                microbatch_size -= 1

        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        processed = 0
        for _ in range(batch_size // group_size):
            group = sample_group(
                prior=prior,
                num_rows=num_rows,
                group_size=group_size,
                min_train_size=min_train_size,
                max_train_size=max_train_size,
                rng=rng,
                generator=generator,
                device=device,
            )
            train_size = group.train_size
            for start in range(0, group_size, microbatch_size):
                samples = group.samples[start : start + microbatch_size]
                x = cast(sdm.TableTensor, torch.stack([x for x, _ in samples]))
                y = cast(sdm.TableTensor, torch.stack([y for _, y in samples]))
                y_context = y[..., :train_size, :]
                y_query = y[..., train_size:, :]

                features = sp.Standardize().fit(x[..., :train_size, :])
                x = features.transform(x)
                categorical_mask = torch.zeros(
                    x.size(-1), dtype=torch.bool, device=device
                )

                # Normalize each task using only its context statistics.
                if args.task == "regression":
                    target = sp.Standardize().fit(y_context)
                    y_context = target.transform(y_context)
                    y_query = target.transform(y_query)
                    context_target = y_context.numerical.squeeze(-1)
                else:
                    context_target = y_context.categorical.code.squeeze(-1)

                processed += len(samples)
                sync = (
                    train_model.no_sync()
                    if isinstance(train_model, DDP) and processed < batch_size
                    else nullcontext()
                )
                with sync:
                    out = train_model(
                        x=x.numerical,
                        y=context_target,
                        categorical_mask=categorical_mask,
                    )
                    if args.task == "classification":
                        loss = F.cross_entropy(
                            out.flatten(0, -2),
                            y_query.categorical.code.flatten(),
                        )
                    else:
                        diff = y_query.numerical - out
                        levels = torch.linspace(
                            0.001, 0.999, 999, device=device
                        )
                        loss = torch.maximum(
                            levels * diff, (levels - 1) * diff
                        ).mean()
                    weight = len(samples) / batch_size
                    (loss * weight).backward()
                loss_sum += loss.detach() * weight

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0 if args.stage == 3 else 10.0,
            error_if_nonfinite=True,
        )
        for optimizer in optimizers:
            optimizer.step()
        for scheduler in schedulers:
            scheduler.step()
        loss = loss_sum
        if world_size > 1:
            dist.all_reduce(loss)
            loss /= world_size
        if rank == 0:
            print(  # noqa: T201
                f"step={step}/{args.max_steps} loss={float(loss):.6f}"
            )

    if rank == 0:
        torch.save(
            {
                "model": model.state_dict(),
                "task": args.task,
                "size": args.size,
                "stage": args.stage,
            },
            ckpt_path,
        )
    if world_size > 1:
        dist.barrier()
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
