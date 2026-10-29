# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train KumoTabular on synthetic prior data."""

import argparse
import math
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from train.kumo.tabular.loader import PriorDataset
from train.kumo.tabular.prior import make_prior

from sdm import Task
from sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular
from sdm.nn import LogScale

if not hasattr(torch.optim, "Muon"):
    raise RuntimeError("This training script requires PyTorch >= 2.9.")


def configure_optimizers(
    model: _KumoTabular,
    args: argparse.Namespace,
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
            muon,
            lr=args.lr,
            weight_decay=0.01,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=args.lr,
            fused=next(model.parameters()).is_cuda,
        ),
    ]

    warmup_steps = round(args.warmup_proportion * args.max_steps)

    def lr_factor(step: int) -> float:
        """Return the warmup and cosine learning-rate multiplier."""
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = min(
            1.0,
            (step - warmup_steps) / max(1, args.max_steps - warmup_steps),
        )
        return args.lr_end_factor + (1 - args.lr_end_factor) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
        for optimizer in optimizers
    ]
    return optimizers, schedulers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        type=Task,
        choices=(Task.classification, Task.regression),
        default=Task.classification,
    )
    parser.add_argument(
        "--size", choices=("small", "medium", "large"), default="small"
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize model weights; optimizer and schedule start fresh",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model.pt"),
        help="Final checkpoint path",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Number of optimizer updates; use 20 for a smoke test",
    )
    parser.add_argument("--min-rows", type=int, default=1024)
    parser.add_argument("--max-rows", type=int, default=1024)
    parser.add_argument("--min-train-size", type=float, default=0.3)
    parser.add_argument("--max-train-size", type=float, default=0.9)
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument(
        "--keep-trivial-prob",
        type=float,
        default=0.5,
        help="Probability of allowing trivial datasets through quality checks",
    )
    parser.add_argument(
        "--mem-preserve-threshold",
        type=int,
        default=0,
        help="Row-count heuristic for shrinking microbatches; 0 disables it",
    )
    parser.add_argument("--warmup-proportion", type=float, default=0.02)
    parser.add_argument("--lr-end-factor", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--replay-small",
        action="store_true",
        help="Mix shorter datasets into long-context training",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Sampling workers per rank; 0 inline, -1 uses allocated CPUs",
    )
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument(
        "--precision", choices=("fp32", "fp16", "bf16"), default="fp32"
    )
    args = parser.parse_args()

    # Setup:
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    workers = args.workers
    if workers < 0:
        cpus = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        workers = max(1, cpus // int(os.environ.get("LOCAL_WORLD_SIZE", 1)))
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    # Training:
    try:
        if args.global_batch_size % (world_size * args.group_size):
            raise ValueError(
                "global_batch_size must be divisible by "
                "world_size * group_size"
            )
        batch_size = args.global_batch_size // world_size
        group_size = args.group_size
        if world_size > 1:
            counts = [None] * world_size
            dist.all_gather_object(counts, workers)
            if len(set(counts)) != 1:
                raise ValueError("Use equal worker counts on all ranks")
        torch.manual_seed(args.seed + rank)
        model = _KumoTabular(
            num_classes=10 if args.task == Task.classification else 0,
            num_quantiles=999,
            device=device,
            **MODEL_KWARGS[args.size],
        ).train()
        if args.init_checkpoint is not None:
            checkpoint = torch.load(
                args.init_checkpoint,
                map_location=device,
                weights_only=True,
            )
            model.load_state_dict(checkpoint["model"])
        optimizers, schedulers = configure_optimizers(
            model=model,
            args=args,
        )
        # Select the training entry point before DDP wraps the module call.
        model.forward = model.forward_train  # ty: ignore[invalid-assignment]
        train_model = (
            DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
            )
            if world_size > 1
            else model
        )
        prior = make_prior(args.task)
        batches = iter(
            DataLoader(
                PriorDataset(
                    prior=prior,
                    batch_size=batch_size,
                    group_size=group_size,
                    min_rows=args.min_rows,
                    max_rows=args.max_rows,
                    min_train_size=args.min_train_size,
                    max_train_size=args.max_train_size,
                    replay_small=args.replay_small,
                    seed=args.seed,
                    rank=rank,
                    world_size=world_size,
                    keep_trivial_prob=args.keep_trivial_prob,
                ),
                batch_size=None,
                num_workers=workers,
                prefetch_factor=args.prefetch if workers else None,
                pin_memory=bool(workers and device.type == "cuda"),
                multiprocessing_context="spawn" if workers else None,
            )
        )
        dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[args.precision]
        scaler = torch.amp.GradScaler(
            device.type, enabled=args.precision == "fp16"
        )

        # Training loop:
        step = skipped = consecutive_skips = 0
        while step < args.max_steps:
            groups = next(batches)
            num_rows = groups[0].x.size(1)

            # Shrink microbatches for large datasets; gradients accumulate.
            microbatch_size = group_size
            if (
                args.mem_preserve_threshold > 0
                and num_rows >= 2 * args.mem_preserve_threshold
            ):
                microbatch_size = max(
                    1, group_size * args.mem_preserve_threshold // num_rows
                )
                # Keep equally sized microbatches within each sampling group.
                while group_size % microbatch_size:
                    microbatch_size -= 1

            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            processed = 0
            # Accumulate all groups before a single optimizer step.
            for group in groups:
                train_size = group.train_size
                for start in range(0, group_size, microbatch_size):
                    batch = slice(start, start + microbatch_size)
                    x = group.x[batch].to(device, non_blocking=True)
                    y = group.y[batch].to(device, non_blocking=True)
                    y_context, y_query = y[:, :train_size], y[:, train_size:]
                    processed += x.size(0)
                    # Suppress gradient sync until the final microbatch.
                    sync = (
                        train_model.no_sync()
                        if isinstance(train_model, DDP)
                        and processed < batch_size
                        else nullcontext()
                    )
                    with sync:
                        with torch.autocast(
                            device_type=device.type,
                            dtype=dtype,
                            enabled=args.precision != "fp32",
                        ):
                            out = train_model(
                                x=x,
                                y=y_context,
                                categorical_mask=group.categorical_mask[
                                    batch
                                ].to(device, non_blocking=True),
                                num_columns=group.num_columns[batch].to(
                                    device, non_blocking=True
                                ),
                            )
                        # Compute the loss in FP32, outside autocast.
                        out = out.float()
                        if args.task == Task.classification:
                            loss = F.cross_entropy(
                                out.flatten(0, -2),
                                y_query.flatten(),
                            )
                        else:
                            diff = y_query.unsqueeze(-1) - out
                            levels = torch.linspace(
                                0.001, 0.999, 999, device=device
                            )
                            loss = torch.maximum(
                                levels * diff, (levels - 1) * diff
                            ).mean()
                        # Equal dataset weights; backward frees this graph.
                        weight = x.size(0) / batch_size
                        scaler.scale(loss * weight).backward()
                    loss_sum += loss.detach() * weight

            # Keep one scale for all microbatches; unscale before clipping.
            for optimizer in optimizers:
                scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.grad_clip,
            )
            # Muon and AdamW must either both update or both skip.
            if not norm.isfinite():
                scaler.update()
                skipped += 1
                consecutive_skips += 1
                if consecutive_skips >= 100:
                    raise FloatingPointError(
                        "100 consecutive nonfinite updates"
                    )
                continue
            for optimizer in optimizers:
                scaler.step(optimizer)
            scaler.update()
            for scheduler in schedulers:
                scheduler.step()
            step += 1
            consecutive_skips = 0
            loss = loss_sum
            if world_size > 1:
                dist.all_reduce(loss)
                loss /= world_size
            if rank == 0:
                print(  # noqa: T201
                    f"step={step}/{args.max_steps} loss={float(loss):.6f} "
                    f"skipped={skipped}"
                )

        if rank == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "task": args.task.value,
                    "size": args.size,
                    "precision": args.precision,
                },
                args.output,
            )
        if world_size > 1:
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
