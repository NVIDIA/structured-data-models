# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    """KumoTabular training settings for one stage."""

    max_steps: int
    lr: float
    min_rows: int
    max_rows: int
    min_train_size: float
    max_train_size: float
    global_batch_size: int = 64
    group_size: int = 8
    mem_preserve_threshold: int = 0
    warmup_proportion: float = 0.02
    lr_end_factor: float = 0.0
    grad_clip: float = 10.0


CONFIGS = {
    "small": {
        1: TrainConfig(
            max_steps=500_000,
            lr=3e-4,
            min_rows=1024,
            max_rows=1024,
            min_train_size=0.3,
            max_train_size=0.9,
            global_batch_size=64,
            group_size=8,
        ),
        2: TrainConfig(
            max_steps=40_000,
            lr=4e-5,
            min_rows=400,
            max_rows=10_240,
            min_train_size=0.79,
            max_train_size=0.81,
            global_batch_size=64,
            group_size=8,
            mem_preserve_threshold=2048,
            warmup_proportion=0.01,
            lr_end_factor=0.001,
        ),
        3: TrainConfig(
            max_steps=12_000,
            lr=1e-5,
            min_rows=400,
            max_rows=60_000,
            min_train_size=0.79,
            max_train_size=0.81,
            global_batch_size=64,
            group_size=8,
            mem_preserve_threshold=512,
            warmup_proportion=0.01,
            lr_end_factor=0.01,
            grad_clip=1.0,
        ),
    },
    "medium": {
        1: TrainConfig(
            max_steps=500_000,
            lr=3e-4,
            min_rows=1024,
            max_rows=1024,
            min_train_size=0.3,
            max_train_size=0.9,
            global_batch_size=128,
            group_size=2,
        ),
        2: TrainConfig(
            max_steps=40_000,
            lr=4e-5,
            min_rows=400,
            max_rows=10_240,
            min_train_size=0.79,
            max_train_size=0.81,
            global_batch_size=128,
            group_size=1,
            mem_preserve_threshold=2048,
            warmup_proportion=0.01,
            lr_end_factor=0.001,
        ),
        3: TrainConfig(
            max_steps=12_000,
            lr=1e-5,
            min_rows=400,
            max_rows=60_000,
            min_train_size=0.79,
            max_train_size=0.81,
            global_batch_size=128,
            group_size=1,
            mem_preserve_threshold=512,
            warmup_proportion=0.01,
            lr_end_factor=0.01,
            grad_clip=1.0,
        ),
    },
    "large": {
        1: TrainConfig(
            max_steps=1_000_000,
            lr=3e-4,
            min_rows=1024,
            max_rows=1024,
            min_train_size=0.3,
            max_train_size=0.9,
            global_batch_size=128,
            group_size=2,
        ),
        2: TrainConfig(
            max_steps=60_000,
            lr=4e-5,
            min_rows=400,
            max_rows=10_240,
            min_train_size=0.79,
            max_train_size=0.81,
            global_batch_size=128,
            group_size=1,
            mem_preserve_threshold=2048,
            warmup_proportion=0.01,
            lr_end_factor=0.001,
        ),
        3: TrainConfig(
            max_steps=18_000,
            lr=1e-5,
            min_rows=400,
            max_rows=60_000,
            min_train_size=0.79,
            max_train_size=0.81,
            global_batch_size=128,
            group_size=1,
            mem_preserve_threshold=512,
            warmup_proportion=0.01,
            lr_end_factor=0.01,
            grad_clip=1.0,
        ),
    },
}
