# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch.distributed as dist
from torch.distributed import ProcessGroup


class RowPartition:
    """A contiguous context-row partition over a caller-owned process group."""

    def __init__(self, group: ProcessGroup | None = None) -> None:
        parent = dist.group.WORLD if group is None else group
        assert parent is not None
        self.group = parent
        self.rank = dist.get_rank(parent)
        self.world_size = dist.get_world_size(parent)
        self.source = dist.get_process_group_ranks(parent)[0]

    def rows(self, length: int) -> tuple[int, int]:
        """Return this rank's context row interval."""
        return self.bounds(length, self.rank, self.world_size)

    @staticmethod
    def bounds(length: int, rank: int, parts: int) -> tuple[int, int]:
        """Contiguous balanced partition, preserving global sequence order."""
        return length * rank // parts, length * (rank + 1) // parts
