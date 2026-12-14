# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remove one integrated eager optimization at a time."""

import argparse
import contextlib
import functools
import json
from pathlib import Path
from unittest.mock import patch

import torch

from benchmark.tabular.tabiclv2.runtime import make_data, measure
from sdm._kernels import eager_transformer
from sdm.models import TabICLv2
from sdm.models.tabiclv2.block import TabICLv2TransformerBlock
from sdm.nn import TransformerBlock
from sdm.nn.scaling import _ScalarMLP


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = []
    torch.set_num_threads(4)
    core = TabICLv2(task="classification", device="cuda").models[
        "classification"
    ]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for n, c in (
            (128, 16),
            (512, 16),
            (2048, 64),
            (2048, 256),
            (8192, 64),
        ):
            _, x, y = make_data(n, c, "numerical", 0, 3)
            y = y[:, : n * 3 // 4]
            fn = functools.partial(core, x, y, num_classes=10)
            for name in (
                "full",
                "no-qkv",
                "no-post",
                "no-qass",
                "no-short",
                "no-private",
            ):
                with contextlib.ExitStack() as stack:
                    if name in ("no-qkv", "no-post", "no-short"):
                        attr = {
                            "no-qkv": "norm_qkv_rope",
                            "no-post": "project_add_norm",
                            "no-short": "short_attention",
                        }[name]
                        stack.enter_context(
                            patch.object(
                                eager_transformer, attr, lambda *a, **kw: None
                            )
                        )
                    if name == "no-qass":
                        stack.enter_context(
                            patch.object(
                                _ScalarMLP, "_weights", lambda *args: None
                            )
                        )
                    if name == "no-private":
                        stack.enter_context(
                            patch.object(
                                TabICLv2TransformerBlock,
                                "_forward",
                                TransformerBlock._forward,
                            )
                        )
                    torch.clear_autocast_cache()
                    row = {
                        "rows": n,
                        "columns": c,
                        "variant": name,
                        **measure(fn, args.repeats),
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
