# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NanoTabICL
==========

Build a small tabular foundation model from scratch with SDM and PyTorch.
Use 64 labeled rows to predict class logits for 64 unlabeled rows in a
single forward pass.

This classifier uses the `sdm.nn`_ building blocks to implement a simplified
version of `TabICLv2 <https://arxiv.org/abs/2602.11139>`_. It runs on CPU
or CUDA with synthetic data and randomly initialized weights.

`TabICL <https://arxiv.org/abs/2502.05564>`_ introduced the
**Compress-then-ICL** approach. Compressing each row into a single vector
lets the `in-context learning (ICL)`_ stage attend over rows instead of
individual cells. `TabPFN-3 <https://arxiv.org/abs/2605.13986>`_,
`TabFM <https://arxiv.org/abs/2609.37959>`_ and
`KumoTabular <https://arxiv.org/abs/2611.23001>`_ also use this approach.

.. image:: /images/nanotabicl_light.svg
   :alt: Column and row attention compress the table before ICL and prediction.
   :width: 100%

1. **Row-wise compression** maps each row to a fixed-size embedding.
2. **In-context learning** updates each row using the labeled context.
3. **The prediction head** maps each query embedding to class logits.

.. _sdm.nn: https://nvidia.github.io/structured-data-models/api/nn.html
.. _in-context learning (ICL): https://nvidia.github.io/structured-data-models/icl.html
"""

# sphinx_gallery_thumbnail_path = "images/nanotabicl_light.svg"

import torch
from torch import Tensor

import sdm

# %%
# Row-wise Compression
# --------------------
#
# First, each cell gathers information from the context rows in its column.
# Then attention across the columns combines the cells into a row embedding.
# We omit the leading batch dimension throughout this tutorial.
#
# Column-wise Attention
# ~~~~~~~~~~~~~~~~~~~~~
#
# Full self-attention within a column would compare every pair of rows.
# Instead, we use induced attention from the
# `Set Transformer <https://arxiv.org/abs/1810.00825>`_. A fixed number of
# learned inducing points summarize the labeled context. Every cell in the
# column can attend to that summary. Keeping query rows out of the summary
# makes their predictions independent and lets us reuse the context.
#
# Each `sdm.nn.InducedTransformerBlock`_ contains two
# `sdm.nn.TransformerBlock`_ modules. The ``inducing_block`` updates the
# inducing points from context cells. The ``output_block`` updates the cells
# from those inducing points. Both use the same multilayer perceptron (MLP)
# architecture after attention.
#
# .. _sdm.nn.InducedTransformerBlock: https://nvidia.github.io/structured-data-models/api/generated/sdm.nn.InducedTransformerBlock.html
# .. _sdm.nn.TransformerBlock: https://nvidia.github.io/structured-data-models/api/generated/sdm.nn.TransformerBlock.html


def MLP(in_channels: int, out_channels: int) -> torch.nn.Sequential:
    """Build a feed-forward network that normalizes its input first."""
    return torch.nn.Sequential(
        torch.nn.LayerNorm(in_channels),
        torch.nn.Linear(in_channels, 2 * in_channels),
        torch.nn.GELU(),
        torch.nn.Linear(2 * in_channels, out_channels),
    )


# %%
# Each cell of a table with ``R`` rows and ``C`` columns has an embedding of
# width ``D``. The first ``y.size(0)`` rows are the context. We add a learned
# embedding of each context label to every cell in that row so the model can
# identify relevant features for the task. This example supports ten classes.
#
# In each Transformer, ``channels`` sets the embedding width and
# ``num_heads`` sets the number of attention heads. The column and row
# Transformers use width ``D``. The ICL Transformer uses width ``4 * D``.
#
# We stack three induced attention layers, each with 128 inducing points.
# Following TabICLv2, we apply `LayerNorm`_ before attention and before the
# feed-forward network. When the inducing points attend to the context,
# `sdm.nn.QASSMax`_ scales their queries based on the number of context rows.
#
# .. _LayerNorm: https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
# .. _sdm.nn.QASSMax: https://nvidia.github.io/structured-data-models/api/generated/sdm.nn.QASSMax.html


class ColumnTransformer(torch.nn.Module):
    """Apply induced attention to each column independently."""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.class_emb = torch.nn.Embedding(10, channels)
        self.blocks = torch.nn.ModuleList(
            [
                sdm.nn.InducedTransformerBlock(
                    channels=channels,
                    num_inducing_points=128,
                    inducing_block=sdm.nn.TransformerBlock(
                        channels=channels,
                        num_query_heads=num_heads,
                        query_norm=torch.nn.LayerNorm(channels),
                        key_value_norm=torch.nn.LayerNorm(channels),
                        mlp=MLP(channels, channels),
                        query_scaling=sdm.nn.QASSMax(
                            channels=channels // num_heads,
                            num_heads=num_heads,
                        ),
                    ),
                    output_block=sdm.nn.TransformerBlock(
                        channels=channels,
                        num_query_heads=num_heads,
                        query_norm=torch.nn.LayerNorm(channels),
                        key_value_norm=torch.nn.LayerNorm(channels),
                        mlp=MLP(channels, channels),
                    ),
                )
                for _ in range(3)
            ]
        )

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """Update all cells using only the labeled rows as context."""
        n = y.size(0)
        context = x[:n] + self.class_emb(y)[:, None, :]
        x = torch.cat([context, x[n:]], dim=0)  # [R, C, D]
        x = x.transpose(0, 1)  # [C, R, D]
        for block in self.blocks:
            x = block(query=x, key_value=x[:, :n])
        return x.transpose(0, 1)  # [R, C, D]


# %%
# Row-wise Attention
# ~~~~~~~~~~~~~~~~~~
#
# Now apply full self-attention across the cells of each row. Tables
# typically have fewer columns than rows, which makes this affordable.
# `sdm.nn.RotaryEmbedding`_ (RoPE) encodes column positions so attention
# can distinguish features with similar cell embeddings.
#
# We prepend four learnable ``[CLS]`` tokens to each row and initialize them
# from a truncated normal distribution. After three attention layers, we
# concatenate the four output tokens. This gives each row a fixed width of
# ``4 * D`` regardless of the number of columns, with more capacity than a
# single token.
#
# .. _sdm.nn.RotaryEmbedding: https://nvidia.github.io/structured-data-models/api/generated/sdm.nn.RotaryEmbedding.html


class RowTransformer(torch.nn.Module):
    """Compress cells into four tokens per row using multi-head attention."""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.cls_tokens = torch.nn.Parameter(torch.empty(4, channels))
        torch.nn.init.trunc_normal_(self.cls_tokens, std=0.02)

        rope = sdm.nn.RotaryEmbedding(
            channels=channels // num_heads,
            layout="split_half",
        )
        self.blocks = torch.nn.ModuleList(
            [
                sdm.nn.TransformerBlock(
                    channels=channels,
                    num_query_heads=num_heads,
                    query_norm=torch.nn.LayerNorm(channels),
                    key_value_norm=torch.nn.LayerNorm(channels),
                    query_transform=rope,
                    key_transform=rope,
                    mlp=MLP(channels, channels),
                )
                for _ in range(3)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return one embedding per row."""
        cls = self.cls_tokens.expand(x.size(0), -1, -1)  # [R, 4, D]
        x = torch.cat([cls, x], dim=1)  # [R, 4 + C, D]
        for block in self.blocks:
            x = block(x)
        return x[:, :4].flatten(1)  # [R, 4 * D]


# %%
# In-Context Learning
# -------------------
#
# Each row is now a single token. We add the label embeddings again, this
# time to the compressed context rows. Each of the 12 Transformer blocks
# uses every row as a query, but only context rows as keys and values.
#
# This lets context rows attend to one another without seeing any query
# rows. Each query can use the entire context without seeing the other
# queries. Only the query embeddings go to the prediction head.


class ICLTransformer(torch.nn.Module):
    """Run in-context learning over the compressed rows."""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.class_emb = torch.nn.Embedding(10, channels)
        self.blocks = torch.nn.ModuleList(
            [
                sdm.nn.TransformerBlock(
                    channels=channels,
                    num_query_heads=num_heads,
                    query_norm=torch.nn.LayerNorm(channels),
                    key_value_norm=torch.nn.LayerNorm(channels),
                    query_scaling=sdm.nn.QASSMax(
                        channels=channels // num_heads,
                        num_heads=num_heads,
                    ),
                    mlp=MLP(channels, channels),
                )
                for _ in range(12)
            ]
        )

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """Return the updated query rows."""
        n = y.size(0)
        context = x[:n] + self.class_emb(y)
        x = torch.cat([context, x[n:]], dim=0)
        for block in self.blocks:
            x = block(query=x, key_value=x[:n])
        return x[n:]  # [R_query, 4 * D]


# %%
# Putting It All Together
# -----------------------
#
# Embed each numerical feature value in 128 dimensions. The column and row
# Transformers compress each row to 512 dimensions. After in-context
# learning, the MLP head maps each query row to ten class logits.


class NanoTabICL(torch.nn.Module):
    """Classify query rows given a table and labels for its first rows."""

    def __init__(self) -> None:
        super().__init__()
        self.cell_emb = torch.nn.Linear(1, 128)
        self.column_transformer = ColumnTransformer(128, num_heads=8)
        self.row_transformer = RowTransformer(128, num_heads=8)
        self.icl_transformer = ICLTransformer(4 * 128, num_heads=8)
        self.head = MLP(4 * 128, 10)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """Map numerical features and context labels to query logits."""
        x = self.cell_emb(x.unsqueeze(-1))  # [R, C, D]
        x = self.column_transformer(x, y)  # [R, C, D]
        x = self.row_transformer(x)  # [R, 4 * D]
        x = self.icl_transformer(x, y)  # [R_query, 4 * D]
        return self.head(x)  # [R_query, 10]


# %%
# Run a forward pass
# ~~~~~~~~~~~~~~~~~~
#
# Create a floating-point feature table ``x`` with 128 rows and 32 columns.
# Supply integer labels ``y`` for the first 64 rows only. For real data,
# encode categories, handle missing values and scale features first.
# Fit any learned preprocessing on the context rows alone.
#
# The result should have shape ``[64, 10]``, one score per query row and
# class. The model is untrained, so this checks the data flow and shapes
# without measuring classification accuracy.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(128, 32, device=device)
y = torch.randint(0, 10, (64,), device=device)

model = NanoTabICL().to(device).eval()
with torch.inference_mode():
    out = model(x, y)
print(out.shape)
