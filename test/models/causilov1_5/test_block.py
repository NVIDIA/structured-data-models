# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import Tensor

from sdm.models.causilov1_5.block import (
    BoundedQASSMax,
    CausiloV1_5TransformerBlock,
)
from sdm.nn import InducedTransformerBlock
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference script.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


@withCUDA
def test_bounded_qassmax(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.layers.scaling.QueryScale`.
    module = BoundedQASSMax(channels=4, num_heads=3, device=device)
    _fill_parameters(
        module,
        {
            "scale.0.weight": (0.1, 0.5),
            "scale.0.bias": (0.2, 0.3),
            "scale.2.weight": (0.3, 0.075),
            "scale.2.bias": (0.4, 0.2),
            "gate.0.weight": (0.5, 0.4),
            "gate.0.bias": (0.6, 0.2),
            "gate.2.weight": (0.7, 0.08),
            "gate.2.bias": (0.8, 0.1),
        },
    )
    # Leading axes only broadcast: two positions, three heads, four channels.
    query = _distinct_values(2, 3, 4, offset=0.9).to(device)

    out = module(query, key_len=7)

    expected = torch.tensor(
        [
            [
                [4.5803366, 2.0881341, 0.25172228, 0.45410177],
                [3.3950958, 1.3418036, 0.0076641981, -0.10535666],
                [-1.7561831, -3.8649914, -0.51376885, -0.1979149],
            ],
            [
                [-4.3144436, -1.1227591, -0.056403067, 0.090595312],
                [2.6415482, 2.9467838, 0.32449958, 0.28472206],
                [2.4385812, 2.691726, 0.18613411, 0.003353178],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))


def _transformer_block(
    query_scaling: bool,
    mlp: bool,
    device: torch.device,
    shift: float = 0.0,
) -> CausiloV1_5TransformerBlock:
    # Six channels in two heads; weights as in the upstream reference, with
    # every offset moved by `shift`.
    module = CausiloV1_5TransformerBlock(
        channels=6,
        num_heads=2,
        query_scaling=BoundedQASSMax(channels=3, num_heads=2)
        if query_scaling
        else None,
        mlp=mlp,
        device=device,
    )
    spec = {
        "attn.qkv_lin.weight": (1.0, 0.5),
        "attn.qkv_lin.bias": (1.1, 0.1),
        "attn.out_lin.weight": (1.2, 0.4),
        "attn.out_lin.bias": (1.3, 0.1),
        "query_norm.weight": (1.4, 1.0),
    }
    if query_scaling:
        spec |= {
            "attn.query_scaling.scale.0.weight": (1.5, 0.5),
            "attn.query_scaling.scale.0.bias": (1.6, 0.3),
            "attn.query_scaling.scale.2.weight": (1.7, 0.05),
            "attn.query_scaling.scale.2.bias": (1.8, 0.1),
            "attn.query_scaling.gate.0.weight": (1.9, 0.4),
            "attn.query_scaling.gate.0.bias": (2.0, 0.2),
            "attn.query_scaling.gate.2.weight": (2.1, 0.05),
            "attn.query_scaling.gate.2.bias": (2.2, 0.05),
        }
    if mlp:
        spec |= {
            "mlp.1.up_lin.weight": (2.3, 0.4),
            "mlp.1.up_lin.bias": (2.4, 0.1),
            "mlp.1.gate_lin.weight": (2.5, 0.4),
            "mlp.1.gate_lin.bias": (2.6, 0.1),
            "mlp.1.down_lin.weight": (2.7, 0.3),
            "mlp.1.down_lin.bias": (2.8, 0.1),
            "mlp.0.weight": (2.9, 1.0),
        }
    spec = {
        name: (offset + shift, scale) for name, (offset, scale) in spec.items()
    }
    _fill_parameters(module, spec)
    return module.to(device)


@withCUDA
def test_transformer_block_context_rows(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.layers.attention.AttentionLayer` with
    # `scale_query=True` and `context_rows=4`.
    module = _transformer_block(query_scaling=True, mlp=True, device=device)
    rows = _distinct_values(5, 6, offset=3.1, scale=1.5).to(device)

    out = module(rows, key_value=rows[:4])

    expected = torch.tensor(
        [
            [
                -0.24981371,
                -0.13374844,
                -0.6515137,
                -1.5890114,
                -1.7643255,
                -1.162674,
            ],
            [
                -1.3598704,
                -0.54984802,
                -0.16793835,
                0.066174626,
                0.57028115,
                1.2721798,
            ],
            [
                1.1646962,
                1.3577013,
                2.1191099,
                0.56664306,
                0.31638667,
                0.61499786,
            ],
            [
                -0.76806939,
                -0.61290324,
                -1.0474809,
                -1.7555416,
                -1.6905546,
                -0.96082115,
            ],
            [
                -1.6021458,
                -0.10536899,
                1.1751511,
                -0.051990211,
                0.82968581,
                2.2598205,
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))


@withCUDA
def test_transformer_block_without_query_scaling(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.layers.attention.AttentionLayer` with
    # `scale_query=False` and a separate context.
    module = _transformer_block(query_scaling=False, mlp=True, device=device)
    rows = _distinct_values(5, 6, offset=3.1, scale=1.5).to(device)
    context = _distinct_values(4, 6, offset=4.2, scale=1.5).to(device)

    out = module(rows, key_value=context)

    expected = torch.tensor(
        [
            [
                -0.17352685,
                -0.060472459,
                -0.82532346,
                -1.459594,
                -1.7340558,
                -1.3281918,
            ],
            [
                -1.294415,
                -0.50919849,
                -0.28470221,
                0.16441351,
                0.57165563,
                1.1727452,
            ],
            [
                1.3101652,
                1.5067348,
                1.7898271,
                0.80029553,
                0.37508944,
                0.31939965,
            ],
            [
                -0.70081431,
                -0.5352385,
                -1.2140884,
                -1.6330745,
                -1.665868,
                -1.1151342,
            ],
            [
                -1.5169716,
                -0.12111697,
                1.1175622,
                0.054702163,
                0.73826021,
                2.2531257,
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))


@withCUDA
def test_transformer_block_without_mlp(device: torch.device) -> None:
    # Reference: the attention step of `causilo.v1_5.nn.row.RowLayer`,
    # `rows + attention(norm(rows), norm(context))`.
    module = _transformer_block(query_scaling=True, mlp=False, device=device)
    rows = _distinct_values(5, 6, offset=3.1, scale=1.5).to(device)
    context = _distinct_values(4, 6, offset=4.2, scale=1.5).to(device)

    out = module(rows, key_value=context)

    expected = torch.tensor(
        [
            [
                0.33031669,
                -0.22116968,
                -1.2441308,
                -0.96502352,
                -1.4246346,
                -1.7739989,
            ],
            [
                -0.98905909,
                -0.57809824,
                -0.58346575,
                0.53722101,
                0.81373388,
                0.86580652,
            ],
            [
                1.4571173,
                1.4824781,
                1.6596825,
                0.983482,
                0.58193523,
                0.23737392,
            ],
            [
                -0.22693175,
                -0.70971298,
                -1.5977166,
                -1.140283,
                -1.3925521,
                -1.5408312,
            ],
            [
                -0.88569081,
                -0.29093668,
                0.55348647,
                0.60141718,
                1.2301233,
                1.6132811,
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))


@withCUDA
def test_column_layer(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.column.ColumnLayer` with `context_rows=4`.
    module = InducedTransformerBlock(
        channels=6,
        num_inducing_points=7,
        inducing_block=_transformer_block(
            query_scaling=True,
            mlp=True,
            device=device,
        ),
        output_block=_transformer_block(
            query_scaling=False,
            mlp=True,
            device=device,
            shift=3.0,
        ),
        device=device,
    )
    with torch.no_grad():
        module.inducing_points.copy_(_distinct_values(7, 6, offset=6.5))
    rows = _distinct_values(5, 6, offset=3.1, scale=1.5).to(device)

    out = module(rows, key_value=rows[:4])

    expected = torch.tensor(
        [
            [
                0.41548607,
                -1.1323143,
                -1.0871005,
                -1.0054302,
                -1.4338946,
                -1.6401134,
            ],
            [
                -1.1334887,
                -1.1087824,
                -0.48770621,
                0.29579812,
                0.88295633,
                1.1219684,
            ],
            [
                1.4225208,
                1.3927797,
                1.1354274,
                1.1435617,
                0.71275103,
                -0.036007393,
            ],
            [
                -0.26512104,
                -1.5364625,
                -1.3661134,
                -1.2973293,
                -1.4197779,
                -1.2810807,
            ],
            [
                -0.14627486,
                -0.46754742,
                -0.71813059,
                1.3653357,
                1.66471,
                0.60132092,
            ],
        ]
    )
    torch.testing.assert_close(out, expected.to(device))

    # Keys and values recorded from the context reproduce the query rows.
    with torch.no_grad():
        _, key_value = module(
            rows[:4],
            key_value=rows[:4],
            return_key_value=True,
        )
        replayed = module(rows[4:], key_value=key_value)
    torch.testing.assert_close(replayed, out[4:])


@withCUDA
def test_transformer_block_chunks(device: torch.device) -> None:
    # Chunks of the leading axes give the same rows as a single pass.
    module = _transformer_block(query_scaling=True, mlp=True, device=device)
    rows = _distinct_values(3, 5, 6, offset=3.1, scale=1.5).to(device)

    with torch.no_grad():
        expected = module(rows, key_value=rows[..., :4, :])
        out = module(rows, key_value=rows[..., :4, :], batch_size_limit=1)

    torch.testing.assert_close(out, expected)


@withCUDA
def test_column_layer_chunks(device: torch.device) -> None:
    # Chunks of the columns give the same rows and recorded keys and values.
    module = InducedTransformerBlock(
        channels=6,
        num_inducing_points=7,
        inducing_block=_transformer_block(
            query_scaling=True,
            mlp=True,
            device=device,
        ),
        output_block=_transformer_block(
            query_scaling=False,
            mlp=True,
            device=device,
            shift=3.0,
        ),
        device=device,
    )
    columns = _distinct_values(3, 5, 6, offset=3.1, scale=1.5).to(device)

    with torch.no_grad():
        expected, expected_kv = module(
            columns,
            key_value=columns[..., :4, :],
            return_key_value=True,
        )
        out, kv = module(
            columns,
            key_value=columns[..., :4, :],
            return_key_value=True,
            batch_size_limit=1,
        )

    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(kv.key, expected_kv.key)
    torch.testing.assert_close(kv.value, expected_kv.value)
