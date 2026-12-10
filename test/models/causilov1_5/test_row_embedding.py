# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import cast

import torch
from torch import Tensor
from torch.nn import Embedding

from sdm.cache import Cache
from sdm.models.causilov1_5.row_embedding import RowEmbedding, RowLayer
from sdm.testing import withCUDA


def _distinct_values(*shape: int, offset: float, scale: float = 1.0) -> Tensor:
    # Distinct, mixed-sign values, as in the upstream reference scripts.
    values = torch.arange(math.prod(shape)) * 0.37 + offset
    return values.sin().reshape(shape) * scale


def _fill_parameters(
    module: torch.nn.Module,
    spec: dict[str, tuple[float, float]],
) -> None:
    # Every parameter from `{name: (offset, scale)}`; all must be listed.
    params = dict(module.named_parameters())
    assert params.keys() == spec.keys()
    with torch.no_grad():
        for name, (offset, scale) in spec.items():
            param = params[name]
            param.copy_(
                _distinct_values(*param.size(), offset=offset, scale=scale)
            )


def _row_layer(final: bool, device: torch.device) -> RowLayer:
    # Six channels in two heads; weights as in the upstream reference.
    module = RowLayer(
        channels=6,
        num_heads=2,
        num_readout_tokens=4,
        final=final,
        device=device,
    )
    spec = {}
    for name, shift in (("gather", 0.0), ("broadcast", 2.0)):
        scaling = f"{name}.attn.query_scaling"
        spec |= {
            f"{name}.attn.qkv_lin.weight": (1.0 + shift, 0.5),
            f"{name}.attn.qkv_lin.bias": (1.1 + shift, 0.1),
            f"{name}.attn.out_lin.weight": (1.2 + shift, 0.4),
            f"{name}.attn.out_lin.bias": (1.3 + shift, 0.1),
            f"{scaling}.scale.0.weight": (1.4 + shift, 0.5),
            f"{scaling}.scale.0.bias": (1.5 + shift, 0.3),
            f"{scaling}.scale.2.weight": (1.6 + shift, 0.05),
            f"{scaling}.scale.2.bias": (1.7 + shift, 0.1),
            f"{scaling}.gate.0.weight": (1.8 + shift, 0.4),
            f"{scaling}.gate.0.bias": (1.9 + shift, 0.2),
            f"{scaling}.gate.2.weight": (2.0 + shift, 0.05),
            f"{scaling}.gate.2.bias": (2.1 + shift, 0.05),
            f"{name}.query_norm.weight": (2.2 + shift, 1.0),
        }
    spec |= {
        "mlp.1.up_lin.weight": (4.3, 0.4),
        "mlp.1.up_lin.bias": (4.4, 0.1),
        "mlp.1.gate_lin.weight": (4.5, 0.4),
        "mlp.1.gate_lin.bias": (4.6, 0.1),
        "mlp.1.down_lin.weight": (4.7, 0.3),
        "mlp.1.down_lin.bias": (4.8, 0.1),
        "mlp.0.weight": (4.9, 1.0),
    }
    _fill_parameters(module, spec)
    return module


@withCUDA
def test_row_layer(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.row.RowLayer` with `final=False`.
    module = _row_layer(final=False, device=device)
    readout_token = _distinct_values(4, 6, offset=5.3, scale=1.2).to(device)
    x = _distinct_values(5, 6, offset=6.4, scale=1.5).to(device)

    out = module(torch.cat([readout_token, x], dim=-2))

    expected_readout_token = torch.tensor(
        [
            [
                -0.78380334,
                -0.95058912,
                -0.55237758,
                0.47221667,
                0.53089768,
                0.37644792,
            ],
            [
                1.2213569,
                0.58696467,
                1.4074484,
                0.99646252,
                0.0047409832,
                0.14880611,
            ],
            [
                -0.59082508,
                -0.87655133,
                -0.91354424,
                -1.4522114,
                -1.0482228,
                -1.0963342,
            ],
            [
                -0.63222682,
                -0.43761736,
                0.14000337,
                0.58336949,
                0.76846588,
                1.1002892,
            ],
        ]
    )
    expected_x = torch.tensor(
        [
            [
                0.11050318,
                0.46287274,
                1.3317864,
                1.1709266,
                1.2995569,
                1.5601784,
            ],
            [
                0.98267019,
                0.60717332,
                0.0702696,
                -0.63414943,
                -0.98246688,
                -1.3665942,
            ],
            [
                -1.7175081,
                -1.2661098,
                -1.4116486,
                -1.1129367,
                -0.20143002,
                -0.074654996,
            ],
            [
                0.64725965,
                0.89512938,
                1.6205019,
                1.2560836,
                1.1754856,
                1.2575331,
            ],
            [
                0.5191415,
                0.10149208,
                -0.52972525,
                -1.1169254,
                -1.3196585,
                -1.5981824,
            ],
        ]
    )
    torch.testing.assert_close(out[:4], expected_readout_token.to(device))
    torch.testing.assert_close(out[4:], expected_x.to(device))


@withCUDA
def test_final_row_layer(device: torch.device) -> None:
    # Reference: `causilo.v1_5.nn.row.RowLayer` with `final=True`.
    module = _row_layer(final=True, device=device)
    readout_token = _distinct_values(4, 6, offset=5.3, scale=1.2).to(device)
    x = _distinct_values(5, 6, offset=6.4, scale=1.5).to(device)

    out = module(torch.cat([readout_token, x], dim=-2))

    expected_readout_token = torch.tensor(
        [
            [
                -0.7567693,
                -1.0140319,
                -0.50441527,
                0.48079616,
                0.47259143,
                0.43522298,
            ],
            [
                1.2645421,
                0.49769494,
                1.4734384,
                1.0058291,
                -0.073751271,
                0.23509292,
            ],
            [
                -0.57854462,
                -0.89359766,
                -0.90522933,
                -1.4450322,
                -1.0653034,
                -1.083002,
            ],
            [
                -0.65534437,
                -0.42309231,
                0.14500649,
                0.56250614,
                0.78939664,
                1.0957532,
            ],
        ]
    )
    torch.testing.assert_close(out, expected_readout_token.to(device))


@withCUDA
def test_row_layer_inplace(device: torch.device) -> None:
    # Writing into the input, in chunks of rows or not, gives the same result.
    readout_token = _distinct_values(3, 4, 6, offset=5.3, scale=1.2)
    x = _distinct_values(3, 5, 6, offset=6.4, scale=1.5)
    x = torch.cat([readout_token, x], dim=-2).to(device)

    for final in (False, True):
        module = _row_layer(final=final, device=device)
        with torch.no_grad():
            expected = module(x)
            for batch_size_limit in (None, 1):
                buffer = x.clone()
                out = module(
                    buffer,
                    batch_size_limit=batch_size_limit,
                    inplace=True,
                )
                assert out.data_ptr() == buffer.data_ptr()
                torch.testing.assert_close(out, expected)


def _block_spec(
    prefix: str,
    base: float,
    query_scaling: bool,
    mlp: bool,
) -> dict[str, tuple[float, float]]:
    # Weights of one `CausiloV1_5TransformerBlock`, offsets from `base`, as for
    # an upstream `AttentionLayer` in the reference.
    spec = {
        "attn.qkv_lin.weight": (0.0, 0.5),
        "attn.qkv_lin.bias": (0.1, 0.1),
        "attn.out_lin.weight": (0.2, 0.4),
        "attn.out_lin.bias": (0.3, 0.1),
        "query_norm.weight": (0.4, 1.0),
    }
    if query_scaling:
        spec |= {
            "attn.query_scaling.scale.0.weight": (0.5, 0.5),
            "attn.query_scaling.scale.0.bias": (0.6, 0.3),
            "attn.query_scaling.scale.2.weight": (0.7, 0.05),
            "attn.query_scaling.scale.2.bias": (0.8, 0.1),
            "attn.query_scaling.gate.0.weight": (0.9, 0.4),
            "attn.query_scaling.gate.0.bias": (1.0, 0.2),
            "attn.query_scaling.gate.2.weight": (1.1, 0.05),
            "attn.query_scaling.gate.2.bias": (1.2, 0.05),
        }
    if mlp:
        spec |= {
            "mlp.1.up_lin.weight": (1.3, 0.4),
            "mlp.1.up_lin.bias": (1.4, 0.1),
            "mlp.1.gate_lin.weight": (1.5, 0.4),
            "mlp.1.gate_lin.bias": (1.6, 0.1),
            "mlp.1.down_lin.weight": (1.7, 0.3),
            "mlp.1.down_lin.bias": (1.8, 0.1),
            "mlp.0.weight": (1.9, 1.0),
        }
    return {
        prefix + name: (base + offset, scale)
        for name, (offset, scale) in spec.items()
    }


def _row_embedding(num_classes: int, device: torch.device) -> RowEmbedding:
    # Four channels, two layers, two heads per column and row layer, seven
    # inducing points and four readout tokens.
    module = RowEmbedding(
        num_classes=num_classes,
        channels=4,
        num_layers=2,
        num_col_heads=2,
        num_row_heads=2,
        num_frequencies=16,
        num_rank_frequencies=4,
        num_inducing_points=7,
        num_readout_tokens=4,
        device=device,
    )
    spec = {
        "cell_embedding.freq": (0.1, 0.3),
        "cell_embedding.rank_freq": (0.2, 0.8),
        "cell_embedding.lin.weight": (0.3, 0.3),
        "cell_embedding.lin.bias": (0.4, 0.1),
        "cell_embedding.nan_lin.weight": (0.5, 0.5),
        "readout_token": (0.8, 1.0),
        "norm.weight": (0.9, 1.0),
    }
    if num_classes:
        spec["y_emb.weight"] = (0.6, 0.5)  # Overwritten below.
    else:
        spec |= {"y_lin.weight": (0.6, 0.5), "y_lin.bias": (0.7, 0.1)}
    for i in range(2):
        base = 1.0 + 10 * i
        col, row = f"col_blocks.{i}.", f"row_blocks.{i}."
        spec[f"{col}inducing_points"] = (base, 1.0)
        spec |= _block_spec(f"{col}inducing_block.", base + 0.05, True, True)
        spec |= _block_spec(f"{col}output_block.", base + 2.05, False, True)
        spec |= _block_spec(f"{row}gather.", base + 4.05, True, False)
        spec |= _block_spec(f"{row}broadcast.", base + 6.05, True, False)
        spec |= {
            f"{row}{name}": value
            for name, value in _block_spec(
                "", base + 8.05, False, True
            ).items()
            if name.startswith("mlp.")
        }
    _fill_parameters(module, spec)
    if num_classes:
        # Upstream embeds one-hot classes with a linear layer; the embedding's
        # rows are that layer's weight columns plus its bias.
        weight = _distinct_values(4, num_classes, offset=0.6, scale=0.5)
        bias = _distinct_values(4, offset=0.7, scale=0.1)
        with torch.no_grad():
            cast(Embedding, module.y_emb).weight.copy_(weight.T + bias)
    return module


def _table(device: torch.device) -> Tensor:
    # The first three rows are context; NaN in context and query rows.
    nan = math.nan
    return torch.tensor(
        [
            [0.7, nan, 1.9],
            [-1.3, 0.2, -0.4],
            [0.7, -0.6, 0.3],
            [2.4, -0.6, nan],
            [-0.2, 1.1, -0.4],
        ],
        device=device,
    )


@withCUDA
def test_row_embedding_classification(device: torch.device) -> None:
    # Reference: `causilo.v1_5.execution.runner.ModelRunner._encode_rows` on a
    # classifier with these dimensions.
    module = _row_embedding(num_classes=10, device=device)
    x = _table(device)
    y = torch.tensor([2, 0, 7], device=device)

    out = module(x, y)

    expected = torch.tensor(
        [
            [
                [-0.15680878, 1.3363439, 0.94090676, 0.95471901],
                [-0.10110878, 1.6564378, 0.86375207, -0.43001124],
                [-0.39055717, -1.0106883, -1.5880197, -0.28285137],
                [-0.62203383, -1.2933384, -1.0434383, 0.60151231],
            ],
            [
                [-0.23743612, 1.3626784, 1.0313169, 0.81145245],
                [-0.22429408, 1.5666322, 0.94599193, -0.51851296],
                [-0.55567694, -0.90587169, -1.5290329, -0.4507252],
                [-0.89195085, -1.2304771, -0.84922409, 0.51115018],
            ],
            [
                [-0.15143861, 1.3700864, 0.94541812, 0.90812147],
                [-0.11231824, 1.6370454, 0.83633399, -0.52674717],
                [-0.45927557, -0.96491402, -1.5707814, -0.35786548],
                [-0.70774132, -1.2803121, -0.99366134, 0.56852973],
            ],
            [
                [-0.2482366, 1.3465171, 1.039916, 0.8222596],
                [-0.24653615, 1.5612699, 0.967466, -0.48591346],
                [-0.69701856, -0.9498229, -1.4022483, -0.44658086],
                [-1.0195587, -1.2064582, -0.62584066, 0.50932646],
            ],
            [
                [-0.20047835, 1.3837261, 0.99536693, 0.82953173],
                [-0.15014079, 1.6068032, 0.86381954, -0.56022662],
                [-0.53884697, -0.92080784, -1.5352093, -0.4332059],
                [-0.87167966, -1.242238, -0.85317409, 0.52664429],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.flatten(-2).to(device))

    # Without gradients, the stages write into one buffer.
    with torch.no_grad():
        torch.testing.assert_close(module(x, y), out)

    # The context recorded in `fit` embeds the query rows alone in `predict`.
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            cache = Cache()
            module(x[:3], y, cache=cache)
            replayed = module(x[3:], y[:0], cache=cache.freeze())
        torch.testing.assert_close(replayed, out[3:])


@withCUDA
def test_row_embedding_regression(device: torch.device) -> None:
    # Reference: `causilo.v1_5.execution.runner.ModelRunner._encode_rows` on a
    # regressor with these dimensions.
    module = _row_embedding(num_classes=0, device=device)
    x = _table(device)
    y = torch.tensor([0.3, -1.1, 0.8], device=device)

    out = module(x, y)

    expected = torch.tensor(
        [
            [
                [-0.1431554, 1.3428159, 0.92967534, 0.95847702],
                [-0.06735193, 1.6661173, 0.83704013, -0.44834685],
                [-0.39718345, -1.0020415, -1.5883989, -0.29609701],
                [-0.62001157, -1.2957841, -1.0365548, 0.60931867],
            ],
            [
                [-0.29308131, 1.396976, 1.0840899, 0.66494983],
                [-0.30089265, 1.5036973, 0.96297735, -0.60167289],
                [-0.77448404, -0.79779512, -1.36141, -0.61541861],
                [-1.1377342, -1.1066115, -0.61010361, 0.3774341],
            ],
            [
                [-0.11984993, 1.3391416, 0.9063133, 0.98540097],
                [-0.03387057, 1.6770899, 0.80230409, -0.46847484],
                [-0.43479255, -0.97802889, -1.5794066, -0.33472916],
                [-0.67777354, -1.2912186, -0.99414408, 0.59387255],
            ],
            [
                [-0.24675256, 1.3473758, 1.0379939, 0.82359058],
                [-0.24369568, 1.5635245, 0.96409619, -0.48682818],
                [-0.70341933, -0.95021826, -1.3964095, -0.4474853],
                [-1.0236104, -1.2050523, -0.6178813, 0.50946522],
            ],
            [
                [-0.19902852, 1.3814991, 0.99297446, 0.83566844],
                [-0.14865328, 1.6089635, 0.86246556, -0.55689454],
                [-0.54618043, -0.92633593, -1.528353, -0.43030605],
                [-0.87373537, -1.2455413, -0.83944303, 0.53321284],
            ],
        ]
    )
    torch.testing.assert_close(out, expected.flatten(-2).to(device))


@withCUDA
def test_row_embedding_autocast(device: torch.device) -> None:
    # Under autocast, the buffer and residual stream stay in float32, as
    # upstream keeps them; only the products run in low precision.
    module = _row_embedding(num_classes=10, device=device)
    x = _table(device)
    y = torch.tensor([2, 0, 7], device=device)

    with torch.no_grad():
        expected = module(x, y)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out = module(x, y)

    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02)
