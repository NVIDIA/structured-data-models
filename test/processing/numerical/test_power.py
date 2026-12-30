# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from sdm import TableTensor
from sdm.processing import PowerTransform
from sdm.processing.numerical import power as power_module
from sdm.testing import onlyCUDA, onlyFullTest, withCUDA, withDevice


@withDevice
@pytest.mark.parametrize(
    ("dtype", "low", "high"),
    [
        (torch.float16, 1500, 2500),
        (torch.bfloat16, 1500, 2500),
        (torch.float32, -1e20, 1e20),
    ],
)
def test_power_transform_fit_precision(
    device: torch.device, dtype: torch.dtype, low: float, high: float
) -> None:
    inp = torch.tensor([[low], [high]], dtype=dtype, device=device)
    table = TableTensor.from_tensor(inp.repeat(64, 1))
    out = PowerTransform().fit_transform(table)
    torch.testing.assert_close(
        out.numerical.std(correction=0), inp.new_tensor(1.0)
    )


@onlyFullTest
@onlyCUDA
@pytest.mark.usefixtures("compilation")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_power_transform_accepts_caller_compiled_optimizer(
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inp = torch.linspace(
        -3,
        3,
        steps=2 * 17 * 3,
        device="cuda",
        dtype=dtype,
    ).view(2, 17, 3)
    table = TableTensor.from_tensor(inp)

    with torch.inference_mode():
        eager = PowerTransform().fit_transform(table).numerical
        compiled_optimizer = torch.compile(
            power_module._optimize_lambdas,
            fullgraph=True,
        )
        monkeypatch.setattr(
            power_module,
            "_optimize_lambdas",
            compiled_optimizer,
        )
        compiled = PowerTransform().fit_transform(table).numerical

    assert compiled.shape == inp.shape
    assert torch.isfinite(compiled).all()
    torch.testing.assert_close(compiled, eager, atol=1e-3, rtol=1e-3)


@withCUDA
def test_power_transform_standardized_fit_transform_and_inverse_round_trip(
    device: torch.device,
) -> None:
    inp = torch.tensor(
        [
            [-2.0, 1.0, 4.0],
            [-1.0, 2.0, 4.0],
            [0.0, 4.0, 4.0],
            [1.0, 8.0, 4.0],
            [2.0, 16.0, 4.0],
        ],
        dtype=torch.float64,
        device=device,
    )

    processor = PowerTransform().fit(TableTensor.from_tensor(inp))
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical
    finite_var = transformed[:, :2].var(dim=0, correction=0)

    assert torch.allclose(
        transformed[:, :2].mean(dim=0),
        torch.zeros(2, dtype=inp.dtype, device=device),
    )
    assert torch.allclose(
        finite_var,
        torch.ones(2, dtype=inp.dtype, device=device),
    )
    assert torch.allclose(
        transformed[:, 2],
        torch.zeros(inp.shape[0], dtype=inp.dtype, device=device),
    )
    assert torch.allclose(
        processor.inverse_transform(
            TableTensor.from_tensor(transformed)
        ).numerical,
        inp,
        atol=1e-8,
    )


@withCUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_power_transform_preserves_expanded_inputs_and_fitted_state(
    device: torch.device, dtype: torch.dtype
) -> None:
    values = (
        torch.tensor(
            [-3.0, -1.0, -1e-12, 0.0, 1e-12, 1.0, 3.0, float("nan")],
            device=device,
            dtype=dtype,
        )
        .view(1, -1, 1)
        .expand(2, -1, 4)
    )
    original = values.clone()
    table = TableTensor(numerical=values)
    processor = PowerTransform(standardize=False).fit(table)
    processor.lambdas.copy_(
        values.new_tensor([0, torch.finfo(dtype).eps / 2, 1, 2])
    )
    lambdas = processor.lambdas.clone()

    first = processor.transform(table)
    second = processor.transform(table)

    torch.testing.assert_close(
        first.numerical, second.numerical, equal_nan=True
    )
    torch.testing.assert_close(
        processor.inverse_transform(first).numerical,
        values,
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    )
    torch.testing.assert_close(values, original, equal_nan=True)
    torch.testing.assert_close(processor.lambdas, lambdas)


@withCUDA
def test_power_transform_fits_strided_nonfinite_context(
    device: torch.device,
) -> None:
    values = (
        torch.tensor(
            [
                [-3.0, float("nan"), 1.0],
                [-1.0, -float("inf"), 2.0],
                [0.0, float("inf"), 4.0],
                [1.0, float("nan"), 16.0],
                [3.0, float("nan"), 32.0],
            ],
            dtype=torch.float64,
            device=device,
        )
        .T.contiguous()
        .T
    )
    before = values.clone()
    processor = PowerTransform().fit(TableTensor(numerical=values))
    reference = PowerTransform().fit(
        TableTensor(numerical=values.contiguous())
    )
    query = TableTensor(numerical=values[:3, :])

    torch.testing.assert_close(
        processor.transform(query).numerical,
        reference.transform(query).numerical,
        equal_nan=True,
    )
    torch.testing.assert_close(values, before, equal_nan=True)


@withCUDA
def test_power_transform_wide_inverse_round_trip(device: torch.device) -> None:
    inp = torch.linspace(-3, 3, steps=32 * 40, device=device).view(32, 40)

    processor = PowerTransform().fit(TableTensor.from_tensor(inp))
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical
    inverse = processor.inverse_transform(
        TableTensor.from_tensor(transformed)
    ).numerical

    assert torch.allclose(inverse, inp, atol=1e-4, rtol=1e-4)


@withCUDA
def test_power_transform_without_standardization_is_near_identity(
    device: torch.device,
) -> None:
    inp = torch.tensor(
        [[-2.0], [-1.0], [0.0], [1.0], [2.0]],
        dtype=torch.float64,
        device=device,
    )

    processor = PowerTransform(standardize=False).fit(
        TableTensor.from_tensor(inp)
    )
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical

    assert torch.allclose(
        processor.lambdas,
        torch.ones((1, 1), dtype=inp.dtype, device=device),
        atol=1e-5,
    )
    assert torch.allclose(transformed, inp, atol=1e-5)
    assert torch.allclose(
        processor.inverse_transform(
            TableTensor.from_tensor(transformed)
        ).numerical,
        inp,
    )


@withCUDA
def test_power_transform_learns_skewed_lambda(
    device: torch.device,
) -> None:
    inp = torch.tensor(
        [[0.0], [1.0], [2.0], [4.0], [8.0], [16.0], [32.0]],
        dtype=torch.float64,
        device=device,
    )

    processor = PowerTransform(standardize=False).fit(
        TableTensor.from_tensor(inp)
    )
    expected = torch.tensor(
        [[-0.057856304067531325]],
        dtype=inp.dtype,
        device=device,
    )

    assert torch.allclose(processor.lambdas, expected, atol=1e-4)
    assert not torch.allclose(
        processor.lambdas,
        torch.ones_like(processor.lambdas),
    )


@withCUDA
def test_power_transform_constant_columns_use_identity_lambda(
    device: torch.device,
) -> None:
    inp = torch.full((4, 2), 3.0, device=device)

    processor = PowerTransform().fit(TableTensor.from_tensor(inp))
    transformed = processor.transform(TableTensor.from_tensor(inp)).numerical

    assert torch.equal(processor.lambdas, torch.ones((1, 2), device=device))
    assert torch.equal(transformed, torch.zeros_like(inp))
    assert torch.equal(
        processor.inverse_transform(
            TableTensor.from_tensor(transformed)
        ).numerical,
        inp,
    )


@withCUDA
@pytest.mark.parametrize("standardize", [False, True])
def test_power_transform_preserves_nan(
    device: torch.device,
    standardize: bool,
) -> None:
    inp = torch.tensor(
        [
            [1.0, float("nan"), float("nan"), 4.0],
            [3.0, 10.0, float("nan"), float("nan")],
            [5.0, 14.0, float("nan"), float("nan")],
        ],
        device=device,
    )
    original = inp.clone()
    processor = PowerTransform(standardize=standardize)
    processor.fit(TableTensor.from_tensor(inp))

    out = processor.transform(TableTensor.from_tensor(inp))

    assert torch.equal(out.numerical.isnan(), inp.isnan())
    assert torch.equal(out.numerical.isfinite(), inp.isfinite())
    torch.testing.assert_close(
        processor.inverse_transform(out).numerical,
        inp,
        equal_nan=True,
    )
    torch.testing.assert_close(inp, original, equal_nan=True)


@withCUDA
def test_power_transform_sparse_feature_uses_finite_count(
    device: torch.device,
) -> None:
    inp = torch.full((1000, 1), float("nan"), device=device)
    inp[:4, 0] = torch.tensor(
        [100_000.0, 100_001.0, 100_004.0, 100_016.0],
        device=device,
    )
    processor = PowerTransform(standardize=False)
    processor.fit(TableTensor.from_tensor(inp))

    assert not torch.equal(
        processor.lambdas, torch.ones_like(processor.lambdas)
    )


@withCUDA
def test_power_transform_inverse_overflow_with_positive_lambda_clamps_to_max(
    device: torch.device,
) -> None:
    # The first column fits a positive lambda, whose inverse-domain has no
    # upper bound. A non-finite model output must fall back to the fitted
    # per-column max, or zero for the entirely missing second column.
    inp = torch.tensor(
        [
            [0.0, float("nan")],
            [1.0, float("nan")],
            [4.0, float("nan")],
            [9.0, float("nan")],
            [16.0, float("nan")],
            [25.0, float("nan")],
            [36.0, float("nan")],
            [49.0, float("nan")],
        ],
        dtype=torch.float64,
        device=device,
    )

    processor = PowerTransform()
    processor.fit(TableTensor.from_tensor(inp))
    assert (processor.lambdas > 0).all()

    extreme = torch.tensor(
        [[float("inf"), float("inf")]], dtype=inp.dtype, device=device
    )
    out = processor.inverse_transform(TableTensor.from_tensor(extreme))

    torch.testing.assert_close(
        out.numerical,
        torch.tensor([[49.0, 0.0]], dtype=inp.dtype, device=device),
    )


@withCUDA
def test_power_transform_fits_leading_batches_independently(
    device: torch.device,
) -> None:
    context = torch.tensor(
        [
            [[-2.0], [-1.0], [0.0], [1.0], [4.0]],
            [[0.0], [1.0], [2.0], [8.0], [32.0]],
        ],
        dtype=torch.float64,
        device=device,
    )
    query = torch.tensor([[[-0.5], [2.0]], [[1.5], [16.0]]], device=device)

    processor = PowerTransform().fit(TableTensor.from_tensor(context))
    actual = processor.transform(TableTensor.from_tensor(query)).numerical
    expected = []
    for batch in range(context.size(0)):
        independent = PowerTransform().fit(
            TableTensor.from_tensor(context[batch])
        )
        expected.append(
            independent.transform(
                TableTensor.from_tensor(query[batch])
            ).numerical
        )

    torch.testing.assert_close(
        actual,
        torch.stack(expected),
        rtol=2e-5,
        atol=2e-5,
    )


@withCUDA
def test_power_transform_fit_ignores_missing_cells(
    device: torch.device,
) -> None:
    values = torch.linspace(0.1, 5.0, 300, device=device).exp().unsqueeze(-1)
    missing = torch.zeros(300, dtype=torch.bool, device=device)
    missing[::3] = True
    query = TableTensor.from_tensor(
        torch.tensor([[0.5], [2.0], [40.0]], device=device)
    )

    with_missing = PowerTransform().fit(
        TableTensor.from_tensor(
            values.masked_fill(missing.unsqueeze(-1), float("nan"))
        )
    )
    on_finite = PowerTransform().fit(TableTensor.from_tensor(values[~missing]))

    torch.testing.assert_close(
        with_missing.transform(query).numerical,
        on_finite.transform(query).numerical,
        rtol=5e-3,
        atol=5e-3,
    )


@withCUDA
def test_power_transform_keeps_queries_beyond_the_fitted_range_finite(
    device: torch.device,
) -> None:
    # Small-magnitude columns fit a large lambda, which overflows for inputs
    # above the fitted range.
    decay = torch.linspace(0.0, 1.0, 2000, device=device).pow(8)
    inp = (0.01 * (1.0 - decay)).unsqueeze(-1)
    processor = PowerTransform().fit(TableTensor.from_tensor(inp))

    out = processor.transform(
        TableTensor.from_tensor(torch.tensor([[1.0], [10.0]], device=device))
    )

    assert out.numerical.isfinite().all()


@withCUDA
def test_power_transform_inverse_beyond_the_fitted_bound_falls_back_to_max(
    device: torch.device,
) -> None:
    # A right-skewed column fits a negative lambda, whose inverse has a
    # finite asymptote; past it the power formula yields NaN rather than inf.
    inp = torch.linspace(0.1, 5.0, 2000, device=device).exp().unsqueeze(-1)
    processor = PowerTransform().fit(TableTensor.from_tensor(inp))

    restored = processor.inverse_transform(
        TableTensor.from_tensor(
            torch.tensor([[2.0], [20.0], [1e6]], device=device)
        )
    ).numerical

    assert restored.isfinite().all()
    assert (restored[1:] == inp.max()).all()


@withCUDA
def test_power_transform_is_differentiable(device: torch.device) -> None:
    context = torch.randn(64, 3, dtype=torch.float64, device=device)
    context[:, 0] = context[:, 0].exp()
    context[:, 1] = -context[:, 1].exp()
    processor = PowerTransform().fit(TableTensor.from_tensor(context))
    query = torch.tensor(
        [[0.0, -1.5, 0.3], [2.0, 0.0, -0.7], [-0.4, 1.0, 0.0]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    def transform(x: torch.Tensor) -> torch.Tensor:
        return processor.transform(TableTensor.from_tensor(x)).numerical

    with torch.no_grad():
        expected = transform(query)
    torch.testing.assert_close(transform(query), expected)
    assert torch.autograd.gradcheck(transform, query)


@withCUDA
def test_power_transform_is_differentiable_at_log_lambdas(
    device: torch.device,
) -> None:
    processor = PowerTransform(standardize=False).fit(
        TableTensor.from_tensor(
            torch.randn(16, 2, dtype=torch.float64, device=device)
        )
    )
    # λ = 0 and λ = 2 use the logarithmic branch for x >= 0 and x < 0. No
    # context fits to exactly these values, so set them directly.
    processor.lambdas.copy_(processor.lambdas.new_tensor([[0.0, 2.0]]))
    query = torch.tensor(
        [[0.5, -0.5], [-0.5, 0.5], [0.0, 0.0]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    assert torch.autograd.gradcheck(
        lambda x: processor.transform(TableTensor.from_tensor(x)).numerical,
        query,
    )


@withCUDA
def test_power_transform_gradient_is_finite_on_overflow(
    device: torch.device,
) -> None:
    processor = PowerTransform(standardize=False).fit(
        TableTensor.from_tensor(torch.randn(16, 2, device=device))
    )
    # Both exponents overflow float32 for |x| = 1e30 on one side of zero.
    processor.lambdas.copy_(processor.lambdas.new_tensor([[0.5, 1.5]]))
    query = torch.tensor(
        [[1e30, 1e30], [-1e30, -1e30], [math.inf, math.inf]],
        device=device,
        requires_grad=True,
    )

    actual = processor.transform(TableTensor.from_tensor(query))
    (grad,) = torch.autograd.grad(actual.numerical.sum(), query)

    assert grad.isfinite().all()


@withCUDA
def test_power_transform_gradient_is_zero_at_missing_values(
    device: torch.device,
) -> None:
    processor = PowerTransform().fit(
        TableTensor.from_tensor(torch.randn(16, 2, device=device))
    )
    query = torch.tensor(
        [[math.nan, 0.5], [-0.5, math.nan]],
        device=device,
        requires_grad=True,
    )

    out = processor.transform(TableTensor.from_tensor(query)).numerical
    assert out.isnan().equal(query.isnan())
    (grad,) = torch.autograd.grad(out.nan_to_num().sum(), query)

    assert (grad[query.isnan()] == 0).all()
    assert (grad[~query.isnan()] != 0).all()
