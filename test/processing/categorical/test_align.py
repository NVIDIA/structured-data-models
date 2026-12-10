# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import pandas as pd
import pytest
import torch

from sdm import CategoricalTensor, EnsembleTable, StringTensor, TableTensor
from sdm.processing import AlignCategories
from sdm.testing import withCUDA


def _table(
    values: list[list[int]],
    *,
    categories: tuple[tuple[str, ...], ...],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.int32,
) -> TableTensor:
    return TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor(values, dtype=dtype, device=device),
            categories=tuple(
                StringTensor.from_list(category, device=device)
                for category in categories
            ),
        ),
    )


@withCUDA
def test_align_categories_remaps_independent_vocabularies(
    device: torch.device,
) -> None:
    context = _table(
        [[0, 0], [1, 1], [0, -1]],
        categories=(("red", "blue", "unused"), ("x", "y")),
        device=device,
    )
    query = _table(
        [[0, 0], [1, 1], [2, 0], [-1, -1]],
        categories=(("green", "blue", "red"), ("y", "z")),
        device=device,
    )

    output = AlignCategories().fit(context).transform(query)

    assert torch.equal(
        output.categorical.code,
        torch.tensor(
            [[-1, 1], [1, -1], [0, 1], [-1, -1]],
            dtype=torch.int32,
            device=device,
        ),
    )
    assert output.categorical.categories[0].tolist() == ["red", "blue"]
    assert output.categorical.categories[1].tolist() == ["x", "y"]


@withCUDA
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_align_categories_keeps_string_vocabularies_column_local(
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    context = _table(
        [[0, 0], [1, 1]],
        categories=(("shared", "left"), ("right", "shared")),
        device=device,
        dtype=dtype,
    )
    query = _table(
        [[0, 0], [1, 1], [2, 2], [-1, -1]],
        categories=(
            ("shared", "right", "left"),
            ("shared", "left", "right"),
        ),
        device=device,
        dtype=dtype,
    )

    output = AlignCategories().fit(context).transform(query)

    assert output.categorical.code.dtype == dtype
    assert torch.equal(
        output.categorical.code,
        torch.tensor(
            [[0, 1], [-1, -1], [1, 0], [-1, -1]],
            dtype=dtype,
            device=device,
        ),
    )


def test_align_categories_removes_query_only_joint_vocabulary() -> None:
    table = TableTensor.from_pandas(
        pd.DataFrame({"kind": ["red", "blue", "green", "blue"]}),
        stypes={"kind": "categorical"},
    )

    processor = AlignCategories().fit(table[:2])
    context = processor.transform(table[:2])
    query = processor.transform(table[2:])

    assert context.categorical.categories[0].tolist() == ["red", "blue"]
    assert context.categorical.code.squeeze(-1).tolist() == [0, 1]
    assert query.categorical.categories[0].tolist() == ["red", "blue"]
    assert query.categorical.code.squeeze(-1).tolist() == [-1, 1]


@pytest.mark.parametrize("sort_by", ["code", "frequency", "value"])
def test_align_categories_orders_joint_vocabulary(
    sort_by: Literal["code", "frequency", "value"],
) -> None:
    table = TableTensor.from_pandas(
        pd.DataFrame({"kind": ["blue", "red", "red", "red"]}),
        stypes={"kind": "categorical"},
    )

    processor = AlignCategories(sort_by).fit(table[:3])
    context = processor.transform(table[:3])
    query = processor.transform(table[3:])

    if sort_by == "code":
        assert context.categorical.categories[0].tolist() == ["blue", "red"]
        assert context.categorical.code.squeeze(-1).tolist() == [
            0,
            1,
            1,
        ]
        assert query.categorical.code.squeeze(-1).tolist() == [1]
    elif sort_by == "frequency":
        assert context.categorical.categories[0].tolist() == ["red", "blue"]
        assert context.categorical.code.squeeze(-1).tolist() == [
            1,
            0,
            0,
        ]
        assert query.categorical.code.squeeze(-1).tolist() == [0]
    else:
        assert sort_by == "value"
        assert context.categorical.categories[0].tolist() == ["blue", "red"]
        assert context.categorical.code.squeeze(-1).tolist() == [
            0,
            1,
            1,
        ]
        assert query.categorical.code.squeeze(-1).tolist() == [1]


@withCUDA
def test_align_categories_filters_rare_categories(
    device: torch.device,
) -> None:
    context = _table(
        [[-1], [2], [1], [2], [0], [3], [1], [0]],
        categories=(("alpha", "beta", "gamma", "rare", "unused"),),
        device=device,
    )
    query = _table(
        [[3], [0], [2], [1], [4], [-1]],
        categories=(("gamma", "other", "alpha", "beta", "rare"),),
        device=device,
    )

    processor = AlignCategories(min_frequency=2)
    context_output = processor.fit_transform(context)
    query_output = processor.transform(query)

    assert context_output.categorical.categories[0].tolist() == [
        "alpha",
        "beta",
        "gamma",
    ]
    assert context_output.categorical.code.squeeze(-1).tolist() == [
        -1,
        2,
        1,
        2,
        0,
        -1,
        1,
        0,
    ]
    assert query_output.categorical.code.squeeze(-1).tolist() == [
        1,
        2,
        0,
        -1,
        -1,
        -1,
    ]


@withCUDA
def test_align_categories_filters_per_ensemble_member(
    device: torch.device,
) -> None:
    first = _table(
        [[0], [0], [1]],
        categories=(("red", "blue", "green"),),
        device=device,
    )
    second = _table(
        [[1], [1], [2]],
        categories=(("red", "blue", "green"),),
        device=device,
    )
    context = EnsembleTable.from_tables(
        tables=(first, second),
        member_table_ids=(0, 1),
    )

    output = AlignCategories(min_frequency=2).fit_transform_ensemble(context)

    assert output[0].categorical.categories[0].tolist() == ["red"]
    assert output[0].categorical.code.squeeze(-1).tolist() == [0, 0, -1]
    assert output[1].categorical.categories[0].tolist() == ["blue"]
    assert output[1].categorical.code.squeeze(-1).tolist() == [0, 0, -1]


@withCUDA
def test_align_categories_orders_values(
    device: torch.device,
) -> None:
    context = _table(
        [[0], [1], [2], [-1]],
        categories=(("zebra", "éclair", "ant", "unused"),),
        device=device,
    )
    query = _table(
        [[0], [1], [2], [-1]],
        categories=(("éclair", "zebra", "ant"),),
        device=device,
    )

    processor = AlignCategories(sort_by="value")
    context_output = processor.fit_transform(context)
    query_output = processor.transform(query)

    assert context_output.categorical.categories[0].tolist() == [
        "ant",
        "zebra",
        "éclair",
    ]
    assert torch.equal(
        context_output.categorical.code,
        torch.tensor([[1], [2], [0], [-1]], dtype=torch.int32, device=device),
    )
    assert torch.equal(
        query_output.categorical.code,
        torch.tensor([[2], [1], [0], [-1]], dtype=torch.int32, device=device),
    )


@withCUDA
def test_align_categories_numeric_values(device: torch.device) -> None:
    context = TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor(
                [[0], [1], [0]],
                dtype=torch.int32,
                device=device,
            ),
            categories=(torch.tensor([20, 10, 30], device=device),),
        ),
    )
    query = TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor(
                [[0], [1], [2], [-1]],
                dtype=torch.int32,
                device=device,
            ),
            categories=(torch.tensor([10, 40, 20], device=device),),
        ),
    )

    output = AlignCategories().fit(context).transform(query)

    assert torch.equal(
        output.categorical.code,
        torch.tensor(
            [[1], [-1], [0], [-1]],
            dtype=torch.int32,
            device=device,
        ),
    )
    assert torch.equal(
        output.categorical.categories[0],
        torch.tensor([20, 10], device=device),
    )


@withCUDA
def test_align_categories_does_not_match_nan_category_values(
    device: torch.device,
) -> None:
    context = TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [1]], dtype=torch.int32, device=device),
            categories=(torch.tensor([torch.nan, 1.0], device=device),),
        ),
    )
    query = TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor(
                [[0], [1], [2]],
                dtype=torch.int32,
                device=device,
            ),
            categories=(torch.tensor([torch.nan, 2.0, 1.0], device=device),),
        ),
    )

    output = AlignCategories().fit(context).transform(query)

    assert output.categorical.code.squeeze(-1).tolist() == [-1, -1, -1]


def test_align_categories_scales_to_large_numeric_vocabulary() -> None:
    size = 10_000
    codes = torch.arange(size, dtype=torch.int32).unsqueeze(-1)
    context = TableTensor(
        categorical=CategoricalTensor(
            code=codes,
            categories=(torch.arange(size),),
        ),
    )
    query = TableTensor(
        categorical=CategoricalTensor(
            code=codes,
            categories=(torch.arange(size).flip(0),),
        ),
    )

    output = AlignCategories().fit(context).transform(query)

    assert torch.equal(
        output.categorical.code.squeeze(-1),
        torch.arange(size - 1, -1, -1, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    ("dtype", "largest"),
    [
        ("uint16", 2**16 - 1),
        ("uint32", 2**32 - 1),
        ("uint64", 2**63 + 1),
    ],
)
def test_align_categories_unsigned_pandas_values(
    dtype: str,
    largest: int,
) -> None:
    context = TableTensor.from_pandas(
        pd.DataFrame(
            {"value": pd.Series([largest, 1], dtype=dtype)},
        ),
        stypes={"value": "categorical"},
    )
    query = TableTensor.from_pandas(
        pd.DataFrame(
            {"value": pd.Series([1, largest - 1, largest], dtype=dtype)},
        ),
        stypes={"value": "categorical"},
    )

    output = AlignCategories().fit(context).transform(query)

    assert output.categorical.code.squeeze(-1).tolist() == [1, -1, 0]
    assert output.categorical.categories[0].dtype == getattr(torch, dtype)
    assert output.categorical.categories[0].tolist() == [largest, 1]


@withCUDA
@pytest.mark.parametrize(
    ("dtype", "largest"),
    [
        ("uint16", 2**16 - 1),
        ("uint32", 2**32 - 1),
        ("uint64", 2**63 + 1),
    ],
)
def test_align_categories_orders_unsigned_pandas_values(
    dtype: str,
    largest: int,
    device: torch.device,
) -> None:
    context = TableTensor.from_pandas(
        pd.DataFrame(
            {"value": pd.Series([largest, 1], dtype=dtype)},
        ),
        stypes={"value": "categorical"},
        device=device,
    )
    query = TableTensor.from_pandas(
        pd.DataFrame(
            {"value": pd.Series([1, largest - 1, largest], dtype=dtype)},
        ),
        stypes={"value": "categorical"},
        device=device,
    )

    output = AlignCategories(sort_by="value").fit(context).transform(query)

    assert output.categorical.code.squeeze(-1).tolist() == [0, -1, 1]
    assert output.categorical.categories[0].dtype == getattr(torch, dtype)
    assert output.categorical.categories[0].tolist() == [1, largest]


def test_align_categories_all_missing_context_has_empty_vocabulary() -> None:
    context = _table(
        [[-1], [-1]],
        categories=(("red", "blue"),),
    )
    query = _table(
        [[0], [1], [-1]],
        categories=(("red", "green"),),
    )

    output = AlignCategories().fit(context).transform(query)

    assert output.categorical.categories[0].numel() == 0
    assert output.categorical.code.squeeze(-1).tolist() == [-1, -1, -1]


@withCUDA
def test_align_wide_binary_preserves_large_integer_values(
    device: torch.device,
) -> None:
    limit = torch.iinfo(torch.int64).max
    codes = torch.tensor([[0, 1, -1], [1, 0, 1]], device=device)
    context = TableTensor(
        categorical=CategoricalTensor(
            code=codes.repeat(1, 24),
            categories=(
                torch.tensor([limit, limit - 1], device=device),
                torch.tensor([-limit, limit], device=device),
                torch.tensor([limit - 1, limit - 2], device=device),
            )
            * 24,
        )
    )
    aligned = AlignCategories(sort_by="value").fit_transform(context)
    fitted = AlignCategories(sort_by="value").fit(context)
    query = fitted.transform(context)
    expected = torch.tensor([[1, 1, -1], [0, 0, 0]], device=device)
    assert torch.equal(aligned.categorical.code, expected.repeat(1, 24))
    assert torch.equal(query.categorical.code, aligned.categorical.code)
    assert [c.tolist() for c in query.categorical.categories[:3]] == [
        [limit - 1, limit],
        [-limit, limit],
        [limit - 2],
    ]
    if device.type == "cuda":
        batch = context.categorical.code.unsqueeze(0)
        result = fitted._fit_binary_columns(
            batch, context.categorical.categories, align_codes=True
        )
        assert result is not None
        _, output_codes = result
        assert output_codes is not None
        assert torch.equal(output_codes.squeeze(0), aligned.categorical.code)


@withCUDA
@pytest.mark.parametrize("category_dtype", [torch.int8, torch.uint8])
def test_align_wide_binary_columns(
    device: torch.device,
    category_dtype: torch.dtype,
) -> None:
    values = torch.tensor(
        [[0, 0, 0, -1], [1, 1, 0, -2], [0, 1, -1, -1], [1, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    ).repeat(1, 16)
    backing = values.new_empty((4, 128))
    codes = backing[:, ::2].copy_(values)
    categories = (
        tuple(
            torch.tensor(category, dtype=category_dtype, device=device)
            for category in ([9, 2], [7, 1], [4], [8, 3])
        )
        * 16
    )
    table = TableTensor(
        categorical=CategoricalTensor(code=codes, categories=categories)
    )
    expected = torch.tensor(
        [[1, -1, 0, -1], [0, 0, 0, -1], [1, 0, -1, -1], [0, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    ).repeat(1, 16)
    fused = AlignCategories(sort_by="value", min_frequency=2).fit_transform(
        table
    )
    separate = AlignCategories(sort_by="value", min_frequency=2).fit(table)
    for output in (fused, separate.transform(table)):
        assert torch.equal(output.categorical.code, expected)
        assert [
            category.tolist() for category in output.categorical.categories
        ] == [
            [2, 9],
            [1],
            [4],
            [],
        ] * 16


@withCUDA
def test_align_wide_binary_loads_distinct_member_vocabularies(
    device: torch.device,
) -> None:
    vocabulary = torch.tensor([7, 2], dtype=torch.uint8, device=device)

    def ensemble(second_code: int) -> EnsembleTable:
        codes = torch.tensor(
            [[0, 0, -1], [second_code, second_code, -1]],
            dtype=torch.int32,
            device=device,
        )
        group = TableTensor(
            categorical=CategoricalTensor(
                code=codes.unsqueeze(-1).expand(-1, -1, 64).contiguous(),
                categories=(vocabulary,) * 64,
            ),
        )
        return EnsembleTable((group,), ((0, 0), (0, 1)))

    replacement = ensemble(second_code=1)
    fitted = AlignCategories(sort_by="value").fit_ensemble(ensemble(0))
    state = AlignCategories(sort_by="value").fit_ensemble(replacement)
    fitted.load_state_dict(state.state_dict())
    output = fitted.transform_ensemble(replacement)

    for i, value in enumerate((7, 2)):
        assert output[i].categorical.categories[0].tolist() == [value]
        assert output[i].categorical.code[:, 0].tolist() == [0, 0, -1]


@withCUDA
@pytest.mark.parametrize("code_dtype", [torch.int32, torch.int64])
def test_align_wide_binary_honors_per_column_count_dtype(
    device: torch.device,
    code_dtype: torch.dtype,
) -> None:
    codes = torch.tensor([[0], [1], [-1]], dtype=code_dtype, device=device)
    category = torch.tensor([9, 2], dtype=torch.uint8, device=device)
    narrow = TableTensor(
        categorical=CategoricalTensor(code=codes, categories=(category,))
    )
    wide = TableTensor(
        categorical=CategoricalTensor(
            code=codes.expand(-1, 64), categories=(category,) * 64
        )
    )
    threshold = 2**31
    expected = AlignCategories(
        sort_by="value", min_frequency=threshold
    ).fit_transform(narrow)
    actual = AlignCategories(
        sort_by="value", min_frequency=threshold
    ).fit_transform(wide)
    assert torch.equal(
        actual.categorical.code, expected.categorical.code.expand(-1, 64)
    )
    assert all(
        torch.equal(values, expected.categorical.categories[0])
        for values in actual.categorical.categories
    )


@withCUDA
@pytest.mark.parametrize("category_dtype", [torch.int8, torch.uint8])
def test_transform_wide_binary_query(
    device: torch.device,
    category_dtype: torch.dtype,
) -> None:
    context_values = ([4, 7], [5, 3], [9], [2, 1])
    query_values = ([7, 4], [5, 6], [9], [1, 2])
    context_codes = [[0, 0, 0, -1], [1, 0, 0, -2], [1, 1, -1, -1]]
    query_codes = [[0, 0, 0, 1], [1, 1, -2, 0], [-2, -1, 0, -1]]
    context, query = (
        TableTensor(
            categorical=CategoricalTensor(
                code=torch.tensor(codes, dtype=torch.int32, device=device)
                .repeat(1, 16)
                .repeat_interleave(2, dim=-1)[:, ::2],
                categories=tuple(
                    torch.tensor(values, dtype=category_dtype, device=device)
                    for values in vocabulary
                )
                * 16,
            )
        )
        for codes, vocabulary in (
            (context_codes, context_values),
            (query_codes, query_values),
        )
    )
    output = (
        AlignCategories(sort_by="value", min_frequency=2)
        .fit(context)
        .transform(query)
    )
    expected = torch.tensor(
        [[0, 0, 0, -1], [-1, -1, -1, -1], [-1, -1, 0, -1]],
        dtype=torch.int32,
        device=device,
    ).repeat(1, 16)
    assert torch.equal(output.categorical.code, expected)
    assert [c.tolist() for c in output.categorical.categories] == [
        [7],
        [5],
        [9],
        [],
    ] * 16


def test_align_categories_all_missing_pandas_context_accepts_strings() -> None:
    context = TableTensor.from_pandas(
        pd.DataFrame({"kind": [None, None]}),
        stypes={"kind": "categorical"},
    )
    query = TableTensor.from_pandas(
        pd.DataFrame({"kind": ["red", None]}),
        stypes={"kind": "categorical"},
    )

    output = AlignCategories(sort_by="value").fit(context).transform(query)

    assert output.categorical.categories[0].numel() == 0
    assert output.categorical.code.squeeze(-1).tolist() == [-1, -1]


def test_align_categories_rejects_changed_category_value_type() -> None:
    processor = AlignCategories().fit(_table([[0]], categories=(("red",),)))
    query = TableTensor(
        categorical=CategoricalTensor(
            code=torch.tensor([[0]], dtype=torch.int32),
            categories=(torch.tensor([1]),),
        ),
    )

    with pytest.raises(NotImplementedError):
        processor.transform(query)


@withCUDA
def test_align_categories_ensemble_matches_member_fits(
    device: torch.device,
) -> None:
    first_context = _table(
        [[0], [1]],
        categories=(("red", "blue", "green"),),
        device=device,
    )
    second_context = _table(
        [[1], [2]],
        categories=(("red", "blue", "green"),),
        device=device,
    )
    member_table_ids = (1, 0, 1, 0, 0, 1, 1, 0)
    context = EnsembleTable.from_tables(
        tables=(first_context, second_context),
        member_table_ids=member_table_ids,
    )
    query = _table(
        [[0], [1], [2]],
        categories=(("red", "blue", "green"),),
        device=device,
    )
    query_ensemble = EnsembleTable.from_tables(
        tables=(query, query),
        member_table_ids=member_table_ids,
    )
    combined = AlignCategories()
    fitted = AlignCategories().fit_ensemble(context)

    context_output = combined.fit_transform_ensemble(context)
    query_output = combined.transform_ensemble(query_ensemble)
    fitted_query_output = fitted.transform_ensemble(query_ensemble)
    references = [
        AlignCategories().fit(first_context),
        AlignCategories().fit(second_context),
    ]
    context_tables = (first_context, second_context)
    for member_id, table_id in enumerate(member_table_ids):
        reference = references[table_id]
        assert context_output[member_id].equal(
            reference.transform(context_tables[table_id])
        )
        expected_query = reference.transform(query)
        assert query_output[member_id].equal(expected_query)
        assert fitted_query_output[member_id].equal(expected_query)


def test_string_category_lookups_compile(compilation: None) -> None:
    fitted = (
        StringTensor.from_list(["a", "b"]),
        StringTensor.from_list(["a", "x"]),
    )
    codes = torch.empty((), dtype=torch.int32)

    def lookups(categories: StringTensor) -> tuple[torch.Tensor, ...]:
        return AlignCategories._string_category_lookups(
            input_categories=(categories, categories),
            fitted_categories=fitted,
            codes=codes,
        )

    compiled = torch.compile(lookups, backend="inductor", fullgraph=True)
    first, second = compiled(StringTensor.from_list(["b", "z", "a"]))
    torch.testing.assert_close(
        actual=first,
        expected=torch.tensor([1, -1, 0], dtype=codes.dtype),
    )
    torch.testing.assert_close(
        actual=second,
        expected=torch.tensor([-1, -1, 0], dtype=codes.dtype),
    )

    first, second = compiled(StringTensor.from_list(["x", "z", "q"]))
    torch.testing.assert_close(
        actual=first,
        expected=torch.tensor([-1, -1, -1], dtype=codes.dtype),
    )
    torch.testing.assert_close(
        actual=second,
        expected=torch.tensor([1, -1, -1], dtype=codes.dtype),
    )
