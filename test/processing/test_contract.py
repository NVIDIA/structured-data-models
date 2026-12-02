# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import cast

import pytest
import torch

import sdm.processing as sp
from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    EnsembleTable,
    StringTensor,
    Stype,
    TableTensor,
)
from sdm.testing import onlyCUDA


def make_table() -> EnsembleTable:
    categories = (StringTensor.from_list(["a", "b"]),)
    numerical = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    numerical[:, 1] = 1
    table_a = TableTensor(
        numerical=numerical,
        categorical=CategoricalTensor(
            code=torch.tensor([[0], [0], [1], [-1]], dtype=torch.int32),
            categories=categories,
        ),
        datetime=torch.arange(4, dtype=torch.int64)[:, None] * 86_400_000_000,
        text=StringTensor.from_list(
            [["alpha beta"], ["beta"], ["gamma"], ["alpha"]],
        ),
        id=ColumnarTensor((torch.arange(10, 14),)),
    )
    table_b = TableTensor(
        numerical=numerical + 2,
        categorical=CategoricalTensor(
            code=torch.tensor([[-1], [1], [0], [-1]], dtype=torch.int32),
            categories=categories,
        ),
        datetime=table_a.datetime + 60_000_000,
        text=StringTensor.from_list(
            [["alpha"], ["beta gamma"], ["unseen"], [""]],
        ),
        id=ColumnarTensor((torch.arange(20, 24),)),
    )
    return EnsembleTable.from_tables(
        tables=(table_a, table_b), member_table_ids=(0, 1, 0, 1)
    )


def _make_impute_mean_table() -> EnsembleTable:
    table = make_table()
    table_a, table_b = table[0], table[1]
    numerical = table_b.numerical.clone()
    numerical[0, 0] = float("nan")
    return EnsembleTable.from_tables(
        tables=(table_a, table_b.replace_blocks(numerical=numerical)),
        member_table_ids=(0, 1, 0, 1),
    )


def _make_align_categories_table() -> EnsembleTable:
    table = make_table()
    table_a, table_b = table[0], table[1]
    categorical = CategoricalTensor(
        code=torch.tensor([[0], [1], [-1], [0]], dtype=torch.int32),
        categories=(StringTensor.from_list(["b", "c"]),),
    )
    return EnsembleTable.from_tables(
        tables=(table_a, table_b.replace_blocks(categorical=categorical)),
        member_table_ids=(0, 1, 0, 1),
    )


def _make_reduction_table() -> EnsembleTable:
    table_a = TableTensor.from_tensor(
        torch.tensor(
            [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]],
            dtype=torch.float32,
        )
    )
    table_b = TableTensor.from_tensor(table_a.numerical + 1.0)
    return EnsembleTable.from_tables(
        tables=(table_a, table_b), member_table_ids=(0, 1, 0, 1)
    )


@dataclass(frozen=True)
class ProcessorCase:
    processor: sp.Processor
    make_table: Callable[[], EnsembleTable] = make_table


def _make_processor_pair(
    processor: sp.Processor,
) -> tuple[sp.EnsembleProcessor, sp.EnsembleProcessor]:
    return (
        sp.EnsembleProcessor.as_processor(deepcopy(processor)),
        sp.EnsembleProcessor.as_processor(deepcopy(processor)),
    )


PROCESSOR_CASES = (
    ProcessorCase(sp.Identity()),
    ProcessorCase(sp.Callable(lambda table: table)),
    ProcessorCase(sp.DropStypes(Stype.id)),
    ProcessorCase(sp.ToNumerical()),
    ProcessorCase(sp.ToOneHot()),
    ProcessorCase(sp.ShuffleColumns()),
    ProcessorCase(sp.SelectColumns(2)),
    ProcessorCase(sp.TFIDF(ngram_range=(2, 2))),
    ProcessorCase(sp.Cast(torch.float64)),
    ProcessorCase(sp.Clip(-2.0, 20.0)),
    ProcessorCase(sp.ClipQuantiles()),
    ProcessorCase(sp.ClipSigma()),
    ProcessorCase(sp.Clip(-3.0, 3.0, method="saturate")),
    ProcessorCase(sp.ClipSigma(method="log")),
    ProcessorCase(sp.ImputeMean(), _make_impute_mean_table),
    ProcessorCase(sp.ImputeConstant(fill_value=0.0), _make_impute_mean_table),
    ProcessorCase(sp.PowerTransform()),
    ProcessorCase(
        sp.QuantileTransform(n_quantiles=4, subsample=None),
    ),
    ProcessorCase(sp.Standardize()),
    ProcessorCase(sp.RankGaussian()),
    ProcessorCase(sp.RobustScale()),
    ProcessorCase(sp.MinMaxScale()),
    ProcessorCase(sp.FlipSign()),
    ProcessorCase(sp.Asinh()),
    ProcessorCase(sp.DropConstantColumns()),
    ProcessorCase(sp.PCA(2)),
    ProcessorCase(sp.RandomProjection(2)),
    ProcessorCase(sp.AlignCategories(), _make_align_categories_table),
    ProcessorCase(sp.ShuffleCategories()),
    ProcessorCase(sp.ImputeMode()),
    ProcessorCase(sp.AddCategoryCounts()),
    ProcessorCase(sp.DropHighCardinalityColumns(threshold=2)),
    ProcessorCase(sp.AddCalendarFields(["month"])),
    ProcessorCase(sp.Softmax()),
    ProcessorCase(sp.SortQuantiles()),
    ProcessorCase(sp.AverageEstimators(), _make_reduction_table),
    ProcessorCase(
        sp.AverageEstimators(trim_fraction=0.25),
        _make_reduction_table,
    ),
    ProcessorCase(sp.EnsembleProcessorAdapter(sp.Standardize())),
    ProcessorCase(
        sp.Sequential(
            sp.StypeDispatch(
                numerical=sp.Choice(
                    sp.Standardize(),
                    sp.ShuffleColumns(),
                    method="round_robin",
                )
            ),
            sp.StypeDispatch(numerical=sp.ShuffleColumns()),
        ),
    ),
    ProcessorCase(
        sp.StypeDispatch(
            numerical=sp.Standardize(),
            categorical=sp.Identity(),
        ),
    ),
    ProcessorCase(
        sp.Choice(
            sp.Standardize(),
            sp.ShuffleColumns(),
            method="round_robin",
        ),
    ),
)

FITTED_PROCESSOR_CASES = tuple(
    case for case in PROCESSOR_CASES if case.processor.requires_fit
)
INVERTIBLE_PROCESSOR_CASES = tuple(
    case
    for case in PROCESSOR_CASES
    # Lossy transforms with passthrough inverses do not round-trip.
    if isinstance(case.processor, sp.InvertibleMixin)
    and not isinstance(case.processor, (sp.Clip, sp.ImputeConstant))
)


def test_all_public_processors_have_contract_cases() -> None:
    public_processors = set()
    for name in sp.__all__:
        value = getattr(sp, name)
        if (
            isinstance(value, type)
            and issubclass(value, sp.Processor)
            and not inspect.isabstract(value)
        ):
            public_processors.add(value)

    covered_processors = {type(case.processor) for case in PROCESSOR_CASES}
    # Their specialized behavior is covered in their dedicated test modules.
    specialized_processors = {
        sp.TaskDispatch,
        sp.TableDispatch,
        sp.SentenceTransformer,
        sp.TILE,
        sp.Detrend,
        sp.Interpolate,
        sp.ClipNonnegative,
    }
    assert public_processors == covered_processors | specialized_processors


@pytest.mark.parametrize(
    "case",
    PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_fit_transform_matches_fit_then_transform(
    case: ProcessorCase,
) -> None:
    table = case.make_table()
    processor_a, processor_b = _make_processor_pair(case.processor)
    processor_a.fit_ensemble(
        table,
        generator=torch.Generator().manual_seed(0),
    )
    expected = processor_a.transform_ensemble(table)
    actual = processor_b.fit_transform_ensemble(
        table,
        generator=torch.Generator().manual_seed(0),
    )
    assert len(actual) == len(expected)
    for member_id in range(len(actual)):
        assert actual[member_id].equal(expected[member_id])


@pytest.mark.parametrize(
    "case",
    FITTED_PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_save_and_load_preserves_fitted_processor_behavior(
    case: ProcessorCase,
) -> None:
    table = case.make_table()
    processor_a, processor_b = _make_processor_pair(case.processor)
    processor_a.fit_ensemble(table)
    expected = processor_a.transform_ensemble(table)
    processor_b.load_state_dict(processor_a.state_dict())
    actual = processor_b.transform_ensemble(table)
    assert len(actual) == len(expected)
    for member_id in range(len(actual)):
        assert actual[member_id].equal(expected[member_id])


@pytest.mark.parametrize(
    "case",
    INVERTIBLE_PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_inverse_transform_round_trip(case: ProcessorCase) -> None:
    table = case.make_table()
    processor = sp.EnsembleProcessor.as_processor(deepcopy(case.processor))
    transformed = processor.fit_transform_ensemble(table)
    restored = cast(
        sp.EnsembleInvertibleMixin, processor
    ).inverse_transform_ensemble(transformed)
    assert len(restored) == len(table)
    for member_id in range(len(restored)):
        torch.testing.assert_close(
            restored[member_id].numerical,
            table[member_id].numerical,
            atol=1e-3,
            rtol=1e-5,
            equal_nan=True,
        )


@pytest.mark.parametrize(
    "case",
    PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_preserves_rows_and_unhandled_stypes(
    case: ProcessorCase,
) -> None:
    table = case.make_table()
    processor = sp.EnsembleProcessor.as_processor(deepcopy(case.processor))
    output = processor.fit_transform_ensemble(table)
    for member_id in range(len(output)):
        before = table[member_id]
        after = output[member_id]
        assert after.size()[:-1] == before.size()[:-1]
        for stype in before.active_stypes.difference(processor.handles_stypes):
            columns = before.columns[stype]
            assert all(column in after.column_names for column in columns)
            assert all(after.stype(column) == stype for column in columns)
            assert after.select_columns(columns).equal(
                before.select_columns(columns)
            )


@pytest.mark.parametrize(
    "case",
    PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_processor_state_moves_to_dtype(case: ProcessorCase) -> None:
    dtype = torch.float64
    source = case.make_table()
    target = source.replace_groups(
        [
            group.replace_blocks(numerical=group.numerical.to(dtype))
            for group in source._iter_groups()
        ]
    )
    processor = sp.EnsembleProcessor.as_processor(deepcopy(case.processor))
    processor.fit_ensemble(source)
    expected = processor.transform_ensemble(source)
    processor.to(dtype=dtype)
    actual = processor.transform_ensemble(target)
    assert all(
        actual[member_id].dtype == dtype for member_id in range(len(actual))
    )
    assert len(actual) == len(expected)
    for member_id in range(len(actual)):
        actual_table = actual[member_id]
        expected_table = expected[member_id]
        assert actual_table.columns == expected_table.columns
        torch.testing.assert_close(
            actual_table.numerical,
            expected_table.numerical,
            equal_nan=True,
            check_dtype=False,
        )
        assert actual_table.categorical.equal(expected_table.categorical)


@pytest.mark.parametrize(
    "case",
    PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_tensor_ops_match_transform(case: ProcessorCase) -> None:
    table = case.make_table().select_stypes(Stype.numerical)
    # One group of all members, each with its own fitted state:
    group = torch.stack([table[i] for i in range(len(table))])
    table = EnsembleTable(
        [cast(TableTensor, group)], [(0, i) for i in range(len(table))]
    )
    processor = sp.EnsembleProcessor.as_processor(deepcopy(case.processor))
    processor.fit_ensemble(table)
    expected = processor.transform_ensemble(table)
    for member_id in range(len(table)):
        member = table[member_id]
        found = processor._member_tensor_ops(
            member_id, member.numerical_columns
        )
        if found is None:
            pytest.skip("The processor has no tensor ops.")
        ops, columns = found
        x = member.numerical[None]
        for fn, args in ops:
            x = fn(x, *args)
        assert columns == expected[member_id].numerical_columns
        torch.testing.assert_close(
            x[0],
            expected[member_id].numerical,
            rtol=0,
            atol=0,
            equal_nan=True,
        )


@onlyCUDA
@pytest.mark.parametrize(
    "case",
    PROCESSOR_CASES,
    ids=lambda case: type(case.processor).__name__,
)
def test_processor_state_moves_to_cuda(case: ProcessorCase) -> None:
    if isinstance(case.processor, sp.TFIDF):
        pytest.importorskip("cudf")
        pytest.importorskip("cupy")
        pytest.importorskip("pylibcudf")

    device = torch.device("cuda")
    source = case.make_table()
    target = source.replace_groups(
        [
            cast(TableTensor, group.to(device))
            for group in source._iter_groups()
        ]
    )
    processor_a, processor_b = _make_processor_pair(case.processor)
    processor_a.fit_ensemble(source)
    expected = processor_a.transform_ensemble(source)
    processor_b.load_state_dict(processor_a.state_dict())
    processor_b.to(device=device)
    actual = processor_b.transform_ensemble(target)
    assert all(
        actual[member_id].device.type == device.type
        for member_id in range(len(actual))
    )
    assert len(actual) == len(expected)
    for member_id in range(len(actual)):
        actual_table = actual[member_id]
        expected_table = expected[member_id]
        assert actual_table.columns == expected_table.columns
        torch.testing.assert_close(
            actual_table.numerical.cpu(),
            expected_table.numerical,
            equal_nan=True,
        )
        assert actual_table.categorical.cpu().equal(expected_table.categorical)
