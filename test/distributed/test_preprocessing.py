# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native recipe parity, source-only inputs and collective error handling."""

import copy
import os
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import sdm.models.kumo.tabular.sharded_recipe as sharded_recipe
import sdm.processing as sp
from sdm import CategoricalTensor, Recipe, Stype, TableTensor
from sdm.distributed.layout import RowPartition
from sdm.models.base.icl import _categorical_mask
from sdm.models.kumo.tabular.distributed import ContextParallelKumoTabular
from sdm.models.kumo.tabular.model import KumoTabular
from sdm.models.kumo.tabular.prepared import PreparedInputs
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.processing.execution import RecipeExecution
from test.distributed._kumo import (
    assert_public_predictions,
    initialize_parameters,
    tiny_model_config,
)
from test.distributed._runtime import distributed_session, spawn_workers


def _cases() -> list[
    tuple[TableTensor, TableTensor, torch.Tensor, int | None, int]
]:
    numerical = torch.arange(67 * 7).reshape(67, 7).float().sin()
    # Constant, missing and infinite values exercise filtering and imputation.
    numerical[:, 1] = 1
    numerical[2, 3] = torch.nan
    numerical[3, 4] = torch.inf
    categorical = torch.stack(
        (torch.arange(67) % 60, torch.arange(67) % 3), -1
    )
    mixed = TableTensor(
        columns={
            "numerical": ["z", "cat__count", "a", "é", "b", "n5", "n6"],
            "categorical": ["cat", "smallcat"],
        },
        numerical=numerical,
        categorical=CategoricalTensor(
            categorical,
            categories=[torch.arange(60), torch.arange(3)],
        ),
    )
    batched_mixed = cast(TableTensor, mixed.unsqueeze(0).expand(8, -1, -1))
    categories = TableTensor(
        columns={"categorical": ["a"]},
        categorical=CategoricalTensor(
            torch.tensor([[0], [1], [2]]),
            categories=[torch.tensor([10, 20, 30])],
        ),
    )
    # Category 90 exists only at query time; fit must not learn from it.
    unseen = TableTensor(
        columns={"categorical": ["a"]},
        categorical=CategoricalTensor(
            torch.tensor([[0], [1]]),
            categories=[torch.tensor([20, 90])],
        ),
    )
    varied = torch.arange(8 * 7 * 8).reshape(8, 7, 8).float().sin()
    # Members lose different numbers of constant columns.
    for member in range(8):
        varied[member, :, :member] = 0
    varied = TableTensor.from_tensor(varied)
    # Cross the 500-column cap; also keep a singleton-feature case below.
    wide = TableTensor.from_tensor(
        torch.arange(9 * 517).reshape(9, 517).float().mul(0.13).sin()
    )
    return [
        (
            mixed,
            mixed[:3],
            torch.arange(67).reshape(-1, 1).float().sin(),
            8,
            8,
        ),
        (categories, unseen, torch.arange(3).reshape(-1, 1), 8, 8),
        (
            batched_mixed,
            batched_mixed[:, :3],
            torch.arange(8 * 67).reshape(8, 67, 1).float().sin(),
            None,
            8,
        ),
        (
            varied,
            varied[:, :2],
            torch.arange(56).reshape(8, 7, 1).float().sin(),
            None,
            8,
        ),
        (wide, wide[:2], torch.arange(9).reshape(-1, 1).float().sin(), 2, 500),
        (
            TableTensor.from_tensor(torch.arange(9).view(9, 1).float()),
            TableTensor.from_tensor(torch.arange(3).view(3, 1).float()),
            torch.arange(9).view(-1, 1).float(),
            2,
            1,
        ),
    ]


def _assert_prepared_member(
    member, original, start, end, device, tolerance, max_columns
):
    """Check owned values, names, classes, masks and context means."""
    if max_columns == 500:
        assert member.context.x.size(-1) == max_columns
    selected = original.x.numerical[..., start:end, :].cpu()
    torch.testing.assert_close(
        member.context.x.numerical,
        selected,
        equal_nan=True,
        atol=tolerance,
        rtol=tolerance,
    )
    expected_names = tuple(original.x.columns[Stype.numerical])
    assert tuple(member.context.x.columns[Stype.numerical]) == expected_names
    expected_mask = torch.tensor(
        [
            original.input_stypes.get(name) == Stype.categorical
            for name in expected_names
        ],
        dtype=torch.bool,
    )
    assert torch.equal(
        _categorical_mask((member.context,)).cpu(), expected_mask
    )
    mean = original.x.numerical.nanmean(-2, keepdim=True)
    mean = mean.masked_fill(mean.isnan(), 0)
    torch.testing.assert_close(
        member.mean,
        mean.cpu(),
        atol=tolerance,
        rtol=tolerance,
    )
    torch.testing.assert_close(
        member.context.y.numerical,
        original.y.numerical[..., start:end, :].cpu(),
    )
    torch.testing.assert_close(
        member.context.y.categorical.code,
        original.y.categorical.code[..., start:end, :].cpu(),
    )


def _preprocessing_parity(
    rank: int,
    partition: RowPartition,
    device: torch.device | None = None,
) -> None:
    device = torch.device("cpu") if device is None else device
    tolerance = 2e-6 if device.type == "cpu" else 2e-5
    for x, query, y, estimators, max_columns in _cases():
        reference = RecipeExecution(default_recipe())
        reference_generator = torch.Generator(device=device).manual_seed(37)
        expected = reference.fit_transform(
            x.to(device),
            y.to(device),
            None,
            num_members=estimators,
            generator=reference_generator,
        )
        expected_queries = reference.transform(query.to(device), None)
        prepared = PreparedInputs(partition, device)
        generator = torch.Generator(device=device).manual_seed(37)
        recipe = default_recipe()
        target_state = copy.deepcopy(recipe.target.state_dict())
        output_state = copy.deepcopy(recipe.output.state_dict())
        actual = prepared.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            recipe,
            estimators,
            generator,
        )
        torch.testing.assert_close(recipe.target.state_dict(), target_state)
        torch.testing.assert_close(recipe.output.state_dict(), output_state)
        if rank == 0:
            torch.testing.assert_close(
                generator.get_state(), reference_generator.get_state()
            )
        start, end = partition.rows(x.size(-2))
        for member, original in zip(actual, expected, strict=True):
            _assert_prepared_member(
                member, original, start, end, device, tolerance, max_columns
            )
        for _ in range(2):
            queries = prepared.transform(query if rank == 0 else None)
            for member, original in zip(
                queries, expected_queries, strict=True
            ):
                torch.testing.assert_close(
                    member.x.numerical,
                    original.x.numerical.cpu(),
                    equal_nan=True,
                    atol=tolerance,
                    rtol=tolerance,
                )


def _check_public_task(task, rank, device, x, query):
    """Compare native and context-parallel fit, refit, predict and clear."""
    reference = KumoTabular(
        task=task,
        size="small",
        pretrained=False,
        device=device,
    )
    with torch.no_grad():
        initialize_parameters(reference, device)
    targets = torch.arange(19).reshape(-1, 1)
    y = targets % 12 if task == "classification" else targets.float().sin()
    reference.fit(
        x.to(device),
        y.to(device),
        num_estimators=8,
        estimator_batch_size=2,
        generator=torch.Generator(device=device).manual_seed(37),
    )
    expected = reference.predict(query.to(device))
    model = ContextParallelKumoTabular(
        task=task,
        size="small",
        pretrained=False,
        device=device,
    )
    with pytest.raises(ValueError, match="does not support 'offload'"):
        model.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            offload="cpu",
        )
    with pytest.raises(ValueError, match="context-only"):
        model.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            context_only_columns=["x0"],
        )
    model.models[task].load_state_dict(reference.models[task].state_dict())
    for _ in range(2):
        model.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            num_estimators=8,
            estimator_batch_size=2,
            generator=torch.Generator(device=device).manual_seed(37),
        )
        assert_public_predictions(
            model,
            query if rank == 0 else None,
            query[:1] if rank == 0 else None,
            expected,
        )
    model.clear()
    with pytest.raises(RuntimeError, match="Call fit"):
        model.predict(query if rank == 0 else None)
    with pytest.raises(RuntimeError, match=r"fit.*predict"):
        model(x, y, query)


def _lifecycle(
    rank: int,
    world: int,
    device: torch.device | None = None,
) -> None:
    device = torch.device("cpu") if device is None else device
    with tiny_model_config():
        x = TableTensor.from_tensor(
            torch.arange(19 * 17).reshape(19, 17).float().sin()
        )
        query = TableTensor.from_tensor(
            torch.arange(51).reshape(3, 17).float().cos()
        )
        x.numerical[2, 0] = torch.nan
        query.numerical[1, 0] = torch.nan
        for task in ("regression", "classification"):
            _check_public_task(task, rank, device, x, query)


def _inject_preprocessing_failure(
    patch, partition, failure, original_route, encoder
):
    """Only the last owner fails, before any dependent payload collective."""
    if failure == "route":

        class FailingRoute:
            def to(self, device):
                raise RuntimeError("injected route transfer failure")

        patch.setattr(
            sharded_recipe,
            "_deterministic_route",
            lambda recipe: (
                FailingRoute()
                if partition.rank == partition.world_size - 1
                else original_route(recipe)
            ),
        )
        message = "injected route transfer failure"
    else:

        def invalid_name(metadata, dictionary):
            if partition.rank == partition.world_size - 1:
                return encoder(
                    [(("injected_unknown_column",), (), ())],
                    dictionary,
                )
            return encoder(metadata, dictionary)

        patch.setattr(sharded_recipe, "encode_column_metadata", invalid_name)
        message = "injected_unknown_column"
    return message


def _failure_propagation(rank: int, partition: RowPartition) -> None:
    x = torch.arange(12).reshape(3, 4).float()
    y = torch.arange(3).reshape(-1, 1).float()
    prepared = PreparedInputs(partition, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="default_recipe"):
        prepared.fit(
            x if rank == 0 else None,
            y if rank == 0 else None,
            Recipe(features=sp.Standardize()),
            1,
            torch.Generator(),
        )
    original_route = sharded_recipe._deterministic_route
    encoder = sharded_recipe.encode_column_metadata
    for failure in ("route", "metadata"):
        with pytest.MonkeyPatch.context() as patch:
            message = _inject_preprocessing_failure(
                patch, partition, failure, original_route, encoder
            )
            failing = PreparedInputs(partition, torch.device("cpu"))
            with pytest.raises(RuntimeError, match=message) as caught:
                failing.fit(
                    x if rank == 0 else None,
                    y if rank == 0 else None,
                    default_recipe(),
                    1,
                    torch.Generator(),
                )
            error = str(caught.value)
            # The traceback retains the worker frame and its process group.
            del caught
            assert f"rank {partition.world_size - 1}:" in error
            # Test-only gather compares errors after the typed path failed.
            errors: list[str | None] = [None] * partition.world_size
            dist.all_gather_object(errors, error, group=partition.group)
            assert len(set(errors)) == 1
            completed = torch.tensor([1])
            dist.all_reduce(completed, group=partition.group)
            assert completed.item() == partition.world_size
    prepared.fit(
        x if rank == 0 else None,
        y if rank == 0 else None,
        default_recipe(),
        1,
        torch.Generator(),
    )
    with pytest.raises(RuntimeError, match="same schema"):
        prepared.transform(x[:, :2] if rank == 0 else None)


def _subgroup_worker(rank: int, world: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    # Keep references across session teardown to detect stale cached groups.
    prior: list[PreparedInputs] = []
    for session in range(2):
        with distributed_session(rank, world, f"{rendezvous}-{session}"):
            parents = [
                dist.new_group([0, 2], backend="gloo"),
                dist.new_group([1, 3], backend="gloo"),
            ]
            parent = cast(ProcessGroup, parents[rank % 2])
            partition = RowPartition(parent)
            source = rank % 2
            x = torch.arange(24).reshape(6, 4).float().sin() + source
            y = torch.arange(6).reshape(-1, 1).float()
            prepared = PreparedInputs(partition, torch.device("cpu"))
            members = prepared.fit(
                x if rank == source else None,
                y if rank == source else None,
                default_recipe(),
                1,
                torch.Generator().manual_seed(31),
            )
            expected = RecipeExecution(default_recipe()).fit_transform(
                TableTensor.from_tensor(x),
                TableTensor.from_tensor(y),
                None,
                num_members=1,
                generator=torch.Generator().manual_seed(31),
            )[0]
            start, end = partition.rows(len(x))
            torch.testing.assert_close(
                members[0].context.x.numerical,
                expected.x.numerical[start:end],
            )
            queries = prepared.transform(x[:2] if rank == source else None)
            assert len(queries) == 1
            prior.append(prepared)
            groups = dist.get_pg_count()
            for _ in range(32):
                current = RowPartition(parent)
                value = torch.tensor([rank])
                dist.all_reduce(value, group=current.group)
                assert value.item() == (2 if source == 0 else 4)
            assert dist.get_pg_count() == groups
            dist.barrier()


def test_preprocessing_subgroups_and_session_reuse() -> None:
    """Subgroups stay isolated and caller-owned groups are reused."""
    spawn_workers(_subgroup_worker, 4)


def _worker(rank: int, world: int, rendezvous: str) -> None:
    with distributed_session(
        rank, world, rendezvous, backend="gloo", timeout_seconds=12
    ):
        partition = RowPartition()
        _preprocessing_parity(rank, partition)
        _lifecycle(rank, world)
        _failure_propagation(rank, partition)
        # Finish checking the last collective error before any peer exits.
        dist.barrier()


@pytest.mark.parametrize("world", [2, 4])
def test_distributed_preprocessing(world: int) -> None:
    """Native parity, refits and collective errors hold on CPU ranks."""
    spawn_workers(_worker, world)


def _cuda_worker(rank: int, world: int, rendezvous: str) -> None:
    with distributed_session(
        rank, world, rendezvous, backend="nccl", timeout_seconds=90
    ) as device:
        _preprocessing_parity(rank, RowPartition(), device)
        _lifecycle(rank, world, device)
        if world == 4:
            parents = [
                dist.new_group([0, 2], backend="nccl"),
                dist.new_group([1, 3], backend="nccl"),
            ]
            parent = cast(ProcessGroup, parents[rank % 2])
            partition = RowPartition(parent)
            _preprocessing_parity(partition.rank, partition, device)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires two CUDA devices",
)
def test_distributed_preprocessing_cuda() -> None:
    """CUDA preprocessing and public models preserve native behavior."""
    world = int(os.environ.get("SDM_TEST_CUDA_WORLD_SIZE", "2"))
    spawn_workers(_cuda_worker, world)


def test_preprocessing_selector_removed() -> None:
    """Removed compatibility modes cannot be silently requested."""
    kwargs: dict[str, Any] = {"preprocessing": "replicated"}
    with pytest.raises(
        TypeError, match="unexpected keyword argument 'preprocessing'"
    ):
        ContextParallelKumoTabular(**kwargs)
