# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from torch import Tensor

import sdm.processing as sp
from sdm import EnsembleTable, Recipe, Stype, TableTensor
from sdm.distributed.layout import RowPartition
from sdm.models.kumo.tabular.column_metadata import (
    ColumnMetadata,
    column_dictionary,
    encode_column_metadata,
    gather_column_metadata,
)
from sdm.models.kumo.tabular.column_shard import split_inputs
from sdm.models.kumo.tabular.input import ColumnShard
from sdm.models.kumo.tabular.partition import (
    PreparedContext,
)
from sdm.models.kumo.tabular.recipe import default_recipe
from sdm.models.kumo.tabular.typed_exchange import exchange_member
from sdm.processing.execution import (
    MemberContext,
    MemberQuery,
    RecipeExecution,
)

if TYPE_CHECKING:
    from sdm.models.kumo.tabular.prepared import PreparedInputs


def _check_recipe(recipe: Recipe) -> None:
    if repr(recipe) != repr(default_recipe()):
        raise ValueError(
            "Sharded preprocessing requires KumoTabular.default_recipe()"
        )


def _deterministic_route(recipe: Recipe) -> sp.EnsembleProcessor:
    route = copy.deepcopy(
        cast(sp.EnsembleProcessor, next(iter(recipe.features.children())))
    )
    return Recipe(features=route).remove_from_features(sp.FlipSign).features


def _process_local(
    raw: EnsembleTable,
    recipe: Recipe,
    local_raw_stypes: tuple[Mapping[str, Stype], ...],
    processing_device: torch.device,
    names: tuple[str, ...],
) -> tuple[sp.EnsembleProcessor, list[TableTensor], Tensor]:
    """Fit owned columns and encode metadata before collective admission."""
    local_route = _deterministic_route(recipe).to(processing_device)
    on_device = raw.replace_groups(
        [
            cast(TableTensor, group.to(processing_device))
            for group in raw._iter_groups()
        ]
    )
    processed = local_route.fit_transform_ensemble(on_device)
    # Retain processed feature values on their processing device.
    local = [processed[i] for i in range(len(processed))]
    # Generated counts can reuse dropped raw numerical names. Fitted route
    # ownership determines the global numerical sign draws.
    numerical_route = cast(sp.StypeDispatch, local_route).processors[
        "numerical"
    ]
    drop = next(
        module
        for module in numerical_route.modules()
        if isinstance(module, sp.DropConstantColumns)
    )
    categorical_route = cast(sp.StypeDispatch, local_route).processors[
        "categorical"
    ]
    counter = next(
        module
        for module in categorical_route.modules()
        if isinstance(module, sp.EnsembleProcessorAdapter)
        and isinstance(module.processor, sp.AddCategoryCounts)
    )
    metadata = []
    for member, table in enumerate(local):
        raw_names = raw[member].columns[Stype.numerical]
        numeric_names = (
            tuple(raw_names[index] for index in drop._kept_indices[member])
            if raw_names
            else ()
        )
        count_names: tuple[str, ...] = ()
        if raw[member].categorical.size(-1):
            group, _ = counter._fitted_locations[member]
            counts = cast(sp.AddCategoryCounts, counter._processors[group])
            count_names = tuple(f"{name}__count" for name in counts._columns)
        metadata.append(
            (
                table.columns[Stype.numerical],
                numeric_names,
                count_names,
                tuple(
                    name
                    for name, stype in local_raw_stypes[member].items()
                    if stype == Stype.numerical
                ),
                tuple(
                    name
                    for name, stype in local_raw_stypes[member].items()
                    if stype == Stype.categorical
                ),
            )
        )
    # Encode inside local_result so unknown names fail on every rank before
    # entering the metadata tensor collectives.
    return local_route, local, encode_column_metadata(metadata, names)


def _draw_plan(
    raw_columns: Mapping[Stype, tuple[str, ...]],
    partition: RowPartition,
    local: list[TableTensor],
    gathered: list[ColumnMetadata],
    targets: tuple[MemberContext, ...],
    recipe: Recipe,
    generator: torch.Generator,
) -> tuple[
    list[tuple[tuple[str, ...], Tensor, tuple[str, ...]]],
    list[list[TableTensor]],
]:
    """Sample one global feature plan and partition targets; no collectives."""
    numeric_raw = raw_columns[Stype.numerical]
    categorical_raw = raw_columns[Stype.categorical]
    categorical_order = (
        *(f"{name}__count" for name in categorical_raw),
        *categorical_raw,
    )
    columns_by_member = []
    numeric_by_member = []
    for member in range(len(local)):
        if any(
            name in categorical_raw
            for owner in gathered
            for name in owner[member][2]
        ):
            raise ValueError(
                "Category count names collide with raw categorical columns"
            )
        retained = [name for owner in gathered for name in owner[member][0]]
        if len(retained) != len(set(retained)):
            raise ValueError(
                "Recipe generated duplicate processed column names "
                "across owners"
            )
        numerical = {name for owner in gathered for name in owner[member][1]}
        categorical = set(retained) - numerical
        numeric_names = tuple(
            name for name in numeric_raw if name in numerical
        )
        columns = (
            *numeric_names,
            *(name for name in categorical_order if name in categorical),
        )
        if not columns:
            raise ValueError(
                "Recipe must retain at least one numerical feature"
            )
        columns_by_member.append(columns)
        numeric_by_member.append(numeric_names)
    sign_tables = [
        TableTensor.from_tensor(
            torch.empty(
                (*local[i].shape[:-2], 0, len(names)),
                dtype=torch.float64,
                device="cpu",
            ),
            columns=names,
        )
        for i, names in enumerate(numeric_by_member)
    ]
    if any(numeric_by_member):
        probability = next(
            module.probability
            for module in recipe.features.modules()
            if isinstance(module, sp.FlipSign)
        )
        flip = sp.FlipSign(probability=probability)
        flip._fit_ensemble(
            EnsembleTable.from_tables(
                sign_tables, member_table_ids=range(len(sign_tables))
            ),
            generator=generator,
        )
        signs = [sign.cpu() for sign in flip._signs]
    else:
        # The ordinary dispatcher skips FlipSign entirely when no
        # numerical route survives. Do not advance a CUDA RNG here.
        signs = [
            torch.empty(
                (*table.shape[:-2], 1, 0),
                dtype=torch.float64,
                device="cpu",
            )
            for table in sign_tables
        ]
    shuffle_tables = [
        TableTensor.from_tensor(
            torch.empty(
                (*local[i].shape[:-2], 0, len(names)),
                dtype=torch.float64,
                device="cpu",
            ),
            columns=names,
        )
        for i, names in enumerate(columns_by_member)
    ]
    # Share global permutation and selection with the native default recipe.
    global_route = copy.deepcopy(
        sp.Sequential(*tuple(recipe.features.children())[1:])
    )
    selected = global_route.fit_transform_ensemble(
        EnsembleTable.from_tables(
            shuffle_tables, member_table_ids=range(len(shuffle_tables))
        ),
        generator=generator,
    )
    plans = []
    target_parts = [[] for _ in range(partition.world_size)]
    for member in range(len(columns_by_member)):
        chosen = selected[member].numerical_columns
        plans.append((numeric_by_member[member], signs[member], chosen))
        target = targets[member]
        for rank in range(partition.world_size):
            start, end = partition.bounds(
                target.y.size(-2), rank, partition.world_size
            )
            target_parts[rank].append(target.y[..., start:end, :].clone())
    return plans, target_parts


def fit_sharded(
    prepared: PreparedInputs,
    x: Tensor | TableTensor | ColumnShard | None,
    y: Tensor | TableTensor | None,
    recipe: Recipe,
    num_estimators: int | None,
    generator: torch.Generator,
) -> list[PreparedContext]:
    """Fit complete owned columns, then exchange final model shards."""
    prepared.local_result(lambda: _check_recipe(recipe))
    raw = split_inputs(prepared, x, num_estimators, fitting=True, y=y)

    prepared.num_estimators = num_estimators
    prepared.local_raw_stypes = tuple(raw[i].stypes for i in range(len(raw)))

    def fit_target() -> tuple[MemberContext, ...]:
        assert x is not None
        assert y is not None
        if y.device.type != "cpu":
            raise ValueError(
                "Raw distributed targets must be on the source host"
            )
        # Reuse the standard target/output execution, including ensemble
        # locations and target inversion, without processing any features.
        target_recipe = copy.deepcopy(
            Recipe(target=recipe.target, output=recipe.output)
        )
        prepared.execution = RecipeExecution(target_recipe)
        source_table = x.table if isinstance(x, ColumnShard) else x
        dummy = torch.empty(
            (*source_table.shape[:-1], 0), dtype=torch.float32, device="cpu"
        )
        return prepared.execution.fit_transform(
            dummy,
            y,
            None,
            num_members=num_estimators,
            generator=generator,
        )

    targets = prepared.source_result(fit_target)
    # Source-input mode keeps the global schema on rank0. Share the dictionary
    # once per fit; ordered per-member metadata subsequently travels as IDs.
    names = (
        column_dictionary(prepared.raw_columns)
        if prepared.prepartitioned
        else prepared.broadcast(
            column_dictionary(prepared.raw_columns)
            if prepared.is_source
            else None
        )
    )
    processing_device = prepared.device

    prepared.local_route, local, metadata = prepared.local_result(
        lambda: _process_local(
            raw=raw,
            recipe=recipe,
            local_raw_stypes=prepared.local_raw_stypes,
            processing_device=processing_device,
            names=names,
        )
    )
    use_nccl = dist.get_backend(prepared.partition.group) == "nccl"
    gathered = gather_column_metadata(
        metadata,
        names,
        group=prepared.partition.group if use_nccl else prepared.group,
        device=prepared.device if use_nccl else torch.device("cpu"),
    )

    plan_and_targets = prepared.source_result(
        lambda: _draw_plan(
            raw_columns=prepared.raw_columns,
            partition=prepared.partition,
            local=local,
            gathered=gathered,
            targets=targets,
            recipe=recipe,
            generator=generator,
        )
    )
    plans = prepared.broadcast(
        plan_and_targets[0] if prepared.is_source else None
    )
    local_targets = prepared.scatter(
        plan_and_targets[1] if prepared.is_source else None
    )
    prepared.transport_owner_names = tuple(
        tuple(tuple(owner[member][0]) for owner in gathered)
        for member in range(len(local))
    )
    prepared.plans = plans
    prepared.local_signs = []
    signed = []
    for member, table in enumerate(local):
        numeric_names, signs, _chosen = plans[member]
        signs = signs.to(table.device)
        lookup = {name: index for index, name in enumerate(numeric_names)}
        local_sign = torch.ones(
            (*table.shape[:-2], 1, table.numerical.size(-1)),
            dtype=torch.float64,
            device=table.device,
        )
        for column, name in enumerate(table.columns[Stype.numerical]):
            if name in lookup:
                local_sign[..., column] = signs[..., lookup[name]]
        prepared.local_signs.append(local_sign)
        signed.append(
            table.replace_blocks(
                numerical=(table.numerical * local_sign).float()
            )
        )
    # Raw type lists travel in the same metadata payload. Reuse them for each
    # member instead of gathering Python type maps inside the exchange loop.
    input_types = [
        {
            name: stype
            for owner in gathered
            for names, stype in zip(
                owner[member][3:],
                (Stype.numerical, Stype.categorical),
                strict=True,
            )
            for name in names
        }
        for member in range(len(local))
    ]
    prepared.members = _exchange(
        prepared,
        signed,
        local_targets,
        fitting=True,
        input_types=input_types,
    )
    return prepared.members


def _exchange(
    prepared: PreparedInputs,
    local: list[TableTensor],
    targets: list[TableTensor] | None,
    *,
    fitting: bool,
    input_types: list[dict[str, Stype]] | None = None,
) -> list[Any]:
    partition = prepared.partition
    results = []
    for member, table in enumerate(local):
        names = tuple(prepared.plans[member][2])
        rows = table.size(-2)
        # Fit shards context rows. Every rank replays the full query batch.
        row_bounds = [
            partition.bounds(rows, rank, partition.world_size)
            if fitting
            else (0, rows)
            for rank in range(partition.world_size)
        ]
        data, mean = exchange_member(
            prepared,
            table.numerical,
            tuple(table.columns[Stype.numerical]),
            prepared.transport_owner_names[member],
            names,
            row_bounds,
        )
        output = TableTensor.from_tensor(data, columns=names)
        if not fitting:
            results.append(MemberQuery(output, None))
            continue
        assert targets is not None
        assert input_types is not None
        input_stypes = input_types[member]
        results.append(
            PreparedContext(
                context=MemberContext(
                    x=output,
                    y=targets[member],
                    x_context_only=None,
                    related_tables=None,
                    input_stypes=input_stypes,
                ),
                context_rows=rows,
                mean=mean,
            )
        )
    return results


def transform_sharded(
    prepared: PreparedInputs,
    x: Tensor | TableTensor | ColumnShard | None,
) -> list[MemberQuery]:
    """Apply fitted column transforms and assemble complete query rows."""
    raw = split_inputs(prepared, x, prepared.num_estimators, fitting=False)
    processing_device = prepared.device

    def transform_local() -> list[TableTensor]:
        on_device = raw.replace_groups(
            [
                cast(TableTensor, group.to(processing_device))
                for group in raw._iter_groups()
            ]
        )
        processed = prepared.local_route.transform_ensemble(on_device)
        local = []
        for member in range(len(processed)):
            table = processed[member]
            local.append(
                table.replace_blocks(
                    numerical=(
                        table.numerical
                        * prepared.local_signs[member].to(table.device)
                    ).float()
                )
            )
        return local

    local = prepared.local_result(transform_local)
    return cast(
        list[MemberQuery], _exchange(prepared, local, None, fitting=False)
    )
