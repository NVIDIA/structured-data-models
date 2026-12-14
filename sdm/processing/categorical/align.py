# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from typing import Literal, cast

import torch
from torch import Tensor

from sdm import (
    CategoricalTensor,
    ColumnarTensor,
    EnsembleTable,
    StringTensor,
    Stype,
    TableTensor,
)
from sdm.nn._buffer import BufferList
from sdm.processing import EnsembleProcessor
from sdm.relational.join import join_index
from sdm.tensor.categorical import _iter_categories
from sdm.tensor.var_len import _cat, _contiguous

_UNSIGNED_DTYPES = frozenset({torch.uint16, torch.uint32, torch.uint64})


class AlignCategories(EnsembleProcessor):
    """Align categorical columns to categories observed during fitting.

    A categorical column stores each value as an integer code indexing an
    ordered list of categories. Separately created tables can use different
    codes for the same value. Fitting learns the category list for each column,
    and transforming remaps another table to use it. Missing values and
    categories not retained during fitting receive code ``-1``.

    Args:
        sort_by: How to order fitted categories.
            ``"code"`` keeps observed categories in original order.
            ``"frequency"`` orders observed categories by descending frequency.
            ``"value"`` orders observed categories by ascending value.
        min_frequency: Minimum number of observations required to retain a
            category. Values of rarer categories receive code ``-1``.
            Must be positive.

    >>> import pandas as pd
    >>> import sdm
    >>> from sdm.processing import AlignCategories
    >>> table1 = sdm.TableTensor.from_pandas(
    ...     pd.DataFrame({"color": ["red", "blue", "red"]}),
    ...     stypes={"color": "categorical"},
    ... )
    >>> table2 = sdm.TableTensor.from_pandas(
    ...     pd.DataFrame({"color": ["blue", "green", None]}),
    ...     stypes={"color": "categorical"},
    ... )
    >>> table1.categorical.categories[0].tolist()
    ['red', 'blue']
    >>> table2.categorical.categories[0].tolist()
    ['blue', 'green']
    >>> table2.categorical.code[:, 0].tolist()
    [0, 1, -1]
    >>> processor = AlignCategories().fit(table1)
    >>> table2 = processor.transform(table2)
    >>> table2.categorical.categories[0].tolist()
    ['red', 'blue']
    >>> table2.categorical.code[:, 0].tolist()
    [1, -1, -1]

    Here, ``"blue"`` changes from code ``0`` to ``1``, while unseen
    ``"green"`` and the missing value use ``-1``.
    """

    handles_stypes = (Stype.categorical,)
    requires_fit = True

    def __init__(
        self,
        sort_by: Literal["code", "frequency", "value"] = "code",
        *,
        min_frequency: int = 1,
    ) -> None:
        super().__init__()
        if min_frequency <= 0:
            raise ValueError("min_frequency must be positive")
        self.sort_by = sort_by
        self.min_frequency = min_frequency
        self._categories: BufferList[BufferList[Tensor]] = BufferList()

    def _fit_columns(
        self,
        table: TableTensor,
        *,
        align_codes: bool,
    ) -> tuple[tuple[tuple[Tensor, ...], ...], Tensor | None]:
        codes = table.categorical.code
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        assert codes.dim() == 3 or codes.size(-1) == 0
        categories = tuple(_iter_categories(table.categorical))
        lengths = [category.numel() for category in categories]
        total = sum(lengths)
        batch_size = codes.size(0)
        if total == 0:
            return (categories,) * batch_size, (
                torch.full_like(codes, -1) if align_codes else None
            )

        # Flatten column-local category codes into one disjoint vocabulary.
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        offsets = torch.tensor(boundaries, device=codes.device)
        mask = codes >= 0
        # Otherwise a code outside its vocabulary could map to another column.
        if (codes >= offsets.diff()).any():
            raise ValueError("Categorical code exceeds its column vocabulary")
        indices = torch.where(mask, codes.long() + offsets[:-1], 0).flatten(1)
        counts = codes.new_zeros((batch_size, total))
        counts.scatter_add_(1, indices, mask.to(codes.dtype).flatten(1))

        sorted_columns: tuple[tuple[Tensor, Tensor], ...] = ()
        if (
            self.sort_by == "value"
            and len(categories) > 1
            and categories[0].dtype not in _UNSIGNED_DTYPES
            and all(
                not isinstance(category, StringTensor)
                and category.dtype == categories[0].dtype
                and category.device == categories[0].device
                and category.shape == categories[0].shape
                for category in categories
            )
        ):
            values, permutations = torch.stack(categories).sort(dim=-1)
            sorted_columns = tuple(
                zip(values.unbind(0), permutations.unbind(0))
            )
        orders = []
        ordered_categories = []
        for i, category in enumerate(categories):
            if self.sort_by == "frequency":
                order = counts[:, boundaries[i] : boundaries[i + 1]].argsort(
                    dim=1,
                    descending=True,
                    stable=True,
                )
                ordered_categories.append(category)
            elif self.sort_by == "value":
                if sorted_columns:
                    ordered, perm = sorted_columns[i]
                elif category.is_cuda and category.dtype in _UNSIGNED_DTYPES:
                    key = category.to(torch.int64)
                    if category.dtype == torch.uint64:
                        key = key.bitwise_xor(torch.iinfo(torch.int64).min)
                    perm = key.argsort()
                    ordered = category.index_select(0, perm)
                else:
                    ordered, perm = category.sort()
                ordered_categories.append(ordered)
                order = perm.expand(batch_size, -1)
            else:
                assert self.sort_by == "code"
                order = torch.arange(lengths[i], device=codes.device).expand(
                    batch_size,
                    -1,
                )
                ordered_categories.append(category)
            orders.append(order + boundaries[i])
        order = torch.cat(orders, dim=1)
        observed = counts.gather(1, order) >= self.min_frequency
        prefix = torch.nn.functional.pad(
            observed.cumsum(dim=1, dtype=codes.dtype),
            (1, 0),
        )
        column_prefix = prefix.index_select(1, offsets)
        # Ragged vocabulary sizes cross the API boundary together, once.
        kept = column_prefix.diff(dim=1).flatten().tolist()
        if self.sort_by == "code" and all(
            size == lengths[i % len(lengths)] for i, size in enumerate(kept)
        ):
            return (categories,) * batch_size, (
                torch.where(mask, codes, -1) if align_codes else None
            )
        selected = order[observed].split(kept)
        categories_by_batch = []
        for batch_index in range(batch_size):
            batch_categories = []
            for i, category in enumerate(categories):
                index = batch_index * len(categories) + i
                if kept[index] == lengths[i] and self.sort_by != "frequency":
                    batch_categories.append(ordered_categories[i])
                else:
                    local = selected[index] - boundaries[i]
                    if category.dtype in _UNSIGNED_DTYPES and category.is_cpu:
                        batch_categories.append(category[local])
                    else:
                        batch_categories.append(
                            category.index_select(0, local)
                        )
            categories_by_batch.append(tuple(batch_categories))
        fitted_categories = tuple(categories_by_batch)
        if not align_codes:
            return fitted_categories, None
        starts = column_prefix[:, :-1].repeat_interleave(
            torch.tensor(lengths, device=codes.device),
            dim=1,
            output_size=total,
        )
        rank = prefix[:, 1:] - starts - 1
        lookup = torch.full_like(counts, -1)
        lookup.scatter_(1, order, torch.where(observed, rank, -1))
        aligned = lookup.gather(1, indices).view_as(codes)
        return fitted_categories, torch.where(mask, aligned, -1)

    def _fit_and_align(
        self,
        table: TableTensor,
    ) -> tuple[tuple[tuple[Tensor, ...], ...], tuple[TableTensor, ...]]:
        fitted_categories, aligned_codes = self._fit_columns(
            table,
            align_codes=True,
        )
        assert aligned_codes is not None
        return fitted_categories, self._replace_codes(
            table, aligned_codes, fitted_categories
        )

    @staticmethod
    def _replace_codes(
        table: TableTensor,
        codes: Tensor,
        categories: Sequence[Sequence[Tensor]],
    ) -> tuple[TableTensor, ...]:
        single_table = table.categorical.code.dim() == 2
        return tuple(
            (table if single_table else table[index]).replace_blocks(
                categorical=CategoricalTensor(
                    codes[index], categories=tuple(values)
                ),
            )
            for index, values in enumerate(categories)
        )

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        assert table.dim() == 2
        fitted_categories, _ = self._fit_columns(
            table,
            align_codes=False,
        )
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )

    def _fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        assert table.dim() == 2
        fitted_categories, aligned_tables = self._fit_and_align(table)
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )
        return aligned_tables[0]

    def _transform(self, table: TableTensor) -> TableTensor:
        assert table.dim() == 2
        return self._align_to_categories(
            table,
            cast(Sequence[Sequence[Tensor]], self._categories),
        )[0]

    @staticmethod
    def _member_table_ids(
        ensemble_table: EnsembleTable,
    ) -> tuple[int, ...]:
        group_offsets = []
        offset = 0
        for group in ensemble_table._iter_groups():
            group_offsets.append(offset)
            offset += group.size(0)

        # TODO: Replace this private access with a public EnsembleTable
        # operation returning flattened tables and member table IDs.
        return tuple(
            group_offsets[group_index] + position
            for group_index, position in ensemble_table._locations
        )

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        fitted_categories = []
        for group in ensemble_table._iter_groups():
            group_categories, _ = self._fit_columns(
                group,
                align_codes=False,
            )
            fitted_categories.extend(group_categories)
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )

    def _fit_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> EnsembleTable:
        fitted_categories = []
        aligned_tables = []
        for group in ensemble_table._iter_groups():
            group_categories, group_tables = self._fit_and_align(group)
            fitted_categories.extend(group_categories)
            aligned_tables.extend(group_tables)

        member_table_ids = self._member_table_ids(ensemble_table)
        output = ensemble_table.replace_tables(
            tables=aligned_tables,
            member_table_ids=member_table_ids,
        )
        self._categories = BufferList(
            BufferList(categories) for categories in fitted_categories
        )
        return output

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        table_ids = self._member_table_ids(ensemble_table)
        aligned_tables = []
        offset = 0
        for group in ensemble_table._iter_groups():
            end = offset + group.size(0)
            aligned_tables.extend(
                self._align_to_categories(
                    group,
                    tuple(
                        cast(Sequence[Tensor], self._categories[index])
                        for index in range(offset, end)
                    ),
                )
            )
            offset = end

        return ensemble_table.replace_tables(
            tables=aligned_tables,
            member_table_ids=table_ids,
        )

    @staticmethod
    def _string_category_lookups(
        input_categories: tuple[StringTensor, ...],
        fitted_categories: tuple[Tensor, ...],
        codes: Tensor,
    ) -> tuple[Tensor, ...]:
        if not input_categories:
            return ()
        # StringTensor does not handle this custom op. Pass its underlying
        # tensors and layout without copying the string data.
        inputs, input_layout = _flatten_strings(input_categories)
        fitted, fitted_layout = _flatten_strings(fitted_categories)
        lookup = _string_category_lookup(
            inputs=inputs,
            input_layout=input_layout,
            fitted=fitted,
            fitted_layout=fitted_layout,
            codes=codes,
        )
        return lookup.split(
            [category.numel() for category in input_categories]
        )

    def _category_lookup(
        self,
        input_categories: Tensor,
        fitted_categories: Tensor,
        codes: Tensor,
    ) -> Tensor:
        if fitted_categories.numel() == 0:
            return codes.new_full(input_categories.shape, -1)

        comparable_categories = input_categories
        sorted_categories = fitted_categories
        if (
            comparable_categories.dtype == torch.bool
            or comparable_categories.dtype in _UNSIGNED_DTYPES
        ):
            comparable_categories = comparable_categories.to(torch.int64)
            sorted_categories = sorted_categories.to(torch.int64)

        perm = None
        if self.sort_by != "value" or input_categories.dtype == torch.uint64:
            sorted_categories, perm = sorted_categories.sort()
        position = torch.searchsorted(
            sorted_categories,
            comparable_categories,
        )
        position = position.clamp(max=sorted_categories.size(-1) - 1)
        match = sorted_categories.gather(-1, position) == comparable_categories
        result = position if perm is None else perm.gather(-1, position)
        return torch.where(match, result.to(codes.dtype), -1)

    def _align_to_categories(
        self,
        table: TableTensor,
        fitted_categories: Sequence[Sequence[Tensor]],
    ) -> tuple[TableTensor, ...]:
        codes = table.categorical.code
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        categories = tuple(_iter_categories(table.categorical))
        lengths = [category.numel() for category in categories]
        total = sum(lengths)
        if total > 0:
            limits = torch.tensor(lengths, device=codes.device)
            if (codes >= limits).any():
                raise ValueError(
                    "Categorical code exceeds its column vocabulary"
                )
        if all(
            all(actual is fitted for actual, fitted in zip(categories, values))
            for values in fitted_categories
        ):
            aligned_codes = (
                codes.clamp_min(-1)
                if total > 0
                else torch.full_like(codes, -1)
            )
            return self._replace_codes(table, aligned_codes, fitted_categories)
        aligned_codes = torch.full_like(codes, -1)
        # Keyed by the fitted categories themselves, as `id()` would bind
        # compiled code to the tensors of a single fit.
        lookups_by_column: list[dict[Tensor, Tensor]] = [
            {} for _ in range(codes.size(-1))
        ]
        requests: dict[
            tuple[torch.dtype, torch.dtype, int, int] | None,
            list[tuple[int, Tensor, Tensor]],
        ] = {}
        for column_index, input_categories in enumerate(
            _iter_categories(table.categorical)
        ):
            if input_categories.numel() == 0:
                continue

            lookup_by_categories = lookups_by_column[column_index]
            pending_categories: set[Tensor] = set()
            for batch_categories in fitted_categories:
                column_categories = batch_categories[column_index]
                if (
                    column_categories in lookup_by_categories
                    or column_categories in pending_categories
                ):
                    continue
                if column_categories.numel() == 0:
                    lookup_by_categories[column_categories] = codes.new_full(
                        (input_categories.numel(),),
                        -1,
                    )
                    continue
                if isinstance(input_categories, StringTensor) != isinstance(
                    column_categories, StringTensor
                ):
                    raise NotImplementedError(
                        "Cannot align string categories with non-string "
                        "categories"
                    )
                pending_categories.add(column_categories)
                key = (
                    None
                    if isinstance(input_categories, StringTensor)
                    else (
                        input_categories.dtype,
                        column_categories.dtype,
                        input_categories.numel(),
                        column_categories.numel(),
                    )
                )
                requests.setdefault(key, []).append(
                    (column_index, input_categories, column_categories)
                )

        for key, group in requests.items():
            inputs = tuple(actual for _, actual, _ in group)
            fitted = tuple(values for _, _, values in group)
            if key is None:
                lookups = self._string_category_lookups(
                    input_categories=cast(tuple[StringTensor, ...], inputs),
                    fitted_categories=fitted,
                    codes=codes,
                )
            elif len(group) == 1:
                lookups = (self._category_lookup(inputs[0], fitted[0], codes),)
            else:
                lookups = self._category_lookup(
                    torch.stack(inputs), torch.stack(fitted), codes
                ).unbind(0)
            for (column_index, _, values), lookup in zip(
                group, lookups, strict=True
            ):
                lookups_by_column[column_index][values] = lookup

        if total > 0:
            offsets = []
            offset = 0
            for length in lengths:
                offsets.append(offset)
                offset += length
            lookup = torch.stack(
                [
                    torch.cat(
                        [
                            lookups_by_column[i][batch_categories[i]]
                            for i, length in enumerate(lengths)
                            if length > 0
                        ]
                    )
                    for batch_categories in fitted_categories
                ]
            )
            mask = codes >= 0
            indices = codes.long() + torch.tensor(offsets, device=codes.device)
            indices = torch.where(mask, indices, 0).flatten(1)
            aligned_codes = torch.where(
                mask,
                lookup.gather(1, indices).view_as(codes),
                -1,
            )

        return self._replace_codes(table, aligned_codes, fitted_categories)

    def __repr__(self, *, indent: int = 0) -> str:
        arguments = []
        if self.sort_by != "code":
            arguments.append(f"sort_by={self.sort_by!r}")
        if self.min_frequency != 1:
            arguments.append(f"min_frequency={self.min_frequency!r}")
        if not arguments:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}({', '.join(arguments)})"
        )


def _flatten_strings(
    categories: tuple[Tensor, ...],
) -> tuple[list[Tensor | None], list[int]]:
    """Pack vocabulary tensors and their (length, stride, offset) metadata."""
    tensors: list[Tensor | None] = []
    layout: list[int] = []
    for category in categories:
        category = cast(StringTensor, category)
        tensors.extend((category._data, category._offset, category._valid))
        layout.extend(
            (
                category.numel(),
                category.stride(0),
                category._logical_storage_offset,
            )
        )
    return tensors, layout


def _unflatten_strings(
    tensors: list[Tensor | None], layout: list[int]
) -> tuple[StringTensor, ...]:
    """Rebuild string views over the same tensors for the join."""
    return tuple(
        StringTensor(
            data=cast(Tensor, tensors[3 * i]),
            offset=cast(Tensor, tensors[3 * i + 1]),
            valid=tensors[3 * i + 2],
            size=(layout[3 * i],),
            stride=(layout[3 * i + 1],),
            storage_offset=layout[3 * i + 2],
        )
        for i in range(len(layout) // 3)
    )


def _concatenate_strings(categories: tuple[StringTensor, ...]) -> StringTensor:
    # Calling torch.cat here fails on StringTensor during compiled execution.
    # Call SDM's concatenation implementation directly.
    contiguous = tuple(
        category if category.is_contiguous() else _contiguous(category)
        for category in categories
    )
    return cast(StringTensor, _cat(contiguous))


@torch.library.custom_op("sdm::string_category_lookup", mutates_args=())
def _string_category_lookup(
    inputs: list[Tensor | None],
    input_layout: list[int],
    fitted: list[Tensor | None],
    fitted_layout: list[int],
    codes: Tensor,
) -> Tensor:
    """Keep the backend join's dynamic row pairs inside a fixed-size lookup."""
    input_categories = _unflatten_strings(inputs, input_layout)
    fitted_categories = _unflatten_strings(fitted, fitted_layout)
    # Pair IDs for each input category: (total_input_categories,).
    left_pair = torch.cat(
        [
            codes.new_full((categories.numel(),), pair_index)
            for pair_index, categories in enumerate(input_categories)
        ]
    )
    # Pair IDs for each fitted category: (total_fitted_categories,).
    right_pair = torch.cat(
        [
            codes.new_full((categories.numel(),), pair_index)
            for pair_index, categories in enumerate(fitted_categories)
        ]
    )
    left_index, right_index = join_index(
        left_table=TableTensor(
            columns={"id": ("pair", "value")},
            id=ColumnarTensor(
                (left_pair, _concatenate_strings(input_categories)),
            ),
        ),
        right_table=TableTensor(
            columns={"id": ("pair", "value")},
            id=ColumnarTensor(
                (right_pair, _concatenate_strings(fitted_categories)),
            ),
        ),
        left_keys=["pair", "value"],
        right_keys=["pair", "value"],
        dtype=codes.dtype,
    )
    fitted_codes = torch.cat(
        [
            torch.arange(
                categories.numel(),
                dtype=codes.dtype,
                device=codes.device,
            )
            for categories in fitted_categories
        ]
    )
    # Fitted code for each input category: (total_input_categories,).
    lookup = codes.new_full(
        (sum(categories.numel() for categories in input_categories),),
        -1,
    )
    lookup[left_index] = fitted_codes[right_index]
    return lookup


@_string_category_lookup.register_fake
def _string_category_lookup_fake(
    inputs: list[Tensor | None],
    input_layout: list[int],
    fitted: list[Tensor | None],
    fitted_layout: list[int],
    codes: Tensor,
) -> Tensor:
    # E.g. inputs ["red", "blue", "unknown"], fitted ["blue", "red"]:
    # real lookup [1, 0, -1]; the fake result only describes its shape (3,).
    return codes.new_empty((sum(input_layout[::3]),))
