# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic shapes of a compiled :meth:`~sdm.models.ICLModel.predict`."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor

import sdm.processing as sp
from sdm import EnsembleTable, Stype, TableTensor
from sdm.processing.base import TensorOp
from sdm.processing.common.sequential import _chain_tensor_ops
from sdm.tensor.var_len import _mark_dynamic

if TYPE_CHECKING:
    from sdm.models.base.icl import ICLModel


def compile_predict(
    model: ICLModel,
    dynamic_dims: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Callable[..., TableTensor]:
    r"""Compile ``model.predict`` using :func:`torch.compile`.

    One graph serves queries and fits of any size along the dynamic
    dimensions, with any lists of categories, except that a size of zero or
    one compiles a graph of its own, *e.g.*, for a categorical column that
    holds a single category or only missing values in the query or in the
    context. Queries that declare the categories of the context, *e.g.*, a
    pandas ``Categorical`` with fixed categories, avoid it. With dynamic
    dimensions, a query without rows is predicted without the graph.

    Args:
        model: The model.
        dynamic_dims: The dimensions of the query to mark as dynamic
            instead of the default of ``model``, *e.g.*, ``(-2,)`` for the
            rows. The tensors that ``fit`` saved follow the query: with
            ``-2``, the context rows are dynamic as well. ``()`` marks none:
            the shapes are static, and every new shape compiles another
            graph. A dimension that the model cannot keep dynamic fails to
            compile.
        **kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the marked
            dimensions are dynamic. ``isolate_recompiles`` defaults to
            ``True``, since all models would otherwise share one recompile
            limit.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    compiled = torch.compile(model.predict, **kwargs)
    if dynamic_dims is None:
        dynamic_dims = model._default_dynamic_dims()
    # Without dynamic dimensions, none of the steps below are needed.
    if not dynamic_dims:
        return compiled
    for patch in model._dynamic_compile_patches():
        compiled = patch(compiled)

    def predict(
        x: Tensor | TableTensor,  # [..., R, D]
        *args: Any,
        **kwargs: Any,
    ) -> TableTensor:
        rows = x.size(-2)
        cache = model._cache
        if rows == 0 or cache is None:
            return model.predict(x, *args, **kwargs)
        # Counted from the last dimension, *e.g.*, `{-2}` for the rows, as the
        # tensors that `fit` saved declare theirs.
        dims = {dim % x.dim() - x.dim() for dim in dynamic_dims}
        # A graph specializes on sizes of zero and one, so a single row is
        # repeated if the rows are dynamic, unless callbacks see the rows.
        # Without a copy, queries that are different slices of one table, such
        # as `table[40:]` and `table[41:44]`, recompile or fail to compile.
        repeat = rows == 1 and -2 in dims and not kwargs.get("callbacks")
        x = x.clone(memory_format=torch.contiguous_format)
        if repeat:
            x = torch.cat([x, x], dim=-2)
        _mark_query(x, dims)
        cache._mark_dynamic(dims)
        out = compiled(x, *args, **kwargs)
        return out[..., :1, :] if repeat else out

    return predict


def _mark_query(x: Tensor, dims: set[int]) -> None:
    for dim in dims:
        dim %= x.dim()
        if isinstance(x, TableTensor):
            x._mark_dynamic(dim)
        else:
            torch._dynamo.mark_dynamic(x, dim)
    if isinstance(x, TableTensor):
        # Like the fitted lists of categories, the lists of the query follow
        # its data.
        for categories in x.categorical.categories:
            _mark_dynamic(categories, 0)


def compile_component(
    fn: Callable[..., Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    r"""Compile a component of predict using :func:`torch.compile`.

    A component is a step of predict that computes on tensors, *e.g.*, the
    model of one estimator batch. :meth:`~sdm.models.ICLModel._predict` calls
    components in place of its default steps, and runs the rest as plain
    Python: the checks of the input, the loop over estimator batches, the
    copy of the fitted cache to the device and the stacking of the outputs of
    the estimators.

    The compiled code of a component assumes the Python values among its
    inputs, *e.g.*, names of columns, and sizes of zero and one, and compiles
    again when they change. Keep both out of components, so that fits on
    other data reuse the compiled code.

    Args:
        fn: The component.
        kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the sizes that
            are marked, *e.g.*, by :func:`torch._dynamo.maybe_mark_dynamic`,
            may change without compiling again; with ``True``, all sizes may.
            ``isolate_recompiles`` defaults to ``True``, as the components
            compiled from one function, *e.g.*, the models of two tasks,
            would otherwise share one limit on the number of compilations.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    # A copy, as `torch.compile` removes some entries of the options.
    if kwargs.get("options") is not None:
        kwargs["options"] = dict(kwargs["options"])
    # Each size on its own: sizes that are equal in the first call, e.g., 8
    # rows and 8 columns, would otherwise be one variable of the compiled
    # code, which compiles again once they differ.
    return torch.fx.experimental._config.patch(use_duck_shape=False)(
        torch.compile(fn, **kwargs)
    )


def compile_features(**kwargs: Any) -> Callable[..., EnsembleTable]:
    r"""Compile the tensor ops of the fitted feature processors.

    The returned function is called with the fitted feature processors of a
    recipe and a query, and transforms the query as their
    ``transform_ensemble`` does, see
    :meth:`~sdm.processing.execution.RecipeExecution.transform`. The work is
    split in two:

    * Compiled: the tensor ops of the processors, see
      :meth:`~sdm.processing.EnsembleProcessor._member_tensor_ops`. They run
      on the numerical columns of each ensemble member as one tensor, see
      :attr:`~sdm.TableTensor.blocks`, once per route of the
      :class:`~sdm.processing.StypeDispatch`, *i.e.*, the processors of one
      stype, and once for the processors after the dispatch.
    * Plain Python: the names of the columns and the processors without
      tensor ops. For example, the categorical route turns categories into
      numerical columns in Python, with ``AlignCategories``,
      ``AddCategoryCounts`` and ``ToNumerical``, and runs the rest of its
      processors compiled. Columns without a route, *e.g.*, text, pass
      through the dispatch unchanged, and the processors after it transform
      them as tables.

    The compiled code sees no names of columns, so fits on other tables
    reuse it. Two cases run uncompiled: a route with less than two columns
    before or after its ops, as the compiled code would assume that number,
    and feature processors other than ``Sequential(..., StypeDispatch(...),
    ...)`` with tensor ops after the dispatch.

    Args:
        kwargs: Keyword arguments passed to :func:`compile_component`.
            ``dynamic`` defaults to ``True``, as every size of the columns
            and of the fitted tensors follows the data. ``recompile_limit``
            defaults to 32, as each list of ops, *e.g.*, of a route, is
            compiled on its own.

    Returns:
        The function, to pass as ``features`` to
        :meth:`~sdm.models.ICLModel._predict`.
    """
    kwargs = {"dynamic": True, "recompile_limit": 32} | kwargs
    return partial(
        _transform_features, compile_component(_apply_ops, **kwargs)
    )


class _Route(NamedTuple):
    """The processors of :class:`~sdm.processing.StypeDispatch` for a stype.

    ``head`` runs first, on tables, until the columns are numerical. ``ops``
    then run on the numerical columns as a tensor.
    """

    stype: Stype
    head: tuple[sp.EnsembleProcessor, ...]
    #: The names of the columns and the places of the members after ``head``,
    #: for which ``ops`` were made.
    layout: tuple[Any, ...]
    ops: tuple[tuple[TensorOp, ...], ...]  # per member
    #: Whether ``ops`` run compiled: only if every member has at least two
    #: columns before and after them.
    compiled: bool


class _FeaturePlan(NamedTuple):
    """The fitted feature processors, split into Python steps and tensor ops.

    For the processors ``Sequential(*head, dispatch, *tail)``, ``head`` runs
    on tables, and then each of the ``routes`` of ``dispatch``. ``ops``, the
    tensor ops of ``tail``, run on the numerical columns of all routes side
    by side, whose names after ``ops`` are ``columns``. ``tail`` itself runs
    on tables only for the columns without a route, *e.g.*, text.
    """

    #: The columns of the query that the plan was made for.
    query_columns: tuple[tuple[tuple[Stype, tuple[str, ...]], ...], ...]
    head: tuple[sp.EnsembleProcessor, ...]
    dispatch: sp.StypeDispatch
    routes: tuple[_Route, ...]
    tail: tuple[sp.EnsembleProcessor, ...]
    ops: tuple[tuple[TensorOp, ...], ...]  # per member
    columns: tuple[tuple[str, ...], ...]  # per member


# The plan of each fitted feature processor, `None` if it runs uncompiled.
_plans: weakref.WeakKeyDictionary[sp.EnsembleProcessor, _FeaturePlan | None]
_plans = weakref.WeakKeyDictionary()


def _transform_features(
    apply_ops: Callable[..., list[Tensor]],
    processor: sp.EnsembleProcessor,
    ensemble_table: EnsembleTable,
) -> EnsembleTable:
    # A plan is made for the names of the columns of a query, and made again
    # when they change. Processors without a plan stay uncompiled.
    plan = _plans.get(processor)
    if processor not in _plans or (
        plan is not None and plan.query_columns != _columns(ensemble_table)
    ):
        plan = _plans[processor] = _feature_plan(processor, ensemble_table)
    if plan is None:
        return processor.transform_ensemble(ensemble_table)

    for child in plan.head:
        ensemble_table = child.transform_ensemble(ensemble_table)
    outs = []
    for route in plan.routes:
        table = ensemble_table.select_stypes(route.stype)
        for child in route.head:
            table = child.transform_ensemble(table)
        # The ops were made for the names of the columns in the plan, as the
        # compiled code does not see names.
        assert _layout(table) == route.layout
        groups = [group.numerical for group in table._iter_groups()]
        # Copies: the compiled code assumes whether its inputs are views,
        # their strides and whether they are inference tensors, all of which
        # vary between queries.
        blocks = [
            groups[group_id][position : position + 1].clone(
                memory_format=torch.contiguous_format
            )
            for group_id, position in table._locations
        ]
        apply = apply_ops if route.compiled else _apply_ops
        outs.append(apply(blocks, route.ops))
    blocks = apply_ops(
        [torch.cat(member, dim=-1) for member in zip(*outs, strict=True)],
        plan.ops,
    )
    # Columns without a route, e.g., text, pass through the dispatch. The
    # processors after it transform them as tables, which have no numerical
    # columns, and the numerical columns from the ops are added back.
    remainder = plan.dispatch._remainder_ensemble(ensemble_table)
    for child in plan.tail:
        remainder = child.transform_ensemble(remainder)
    tables = []
    for member_id, (columns, block) in enumerate(
        zip(plan.columns, blocks, strict=True)
    ):
        table = remainder[member_id]
        tables.append(
            TableTensor(
                columns=dict(table.column_groups) | {Stype.numerical: columns},
                **dict(TableTensor.items(table)) | {Stype.numerical: block[0]},
            )
        )
    return EnsembleTable.from_tables(
        tables=tables,
        member_table_ids=range(len(tables)),
    )


def _apply_ops(
    blocks: Sequence[Tensor],  # per member [1, ..., R, C]
    ops: Sequence[Sequence[TensorOp]],  # per member
) -> list[Tensor]:  # per member [1, ..., R, C]
    outs = []
    for x, member_ops in zip(blocks, ops, strict=True):
        # TODO: Split the rows, as the transforms of `RankGaussian` and
        # `ClipSigma` do, to bound the memory of large queries.
        for fn, args in member_ops:
            x = fn(x, *args)
        outs.append(x)
    return outs


def _columns(
    ensemble_table: EnsembleTable,
) -> tuple[tuple[tuple[Stype, tuple[str, ...]], ...], ...]:
    return tuple(
        group.column_groups for group in ensemble_table._iter_groups()
    )


def _layout(ensemble_table: EnsembleTable) -> tuple[Any, ...]:
    return _columns(ensemble_table), ensemble_table._locations


def _feature_plan(
    processor: sp.EnsembleProcessor,
    ensemble_table: EnsembleTable,
) -> _FeaturePlan | None:
    # Supported: `Sequential(*head, StypeDispatch, *tail)`, where every
    # processor of `tail` has tensor ops, and every stype of the query with a
    # route was fitted with it. Other stypes, e.g., text, pass through.
    children = list(processor) if isinstance(processor, sp.Sequential) else []
    dispatches = [
        child for child in children if isinstance(child, sp.StypeDispatch)
    ]
    if not dispatches:
        return None
    dispatch = dispatches[0]
    cut = children.index(dispatch)
    query_columns = _columns(ensemble_table)
    head = tuple(children[:cut])
    for child in head:
        ensemble_table = child.transform_ensemble(ensemble_table)
    active = dispatch._active_routes
    # Numerical columns need a route: if they passed through, the ops of
    # `tail` would have to run on them as well.
    if active is None or any(
        str(stype) not in active
        and (str(stype) in dispatch.processors or stype == Stype.numerical)
        for group in ensemble_table._iter_groups()
        for stype in group.active_stypes
    ):
        return None

    routes = []
    columns: list[tuple[str, ...]] = [()] * len(ensemble_table)
    for stype in active:
        route = dispatch.processors[stype]
        rest = list(route) if isinstance(route, sp.Sequential) else [route]
        table = ensemble_table.select_stypes(stype)
        # The processors of the route run on tables, one by one, until the
        # table has only numerical columns and all the remaining processors
        # have tensor ops, e.g., after `ToNumerical` in the categorical route.
        route_head: list[sp.EnsembleProcessor] = []
        while True:
            in_columns = [
                table[i].numerical_columns for i in range(len(table))
            ]
            numerical = all(
                group.active_stypes <= {Stype.numerical}
                for group in table._iter_groups()
            )
            found = _member_ops(rest, in_columns) if numerical else None
            if found is not None:
                break
            if not rest:
                return None
            route_head.append(rest.pop(0))
            table = route_head[-1].transform_ensemble(table)
        ops, out_columns = found
        widths = [len(names) for names in (*in_columns, *out_columns)]
        routes.append(
            _Route(
                stype=Stype(stype),
                head=tuple(route_head),
                layout=_layout(table),
                ops=ops,
                compiled=min(widths) > 1,
            )
        )
        columns = [a + b for a, b in zip(columns, out_columns, strict=True)]

    tail = tuple(children[cut + 1 :])
    found = _member_ops(tail, columns)
    if found is None:
        return None
    return _FeaturePlan(
        query_columns=query_columns,
        head=head,
        dispatch=dispatch,
        routes=tuple(routes),
        tail=tail,
        ops=found[0],
        columns=found[1],
    )


def _member_ops(
    processors: Sequence[sp.EnsembleProcessor],
    columns: Sequence[tuple[str, ...]],  # per member
) -> (
    tuple[tuple[tuple[TensorOp, ...], ...], tuple[tuple[str, ...], ...]] | None
):
    # Per member: the ops of `processors`, one after the other, and the names
    # of the columns after them. `None` if a processor has no ops for some
    # member.
    ops, out_columns = [], []
    for member_id, member_columns in enumerate(columns):
        found = _chain_tensor_ops(processors, member_id, member_columns)
        if found is None:
            return None
        ops.append(found[0])
        out_columns.append(found[1])
    return tuple(ops), tuple(out_columns)
