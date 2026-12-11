# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured data modeling primitives."""

__lazy_modules__ = {
    "sdm.models",
    "sdm._compile",
    "sdm.evaluation",
    "sdm.explain",
    "sdm.prior",
}

from importlib.metadata import PackageNotFoundError, version

from sdm._constants import NaT
from sdm.stype import Stype, StypeLike, infer_stypes
from sdm.task import Task, TaskLike
from sdm.tensor import (
    VarLenTensor,
    StringTensor,
    NullableTensor,
    CategoricalTensor,
    ColumnarTensor,
    TableTensor,
)
from sdm.ensemble import EnsembleData, EnsembleTensor, EnsembleTable, TableLike
from sdm.relational import (
    Relationship,
    RelationalData,
    TaskLink,
    RelatedTables,
)
from sdm.processing import Recipe

import sdm.models as models
from sdm._compile import compile
import sdm.evaluation as evaluation
import sdm.explain as explain
import sdm.prior as prior

try:
    __version__ = version("structured-data-models")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "NaT",
    "Stype",
    "StypeLike",
    "Task",
    "TaskLike",
    "infer_stypes",
    "VarLenTensor",
    "StringTensor",
    "NullableTensor",
    "CategoricalTensor",
    "ColumnarTensor",
    "TableTensor",
    "EnsembleData",
    "EnsembleTensor",
    "EnsembleTable",
    "TableLike",
    "Relationship",
    "RelationalData",
    "TaskLink",
    "RelatedTables",
    "Recipe",
    "models",
    "compile",
    "evaluation",
    "explain",
    "prior",
    "__version__",
]
