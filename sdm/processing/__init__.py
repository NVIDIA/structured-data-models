# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Processors for structured data tables."""

from sdm.processing.base import Processor, InvertibleMixin
from sdm.processing.ensemble import (
    EnsembleProcessor,
    EnsembleInvertibleMixin,
)
from sdm.processing.target import TargetAwareEnsembleProcessor
from sdm.processing.series import SeriesEnsembleProcessor
from sdm.processing.common import (
    Identity,
    Callable,
    Sequential,
    DropStypes,
    StypeDispatch,
    TaskDispatch,
    TableDispatch,
    EnsembleProcessorAdapter,
    Choice,
    ToNumerical,
    ShuffleColumns,
    SelectColumns,
)
from sdm.processing.text import TFIDF, SentenceTransformer, TILE
from sdm.processing.numerical import (
    Cast,
    Clip,
    ClipQuantiles,
    ClipSigma,
    ImputeMean,
    ImputeConstant,
    PowerTransform,
    QuantileTransform,
    RankGaussian,
    Standardize,
    RobustScale,
    MinMaxScale,
    FlipSign,
    Asinh,
    DropConstantColumns,
    PCA,
    RandomProjection,
    Detrend,
    Interpolate,
)
from sdm.processing.categorical import (
    AlignCategories,
    ShuffleCategories,
    ImputeMode,
    ToOneHot,
    AddCategoryCounts,
    DropHighCardinalityColumns,
)
from sdm.processing.datetime import AddCalendarFields
from sdm.processing.output import (
    AverageEstimators,
    Softmax,
    SortQuantiles,
    ClipNonnegative,
    RoundIntegers,
    KeepFirstEstimatorAtZeroMinimum,
)
from sdm.processing.recipe import Recipe

__all__ = [
    "Processor",
    "InvertibleMixin",
    "EnsembleProcessor",
    "EnsembleInvertibleMixin",
    "TargetAwareEnsembleProcessor",
    "SeriesEnsembleProcessor",
    "EnsembleProcessorAdapter",
    "Identity",
    "Callable",
    "Sequential",
    "DropStypes",
    "StypeDispatch",
    "TaskDispatch",
    "TableDispatch",
    "Choice",
    "ToNumerical",
    "ShuffleColumns",
    "SelectColumns",
    "TFIDF",
    "SentenceTransformer",
    "TILE",
    "Cast",
    "Clip",
    "ClipQuantiles",
    "ClipSigma",
    "ImputeMean",
    "ImputeConstant",
    "PowerTransform",
    "QuantileTransform",
    "RankGaussian",
    "Standardize",
    "RobustScale",
    "MinMaxScale",
    "FlipSign",
    "Asinh",
    "DropConstantColumns",
    "PCA",
    "RandomProjection",
    "Detrend",
    "Interpolate",
    "AlignCategories",
    "ShuffleCategories",
    "ImputeMode",
    "ToOneHot",
    "AddCategoryCounts",
    "DropHighCardinalityColumns",
    "AddCalendarFields",
    "AverageEstimators",
    "Softmax",
    "SortQuantiles",
    "ClipNonnegative",
    "RoundIntegers",
    "KeepFirstEstimatorAtZeroMinimum",
    "Recipe",
]
