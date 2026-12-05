# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDM probabilistic-regression adapters for ScoringBench."""

from __future__ import annotations

import abc
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
import torch
from scoringbench.univariate.wrappers import (
    DistributionPrediction,
    ProbabilisticWrapper,
    quantiles_to_distribution,
)

import sdm
from benchmark.tabular.finetune import (
    FINETUNE_CONTEXT_FRAC,
    FINETUNE_EPOCHS,
    FINETUNE_ITERS_PER_EPOCH,
    FINETUNE_LR,
    FINETUNE_TRAIN_SIZE,
    FINETUNE_VAL_FRAC,
    full_finetune,
)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    method: str
    factory: Callable[..., sdm.models.ICLModel]
    autocast_dtype: torch.dtype
    num_estimators: int


def _create_tabiclv2(
    device: torch.device,
    compile: bool = False,
) -> sdm.models.TabICLv2:
    return sdm.models.TabICLv2(
        task="regression", device=device, compile=compile
    )


def _create_kumo_tabular(
    device: torch.device,
    size: Literal["small", "medium", "large"],
    compile: bool = False,
) -> sdm.models.KumoTabular:
    return sdm.models.KumoTabular(
        task="regression", size=size, device=device, compile=compile
    )


MODEL_CONFIGS = {
    "tabiclv2": ModelConfig(
        name="TabICLv2",
        method="sdm_tabiclv2",
        factory=_create_tabiclv2,
        autocast_dtype=torch.float16,
        num_estimators=8,
    ),
    "kumo-tabular-small": ModelConfig(
        name="KumoTabular-Small",
        method="sdm_kumo_tabular_small",
        factory=partial(_create_kumo_tabular, size="small"),
        autocast_dtype=torch.float16,
        num_estimators=8,
    ),
    "kumo-tabular-medium": ModelConfig(
        name="KumoTabular-Medium",
        method="sdm_kumo_tabular_medium",
        factory=partial(_create_kumo_tabular, size="medium"),
        autocast_dtype=torch.float16,
        num_estimators=8,
    ),
    "kumo-tabular-large": ModelConfig(
        name="KumoTabular-Large",
        method="sdm_kumo_tabular_large",
        factory=partial(_create_kumo_tabular, size="large"),
        autocast_dtype=torch.float16,
        num_estimators=16,
    ),
}


@cache
def _compiled_model(
    config: ModelConfig,
    device: torch.device,
) -> sdm.models.ICLModel:
    # Compiled graphs belong to the model object, so all fits of the process
    # share one compiled model.
    return config.factory(device, compile=True)


class SDMQuantileWrapper(ProbabilisticWrapper, abc.ABC):
    config: ClassVar[ModelConfig]

    def __init__(
        self,
        *,
        device: torch.device | str | None = None,
        seed: int = 42,
        batch_size: int | None = None,
        compile: bool = False,
        finetune: bool = False,
        finetune_epochs: int = FINETUNE_EPOCHS,
        finetune_iters_per_epoch: int = FINETUNE_ITERS_PER_EPOCH,
        finetune_lr: float = FINETUNE_LR,
        finetune_train_size: int = FINETUNE_TRAIN_SIZE,
        finetune_context_frac: float = FINETUNE_CONTEXT_FRAC,
        finetune_val_frac: float = FINETUNE_VAL_FRAC,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.seed = seed
        self.batch_size = batch_size
        self.finetune = finetune
        self.finetune_epochs = finetune_epochs
        self.finetune_iters_per_epoch = finetune_iters_per_epoch
        self.finetune_lr = finetune_lr
        self.finetune_train_size = finetune_train_size
        self.finetune_context_frac = finetune_context_frac
        self.finetune_val_frac = finetune_val_frac
        if compile:
            # ScoringBench constructs the wrapper outside of its timer: free
            # the previous fit's cache here, as it frees a fold's model.
            self.model = _compiled_model(self.config, self.device)
            self.model.clear()
            torch.cuda.empty_cache()
        else:
            self.model = self.config.factory(self.device)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SDMQuantileWrapper:
        self._set_train_range(y)
        self.stypes = sdm.infer_stypes(X)

        x_context = sdm.TableTensor.from_pandas(
            df=X,
            stypes=self.stypes,
            device=self.device,
        )
        target_name = str(y.name) if y.name is not None else "__target__"
        y_context = sdm.TableTensor.from_pandas(
            df=y.rename(target_name).to_frame(),
            stypes={target_name: "numerical"},
            device=self.device,
        )

        generator = torch.Generator(device=self.device).manual_seed(self.seed)

        if self.finetune:
            full_finetune(
                self.model,
                x_context,
                y_context,
                task="regression",
                max_epochs=self.finetune_epochs,
                iters_per_epoch=self.finetune_iters_per_epoch,
                train_size=self.finetune_train_size,
                context_frac=self.finetune_context_frac,
                val_frac=self.finetune_val_frac,
                lr=self.finetune_lr,
                num_estimators=self.config.num_estimators,
                generator=generator,
            )

        with torch.amp.autocast(
            self.device.type,
            self.config.autocast_dtype,
            enabled=x_context.is_cuda,
        ):
            self.model.fit(
                x=x_context,
                y=y_context,
                num_estimators=self.config.num_estimators,
                generator=generator,
            )

        return self

    def predict_distribution(self, X: pd.DataFrame) -> DistributionPrediction:
        x_query = sdm.TableTensor.from_pandas(
            df=X,
            stypes=self.stypes,
            device=self.device,
        )

        outs = []
        for batch in x_query.split(self.batch_size or len(x_query), dim=-2):
            with torch.amp.autocast(
                self.device.type,
                self.config.autocast_dtype,
                enabled=x_query.is_cuda,
            ):
                outs.append(self.model.predict(x=batch).numerical)

        assert self._y_train_range is not None
        return quantiles_to_distribution(
            torch.cat(outs, dim=-2).cpu().numpy(),
            np.linspace(0.001, 0.999, 999),
            train_range=self._y_train_range,
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_distribution(X).mean


def num_graphs() -> int:
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def warmup(factory: Callable[[], SDMQuantileWrapper]) -> int:
    """Compile the predictions of ``factory``'s wrappers on synthetic data.

    The fits cover what compiles separately: tables of one and of several
    columns, wider than Kumo Tabular's 500 columns per estimator, long
    contexts, and queries of one and of more rows. ScoringBench's fits run
    one estimator per batch. Afterwards, compiling again raises.

    Returns:
        The number of compiled graphs.
    """
    start = time.perf_counter()
    rng = np.random.default_rng(0)
    with (
        torch.random.fork_rng(),
        torch._dynamo.config.patch(fail_on_recompile_limit_hit=True),
    ):
        for rows, columns in ((96, 1), (96, 6), (96, 700), (2_500, 6)):
            X = pd.DataFrame(rng.standard_normal((rows + 600, columns)))
            X = X.add_prefix("x")
            if columns > 1:
                # ScoringBench passes categorical columns as integer codes.
                X["x0"] = rng.integers(3, size=len(X))
            y = pd.Series(rng.standard_normal(rows), name="y")
            model = factory().fit(X.iloc[:rows], y)
            for query_rows in (1, 3, 37, 600):
                model.predict_distribution(X.iloc[rows : rows + query_rows])
    graphs = num_graphs()
    print(
        f"[compile] warm-up compiled {graphs} graphs in "
        f"{time.perf_counter() - start:.0f} s"
    )
    torch.compiler.set_stance("fail_on_recompile")
    return graphs


class SDMTabICLv2Wrapper(SDMQuantileWrapper):
    config = MODEL_CONFIGS["tabiclv2"]


class SDMKumoTabularSmallWrapper(SDMQuantileWrapper):
    config = MODEL_CONFIGS["kumo-tabular-small"]


class SDMKumoTabularMediumWrapper(SDMQuantileWrapper):
    config = MODEL_CONFIGS["kumo-tabular-medium"]


class SDMKumoTabularLargeWrapper(SDMQuantileWrapper):
    config = MODEL_CONFIGS["kumo-tabular-large"]


WRAPPERS: dict[str, type[SDMQuantileWrapper]] = {
    "tabiclv2": SDMTabICLv2Wrapper,
    "kumo-tabular-small": SDMKumoTabularSmallWrapper,
    "kumo-tabular-medium": SDMKumoTabularMediumWrapper,
    "kumo-tabular-large": SDMKumoTabularLargeWrapper,
}
