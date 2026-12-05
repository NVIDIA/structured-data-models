# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDM tabular model adapter for TALENT."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import TALENT
import torch
import torch.nn.functional as F
from TALENT.model.lib.data import (
    Dataset,
    data_label_process,
    data_nan_process,
)
from TALENT.model.method_registry import (
    METHOD_REGISTRY,
    Architecture,
    Hardware,
    MethodSpec,
    OutputType,
)
from TALENT.model.methods.base import Method

import sdm
from benchmark.tabular.finetune import (
    FINETUNE_CONTEXT_FRAC,
    FINETUNE_ITERS_PER_EPOCH,
    FINETUNE_LR,
    FINETUNE_TRAIN_SIZE,
    FINETUNE_VAL_FRAC,
    cpu_state_dict,
    full_finetune,
    kumo_small_binary_epochs,
)
from benchmark.tabular.fp8 import (
    KV_CACHE_DTYPES,
    set_attention_backend,
    use_fp8,
)

Task = Literal["classification", "regression"]
ModelFactory = Callable[..., sdm.models.ICLModel]

# `factory` is `@lru_cache`d, so fine-tuning would leak across shared
# instances without resetting pristine weights before every fit().
_PRISTINE_STATE_ATTR = "_sdm_pristine_state"


class UnsupportedDatasetError(RuntimeError):
    """The selected model cannot represent a dataset's target."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    factory: ModelFactory
    num_estimators: int
    autocast_dtype: torch.dtype
    max_classes: int | None = None


@lru_cache(maxsize=2)
def _create_tabiclv2(
    task: Task,
    device: torch.device,
    compile: bool = False,
) -> sdm.models.TabICLv2:
    return sdm.models.TabICLv2(task=task, device=device, compile=compile)


@lru_cache(maxsize=2)
def _create_kumo_tabular(
    task: Task,
    device: torch.device,
    *,
    size: Literal["small", "medium", "large"],
    compile: bool = False,
) -> sdm.models.KumoTabular:
    return sdm.models.KumoTabular(
        task=task, size=size, device=device, compile=compile
    )


@lru_cache(maxsize=1)
def _create_tabfm(
    task: Task,
    device: torch.device,
    compile: bool = False,
) -> sdm.models.TabFM:
    return sdm.models.TabFM(
        task=task,
        accept_license=True,
        device=device,
        compile=compile,
    )


MODEL_CONFIGS = {
    "tabiclv2": ModelConfig(
        name="TabICLv2",
        factory=_create_tabiclv2,
        num_estimators=8,
        autocast_dtype=torch.float16,
    ),
    "kumo-tabular-small": ModelConfig(
        name="KumoTabular-Small",
        factory=partial(_create_kumo_tabular, size="small"),
        num_estimators=8,
        autocast_dtype=torch.float16,
    ),
    "kumo-tabular-medium": ModelConfig(
        name="KumoTabular-Medium",
        factory=partial(_create_kumo_tabular, size="medium"),
        num_estimators=8,
        autocast_dtype=torch.float16,
    ),
    "kumo-tabular-large": ModelConfig(
        name="KumoTabular-Large",
        factory=partial(_create_kumo_tabular, size="large"),
        num_estimators=16,
        autocast_dtype=torch.float16,
    ),
    "kumo-tabular-small-ft": ModelConfig(
        name="KumoTabularSmallFT",
        factory=partial(_create_kumo_tabular, size="small"),
        num_estimators=8,
        autocast_dtype=torch.float16,
        max_classes=10,
    ),
    "tabfm": ModelConfig(
        name="TabFM",
        factory=_create_tabfm,
        num_estimators=8,
        autocast_dtype=torch.bfloat16,
        max_classes=10,
    ),
}


@cache
def _compiled_model(
    config: ModelConfig,
    task: Task,
    device: torch.device,
) -> sdm.models.ICLModel:
    # Compiled code belongs to the model object, so all fits of a task share
    # one model, also where `factory` keeps fewer.
    return config.factory(task, device, compile=True)


def _target_vector(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim == 1:
        return values
    if values.ndim == 2 and values.shape[1] == 1:
        return values[:, 0]
    raise ValueError(f"Expected one target column, got shape {values.shape}.")


def _as_float(
    arrays: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray] | None:
    # TALENT's float conversion of numerical features, without imputation.
    if arrays is None:
        return None
    return {
        split: np.asarray(values, dtype=float).reshape(len(values), -1)
        for split, values in arrays.items()
    }


class SDMMethod(Method):
    """Run an SDM in-context model through TALENT's evaluation protocol."""

    def __init__(self, args: Any, is_regression: bool) -> None:
        super().__init__(args, is_regression)
        assert args.normalization == "none"
        assert args.cat_policy == "indices"
        assert args.num_policy == "none"
        assert args.tune is not True

        general = args.config.get("general", {}) or {}
        self._config = MODEL_CONFIGS[general["model"]]
        self._device = torch.device(general.get("device", args.device))
        self.args.device = self._device
        self._num_estimators = general.get(
            "num_estimators",
            self._config.num_estimators,
        )
        self._finetune = general.get("finetune", False)
        self._finetune_epochs = general.get("finetune_epochs")
        self._finetune_iters_per_epoch = general.get(
            "finetune_iters_per_epoch", FINETUNE_ITERS_PER_EPOCH
        )
        self._finetune_lr = general.get("finetune_lr", FINETUNE_LR)
        self._finetune_train_size = general.get(
            "finetune_train_size", FINETUNE_TRAIN_SIZE
        )
        self._finetune_context_frac = general.get(
            "finetune_context_frac", FINETUNE_CONTEXT_FRAC
        )
        self._finetune_val_frac = general.get(
            "finetune_val_frac", FINETUNE_VAL_FRAC
        )
        self._attention_backend = general.get("attention_backend", "torch")
        self._compile = general.get("compile", False)
        self._numerical_stypes: list[str] = []
        if self._compile:
            # TALENT times `fit` and `predict`, not this constructor: release
            # the previous fit of the shared model here.
            task: Task = "regression" if is_regression else "classification"
            _compiled_model(self._config, task, self._device).clear()

    def data_format(
        self,
        is_train: bool = True,
        N: dict[str, np.ndarray] | None = None,
        C: dict[str, np.ndarray] | None = None,
        y: dict[str, np.ndarray] | None = None,
    ) -> None:
        # Missing numerical values reach the model as NaN, which SDM models
        # handle natively, instead of TALENT's train-mean imputation.
        if is_train:
            (
                _,
                self.C,
                self.num_new_value,
                self.imputer,
                self.cat_new_value,
            ) = data_nan_process(
                None,
                self.C,
                self.args.num_nan_policy,
                self.args.cat_nan_policy,
            )
            self.N = _as_float(self.N)
            self._numerical_stypes = self._infer_numerical_stypes(
                None if self.N is None else self.N["train"]
            )
            self.y, self.y_info, self.label_encoder = data_label_process(
                self.y,
                self.is_regression,
            )
            self.y = {
                split: _target_vector(values)
                for split, values in self.y.items()
            }
            self.criterion = F.mse_loss if self.is_regression else F.nll_loss
            return

        _, C_test, _, _, _ = data_nan_process(
            None,
            C,
            self.args.num_nan_policy,
            self.args.cat_nan_policy,
            self.num_new_value,
            self.imputer,
            self.cat_new_value,
        )
        N_test = _as_float(N)
        assert y is not None
        y_test, _, _ = data_label_process(
            y,
            self.is_regression,
            self.y_info,
            self.label_encoder,
        )
        self.N_test = None if N_test is None else N_test["test"]
        self.C_test = None if C_test is None else C_test["test"]
        self.y_test = _target_vector(y_test["test"])

    def _to_table(
        self,
        numerical: np.ndarray | None,
        categorical: np.ndarray | None,
    ) -> sdm.TableTensor:
        data: dict[str, Sequence[Any]] = {}
        stypes: dict[str, str] = {}
        if numerical is not None:
            numerical = np.asarray(numerical)
            for i, column in enumerate(numerical.T):
                name = f"num_{i}"
                data[name] = cast(Sequence[Any], column)
                stypes[name] = self._numerical_stypes[i]
        if categorical is not None:
            categorical = np.asarray(categorical)
            for i, column in enumerate(categorical.T):
                name = f"cat_{i}"
                data[name] = cast(Sequence[Any], column)
                stypes[name] = "categorical"
        return sdm.TableTensor.from_columns(
            data=data,
            stypes=stypes,
            device=self._device,
        )

    def _infer_numerical_stypes(
        self,
        numerical: np.ndarray | None,
    ) -> list[str]:
        if numerical is None:
            return []
        # Typed from the train rows, as the TabArena wrapper types its
        # context: numerical columns with 2 or 3 distinct values become
        # categorical.
        df = pd.DataFrame(numerical).rename(columns=str)
        stypes = sdm.infer_stypes(df)
        return [str(stypes[column]) for column in df.columns]

    def _to_target(self, values: np.ndarray) -> sdm.TableTensor:
        return sdm.TableTensor.from_columns(
            data={"target": cast(Sequence[Any], values)},
            stypes={
                "target": (
                    "numerical" if self.is_regression else "categorical"
                )
            },
            device=self._device,
        )

    def fit(
        self,
        data: tuple[Any, Any, Any],
        info: dict[str, Any],
        train: bool = True,
        config: dict[str, Any] | None = None,
    ) -> None:
        del train, config
        N, C, y = data
        self.D = Dataset(N, C, y, info)
        self.N, self.C, self.y = self.D.N, self.D.C, self.D.y
        self.is_binclass, self.is_multiclass, self.is_regression = (
            self.D.is_binclass,
            self.D.is_multiclass,
            self.D.is_regression,
        )
        self.data_format(is_train=True)

        num_classes = None if self.is_regression else self.y_info["n_classes"]
        if (
            num_classes is not None
            and self._config.max_classes is not None
            and num_classes > self._config.max_classes
        ):
            raise UnsupportedDatasetError(
                f"{self._config.name} supports at most "
                f"{self._config.max_classes} classes, got {num_classes}."
            )

        N_train = None if self.N is None else self.N["train"]
        C_train = None if self.C is None else self.C["train"]
        x_train = self._to_table(N_train, C_train)
        y_train = self._to_target(self.y["train"])
        task: Task = "regression" if self.is_regression else "classification"
        self.model = (
            _compiled_model(self._config, task, self._device)
            if self._compile
            else self._config.factory(task, self._device)
        )
        self.attention_backend = "torch"
        backend = self._attention_backend
        if backend != "torch":
            used = use_fp8(*x_train.shape)
            self.attention_backend = backend if used else "torch"
            set_attention_backend(self.model, self.attention_backend)
        generator = torch.Generator(device=self._device).manual_seed(
            self.args.seed
        )

        pristine_state = getattr(self.model, _PRISTINE_STATE_ATTR, None)
        if pristine_state is not None:
            self.model.load_state_dict(pristine_state)
        elif self._finetune:
            # Cached models need an untouched CPU copy before training.
            pristine_state = cpu_state_dict(self.model)
            setattr(self.model, _PRISTINE_STATE_ATTR, pristine_state)

        tic = time.perf_counter()
        if self._finetune:
            finetune_epochs = kumo_small_binary_epochs(
                self._finetune_epochs,
                is_kumo_small=self._config
                is MODEL_CONFIGS["kumo-tabular-small-ft"],
                is_binary=self.is_binclass,
            )
            full_finetune(
                self.model,
                x_train,
                y_train,
                task=task,
                max_epochs=finetune_epochs,
                iters_per_epoch=self._finetune_iters_per_epoch,
                train_size=self._finetune_train_size,
                context_frac=self._finetune_context_frac,
                val_frac=self._finetune_val_frac,
                lr=self._finetune_lr,
                num_estimators=self._num_estimators,
                generator=generator,
            )

        with torch.amp.autocast(
            self._device.type,
            self._config.autocast_dtype,
            enabled=x_train.is_cuda,
        ):
            self.model.fit(
                x=x_train,
                y=y_train,
                num_estimators=self._num_estimators,
                generator=generator,
                kv_cache_dtype=KV_CACHE_DTYPES.get(self.attention_backend),
            )
        if x_train.is_cuda:
            torch.cuda.synchronize(x_train.device)
        self.fit_time = time.perf_counter() - tic

    def predict(
        self,
        data: tuple[Any, Any, Any],
        info: dict[str, Any],
        model_name: str,
    ) -> tuple[float, tuple[float, ...], tuple[str, ...], np.ndarray]:
        del model_name
        N, C, y = data
        self.data_format(False, N, C, y)
        x_test = self._to_table(self.N_test, self.C_test)

        tic = time.perf_counter()
        with torch.amp.autocast(
            self._device.type,
            self._config.autocast_dtype,
            enabled=x_test.is_cuda,
        ):
            out = self.model.predict(x_test)
        if x_test.is_cuda:
            torch.cuda.synchronize(x_test.device)
        self.predict_time = time.perf_counter() - tic

        if self.is_regression:
            prediction = out.numerical.float().mean(dim=-1).cpu().numpy()
            pred_tensor = torch.as_tensor(prediction).reshape(-1)
            label_tensor = torch.as_tensor(
                self.y_test,
                dtype=torch.float32,
            ).reshape(-1)
            loss = self.criterion(pred_tensor, label_tensor).item()
        else:
            columns = [str(value) for value in self.y_info["classes"]]
            prediction = out.to_pandas()[columns].to_numpy()
            probabilities = torch.as_tensor(prediction.copy())
            loss = self.criterion(
                probabilities.clamp_min(
                    torch.finfo(probabilities.dtype).tiny
                ).log(),
                torch.as_tensor(self.y_test, dtype=torch.long),
            ).item()

        metrics, metric_names = self.metric(
            prediction,
            self.y_test,
            self.y_info,
        )
        if self.is_regression and self.y_info.get("policy") == "mean_std":
            prediction = prediction * self.y_info["std"] + self.y_info["mean"]
        return loss, metrics, metric_names, prediction


def register_sdm_method() -> None:
    """Register the example adapter with TALENT's public method registry."""
    spec = MethodSpec(
        name="sdm",
        module=SDMMethod.__module__,
        class_name=SDMMethod.__name__,
        architecture=Architecture.DEEP,
        hardware=Hardware.GPU,
        output_type=OutputType.PROBABILITIES,
        cat_policy=("indices",),
        normalization="none",
        num_policy="none",
        supports_hpo=False,
        supports_regression=True,
        supports_classification=True,
        train_row_limit=None,
        notes="structured-data-models TALENT benchmark adapter.",
    )
    existing = METHOD_REGISTRY.get(spec.name)
    if existing is not None and existing != spec:
        raise RuntimeError(
            "TALENT already has a different method registered as 'sdm'."
        )
    METHOD_REGISTRY[spec.name] = spec


# The synthetic tables of the warm-up, `(rows, numerical, categorical)`, cover
# what compiles separately: a single column, mixed and categorical columns,
# more columns than Kumo Tabular keeps (500), and many context rows.
_WARMUP_TABLES = (
    (96, 1, 0),
    (96, 4, 2),
    (96, 0, 3),
    (96, 600, 0),
    (2_500, 6, 0),
)
_WARMUP_QUERY_ROWS = (1, 2, 3, 37)


def _subset(
    data: tuple[dict[str, np.ndarray] | None, ...],
    splits: tuple[str, ...],
    rows: int | None = None,
) -> tuple[dict[str, np.ndarray] | None, ...]:
    return tuple(
        None if arrays is None else {s: arrays[s][:rows] for s in splits}
        for arrays in data
    )


def warmup_compile(config: dict[str, Any]) -> None:
    """Compile the predictions of the model of ``config`` on synthetic data.

    Runs TALENT with ``config`` as the benchmark does, on synthetic tables of
    every task, so that later runs on real tables compile nothing.
    """
    max_classes = MODEL_CONFIGS[config["general"]["model"]].max_classes
    rng = np.random.default_rng(0)
    for task_type, num_classes in (
        ("binclass", 2),
        ("multiclass", 3),
        # More classes than the models have outputs.
        ("multiclass", 12),
        ("regression", 0),
    ):
        if max_classes is not None and num_classes > max_classes:
            continue
        for rows, num_numerical, num_categorical in _WARMUP_TABLES:
            # Kumo Tabular Large caches ~100 GB of keys and values in host
            # memory for a wide table with more classes than outputs; TALENT
            # has none (at most 141 columns).
            if num_classes > 10 and num_numerical > 500:
                continue
            sizes = {"train": rows, "val": 16, "test": 3_000}
            N = {
                s: rng.standard_normal((n, num_numerical))
                for s, n in sizes.items()
            }
            C = {
                s: rng.choice(["a", "b", "c"], (n, num_categorical))
                for s, n in sizes.items()
            }
            y = {
                s: np.arange(n) % num_classes
                if num_classes
                else rng.standard_normal(n)
                for s, n in sizes.items()
            }
            data = (
                N if num_numerical else None,
                C if num_categorical else None,
                y,
            )
            info = {
                "task_type": task_type,
                "n_num_features": num_numerical,
                "n_cat_features": num_categorical,
            }
            result = TALENT.run(
                "sdm",
                _subset(data, ("train", "val")),
                _subset(data, ("test",)),
                info,
                config=config,
                tune=False,
                tune_threshold=False,
                return_method=True,
            )
            # TALENT predicts all test rows, these predict a few.
            for num_rows in _WARMUP_QUERY_ROWS:
                result.method.predict(
                    _subset(data, ("test",), num_rows), info, "best-val"
                )
    # Return the memory that the warm-up cached.
    gc.collect()
    torch.cuda.empty_cache()
    torch._C._host_emptyCache()
