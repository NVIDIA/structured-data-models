# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Checks that a ROCm build of PyTorch runs SDM models on an AMD GPU and that
# GPU predictions match CPU predictions.

import math

import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from torch import Tensor

import sdm

if torch.version.hip is None or not torch.cuda.is_available():
    raise SystemExit("No AMD GPU found. Install a ROCm build of PyTorch.")

gpu = torch.device("cuda")  # ROCm builds expose AMD GPUs as "cuda".
cpu = torch.device("cpu")
props = torch.cuda.get_device_properties(gpu)
print(f"PyTorch {torch.__version__}, HIP {torch.version.hip}")
print(f"GPU: {props.name} ({props.gcnArchName})", end="\n\n")


def predict_tabular(df: pd.DataFrame, device: torch.device) -> pd.DataFrame:
    table = sdm.TableTensor.from_pandas(
        df=df,
        stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
        device=device,
    )
    model = sdm.models.KumoTabular(device=device)
    with torch.amp.autocast(device.type, torch.float16, enabled=table.is_cuda):
        out = model(
            x_context=table[:400].drop_columns("target"),
            y_context=table[:400, "target"],
            x_query=table[400:].drop_columns("target"),
            num_estimators=4,
        )
    return out.to_pandas()


def forecast(series: Tensor, device: torch.device) -> Tensor:
    table = sdm.TableTensor.from_tensor(series.to(device), columns=["target"])
    model = sdm.models.Chronos2(device=device)
    with torch.amp.autocast(device.type, torch.float16, enabled=table.is_cuda):
        out = model(
            x_context=table.drop_columns("target"),
            y_context=table["target"],
            x_query=sdm.TableTensor(size=(table.size(0), 24), device=device),
            num_estimators=2,
        )
    return out["target__q50"].numerical.squeeze(-1).float().cpu()


print("# Tabular classification (KumoTabular)")  ##############################
df = load_breast_cancer(as_frame=True).frame
labels = df["target"].to_numpy()[400:]

cpu_proba = predict_tabular(df, cpu)
gpu_proba = predict_tabular(df, gpu)[cpu_proba.columns]  # Align class columns.
cpu_pred = cpu_proba.columns[cpu_proba.to_numpy().argmax(1)].astype(int)
gpu_pred = gpu_proba.columns[gpu_proba.to_numpy().argmax(1)].astype(int)

gpu_accuracy = (gpu_pred == labels).mean()
agreement = (gpu_pred == cpu_pred).mean()
proba_diff = abs(gpu_proba.to_numpy() - cpu_proba.to_numpy()).mean()
print(f"GPU accuracy: {gpu_accuracy:.3f}")
print(f"GPU/CPU label agreement: {agreement:.3f}")
print(f"GPU/CPU mean probability difference: {proba_diff:.4f}", end="\n\n")
assert gpu_accuracy > 0.9
assert agreement > 0.95
assert proba_diff < 0.05

print("# Forecasting (Chronos2)")  ############################################
# 8 noisy daily-seasonal hourly series. Forecast the 24 held-out hours:
steps = torch.arange(24 * 21, dtype=torch.float32)
phases = torch.linspace(0, math.pi, 8).unsqueeze(-1)
values = 10 + 3 * torch.sin(2 * math.pi * steps / 24 + phases)
values = values + 0.1 * torch.randn_like(values)
series, truth = values[:, :-24].unsqueeze(-1), values[:, -24:]

cpu_forecast = forecast(series, cpu)
gpu_forecast = forecast(series, gpu)
gpu_error = (gpu_forecast - truth).abs().mean().item()
forecast_diff = (gpu_forecast - cpu_forecast).abs().mean().item()
print(f"GPU mean absolute error: {gpu_error:.3f}")
print(f"GPU/CPU mean forecast difference: {forecast_diff:.4f}", end="\n\n")
assert gpu_error < 0.5
assert forecast_diff < 0.1

print("All checks passed.")
