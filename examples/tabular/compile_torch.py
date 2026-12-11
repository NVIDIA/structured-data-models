# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from sklearn.datasets import load_breast_cancer

import sdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = load_breast_cancer(as_frame=True).frame

table = sdm.TableTensor.from_pandas(
    df=df,
    stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
    device=device,
)
model = sdm.models.KumoTabular(device=device)
for task, inner in model.models.items():
    model.models[task] = torch.compile(inner)
# Fits stay eager: compiled, they would add graphs of their own.
model.fit = torch.compiler.set_stance("force_eager")(model.fit)
# Predictions declare the dimensions of the model's inputs dynamic by name:
dynamic = torch.compiler.config.patch(dynamic_sources=r"L\['(?!self')")
model.predict = dynamic(model.predict)

with torch.amp.autocast(device.type, torch.float16, enabled=table.is_cuda):
    model.fit(
        x=table[:300].drop_columns("target"),
        y=table[:300, "target"],
        num_estimators=2,
    )
    model.predict(table[300:].drop_columns("target"))  # Compiles.

    # Other query sizes reuse the compiled model:
    model.predict(table[300:350].drop_columns("target"))
    # Except one row, which compiled code specializes: predict two.
    model.predict(table[300:302].drop_columns("target"))[:1]

    # So do fits on other numbers of context rows:
    model.fit(
        x=table[:200].drop_columns("target"),
        y=table[:200, "target"],
        num_estimators=2,
    )
    model.predict(table[300:].drop_columns("target"))

    # And on other numbers of columns:
    model.fit(
        x=table[:300].drop_columns(["target", "mean radius"]),
        y=table[:300, "target"],
        num_estimators=2,
    )
    model.predict(table[300:].drop_columns(["target", "mean radius"]))
