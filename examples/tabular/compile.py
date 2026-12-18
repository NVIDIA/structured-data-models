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
model.compile()  # Enable compilation in place. No graph is compiled yet.

with torch.amp.autocast(device.type, torch.float16, enabled=table.is_cuda):
    model.fit(
        x=table[:300].drop_columns("target"),
        y=table[:300, "target"],
        num_estimators=2,
    )
    # The first prediction compiles the network for cached inference.
    model.predict(table[300:].drop_columns("target"))

    # Other query sizes reuse the compiled model:
    model.predict(table[300:350].drop_columns("target"))
    model.predict(table[300:301].drop_columns("target"))

    # Refitting changes the cached context. The next prediction can reuse
    # the compiled graph even with a different number of context rows.
    model.fit(
        x=table[:200].drop_columns("target"),
        y=table[:200, "target"],
        num_estimators=2,
    )
    model.predict(table[300:].drop_columns("target"))

    # The same applies when the number of columns changes.
    model.fit(
        x=table[:300].drop_columns(["target", "mean radius"]),
        y=table[:300, "target"],
        num_estimators=2,
    )
    model.predict(table[300:].drop_columns(["target", "mean radius"]))
