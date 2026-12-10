# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import cast

import pytest
import torch
from torch import Tensor

from sdm import CategoricalTensor, StringTensor, Stype, TableTensor
from sdm.models.kumo import KumoLabsTLP
from sdm.models.kumo.tlp import lm as tlp_lm
from sdm.models.kumo.tlp import model as tlp_model
from sdm.testing import withCUDA


@pytest.fixture
def model(
    lm_repo: Path,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> KumoLabsTLP:
    # The checkpoint repository is fixed, so point it to a tiny local one:
    monkeypatch.setattr(tlp_model, "_REPO_ID", str(lm_repo))
    tlp = KumoLabsTLP(pretrained=False, device=device)
    # Residual branches are zero-initialized, so randomize them to make the
    # prediction depend on the features it is given.
    for parameter in tlp.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    return tlp


def _x(
    numerical: list[list[float]],
    categorical: list[int],
    device: torch.device,
) -> TableTensor:
    return TableTensor(
        columns={Stype.numerical: ("n0", "n1"), Stype.categorical: ("c",)},
        numerical=torch.tensor(numerical, device=device),
        categorical=CategoricalTensor.from_tensor(
            torch.tensor(categorical, device=device)[:, None]
        ),
    )


def _y(labels: list[int], device: torch.device) -> TableTensor:
    return TableTensor(
        columns={Stype.categorical: ("target",)},
        categorical=CategoricalTensor.from_tensor(
            torch.tensor(labels, device=device)[:, None]
        ),
    )


def _context(device: torch.device) -> tuple[TableTensor, TableTensor]:
    x = _x(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]],
        [0, 1, 0, 1, 0],
        device,
    )
    return x, _y([0, 1, 2, 0, 1], device)


def _query(device: torch.device) -> TableTensor:
    return _x([[2.5, 25.0], [4.0, float("nan")]], [1, 0], device)


def _with_text(x: TableTensor, texts: list[str | None]) -> TableTensor:
    text = StringTensor.from_list(texts, device=x.device).unsqueeze(-1)
    return cast(
        TableTensor,
        torch.cat(
            [x, TableTensor.from_tensor(text, columns=["event"])],
            dim=-1,
        ),
    )


@withCUDA
@torch.inference_mode()
def test_predicts_class_probabilities(
    model: KumoLabsTLP, device: torch.device
) -> None:
    x_context, y_context = _context(device)

    out = model(x_context, y_context, _query(device))

    assert out.size() == (2, 3)
    assert out.numerical_columns == ("0", "1", "2")
    assert out.device.type == device.type
    assert torch.isfinite(out.numerical).all()
    torch.testing.assert_close(
        out.numerical.sum(dim=-1),
        torch.ones(2, device=device),
        atol=1e-4,
        rtol=1e-4,
    )


@torch.inference_mode()
def test_prediction_depends_on_context_labels(model: KumoLabsTLP) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    # The same class shares on other rows leave the prompt text unchanged, so
    # only the encoder's reading of the context can tell them apart:
    shuffled = _y([1, 0, 2, 1, 0], device)
    # The context is read through random views, so both calls need the same:
    generator = torch.Generator(device=device).manual_seed(0)

    out = model(
        x_context, y_context, _query(device), generator=generator.clone_state()
    )
    shuffled_out = model(
        x_context, shuffled, _query(device), generator=generator
    )

    assert not torch.equal(out.numerical, shuffled_out.numerical)


@withCUDA
@torch.inference_mode()
def test_fit_then_predict_matches_one_shot(
    model: KumoLabsTLP, device: torch.device
) -> None:
    x_context, y_context = _context(device)
    x_query = _query(device)
    # The context is read through random views, so both calls need the same:
    generator = torch.Generator(device=device).manual_seed(0)

    expected = model(
        x_context, y_context, x_query, generator=generator.clone_state()
    )
    model.fit(x_context, y_context, generator=generator)
    out = model.predict(x_query)

    torch.testing.assert_close(out.numerical, expected.numerical)


@torch.inference_mode()
def test_fitted_context_is_reused_across_predictions(
    model: KumoLabsTLP,
) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    first, second = _query(device), _x([[5.0, 50.0]], [0], device)
    model.fit(x_context, y_context)

    out = model.predict(first)
    model.predict(second)
    again = model.predict(first)

    torch.testing.assert_close(again.numerical, out.numerical)


@withCUDA
@pytest.mark.parametrize("max_tokens", [1, 9, 20, 1024])
@torch.inference_mode()
def test_prefix_cache_matches_full_sequence(
    model: KumoLabsTLP,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    max_tokens: int,
) -> None:
    monkeypatch.setattr(tlp_lm, "_MAX_BATCHED_TOKENS", max_tokens)
    lm = model.lm
    prefix = torch.randn(5, lm.channels, device=device)  # [P, D]
    suffixes = [torch.randn(n, lm.channels, device=device) for n in (2, 6, 3)]

    out = lm(lm.prefill(prefix), suffixes, answer="y=", num_options=3)

    user_start = lm.embed(lm._user_start)
    reply = lm.embed(lm._reply_start + "y=")
    expected = []
    for suffix in suffixes:
        inputs = torch.cat([user_start, prefix, suffix, reply])  # [L, D]
        hidden = lm.model.get_decoder()(inputs_embeds=inputs.unsqueeze(0))
        logits = lm.model.get_output_embeddings()(
            hidden.last_hidden_state[0, -1]
        )
        expected.append(logits[lm._option_ids[:3]].float())
    torch.testing.assert_close(
        out, torch.stack(expected), atol=1e-4, rtol=1e-4
    )


@torch.inference_mode()
def test_batched_prediction_matches_row_by_row(
    model: KumoLabsTLP, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    nan = float("nan")
    x_query = _x(
        [[2.5, 25.0], [nan, nan], [4.0, nan], [1.0, 10.0], [nan, 30.0]],
        [1, 0, 0, 1, 0],
        device,
    )
    monkeypatch.setattr(tlp_lm, "_MAX_BATCHED_TOKENS", 250)
    model.fit(x_context, y_context)

    out = model.predict(x_query)

    expected = torch.cat(
        [model.predict(x_query[i : i + 1]).numerical for i in range(5)]
    )
    torch.testing.assert_close(out.numerical, expected)


@torch.inference_mode()
def test_estimator_batching_warns(model: KumoLabsTLP) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)

    with pytest.warns(RuntimeWarning, match="estimator_batch_size"):
        model(
            x_context,
            y_context,
            _query(device),
            num_estimators=3,
            estimator_batch_size=3,
        )
    with pytest.warns(RuntimeWarning, match="estimator_batch_size"):
        model.fit(
            x_context,
            y_context,
            num_estimators=3,
            estimator_batch_size=None,
        )


@torch.inference_mode()
def test_too_many_classes_raises(model: KumoLabsTLP) -> None:
    device = torch.device("cpu")
    x_context, _ = _context(device)
    y_context = _y(list(range(5)), device)
    model.max_classes = 3

    with pytest.raises(ValueError, match="at most 3 classes"):
        model(x_context, y_context, _query(device))


@torch.inference_mode()
def test_query_rows_show_values_percentiles_and_missing(
    model: KumoLabsTLP, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    x_query = _x(
        [
            [2.5, 25.0],  # 2 of 5 context values are below
            [12345.6, float("nan")],  # above the maximum, missing
            [0.000123456, float("inf")],  # below the minimum, non-finite
        ],
        [1, 0, 0],
        device,
    )
    texts: list[str] = []
    embed = model.lm.embed

    def recording_embed(text: str) -> Tensor:
        texts.append(text)
        return embed(text)

    monkeypatch.setattr(model.lm, "embed", recording_embed)

    model(x_context, y_context, x_query)

    prompt = "".join(texts)
    assert "n0=2.5 (p40) n1=25 (p40) c=1" in prompt
    assert "n0=12350 (p99) n1=? c=0" in prompt
    assert "n0=0.0001235 (p0) n1=? c=0" in prompt


@torch.inference_mode()
def test_columns_follow_description_order(
    model: KumoLabsTLP, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    x_query = _x([[2.5, 25.0]], [1], device)
    texts: list[str] = []
    embed = model.lm.embed

    def recording_embed(text: str) -> Tensor:
        texts.append(text)
        return embed(text)

    monkeypatch.setattr(model.lm, "embed", recording_embed)

    model(
        x_context,
        y_context,
        x_query,
        description="Weather at a station",
        column_descriptions={"c": "Station", "n1": "Pressure"},
    )

    prompt = "".join(texts)
    assert "Table: Weather at a station" in prompt
    assert (
        "c (categorical): Station n1 (numerical): Pressure n0 (numerical) "
        "target (categorical)"
    ) in prompt
    assert "Query row: c=1 n1=25 (p40) n0=2.5 (p40)" in prompt


@torch.inference_mode()
def test_options_show_class_descriptions(
    model: KumoLabsTLP, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    x_query = _x([[2.5, 25.0]], [1], device)
    texts: list[str] = []
    embed = model.lm.embed

    def recording_embed(text: str) -> Tensor:
        texts.append(text)
        return embed(text)

    monkeypatch.setattr(model.lm, "embed", recording_embed)

    model(
        x_context,
        y_context,
        x_query,
        class_descriptions={"0": "dry", "2": "wet"},
    )

    prompt = "".join(texts)
    assert "(options: A=0 (dry) (40%) B=1 (40%) C=2 (wet) (20%))" in prompt


@torch.inference_mode()
def test_query_descriptions_precede_their_rows(
    model: KumoLabsTLP, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cpu")
    x_context, y_context = _context(device)
    texts: list[str] = []
    embed = model.lm.embed

    def recording_embed(text: str) -> Tensor:
        texts.append(text)
        return embed(text)

    monkeypatch.setattr(model.lm, "embed", recording_embed)

    with pytest.warns(RuntimeWarning, match="context rows are not used"):
        model(
            _with_text(x_context, ["Unused"] * 5),
            y_context,
            _with_text(_query(device), ["A storm is passing ", None]),
        )

    prompt = "".join(texts)
    assert (
        " Query description: A storm is passing\n Query row: n0=2.5" in prompt
    )
    assert prompt.count("Query description") == 1
