# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import cast

import pytest

_LM_TOKENIZER = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
# Larger than the default, so that every layer's state visibly affects the
# option logits:
_LM_INIT_RANGE = 0.2
_LM_CHAT_TEMPLATE = (
    "{% for m in messages %}<|user|>{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


@pytest.fixture(scope="session")
def lm_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    r"""A tiny local repo with an untrained ``lm`` and a ``tokenizer``."""
    pytest.importorskip("transformers")
    # transformers is optional, so it is imported only once available:
    from transformers import (  # noqa: PLC0415
        AutoTokenizer,
        BambaConfig,
        BambaForCausalLM,
        PreTrainedTokenizerBase,
    )

    # A tiny tokenizer that encodes each option letter as a single token:
    tokenizer = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=_LM_TOKENIZER
        ),
    )
    tokenizer.chat_template = _LM_CHAT_TEMPLATE
    path = tmp_path_factory.mktemp("lm_repo")
    tokenizer.save_pretrained(path / "tokenizer")

    # A hybrid language model, whose attention layer carries keys and values
    # and whose Mamba-2 layer carries convolution and recurrent states:
    config = BambaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_layer_indices=[1],
        mamba_n_heads=4,
        mamba_d_head=8,
        mamba_d_state=8,
        mamba_n_groups=1,
        mamba_expand=2,
        mamba_chunk_size=8,
        initializer_range=_LM_INIT_RANGE,
        dtype="float32",
    )
    BambaForCausalLM(config).save_pretrained(path / "lm")
    return path
