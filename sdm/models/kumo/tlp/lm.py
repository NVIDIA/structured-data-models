# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import string
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn import Module
from torch.nn.utils.rnn import pad_sequence

if TYPE_CHECKING:
    from transformers import DynamicCache, PreTrainedTokenizerBase

# Marks where the content of the user turn goes in the chat template:
_SEPARATOR = "<|tlp_content|>"

# The most tokens a decoder call takes, padding included. Rows are packed into
# calls up to this size, and a longer row is split over several calls:
_MAX_BATCHED_TOKENS = 32_768


class _LMClassifier(Module):
    _option_ids: Tensor

    def __init__(
        self,
        repo_id: str,
        revision: str | None,
        tokenizer_subfolder: str,
        model_subfolder: str,
        max_classes: int,
        pretrained: bool,
        device: torch.device | str,
    ) -> None:
        super().__init__()

        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        from transformers.utils import is_kernels_available

        self.tokenizer = cast(
            "PreTrainedTokenizerBase",
            AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path=repo_id,
                subfolder=tokenizer_subfolder,
                revision=revision,
            ),
        )
        if pretrained:
            device = torch.device(device)
            self.model = AutoModelForCausalLM.from_pretrained(
                pretrained_model_name_or_path=repo_id,
                subfolder=model_subfolder,
                revision=revision,
                dtype="auto",
                device_map=device,
                use_kernels=device.type == "cuda" and is_kernels_available(),
            )
        else:
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path=repo_id,
                subfolder=model_subfolder,
                revision=revision,
            )
            with torch.device(device):
                self.model = AutoModelForCausalLM.from_config(config=config)

        self.max_classes = max_classes
        self.option_letters = string.ascii_uppercase[:max_classes]
        self.register_buffer(
            "_option_ids",
            self._init_option_ids(max_classes, device=device),
            persistent=False,
        )

        self._user_start, _, self._reply_start = str(
            self.tokenizer.apply_chat_template(
                conversation=[{"role": "user", "content": _SEPARATOR}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        ).partition(_SEPARATOR)

    def _init_option_ids(
        self,
        max_classes: int,
        device: torch.device | str,
    ) -> Tensor:
        options = [f" {c}" for c in self.option_letters]
        option_ids = cast(
            list[list[int]],
            self.tokenizer(
                text=options,
                add_special_tokens=False,
            )["input_ids"],
        )
        if any(len(ids) != 1 for ids in option_ids):
            raise ValueError(
                "Expected the tokenizer to encode each option "
                "(' A', ' B', ...) as a single token"
            )
        return torch.tensor([ids[0] for ids in option_ids], device=device)

    @property
    def channels(self) -> int:
        return self.model.config.hidden_size

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    def embed(self, text: str) -> Tensor:  # [L, D]
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        embedding = self.model.get_input_embeddings()
        return embedding(torch.tensor(ids, device=self.model.device))

    def prefill(self, prefix: Tensor) -> list[dict[str, Tensor]]:  # [P, D]
        from transformers import DynamicCache
        from transformers.cache_utils import (
            CacheLayerMixin,
            LinearAttentionCacheLayerMixin,
        )

        prefix = torch.cat([self.embed(self._user_start), prefix])  # [P', D]
        past = DynamicCache(config=self.model.config)
        self._decode([prefix], past, num_prefix=0)
        prefix_state = []
        for layer in past.layers:
            state = {}
            if isinstance(layer, CacheLayerMixin) and layer.is_initialized:
                state |= {"key": layer.keys, "value": layer.values}
            if (
                isinstance(layer, LinearAttentionCacheLayerMixin)
                and layer.is_conv_states_initialized[0]
            ):
                state |= {
                    "conv": layer.conv_states[0],
                    "recurrent": layer.recurrent_states[0],
                }
            prefix_state.append(state)
        return prefix_state

    def forward(
        self,
        prefix_state: list[dict[str, Tensor]],
        suffixes: list[Tensor],  # [L_i, D]
        answer: str,
        num_options: int,
    ) -> Tensor:  # [R, num_options]
        reply = self.embed(self._reply_start + answer)  # [T, D]
        suffixes = [torch.cat([suffix, reply]) for suffix in suffixes]
        lengths = [suffix.size(0) for suffix in suffixes]

        groups: list[list[int]] = [[]]
        for i in sorted(range(len(suffixes)), key=lengths.__getitem__):
            size = (len(groups[-1]) + 1) * lengths[i]
            if groups[-1] and size > _MAX_BATCHED_TOKENS:
                groups.append([])
            groups[-1].append(i)

        # Linear attention layers do not track how many tokens they have seen,
        # so the prefix length is read off the attention keys:
        num_prefix = next(
            (
                state["key"].size(-2)
                for state in prefix_state
                if "key" in state
            ),
            0,
        )
        logits = torch.empty(len(suffixes), num_options, device=reply.device)
        for group in groups:
            past = self._expand(prefix_state, num_rows=len(group))
            last = self._decode(
                [suffixes[i] for i in group],
                past,
                num_prefix=num_prefix,
            )  # [B, D]
            options = self.model.get_output_embeddings()(last)  # [B, V]
            logits[group] = options[:, self._option_ids[:num_options]].float()
        return logits

    def _expand(
        self,
        prefix_state: list[dict[str, Tensor]],
        num_rows: int,
    ) -> DynamicCache:
        from transformers import DynamicCache

        # The suffixes extend the cache, so each row gets its own copy:
        past = DynamicCache(config=self.model.config)
        for i, state in enumerate(prefix_state):
            state = {
                k: v.expand(num_rows, *v.size()[1:]) for k, v in state.items()
            }
            if "key" in state:
                past.update(state["key"], state["value"], layer_idx=i)
            if "conv" in state:
                past.update_conv_state(state["conv"], layer_idx=i)
                past.update_recurrent_state(state["recurrent"], layer_idx=i)
        return past

    def _decode(
        self,
        suffixes: list[Tensor],  # [L_i, D]
        past: DynamicCache,
        num_prefix: int,
    ) -> Tensor:  # [R, D]
        padded = pad_sequence(suffixes, batch_first=True)  # [R, L, D]
        num_rows, max_length = padded.size()[:2]

        lengths = torch.tensor(
            [suffix.size(0) for suffix in suffixes],
            device=padded.device,
        )
        position = torch.arange(max_length, device=padded.device)
        mask = position < lengths.unsqueeze(-1)  # [R, L]
        mask = torch.cat([mask.new_ones(num_rows, num_prefix), mask], dim=-1)
        rows = torch.arange(num_rows, device=padded.device)
        last = padded.new_empty(num_rows, padded.size(-1))  # [R, D]
        for start in range(0, max_length, _MAX_BATCHED_TOKENS):
            end = min(start + _MAX_BATCHED_TOKENS, max_length)
            hidden = self.model.get_decoder()(
                inputs_embeds=padded[:, start:end],
                past_key_values=past,
                attention_mask=mask[:, : num_prefix + end],
                position_ids=(num_prefix + position[start:end]).expand(
                    num_rows, -1
                ),
                use_cache=False,
            ).last_hidden_state  # [R, S, D]
            ends = (start < lengths) & (lengths <= end)
            index = (lengths - 1 - start).clamp(0, end - start - 1)
            last = torch.where(ends.unsqueeze(-1), hidden[rows, index], last)
        return last
