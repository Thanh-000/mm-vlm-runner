"""Verbatim PromptedVilt architecture from Tree-Shu-Zhao/RebQ.pytorch (src/model/rebq_vilt.py)."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling
from transformers.models.vilt.modeling_vilt import (
    ViltAttention,
    ViltEmbeddings,
    ViltEncoder,
    ViltLayer,
    ViltPooler,
    ViltPreTrainedModel,
    ViltSelfAttention,
)


class PromptedViltSelfAttention(ViltSelfAttention):
    """Verbatim RebQ PromptedViltSelfAttention injecting memory/language/vision prefix K,V prompts."""

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(*new_shape).permute(0, 2, 1, 3)

    def _reshape_prompt_kv(self, pair: list[torch.Tensor], bsz: int) -> tuple[torch.Tensor, torch.Tensor]:
        pk, pv = pair
        pk = pk.reshape(bsz, -1, self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)
        pv = pv.reshape(bsz, -1, self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)
        return pk, pv

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None, output_attentions: bool = False,
        memory: Any = None, language_prompts: Any = None, vision_prompts: Any = None, text_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, ...]:
        bsz = int(hidden_states.shape[0])
        query_layer = self._transpose_for_scores(self.query(hidden_states))
        key_layer = self._transpose_for_scores(self.key(hidden_states))
        value_layer = self._transpose_for_scores(self.value(hidden_states))

        pk = lpk = vpk = None
        if memory is not None:
            pk, pv = self._reshape_prompt_kv(memory, bsz)
            key_layer = torch.cat((pk, key_layer), dim=2)
            value_layer = torch.cat((pv, value_layer), dim=2)
        if language_prompts is not None and vision_prompts is None:
            lpk, lpv = self._reshape_prompt_kv(language_prompts, bsz)
            key_layer = torch.cat((key_layer[:, :, :1, :], lpk, key_layer[:, :, 1:, :]), dim=2)
            value_layer = torch.cat((value_layer[:, :, :1, :], lpv, value_layer[:, :, 1:, :]), dim=2)
        if language_prompts is not None and vision_prompts is not None:
            assert text_len is not None
            lpk, lpv = self._reshape_prompt_kv(language_prompts, bsz)
            vpk, vpv = self._reshape_prompt_kv(vision_prompts, bsz)
            key_layer = torch.cat(
                (key_layer[:, :, :1, :], lpk, key_layer[:, :, 1 : text_len + 1, :], vpk, key_layer[:, :, text_len + 1 :, :]),
                dim=2,
            )
            value_layer = torch.cat(
                (value_layer[:, :, :1, :], lpv, value_layer[:, :, 1 : text_len + 1, :], vpv, value_layer[:, :, text_len + 1 :, :]),
                dim=2,
            )
        if language_prompts is None and vision_prompts is not None:
            assert text_len is not None
            vpk, vpv = self._reshape_prompt_kv(vision_prompts, bsz)
            key_layer = torch.cat((key_layer[:, :, : text_len + 1, :], vpk, key_layer[:, :, text_len + 1 :, :]), dim=2)
            value_layer = torch.cat((value_layer[:, :, : text_len + 1, :], vpv, value_layer[:, :, text_len + 1 :, :]), dim=2)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            if pk is not None:
                attention_mask = torch.cat((torch.zeros_like(attention_mask[:, :, :, : pk.shape[2]]), attention_mask), dim=-1)
            if lpk is not None and vpk is None:
                attention_mask = torch.cat(
                    (attention_mask[:, :, :, :1], torch.zeros_like(attention_mask[:, :, :, : lpk.shape[2]]), attention_mask[:, :, :, 1:]),
                    dim=-1,
                )
            if lpk is not None and vpk is not None:
                assert text_len is not None
                attention_mask = torch.cat(
                    (
                        attention_mask[:, :, :, :1],
                        torch.zeros_like(attention_mask[:, :, :, : lpk.shape[2]]),
                        attention_mask[:, :, :, 1 : text_len + 1],
                        torch.zeros_like(attention_mask[:, :, :, : vpk.shape[2]]),
                        attention_mask[:, :, :, text_len + 1 :],
                    ),
                    dim=-1,
                )
            if lpk is None and vpk is not None:
                assert text_len is not None
                attention_mask = torch.cat(
                    (
                        attention_mask[:, :, :, : text_len + 1],
                        torch.zeros_like(attention_mask[:, :, :, : vpk.shape[2]]),
                        attention_mask[:, :, :, text_len + 1 :],
                    ),
                    dim=-1,
                )
            attention_scores = attention_scores + attention_mask

        attention_probs = self.dropout(nn.Softmax(dim=-1)(attention_scores))
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        context_layer = torch.matmul(attention_probs, value_layer).permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(*(context_layer.size()[:-2] + (self.all_head_size,)))
        return (context_layer, attention_probs) if output_attentions else (context_layer,)


class PromptedViltAttention(ViltAttention):
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.attention = PromptedViltSelfAttention(config)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None, output_attentions: bool = False,
        memory: Any = None, language_prompts: Any = None, vision_prompts: Any = None, text_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, ...]:
        self_outputs = self.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions,
            memory=memory,
            language_prompts=language_prompts,
            vision_prompts=vision_prompts,
            text_len=text_len,
        )
        return (self.output(self_outputs[0], hidden_states),) + self_outputs[1:]


class PromptedViltLayer(ViltLayer):
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.attention = PromptedViltAttention(config)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None, output_attentions: bool = False,
        memory: Any = None, language_prompts: Any = None, vision_prompts: Any = None, text_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, ...]:
        self_attn_out = self.attention(
            self.layernorm_before(hidden_states),
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
            memory=memory,
            language_prompts=language_prompts,
            vision_prompts=vision_prompts,
            text_len=text_len,
        )
        attention_output = self_attn_out[0]
        hidden_states = attention_output + hidden_states.to(attention_output.device)
        layer_output = self.output(self.intermediate(self.layernorm_after(hidden_states)), hidden_states)
        return (layer_output,) + self_attn_out[1:]


class PromptedViltEncoder(ViltEncoder):
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.layer = nn.ModuleList([PromptedViltLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None, output_attentions: bool = False,
        output_hidden_states: bool = False, return_dict: bool = True,
        vision_prompts: Any = None, vision_prompt_position: Optional[str] = None, vision_prompt_layers: Optional[int] = None,
        language_prompts: Any = None, language_prompt_position: Optional[str] = None, language_prompt_layers: Optional[int] = None,
        memory: Any = None, memory_prompt_position: Optional[str] = None, memory_prompt_layers: Optional[int] = None,
        text_len: Optional[int] = None,
    ) -> Union[Tuple[torch.Tensor, ...], BaseModelOutput]:
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        hidden_states = hidden_states.detach()
        m_layers = int(memory_prompt_layers or 0)
        l_layers = int(language_prompt_layers or 0)
        v_layers = int(vision_prompt_layers or 0)

        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)  # type: ignore[operator]
            layer_head_mask = head_mask[i] if head_mask is not None else None
            bsz, device = int(hidden_states.shape[0]), hidden_states.device
            attention_prompt = False

            if memory is not None and i < m_layers:
                if memory_prompt_position == "input":
                    mem_len = int(memory[0].shape[1])
                    if i == 0:
                        hidden_states = torch.cat((hidden_states[:, :1, :], memory[i], hidden_states[:, 1:, :]), dim=1)
                        if attention_mask is not None:
                            mem_mask = torch.zeros(bsz, 1, 1, mem_len, device=device, dtype=attention_mask.dtype)
                            attention_mask = torch.cat((mem_mask, attention_mask), dim=-1)
                    else:
                        hidden_states = torch.cat((hidden_states[:, :1, :], memory[i], hidden_states[:, 1 + mem_len :, :]), dim=1)
                elif memory_prompt_position == "attention":
                    layer_outputs = layer_module(hidden_states, attention_mask, layer_head_mask, output_attentions, memory=memory[i])
                    attention_prompt = True

            if language_prompts is not None and language_prompt_position == "input" and i < l_layers:
                l_len = int(language_prompts[0].shape[1])
                if i == 0:
                    hidden_states = torch.cat((hidden_states[:, :1, :], language_prompts[i], hidden_states[:, 1:, :]), dim=1)
                    if attention_mask is not None:
                        l_mask = torch.zeros(bsz, 1, 1, l_len, device=device, dtype=attention_mask.dtype)
                        attention_mask = torch.cat((l_mask, attention_mask), dim=-1)
                else:
                    hidden_states = torch.cat((hidden_states[:, :1, :], language_prompts[i], hidden_states[:, 1 + l_len :, :]), dim=1)

            if vision_prompts is not None and vision_prompt_position == "input" and i < v_layers:
                assert text_len is not None
                v_len = int(vision_prompts[0].shape[1])
                l_len = 0 if (language_prompts is None or language_prompt_position == "attention") else int(language_prompts[0].shape[1])
                off = text_len + l_len + 1
                if i == 0:
                    hidden_states = torch.cat((hidden_states[:, :off, :], vision_prompts[i], hidden_states[:, off:, :]), dim=1)
                    if attention_mask is not None:
                        v_mask = torch.zeros(bsz, 1, 1, v_len, device=device, dtype=attention_mask.dtype)
                        attention_mask = torch.cat((v_mask, attention_mask), dim=-1)
                else:
                    hidden_states = torch.cat((hidden_states[:, :off, :], vision_prompts[i], hidden_states[:, off + v_len :, :]), dim=1)

            l_att = language_prompts is not None and language_prompt_position == "attention" and i < l_layers
            v_att = vision_prompts is not None and vision_prompt_position == "attention" and i < v_layers
            if not attention_prompt:
                if l_att and v_att:
                    layer_outputs = layer_module(
                        hidden_states, attention_mask, layer_head_mask, output_attentions,
                        language_prompts=language_prompts[i], vision_prompts=vision_prompts[i], text_len=text_len,
                    )
                elif l_att:
                    layer_outputs = layer_module(
                        hidden_states, attention_mask, layer_head_mask, output_attentions,
                        language_prompts=language_prompts[i], text_len=text_len,
                    )
                elif v_att:
                    layer_outputs = layer_module(
                        hidden_states, attention_mask, layer_head_mask, output_attentions,
                        vision_prompts=vision_prompts[i], text_len=text_len,
                    )
                else:
                    layer_outputs = layer_module(hidden_states, attention_mask, layer_head_mask, output_attentions)

            hidden_states = layer_outputs[0]
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)  # type: ignore[operator]

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)  # type: ignore[operator]
        if not return_dict:
            return tuple(v for v in (hidden_states, all_hidden_states, all_self_attentions) if v is not None)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states, attentions=all_self_attentions)


class PromptedVilt(ViltPreTrainedModel):
    """Verbatim PromptedVilt model from Tree-Shu-Zhao/RebQ.pytorch."""

    def __init__(self, config: Any, add_pooling_layer: bool = False) -> None:
        super().__init__(config)
        self.config = config
        self.embeddings = ViltEmbeddings(config)
        self.encoder = PromptedViltEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pooler = ViltPooler(config) if add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embeddings.text_embeddings.word_embeddings

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embeddings.text_embeddings.word_embeddings = value

    def forward(
        self, input_ids: Optional[torch.LongTensor] = None, attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None, pixel_values: Optional[torch.FloatTensor] = None,
        pixel_mask: Optional[torch.LongTensor] = None, head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None, image_embeds: Optional[torch.FloatTensor] = None,
        image_token_type_idx: Optional[int] = None, output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None, return_dict: Optional[bool] = None,
        vision_prompts: Any = None, vision_prompt_position: Optional[str] = None, vision_prompt_layers: Optional[int] = None,
        language_prompts: Any = None, language_prompt_position: Optional[str] = None, language_prompt_layers: Optional[int] = None,
        memory: Any = None, memory_prompt_position: Optional[str] = None, memory_prompt_layers: Optional[int] = None,
    ) -> Union[BaseModelOutputWithPooling, Tuple[Any, ...]]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        input_shape = input_ids.size() if input_ids is not None else inputs_embeds.size()[:-1]  # type: ignore[union-attr]
        text_batch_size, _ = input_shape
        device = input_ids.device if input_ids is not None else inputs_embeds.device  # type: ignore[union-attr]
        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=device)  # type: ignore[assignment]
        if pixel_mask is None:
            pixel_mask = torch.ones((text_batch_size, self.config.image_size, self.config.image_size), device=device)  # type: ignore[assignment]
        head_mask_exp = self.get_head_mask(head_mask, self.config.num_hidden_layers)
        img_tt_idx = 1 if image_token_type_idx is None else int(image_token_type_idx)
        embedding_output, emb_mask = self.embeddings(
            input_ids, attention_mask, token_type_ids, pixel_values, pixel_mask, inputs_embeds, image_embeds,
            image_token_type_idx=img_tt_idx,
        )
        extended_attention_mask = self.get_extended_attention_mask(emb_mask, input_shape)
        text_len = int(input_ids.size(-1)) if input_ids is not None else int(input_shape[1])
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask_exp,
            output_attentions=bool(output_attentions),
            output_hidden_states=bool(output_hidden_states),
            return_dict=bool(return_dict),
            vision_prompts=vision_prompts,
            vision_prompt_position=vision_prompt_position,
            vision_prompt_layers=vision_prompt_layers,
            language_prompts=language_prompts,
            language_prompt_position=language_prompt_position,
            language_prompt_layers=language_prompt_layers,
            memory=memory,
            memory_prompt_position=memory_prompt_position,
            memory_prompt_layers=memory_prompt_layers,
            text_len=text_len,
        )
        sequence_output = self.layernorm(encoder_outputs[0])
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        if not return_dict:
            return (sequence_output, pooled_output) + encoder_outputs[1:]
        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )
