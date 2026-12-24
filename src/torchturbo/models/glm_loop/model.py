"""TorchTurbo registration and checkpoint layout for GLM-5.4."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchturbo.engine.config import EngineConfig
from torchturbo.parallel import FSDPParallelPlan, FSDPPlanSpec
from torchturbo.utils.flash_attn_utils import cu_seqlens_to_segment_ids
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep

from ..base import TurboModel, TurboVLMModel
from ..glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaPreTrainedModel
from ..glm_moe_dsa.parallel_plan import _replace_moe_only, get_parallel_plan
from ..modules.attention.ulysses import SequenceParallelInputSlicingSpec
from ..registry import register_model
from ..weight_converter import BaseWeightConverter
from .configuration_glm_loop import GlmLoopConfig, GlmLoopTextConfig
from .modeling_glm_loop import GlmLoopTextModel
from .vision import GlmLoopVisionModel, fuse_media


def _replace_text_moe(
    original_module: nn.Module, hf_config: GlmLoopConfig, **kwargs: Any
) -> nn.Module:
    return _replace_moe_only(original_module, hf_config=hf_config.text_config, **kwargs)


class _GlmLoopForLM(TurboModel, GlmMoeDsaPreTrainedModel):
    _no_split_modules = ["GlmLoopDecoderLayer", "GlmOcrVisionBlock"]

    def __init__(self, config: GlmLoopConfig | GlmLoopTextConfig) -> None:
        config._attn_implementation = "eager"
        super().__init__(config)
        text = config.get_text_config()
        if isinstance(config, GlmLoopConfig):
            self.model = nn.Module()
            self.model.visual = GlmLoopVisionModel(config.vision_config)
            self.model.language_model = GlmLoopTextModel(text)
        else:
            self.model = GlmLoopTextModel(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        # The published checkpoint stores the gates at the root, outside the decoder.
        self._gate_names = tuple(f"loop_region_gate_1_{i}" for i in range(text.loop_cycles))
        for name in self._gate_names:
            self.add_module(name, nn.Linear(text.hidden_size, 1))
        self.post_init()
        for name in self._gate_names:
            gate = self.get_submodule(name)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -math.log(text.loop_cycles - 1))

    @property
    def language_model(self) -> GlmLoopTextModel:
        return self.model

    @classmethod
    @contextmanager
    def init_context(
        cls, config: GlmLoopConfig | GlmLoopTextConfig, engine_config: EngineConfig
    ) -> Iterator[None]:
        if engine_config.mtp.enabled:
            raise NotImplementedError("GLM loop training does not support the MTP draft layer.")
        config.get_text_config().num_nextn_predict_layers = 0
        with super().init_context(config, engine_config):
            yield

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        return get_parallel_plan()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.language_model.embed_tokens

    def get_norm(self) -> nn.Module:
        return self.language_model.norm

    def get_sequence_parallel_input_slicing_spec(self) -> SequenceParallelInputSlicingSpec:
        return SequenceParallelInputSlicingSpec(self.language_model, GlmLoopTextModel.forward)

    def on_parallelized(self, parallel_context: dict[str, Any]) -> None:
        sp = parallel_context["sp"]
        self.language_model.sp_group = sp["sp_group"]
        self.language_model.sp_rank = sp["sp_rank"]
        self.language_model.sp_size = sp["sp_size"]

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        return_dict: bool = True,
        mm_token_type_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[torch.Tensor, ...]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise NotImplementedError(
                "GLM loop training only supports full-sequence forward passes."
            )
        if kwargs.get("attention_mask") is not None:
            raise ValueError("Use packed cu_seq_lens_q boundaries for GLM loop training.")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        length = inputs_embeds.size(1)
        device = inputs_embeds.device
        if cu_seq_lens_q is None:
            cu_seq_lens_q = torch.tensor([0, length], dtype=torch.int32, device=device)
        if pixel_values is not None or pixel_values_videos is not None:
            if input_ids is None or not isinstance(self.config, GlmLoopConfig):
                raise ValueError("Media inputs require glm_loop with input_ids.")
            inputs_embeds, position_ids = fuse_media(
                self.model.visual,
                self.config,
                input_ids,
                inputs_embeds,
                position_ids,
                cu_seq_lens_q,
                mm_token_type_ids=mm_token_type_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
        if position_ids is None:
            positions = torch.arange(length, device=device)
            segments = torch.bucketize(positions, cu_seq_lens_q[1:], right=True)
            position_ids = (positions - cu_seq_lens_q[segments]).unsqueeze(0)
        hidden_states = self.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cu_seq_lens_q=cu_seq_lens_q,
            gates=tuple(self.get_submodule(name) for name in self._gate_names),
        )
        logits = self.lm_head(slice_logits_to_keep(hidden_states, logits_to_keep))
        loss = None
        if labels is not None:
            # The engine handles distributed losses. Direct calls also skip sample boundaries.
            segments = cu_seqlens_to_segment_ids(cu_seq_lens_q, length)
            valid = (segments[:, :-1] == segments[:, 1:]) & (segments[:, 1:] != 0)
            targets = labels[:, 1:].masked_fill(~valid, -100)
            targets = F.pad(targets, (0, 1), value=-100)
            targets = slice_logits_to_keep(targets.unsqueeze(-1), logits_to_keep)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.flatten())
        output = CausalLMOutputWithPast(loss=loss, logits=logits)
        return output if return_dict else output.to_tuple()


@register_model("glm_loop_text", config_cls=GlmLoopTextConfig, auto_class=AutoModelForCausalLM)
class TurboGlmLoopForCausalLM(_GlmLoopForLM):
    config_class = GlmLoopTextConfig


@register_model("glm_loop", config_cls=GlmLoopConfig, auto_class=AutoModelForImageTextToText)
class TurboGlmLoopForConditionalGeneration(_GlmLoopForLM, TurboVLMModel):
    config_class = GlmLoopConfig
    multimodal_input_keys = (*TurboVLMModel.multimodal_input_keys, "mm_token_type_ids")
    vision_tower_module_names = (
        "model.visual.patch_embed",
        "model.visual.blocks",
        "model.visual.post_layernorm",
    )
    multi_modal_projector_module_names = ("model.visual.downsample", "model.visual.merger")

    def __init__(self, config: GlmLoopConfig) -> None:
        super().__init__(config)
        self.language_model_module_names = ("model.language_model", "lm_head", *self._gate_names)

    @property
    def language_model(self) -> GlmLoopTextModel:
        return self.model.language_model

    def get_weight_converter(
        self, parallel_context: dict[str, Any], model_path: str
    ) -> BaseWeightConverter:
        converter = super().get_weight_converter(parallel_context, model_path)
        converter.config = self.config.text_config
        return converter

    @classmethod
    def get_default_parallel_plan(cls, **kwargs: Any) -> FSDPParallelPlan:
        plan = get_parallel_plan()
        plan.plan = {
            name.replace("model.", "model.language_model.", 1): spec
            for name, spec in plan.plan.items()
        }
        plan.plan["model.language_model.layers.*.mlp"].replace_module = _replace_text_moe
        plan.plan["model.visual.blocks.*"] = FSDPPlanSpec(activation_checkpoint=True)
        plan.plan["model.visual"] = FSDPPlanSpec(standalone_world_shard=True)
        return plan

    def on_materialized(self) -> None:
        self.model.visual.reset_rotary_embeddings()
