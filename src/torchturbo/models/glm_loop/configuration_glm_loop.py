"""GLM-5.4 configuration for the text backbone and multimodal checkpoint."""

from typing import Any

from transformers import PretrainedConfig

from ..glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from .vision import GlmLoopVisionConfig


class GlmLoopTextConfig(GlmMoeDsaConfig):
    model_type = "glm_loop_text"
    base_config_key = "text_config"
    attribute_map = {**GlmMoeDsaConfig.attribute_map, "sliding_window": "loop_swa_window"}
    ignore_keys_at_rope_validation = {"mrope_section"}

    def __init__(
        self,
        num_hidden_layers: int = 78,
        loop_prelude_layers: int = 26,
        loop_layers: int = 28,
        loop_coda_layers: int = 24,
        loop_cycles: int = 2,
        loop_swa_window: int = 128,
        first_k_dense_replace: int = 3,
        num_nextn_predict_layers: int = 0,
        rope_parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if loop_prelude_layers + loop_layers + loop_coda_layers != num_hidden_layers:
            raise ValueError("GLM loop regions must sum to num_hidden_layers.")
        if min(loop_prelude_layers, loop_coda_layers) < 0 or loop_layers < 1:
            raise ValueError("GLM loop requires a nonempty recurrent region.")
        if loop_cycles < 2 or loop_swa_window < 1:
            raise ValueError("GLM loop requires at least two cycles and a positive window.")
        self.loop_prelude_layers = loop_prelude_layers
        self.loop_layers = loop_layers
        self.loop_coda_layers = loop_coda_layers
        self.loop_cycles = loop_cycles
        self.loop_swa_window = loop_swa_window
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.first_k_dense_replace = first_k_dense_replace

        kwargs.setdefault("max_position_embeddings", 1_048_576)
        kwargs.setdefault("bos_token_id", None)
        if kwargs.get("vocab_size", 154880) == 154880:
            kwargs.setdefault("pad_token_id", 154820)
            kwargs.setdefault("eos_token_id", [154820, 154827, 154829])
        if (num_experts := kwargs.pop("num_experts", None)) is not None:
            kwargs["n_routed_experts"] = num_experts
        if kwargs.get("indexer_types") is None:
            pattern = kwargs.get("index_topk_pattern")
            if isinstance(pattern, (list, tuple)):
                kwargs["indexer_types"] = list(pattern)
            elif {"index_topk_pattern", "index_topk_freq", "index_skip_topk_offset"}.isdisjoint(
                kwargs
            ):
                kwargs.update(index_topk_freq=4, index_skip_topk_offset=3)
        if kwargs.get("mlp_layer_types") is None:
            kwargs["mlp_layer_types"] = [
                "dense" if i < first_k_dense_replace else "sparse" for i in range(num_hidden_layers)
            ]
        rope_parameters = {
            "rope_type": "default",
            "rope_theta": 8_000_000.0,
            **(rope_parameters or {}),
        }
        if kwargs.get("qk_rope_head_dim", 64) == 64:
            rope_parameters.setdefault("mrope_section", [8, 12, 12])
        kwargs.setdefault("position_embedding_type", "mrope-interleave")
        kwargs.setdefault("rope_interleave", True)
        kwargs.setdefault("indexer_rope_interleave", True)
        super().__init__(
            num_hidden_layers=num_hidden_layers, rope_parameters=rope_parameters, **kwargs
        )
        if (
            self.rope_parameters["rope_type"] != "default"
            or self.rope_parameters.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError("GLM loop requires default RoPE over the full rotary head dimension.")
        if (
            self.position_embedding_type != "mrope-interleave"
            or not self.rope_interleave
            or not self.indexer_rope_interleave
        ):
            raise ValueError("GLM loop requires interleaved RoPE in attention and the indexer.")
        sections = self.rope_parameters.get("mrope_section")
        if sections is not None and (
            len(sections) != 3 or min(sections) < 1 or sum(sections) * 2 != self.qk_rope_head_dim
        ):
            raise ValueError(
                "mrope_section must have three positive widths totaling qk_rope_head_dim / 2."
            )
        if self.indexer_types[0] != "full" or self.index_topk < 1:
            raise ValueError("The first layer needs a full indexer with positive index_topk.")
        if self.index_head_dim < self.qk_rope_head_dim or self.index_head_dim & (
            self.index_head_dim - 1
        ):
            raise ValueError("index_head_dim must be a power of two covering qk_rope_head_dim.")
        if self.num_attention_heads != self.num_key_value_heads or self.q_lora_rank is None:
            raise ValueError("GLM loop requires equal head counts and a low-rank query projection.")

    @property
    def effective_num_hidden_layers(self) -> int:
        return self.num_hidden_layers + (self.loop_cycles - 1) * self.loop_layers


class GlmLoopConfig(PretrainedConfig):
    model_type = "glm_loop"
    sub_configs = {"text_config": GlmLoopTextConfig, "vision_config": GlmLoopVisionConfig}

    def __init__(
        self,
        text_config: GlmLoopTextConfig | dict[str, Any] | None = None,
        vision_config: GlmLoopVisionConfig | dict[str, Any] | None = None,
        image_token_id: int = 154854,
        video_token_id: int = 154855,
        image_start_token_id: int = 154830,
        image_end_token_id: int = 154831,
        video_start_token_id: int = 154832,
        video_end_token_id: int = 154833,
        **kwargs: Any,
    ) -> None:
        if not isinstance(text_config, GlmLoopTextConfig):
            text_config = GlmLoopTextConfig(**(text_config or {}))
        if not isinstance(vision_config, GlmLoopVisionConfig):
            vision_config = GlmLoopVisionConfig(**(vision_config or {}))
        self.text_config = text_config
        self.vision_config = vision_config
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.video_start_token_id = video_start_token_id
        self.video_end_token_id = video_end_token_id
        kwargs.setdefault("tie_word_embeddings", False)
        if kwargs.get("eos_token_id") is None:
            kwargs["eos_token_id"] = text_config.eos_token_id
        super().__init__(**kwargs)
        if self.dtype is None:
            self.dtype = text_config.dtype

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        if output.get("dtype") == output["text_config"].get("dtype"):
            output.pop("dtype", None)
        return output
