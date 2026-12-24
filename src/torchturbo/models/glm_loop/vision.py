"""GLM-5.4 vision tower and packed image/video fusion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F
from torchturbo.runtime import get_device_runtime
from torchturbo.utils.flash_attn_utils import cu_seqlens_to_segment_ids
from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrVisionConfig
from transformers.models.glm_ocr.modeling_glm_ocr import (
    GlmOcrVisionModel,
    GlmOcrVisionPatchMerger,
)

if TYPE_CHECKING:
    from .configuration_glm_loop import GlmLoopConfig


class GlmLoopVisionConfig(GlmOcrVisionConfig):
    model_type = "glm_loop_vision"
    image_size: int = 448
    out_hidden_size: int = 6144
    projection_intermediate_size: int = 10240


class GlmLoopVisionModel(GlmOcrVisionModel):
    """GLM-OCR vision encoder with GLM-5.4's checkpoint-specific merger width."""

    config_class = GlmLoopVisionConfig

    def __init__(self, config: GlmLoopVisionConfig) -> None:
        super().__init__(config)
        self.merger = GlmOcrVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.projection_intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.merger.post_projection_norm.eps = config.rms_norm_eps

    def reset_rotary_embeddings(self) -> None:
        """Rebuild non-persistent axial frequencies after meta initialization."""
        rope = self.rotary_pos_emb
        inv_freq, rope.attention_scaling = rope.compute_axial_rope_parameters(self.config)
        rope.inv_freq = inv_freq.to(get_device_runtime().device)
        rope.original_inv_freq = rope.inv_freq.clone()

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return super().forward(pixel_values, grid_thw, return_dict=True).pooler_output


def _packed_positions(
    modalities: torch.Tensor,
    cu_seq_lens_q: torch.Tensor | None,
    grids: dict[int, torch.Tensor],
    merge_size: int,
) -> torch.Tensor:
    """Compute per-sample THW positions, restarting at packed boundaries."""
    segments = (
        cu_seqlens_to_segment_ids(cu_seq_lens_q, modalities.size(1))
        if cu_seq_lens_q is not None
        else torch.ones_like(modalities)
    )
    # Encode (sample, modality) to move only run metadata to the host.
    runs, lengths = torch.unique_consecutive(segments * 3 + modalities, return_counts=True)
    grid_iters = {kind: iter(grid.tolist()) for kind, grid in grids.items()}
    positions = modalities.new_zeros((3, *modalities.shape))
    offset = start = previous_sample = 0
    for run, length in zip(runs.tolist(), lengths.tolist(), strict=True):
        sample, kind = divmod(run, 3)
        if sample == 0:  # SP alignment padding
            break
        if sample != previous_sample:
            offset = 0
            previous_sample = sample
        if kind == 0:
            coords = torch.arange(length, device=modalities.device)
            advance = length
        else:
            grid = next(grid_iters[kind], None)
            if grid is None:
                raise ValueError("Missing grid for a GLM-5.4 media span.")
            t, h, w = grid
            shape = (t, h // merge_size, w // merge_size)
            if length != shape[0] * shape[1] * shape[2]:
                raise ValueError("GLM-5.4 media span length does not match its grid.")
            axes = [torch.arange(size, device=modalities.device) for size in shape]
            coords = torch.stack(torch.meshgrid(*axes, indexing="ij")).reshape(3, -1)
            advance = max(shape)
        positions[:, 0, start : start + length] = coords + offset
        start += length
        offset += advance
    return positions


def fuse_media(
    visual: GlmLoopVisionModel,
    config: GlmLoopConfig,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor | None,
    *,
    mm_token_type_ids: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert all media before sequence sharding, preserving precomputed MRoPE."""
    if input_ids.size(0) != 1:
        raise ValueError("Packed GLM-5.4 media requires a single flattened batch row.")

    # Both modalities use image_token_id. The processor marks video frames with 2.
    if mm_token_type_ids is not None:
        if mm_token_type_ids.numel() != input_ids.numel():
            raise ValueError("mm_token_type_ids must align with the packed input_ids.")
        modalities = mm_token_type_ids.reshape_as(input_ids).long()
    else:
        modalities = (input_ids == config.image_token_id).long()
        if pixel_values_videos is not None:
            starts = (input_ids == config.video_start_token_id).long()
            ends = (input_ids == config.video_end_token_id).long()
            depth = (starts - ends).cumsum(-1)
            if cu_seq_lens_q is not None:
                # A truncated video must not turn the next sample's images into frames.
                segments = cu_seqlens_to_segment_ids(cu_seq_lens_q, input_ids.size(1))
                base = F.pad(depth, (1, 0))[:, cu_seq_lens_q.long()]
                depth = depth - base[:, segments[0] - 1]
            modalities = modalities * (1 + (depth > 0).long())
    merge_size = visual.spatial_merge_size
    patches, indices, grids = [], [], {}
    for kind, values, grid in (
        (1, pixel_values, image_grid_thw),
        (2, pixel_values_videos, video_grid_thw),
    ):
        tokens = torch.where(modalities[0] == kind)[0]
        if values is None and grid is None and tokens.numel() == 0:
            continue
        if values is None or grid is None:
            raise ValueError("GLM-5.4 media requires both pixel values and a THW grid.")
        if kind == 2:
            grid = torch.repeat_interleave(grid, grid[:, 0], dim=0)
            grid[:, 0] = 1
        if tokens.numel() * merge_size**2 != grid.prod(-1).sum().item():
            raise ValueError("GLM-5.4 media token count does not match its grid.")
        patches.append(values)
        indices.append(tokens)
        grids[kind] = grid

    if position_ids is None or position_ids.ndim == 2:
        position_ids = _packed_positions(modalities, cu_seq_lens_q, grids, merge_size)
    if len(patches) == 1:
        features = visual(patches[0], next(iter(grids.values())))
    else:
        features = visual(torch.cat(patches), torch.cat(list(grids.values())))
    inputs_embeds = inputs_embeds.index_copy(
        1, torch.cat(indices), features.to(inputs_embeds).unsqueeze(0)
    )
    return inputs_embeds, position_ids
