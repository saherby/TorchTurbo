"""GLM-5.4 recurrent decoder for packed training."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed import ProcessGroup
from torch.nn import functional as F
from torchturbo.utils.flash_attn_utils import cu_seqlens_to_segment_ids

from ..glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaIndexer,
    GlmMoeDsaRMSNorm,
    GlmMoeDsaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from .configuration_glm_loop import GlmLoopTextConfig
from .npu import (
    KVBank,
    PackedAttention,
    RotaryEmbeddings,
    npu_attention,
    pack_attention,
)

_INDEXER_QUERY_CHUNK = 128


class GlmLoopRotaryEmbedding(GlmMoeDsaRotaryEmbedding):
    def __init__(self, config: GlmLoopTextConfig) -> None:
        super().__init__(config)
        # Materialize lazily after TorchTurbo's meta initialization.
        self.register_buffer("inv_freq", None, persistent=False)
        self.register_buffer("mrope_axes", None, persistent=False)

    def _compute_axes(self, device: torch.device) -> torch.Tensor:
        # Interleave temporal, height and width frequencies until each axis is exhausted.
        sections = self.config.rope_parameters.get("mrope_section")
        if not sections:
            raise ValueError("Multimodal positions require mrope_section.")
        remaining = list(sections)
        axes = []
        for i in range(sum(sections)):
            axis = i % 3
            while remaining[axis] == 0:
                axis = (axis + 1) % 3
            axes.append(axis)
            remaining[axis] -= 1
        return torch.tensor(axes, device=device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> RotaryEmbeddings:
        if self.inv_freq is None:
            self.inv_freq = self._precompute_inv_freq(x.device)
        if position_ids.ndim == 2:
            return super().forward(x, position_ids)
        if position_ids.ndim != 3 or position_ids.size(0) not in (3, 4):
            raise ValueError("Expected three THW position rows and an optional leading text row.")
        if self.mrope_axes is None:
            self.mrope_axes = self._compute_axes(x.device)
        positions = position_ids[-3:].float().index_select(0, self.mrope_axes)
        angles = positions.movedim(0, -1) * self.inv_freq.float()
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal rotation of indexer vectors, with FP32 accumulation."""
    values = x.float()
    width = x.size(-1)
    stride = 1
    while stride < width:
        left, right = values.reshape(-1, 2, stride).unbind(1)
        values = torch.stack((left + right, left - right), dim=1)
        stride *= 2
    return (values.reshape_as(x) * width**-0.5).to(x.dtype)


class GlmLoopIndexer(GlmMoeDsaIndexer):
    @torch.no_grad()
    def project(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: RotaryEmbeddings,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self.wq_b(q_resid).unflatten(-1, (self.n_heads, self.head_dim))
        key = self.wk(hidden_states)
        norm = self.k_norm
        key = F.layer_norm(
            key.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(), norm.eps
        ).to(key.dtype)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            rotary = apply_rotary_pos_emb(
                x[..., : self.qk_rope_head_dim], *position_embeddings, unsqueeze_dim=2
            )
            return _hadamard(torch.cat((rotary, x[..., self.qk_rope_head_dim :]), dim=-1))

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            weights = F.linear(hidden_states.float(), self.weights_proj.weight.float())
        return rotate(query), rotate(key.unsqueeze(2)), weights * self.n_heads**-0.5

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: RotaryEmbeddings,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        query, key, weights = self.project(hidden_states, q_resid, position_embeddings)
        # Bound the FP32 per-head scores while still ranking over all keys.
        key = key.squeeze(2).float()
        k = min(self.index_topk, key.size(1))
        chunks = []
        with torch.autocast(device_type=query.device.type, enabled=False):
            for start in range(0, query.size(1), _INDEXER_QUERY_CHUNK):
                rows = slice(start, start + _INDEXER_QUERY_CHUNK)
                scores = torch.einsum("bshd,btd->bsht", query[:, rows].float(), key)
                scores.mul_(self.softmax_scale).relu_()
                scores = torch.einsum("bsht,bsh->bst", scores, weights[:, rows])
                scores.masked_fill_(~causal_mask[:, rows], -torch.inf)
                chunks.append(scores.topk(k, dim=-1).indices.int())
        return torch.cat(chunks, dim=1)


class GlmLoopAttention(GlmMoeDsaAttention):
    indexer_cls: type[GlmMoeDsaIndexer] = GlmLoopIndexer

    def __init__(self, config: GlmLoopTextConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.q_a_layernorm.variance_epsilon = config.rms_norm_eps
        self.kv_a_layernorm.variance_epsilon = config.rms_norm_eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: RotaryEmbeddings,
        causal_mask: torch.Tensor | None,
        prev_topk: torch.Tensor | None,
        first_bank: KVBank | None,
        local_mask: torch.Tensor | None,
        packed: PackedAttention | None,
    ) -> tuple[torch.Tensor, KVBank]:
        if packed is not None:
            return npu_attention(
                self, hidden_states, position_embeddings, packed, prev_topk, first_bank
            )

        assert causal_mask is not None
        batch_size, seq_len, _ = hidden_states.shape
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(q_resid).view(batch_size, seq_len, self.num_heads, self.qk_head_dim)
        q_nope, q_rope = query.transpose(1, 2).split(
            (self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1
        )
        query = torch.cat((q_nope, apply_rotary_pos_emb(q_rope, *position_embeddings)), dim=-1)

        kv_latent, k_rope = self.kv_a_proj_with_mqa(hidden_states).split(
            (self.kv_lora_rank, self.qk_rope_head_dim), dim=-1
        )
        kv_latent = self.kv_a_layernorm(kv_latent)
        k_rope = apply_rotary_pos_emb(k_rope.unsqueeze(1), *position_embeddings)
        if first_bank is None:
            topk = prev_topk
            if self.indexer is not None:
                topk = self.indexer(hidden_states, q_resid, position_embeddings, causal_mask)
            latents, rope = kv_latent, k_rope
        else:
            first_latent, first_rope, topk = first_bank
            latents = torch.cat((first_latent, kv_latent), dim=1)
            rope = torch.cat((first_rope, k_rope), dim=2)

        # A position present in both banks participates twice in one softmax.
        allowed = torch.zeros_like(causal_mask).scatter_(-1, topk.long(), True) & causal_mask
        if first_bank is not None:
            allowed = torch.cat((allowed, local_mask), dim=-1)
        mask = torch.zeros_like(allowed, dtype=query.dtype).masked_fill_(~allowed, -torch.inf)
        kv = self.kv_b_proj(latents).view(
            batch_size, -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, value = kv.transpose(1, 2).split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)
        key = torch.cat((k_nope, rope.expand(-1, self.num_heads, -1, -1)), dim=-1)
        output, _ = eager_attention_forward(
            self, query, key, value, mask.unsqueeze(1), self.scaling, self.attention_dropout
        )
        return self.o_proj(output.flatten(2)), (kv_latent, k_rope, topk)


class GlmLoopDecoderLayer(GlmMoeDsaDecoderLayer):
    attention_cls: type[GlmMoeDsaAttention] = GlmLoopAttention

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: RotaryEmbeddings,
        causal_mask: torch.Tensor | None,
        prev_topk: torch.Tensor | None,
        packed: PackedAttention | None,
        first_bank: KVBank | None = None,
        local_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, KVBank]:
        output, bank = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            causal_mask,
            prev_topk,
            first_bank,
            local_mask,
            packed,
        )
        hidden_states = hidden_states + output
        mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        if isinstance(mlp_output, tuple):
            # TorchTurbo's parallel MoELayer returns (output, bias).
            mlp_output, _ = mlp_output
        return hidden_states + mlp_output, bank


class GlmLoopTextModel(nn.Module):
    def __init__(self, config: GlmLoopTextConfig) -> None:
        super().__init__()
        self.config = config
        self.sp_group: ProcessGroup | None = None
        self.sp_rank = 0
        self.sp_size = 1
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            GlmLoopDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.rotary_emb = GlmLoopRotaryEmbedding(config)
        self.norm = GlmMoeDsaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def _prepare_npu_attention(
        self, hidden_states: torch.Tensor, cu_seq_lens_q: torch.Tensor
    ) -> PackedAttention | None:
        config = self.config
        if (
            hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.size(0) != 1
            or config.kv_lora_rank != 512
            or config.qk_rope_head_dim != 64
            or config.index_head_dim != 128
            or config.index_n_heads not in (8, 16, 24, 32, 64)
            or config.num_attention_heads not in (1, 2, 4, 8, 16, 32, 64, 128)
            or config.index_topk > 2048
            or config.attention_dropout != 0
        ):
            return None
        return pack_attention(
            cu_seq_lens_q,
            hidden_states.size(1),
            config,
            sp_group=self.sp_group,
            sp_rank=self.sp_rank,
            sp_size=self.sp_size,
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seq_lens_q: torch.Tensor,
        gates: tuple[nn.Linear, ...],
    ) -> torch.Tensor:
        hidden_states = inputs_embeds
        packed = self._prepare_npu_attention(hidden_states, cu_seq_lens_q)
        causal_mask = local_mask = None
        if packed is None:
            if self.sp_size > 1:
                raise ValueError(
                    "GLM loop sequence parallelism requires packed NPU sparse attention."
                )
            batch, length, _ = hidden_states.shape
            positions = torch.arange(length, device=hidden_states.device)
            distance = positions[:, None] - positions
            segments = cu_seqlens_to_segment_ids(cu_seq_lens_q, length)
            same_segment = segments.unsqueeze(-1) == segments.unsqueeze(-2)
            causal_mask = (same_segment & (distance >= 0)).expand(batch, -1, -1)
            local_mask = causal_mask & (distance < self.config.loop_swa_window)

        rope = self.rotary_emb(hidden_states, position_ids)
        start = self.config.loop_prelude_layers
        stop = start + self.config.loop_layers
        topk = None
        for i in range(start):
            hidden_states, bank = self.layers[i](hidden_states, rope, causal_mask, topk, packed)
            topk = bank[-1]

        # Only the first cycle advances the shared index chain. Its KV remains
        # attached to the graph for gradients from every subsequent cycle.
        first_banks: list[KVBank] = []
        for cycle, gate in enumerate(gates):
            residual = hidden_states
            beta = gate(F.rms_norm(residual, (residual.size(-1),))).sigmoid()
            for i in range(start, stop):
                prefix = first_banks[i - start] if cycle else None
                hidden_states, bank = self.layers[i](
                    hidden_states, rope, causal_mask, topk, packed, prefix, local_mask
                )
                if cycle == 0:
                    first_banks.append(bank)
                    topk = bank[-1]
            hidden_states = residual + beta * (hidden_states - residual)

        for i in range(stop, len(self.layers)):
            hidden_states, bank = self.layers[i](hidden_states, rope, causal_mask, topk, packed)
            topk = bank[-1]
        return self.norm(hidden_states)
