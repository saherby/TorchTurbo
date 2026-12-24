"""Packed GLM loop attention. NPU kernels are imported only on the NPU path."""

from bisect import bisect_left, bisect_right
from typing import NamedTuple

import torch
from torch.distributed import ProcessGroup
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaAttention
from ..modules.attention.ulysses import all_gather_sp_with_grad_reduce
from .configuration_glm_loop import GlmLoopTextConfig

_LOOP_ATTENTION_QUERY_CHUNK = 16

KVBank = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
RotaryEmbeddings = tuple[torch.Tensor, torch.Tensor]


class PackedAttention(NamedTuple):
    q_ends: torch.Tensor
    kv_ends: torch.Tensor
    kv_slice: slice
    sp_group: ProcessGroup | None
    sp_size: int
    kv_offsets: torch.Tensor
    local_indices: torch.Tensor


def pack_attention(
    cu_seq_lens: torch.Tensor,
    local_seq_len: int,
    config: GlmLoopTextConfig,
    *,
    sp_group: ProcessGroup | None = None,
    sp_rank: int = 0,
    sp_size: int = 1,
) -> PackedAttention:
    seq_len = local_seq_len * sp_size
    boundaries = cu_seq_lens.tolist()
    last_end = boundaries[-1]
    if last_end > seq_len:
        raise ValueError("Packed sequence boundaries exceed the global token count.")

    seq_ends = cu_seq_lens[1:].to(dtype=torch.int32)
    if last_end < seq_len:
        # Treat tail padding as a separate causal segment.
        seq_ends = F.pad(seq_ends, (0, 1), value=seq_len)
        boundaries.append(seq_len)

    q_start = sp_rank * local_seq_len
    q_stop = q_start + local_seq_len
    first_segment = bisect_right(boundaries, q_start) - 1
    segment_stop = bisect_left(boundaries, q_stop)
    kv_start = boundaries[first_segment]
    # Right-aligned causality needs each KV segment to end with its query shard.
    rank_ends = seq_ends[first_segment:segment_stop].clamp_max(q_stop)
    q_ends = rank_ends - q_start
    kv_ends = rank_ends - kv_start

    positions = torch.arange(q_start, q_stop, dtype=torch.int32, device=cu_seq_lens.device)
    starts = F.pad(seq_ends[:-1], (1, 0))
    segment = torch.bucketize(positions, seq_ends[:-1], right=True)
    token_starts = starts.index_select(0, segment)
    positions = (positions - token_starts).view(-1, 1, 1)
    offsets = torch.arange(config.loop_swa_window, dtype=torch.int32, device=positions.device)
    local_positions = positions - offsets
    kv_offsets = (token_starts - kv_start).view(-1, 1, 1)
    local_indices = (local_positions + kv_offsets).masked_fill(local_positions < 0, -1)
    return PackedAttention(
        q_ends=q_ends,
        kv_ends=kv_ends,
        kv_slice=slice(kv_start, q_stop),
        sp_group=sp_group,
        sp_size=sp_size,
        kv_offsets=kv_offsets,
        local_indices=local_indices,
    )


def _gather_packed_keys(tensor: torch.Tensor, packed: PackedAttention) -> torch.Tensor:
    tensor = all_gather_sp_with_grad_reduce(
        tensor, dim=0, sp_group=packed.sp_group, sp_size=packed.sp_size
    )
    keys = tensor[packed.kv_slice]
    # A recurrent bank can outlive the layer. Avoid pinning other SP shards.
    return keys.clone() if keys.size(0) < tensor.size(0) else keys


def _indexed_attention_chunk(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    key: torch.Tensor,
    key_rope: torch.Tensor,
    topk: torch.Tensor,
    kv_offsets: torch.Tensor,
    local_indices: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    # Map segment-relative top-k and local window positions into the two equal
    # banks inside the checkpoint. Only the original int32 indices stay live.
    prefix = (topk + kv_offsets).masked_fill_(topk < 0, -1)
    local = (local_indices + key.size(0) // 2).masked_fill_(local_indices < 0, -1)
    indices = torch.cat((prefix, local), dim=-1)
    num_queries, num_candidates = indices.shape
    key_ids = indices.clamp_min(0).reshape(-1).long()
    selected = key.index_select(0, key_ids).view(num_queries, num_candidates, -1).float()
    selected_rope = key_rope.index_select(0, key_ids).view(num_queries, num_candidates, -1).float()
    scores = torch.bmm(query.float(), selected.transpose(1, 2))
    scores = scores + torch.bmm(query_rope.float(), selected_rope.transpose(1, 2))
    scores = (scores * scaling).masked_fill(indices[:, None, :] < 0, -torch.inf)
    return torch.bmm(scores.softmax(dim=-1), selected).to(query.dtype)


def _indexed_attention(
    query: torch.Tensor,
    query_rope: torch.Tensor,
    key: torch.Tensor,
    key_rope: torch.Tensor,
    topk: torch.Tensor,
    packed: PackedAttention,
    scaling: float,
) -> torch.Tensor:
    outputs = []
    # Recompute the selected KV per chunk to bound activation memory.
    for start in range(0, query.size(0), _LOOP_ATTENTION_QUERY_CHUNK):
        stop = start + _LOOP_ATTENTION_QUERY_CHUNK
        args = (
            query[start:stop],
            query_rope[start:stop],
            key,
            key_rope,
            topk[start:stop, 0],
            packed.kv_offsets[start:stop, 0],
            packed.local_indices[start:stop, 0],
            scaling,
        )
        if torch.is_grad_enabled():
            output = checkpoint(
                _indexed_attention_chunk, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            output = _indexed_attention_chunk(*args)
        outputs.append(output)
    return torch.cat(outputs, dim=0)


def npu_attention(
    attention: GlmMoeDsaAttention,
    hidden_states: torch.Tensor,
    position_embeddings: RotaryEmbeddings,
    packed: PackedAttention,
    prev_topk: torch.Tensor | None,
    first_bank: KVBank | None,
) -> tuple[torch.Tensor, KVBank]:
    import torch_npu

    from ..glm_moe_dsa.npu import _npu_prepare_qkv_for_mla_absorb

    query, query_rope, kv_latent, _, k_rope, q_resid, kv_weight = _npu_prepare_qkv_for_mla_absorb(
        attention, hidden_states, position_embeddings
    )
    query = query.squeeze(0).contiguous()
    query_rope = query_rope.squeeze(0).contiguous()
    kv_latent = _gather_packed_keys(kv_latent.squeeze(0), packed)
    k_rope = _gather_packed_keys(k_rope.squeeze(0), packed)

    if first_bank is None:
        topk = prev_topk
        if attention.indexer is not None:
            index_query, index_key, weights = attention.indexer.project(
                hidden_states, q_resid, position_embeddings
            )
            index_key = _gather_packed_keys(index_key.squeeze(0), packed)
            topk, _ = torch_npu.npu_lightning_indexer(
                index_query.squeeze(0),
                index_key,
                (weights.squeeze(0) * attention.indexer.softmax_scale).to(torch.bfloat16),
                actual_seq_lengths_query=packed.q_ends,
                actual_seq_lengths_key=packed.kv_ends,
                layout_query="TND",
                layout_key="TND",
                sparse_count=attention.config.index_topk,
                sparse_mode=3,
            )
        assert topk is not None
        output, *_ = torch_npu.npu_sparse_flash_attention(
            query,
            kv_latent,
            kv_latent,
            topk,
            attention.scaling,
            actual_seq_lengths_query=packed.q_ends,
            actual_seq_lengths_kv=packed.kv_ends,
            query_rope=query_rope,
            key_rope=k_rope,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=True,
        )
    else:
        first_latent, first_rope, topk = first_bank
        key = torch.cat((first_latent, kv_latent), dim=0)
        key_rope = torch.cat((first_rope, k_rope), dim=0)
        # Normalize first-pass and local candidates together.
        output = _indexed_attention(
            query,
            query_rope,
            key.squeeze(1),
            key_rope.squeeze(1),
            topk,
            packed,
            attention.scaling,
        )
    value_weight = kv_weight[:, -attention.v_head_dim :]
    output = torch.einsum("shd,hvd->shv", output, value_weight)
    output = output.reshape(1, hidden_states.size(1), -1).to(hidden_states.dtype)
    # The second loop pass reuses this rank's gathered first-pass KV prefix.
    return attention.o_proj(output), (kv_latent, k_rope, topk)
