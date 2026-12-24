"""Small GLM-5.4 training and checkpoint contracts."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from torchturbo.engine.config import EngineConfig, ParameterGroup
from torchturbo.models import get_model
from torchturbo.models.glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    TurboGlmLoopForCausalLM,
    TurboGlmLoopForConditionalGeneration,
)
from torchturbo.models.glm_loop.modeling_glm_loop import GlmLoopRotaryEmbedding
from torchturbo.models.glm_loop.npu import _indexed_attention, pack_attention
from torchturbo.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaIndexer,
    GlmMoeDsaMoE,
)
from transformers import AutoConfig, AutoModelForImageTextToText


def _text_config(**overrides) -> GlmLoopTextConfig:
    kwargs = dict(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        num_hidden_layers=5,
        loop_prelude_layers=1,
        loop_layers=2,
        loop_coda_layers=2,
        loop_swa_window=3,
        first_k_dense_replace=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        index_topk=3,
        index_n_heads=4,
        index_head_dim=16,
        indexer_types=["full", "full", "shared", "shared", "full"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 8_000_000,
            "mrope_section": [2, 1, 1],
        },
    )
    return GlmLoopTextConfig(**{**kwargs, **overrides})


def _config() -> GlmLoopConfig:
    return GlmLoopConfig(
        text_config=_text_config(num_nextn_predict_layers=1),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            out_hidden_size=32,
            projection_intermediate_size=48,
            num_heads=2,
            intermediate_size=32,
            patch_size=2,
            temporal_patch_size=1,
        ),
        image_token_id=99,
        video_start_token_id=91,
        video_end_token_id=92,
    )


def test_config_and_checkpoint_layout(tmp_path: Path) -> None:
    defaults = GlmLoopTextConfig()
    assert defaults.effective_num_hidden_layers == 106
    assert defaults.indexer_types[:7] == ["full"] * 3 + ["shared"] * 3 + ["full"]
    assert defaults.sliding_window == defaults.loop_swa_window == 128
    assert defaults.pad_token_id == 154820
    assert defaults.eos_token_id == [154820, 154827, 154829]
    with pytest.raises(ValueError, match="sum"):
        _text_config(loop_coda_layers=1)
    with pytest.raises(ValueError, match="full indexer"):
        _text_config(indexer_types=["shared"] * 5)
    with pytest.raises(ValueError, match="mrope_section"):
        _text_config(rope_parameters={"mrope_section": [1, 1, 1]})

    _config().save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path)
    assert get_model(config.model_type) is TurboGlmLoopForConditionalGeneration
    assert get_model(config.text_config.model_type) is TurboGlmLoopForCausalLM
    with TurboGlmLoopForConditionalGeneration.init_context(config, EngineConfig()):
        assert config.text_config.num_nextn_predict_layers == 0
        model = AutoModelForImageTextToText.from_config(config)
    assert model.get_sequence_parallel_input_slicing_spec().module is model.model.language_model
    keys = model.state_dict()
    assert keys["loop_region_gate_1_0.weight"].shape == (1, 32)
    assert keys["loop_region_gate_1_1.bias"].shape == (1,)
    assert "model.language_model.layers.1.mlp.experts.0.gate_proj.weight" in keys
    assert "model.language_model.layers.2.self_attn.indexer.wk.weight" not in keys
    assert "model.visual.merger.gate_proj.weight" in keys
    assert model.get_norm() is model.model.language_model.norm
    groups = model.get_parameter_groups()
    grouped = [
        name
        for group in (
            ParameterGroup.LANGUAGE_MODEL,
            ParameterGroup.VISION_TOWER,
            ParameterGroup.MULTI_MODAL_PROJECTOR,
        )
        for name, _ in groups[group]
    ]
    assert sorted(grouped) == sorted(dict(model.named_parameters()))
    plan = model.get_default_parallel_plan()
    assert plan.match("model.language_model.layers.2.mlp").replace_module is not None
    assert plan.match("model.language_model.layers.2.mlp.experts").placement.mesh_dim == "edp"
    assert plan.match("model.visual.blocks.0").activation_checkpoint
    # Subclass selection must leave the original model's constructors unchanged.
    original = GlmMoeDsaDecoderLayer(config.text_config, 0)
    assert type(original.self_attn) is GlmMoeDsaAttention
    assert type(original.self_attn.indexer) is GlmMoeDsaIndexer


def test_nested_dtype_and_indexer_schedule() -> None:
    text = _text_config(dtype="bfloat16", indexer_types=None, index_topk_freq=2)
    assert text.indexer_types == ["full", "full", "shared", "full", "shared"]
    config = GlmLoopConfig(text_config=text, dtype=None)
    assert config.dtype == torch.bfloat16
    assert "dtype" not in config.to_diff_dict()
    assert config.to_diff_dict()["text_config"]["dtype"] == "bfloat16"
    override = GlmLoopConfig(text_config=text, dtype="float32")
    assert override.to_diff_dict()["dtype"] == "float32"


@pytest.mark.parametrize("params", [None, {}, {"rope_type": "default"}])
def test_mrope_checkpoint_axes_and_partial_defaults(params: dict | None) -> None:
    config = GlmLoopTextConfig(rope_parameters=params)
    assert config.rope_parameters["mrope_section"] == [8, 12, 12]
    rotary = GlmLoopRotaryEmbedding(config)
    axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    positions = torch.arange(12).view(3, 1, 4)
    frequencies = 1 / (8_000_000 ** (torch.arange(0, 64, 2).float() / 64))
    angles = positions[axes].movedim(0, -1) * frequencies
    expected = angles.repeat(1, 1, 2)
    for ids in (positions, F.pad(positions, (0, 0, 0, 0, 1, 0))):
        cos, sin = rotary(torch.empty(1, 4, 32), ids)
        torch.testing.assert_close(cos, expected.cos())
        torch.testing.assert_close(sin, expected.sin())
    assert not rotary.state_dict()


@torch.no_grad()
def test_chunked_indexer_preserves_fp32_ranking() -> None:
    torch.manual_seed(65)
    model = TurboGlmLoopForCausalLM(_text_config()).bfloat16().eval()
    indexer = model.model.layers[0].self_attn.indexer
    x = torch.randn(2, 139, 32, dtype=torch.bfloat16)
    residual = torch.randn(2, 139, 16, dtype=x.dtype)
    rope = model.model.rotary_emb(x, torch.arange(139)[None])
    causal = torch.ones(2, 139, 139, dtype=torch.bool).tril()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        query, key, weights = indexer.project(x, residual, rope)
        actual = indexer(x, residual, rope, causal)
    assert query.dtype == key.dtype == torch.bfloat16
    expected_weights = F.linear(x.float(), indexer.weights_proj.weight.float())
    torch.testing.assert_close(weights, expected_weights * indexer.n_heads**-0.5)
    scores = query.float() @ key.squeeze(2).float().transpose(-1, -2).unsqueeze(1)
    scores = weights.unsqueeze(-2) @ (scores * indexer.softmax_scale).relu()
    scores = scores.squeeze(-2).masked_fill(~causal, -torch.inf)
    expected = scores.topk(indexer.index_topk).indices.int()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("cycles", [2, 3])
def test_loop_reuses_layers_and_first_cycle_kv(cycles: int) -> None:
    torch.manual_seed(23)
    config = _text_config(loop_cycles=cycles)
    model = TurboGlmLoopForCausalLM(config)
    layers = model.model.layers
    assert isinstance(layers[1].mlp, GlmMoeDsaMoE)
    calls, banks, index_calls = [], [], []

    def record(layer, args, outputs):
        calls.append(layer.self_attn.layer_idx)
        banks.append(outputs[1])

    handles = [layer.register_forward_hook(record) for layer in layers]
    handles.append(
        layers[1].self_attn.indexer.register_forward_hook(lambda *_: index_calls.append(1))
    )
    ids = torch.randint(0, 80, (1, 12))
    output = model(ids, labels=ids, cu_seq_lens_q=torch.tensor([0, 5, 11], dtype=torch.int32))
    for handle in handles:
        handle.remove()
    assert calls == [0] + [1, 2] * cycles + [3, 4]
    assert len(index_calls) == 1
    # The coda starts with a shared layer and must continue the first cycle's chain.
    assert all(bank[2] is banks[1][2] for bank in banks[2:-1])
    first_kv = banks[1][0]
    later_kv = banks[3][0]
    assert first_kv is not later_kv
    first_kv.retain_grad()
    output.loss.backward()
    for param in (
        first_kv,
        model.loop_region_gate_1_0.weight,
        model.loop_region_gate_1_1.weight,
        layers[1].mlp.shared_experts.gate_proj.weight,
    ):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert layers[1].self_attn.indexer.wq_b.weight.grad is None


@torch.no_grad()
def test_packed_attention_and_loss_respect_boundaries() -> None:
    torch.manual_seed(4)
    model = TurboGlmLoopForCausalLM(_text_config()).eval()
    ids = torch.randint(0, 80, (1, 15))
    cu = torch.tensor([0, 6, 13], dtype=torch.int32)
    output = model(ids, labels=ids, cu_seq_lens_q=cu)
    changed = ids.clone()
    changed[:, :6] += 1
    changed[:, 11:] += 1
    other = model(changed, cu_seq_lens_q=cu)
    torch.testing.assert_close(output.logits[:, 6:11], other.logits[:, 6:11])
    valid = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]
    targets = ids[0, [i + 1 for i in valid]]
    torch.testing.assert_close(output.loss, F.cross_entropy(output.logits[0, valid], targets))
    kept = model(ids, cu_seq_lens_q=cu, logits_to_keep=torch.tensor([4, 11]))
    torch.testing.assert_close(kept.logits, output.logits[:, [4, 11]])


@torch.no_grad()
def test_per_sample_logits_and_loss_selection() -> None:
    model = TurboGlmLoopForCausalLM(_text_config()).eval()
    ids = torch.randint(0, 80, (2, 6))
    cu = torch.tensor([0, 3, 6], dtype=torch.int32)
    logits = model(ids, cu_seq_lens_q=cu).logits
    targets = ids.roll(-1, dims=1)
    targets[:, [2, 5]] = -100
    indices = torch.tensor([[1, 2], [0, 4]])
    mask = torch.tensor([[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]], dtype=torch.bool)
    for keep, select in ((indices, (torch.arange(2)[:, None], indices)), (mask, mask)):
        output = model(ids, labels=ids, cu_seq_lens_q=cu, logits_to_keep=keep)
        torch.testing.assert_close(output.logits, logits[select])
        expected = F.cross_entropy(logits[select].reshape(-1, 128), targets[select].flatten())
        torch.testing.assert_close(output.loss, expected)


def test_packed_image_and_video_backpropagate() -> None:
    torch.manual_seed(5)
    model = TurboGlmLoopForConditionalGeneration(_config())
    ids = torch.tensor([[5, 99, 99, 99, 99, 1, 2, 91, 99, 99, 8, 99, 99, 92, 1, 0]])
    images = torch.randn(16, 12, requires_grad=True)
    videos = torch.randn(16, 12, requires_grad=True)
    kwargs = dict(
        cu_seq_lens_q=torch.tensor([0, 6, 15], dtype=torch.int32),
        pixel_values=images,
        image_grid_thw=torch.tensor([[1, 4, 4]]),
        pixel_values_videos=videos,
        video_grid_thw=torch.tensor([[2, 2, 4]]),
    )
    positions = torch.tensor(
        [
            [[0, 1, 1, 1, 1, 3, 0, 1, 2, 2, 4, 5, 5, 7, 8, 0]],
            [[0, 1, 1, 2, 2, 3, 0, 1, 2, 2, 4, 5, 5, 7, 8, 0]],
            [[0, 1, 2, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0]],
        ]
    )
    logits = model(ids, **kwargs).logits
    with torch.no_grad():
        torch.testing.assert_close(logits, model(ids, position_ids=positions, **kwargs).logits)
    logits.square().mean().backward()
    for media in (images, videos):
        assert torch.isfinite(media.grad).all() and media.grad.abs().sum() > 0


@torch.no_grad()
def test_packed_video_types_restart_after_truncation() -> None:
    model = TurboGlmLoopForConditionalGeneration(_config()).eval()
    ids = torch.tensor([[91, 99, 99, 8, 1, 99, 99, 2]])
    types = torch.tensor([[0, 2, 2, 0, 0, 1, 1, 0]], dtype=torch.int32)
    kwargs = dict(
        cu_seq_lens_q=torch.tensor([0, 4, 8], dtype=torch.int32),
        pixel_values=torch.randn(8, 12),
        image_grid_thw=torch.tensor([[1, 2, 4]]),
        pixel_values_videos=torch.randn(8, 12),
        video_grid_thw=torch.tensor([[1, 2, 4]]),
    )
    expected = model(ids, **kwargs).logits
    inputs = model.on_prepare_inputs(kwargs, source_inputs={"mm_token_type_ids": types})
    assert inputs["mm_token_type_ids"] is types
    torch.testing.assert_close(model(ids, **inputs).logits, expected)
    # Explicit processor types also work when the start marker is truncated.
    ids[:, 0] = 3
    assert torch.isfinite(model(ids, **inputs).logits).all()


def test_sp_window_crosses_shards_but_not_samples() -> None:
    cu = torch.tensor([0, 13, 19], dtype=torch.int32)
    packed = pack_attention(cu, 10, _text_config(), sp_rank=1, sp_size=2)
    assert packed.kv_slice == slice(0, 20)
    assert packed.q_ends.tolist() == [3, 9, 10]
    assert packed.kv_ends.tolist() == [13, 19, 20]
    assert packed.local_indices.dtype == packed.kv_offsets.dtype == torch.int32
    assert packed.local_indices[[0, 3, 9], 0].tolist() == [[10, 9, 8], [13, -1, -1], [19, -1, -1]]


def test_indexed_attention_matches_dense_values_and_gradients() -> None:
    torch.manual_seed(9)
    tensors = [
        torch.randn(*shape, requires_grad=True)
        for shape in [(17, 2, 8), (17, 2, 4), (34, 8), (34, 4)]
    ]
    query, query_rope, key, key_rope = tensors
    positions = torch.arange(17)
    # Cross both a packed boundary and a query chunk boundary.
    cu = torch.tensor([0, 7, 17], dtype=torch.int32)
    packed = pack_attention(cu, 17, _text_config(loop_swa_window=2))
    indices = torch.full((17, 1, 2), -1, dtype=torch.int32)
    indices[:, 0, 0] = positions - (positions >= 7) * 7
    actual = _indexed_attention(*tensors, indices, packed, 0.25)
    mask = torch.zeros(17, 34, dtype=torch.bool)
    mask[positions, positions] = True
    mask[positions, positions + 17] = True
    mask[1:, 17:33].fill_diagonal_(True)
    mask[7, 17 + 6] = False
    scores = (query @ key.T + query_rope @ key_rope.T) * 0.25
    expected = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1) @ key
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, tensors, grad), torch.autograd.grad(expected, tensors, grad)
    )


def test_later_cycle_reads_both_banks_in_one_softmax() -> None:
    torch.manual_seed(8)
    model = TurboGlmLoopForCausalLM(_text_config())
    layer = model.model.layers[1].self_attn
    prefix = torch.randn(1, 6, 32, requires_grad=True)
    current = torch.randn_like(prefix, requires_grad=True)
    positions = torch.arange(6)
    rope = model.model.rotary_emb(prefix, positions[None])
    distance = positions[:, None] - positions
    causal = (distance >= 0).unsqueeze(0)
    window = causal & (distance < 3)
    _, bank = layer(prefix, rope, causal, None, None, None, None)
    output, current_bank = layer(current, rope, causal, None, bank, window, None)
    # For the final query, explicitly gather the selected prefix and the last
    # three local tokens. Gradients into the prefix can only arrive through KV.
    selected = bank[2][0, -1]
    latent = torch.cat((bank[0][0, selected], current_bank[0][0, -3:]))
    key_rope = torch.cat((bank[1][0, 0, selected], current_bank[1][0, 0, -3:]))
    keys, values = layer.kv_b_proj(latent).view(6, 2, 16).chunk(2, dim=-1)
    keys = torch.cat((keys, key_rope[:, None].expand(-1, 2, -1)), dim=-1)
    q = layer.q_b_proj(layer.q_a_layernorm(layer.q_a_proj(current[0, -1]))).view(2, 16)
    even, odd = q[:, 8::2], q[:, 9::2]
    cos, sin = (x[0, -1, :4] for x in rope)
    q = torch.cat((q[:, :8], even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    scores = (keys * q).sum(-1) * layer.scaling
    result = (scores.softmax(0).unsqueeze(-1) * values).sum(0)
    torch.testing.assert_close(output[0, -1], layer.o_proj(result.flatten()))
    output[0, -1].square().sum().backward()
    assert torch.isfinite(prefix.grad).all() and prefix.grad.abs().sum() > 0
    assert current.grad[:, :-3].count_nonzero() == 0
    assert current.grad[:, -3:].abs().sum() > 0
