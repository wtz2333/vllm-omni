# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.linear import LinearBase

from tests.diffusion.ar_diffusion.test_ardiffusion_spi import CPU, _make_pipeline, _set_cpu_parallel
from tests.diffusion.ar_diffusion.test_paged_attention import (
    BLOCK,
    HEAD_DIM,
    N_HEADS,
    POS,
    RAGGED_CHUNK,
    _commit_video_span,
    make_state,
)
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.lingbot_world import kv_rebase
from vllm_omni.diffusion.models.lingbot_world.transformer import CausalLingBotWorldTransformer3DModel
from vllm_omni.experimental.ar_diffusion.kv_cache.config import KV_GATHER_ENV
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import gather_paged_video_kv
from vllm_omni.experimental.ar_diffusion.spi import ShardingMetadata
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
requires_cuda = pytest.mark.skipif(
    not current_omni_platform.is_cuda() or not torch.accelerator.is_available(), reason="requires CUDA"
)


@torch.no_grad()
def _donor(monkeypatch, dtype=torch.float32, patch_frames=1, head_dim=32):
    _set_cpu_parallel(monkeypatch)
    model = CausalLingBotWorldTransformer3DModel(
        patch_size=(patch_frames, 2, 2),
        num_attention_heads=4,
        attention_head_dim=head_dim,
        in_channels=4,
        out_channels=2,
        text_dim=8,
        freq_dim=8,
        ffn_dim=128,
        num_layers=2,
        num_frames_per_block=3,
        rope_max_seq_len=32,
    )
    rng = torch.Generator().manual_seed(17)
    for name, weight in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            weight.fill_(1)
        else:
            weight.normal_(std=0.02, generator=rng)
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.cpu_linear = F.linear
    pipeline = _make_pipeline(model.eval().to(dtype))
    grid = (3 * patch_frames, 4, 6)
    inputs = dict(
        latents=torch.randn(1, 2, *grid, generator=rng).to(dtype),
        condition=torch.randn(1, 2, *grid, generator=rng).to(dtype),
        camera=torch.randn(1, 384, *grid, generator=rng).to(dtype),
        prompt_embeds=torch.randn(1, 5, 8, generator=rng).to(dtype),
    )
    return pipeline, inputs


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rebase_matches_independent_lingbot_forwards(monkeypatch, dtype):
    pipeline, inputs = _donor(monkeypatch, dtype)
    source = pipeline.compile_kv_snapshot(**inputs, target_start_frame=0)
    original = [(k.clone(), v.clone()) for k, v in source.layers]
    key_limit, value_limit = (1e-5, 1e-5) if dtype == torch.float32 else (2.5e-2, 4e-3)
    for start in (3, 18, 60, 120):
        shifted = pipeline.compile_kv_snapshot(**inputs, target_start_frame=start)
        for base, reference in ((source, shifted), (shifted, source)):
            with pipeline.transformer.register_forward_pre_hook(lambda *_: pytest.fail("rebase ran the transformer")):
                result = pipeline.rebase_kv_snapshot(base, target_start_frame=reference.start_frame)
            assert replace(result, layers=()) == replace(reference, layers=())
            for (key, value), (src_k, src_v), (ref_k, ref_v) in zip(
                result.layers, base.layers, reference.layers, strict=True
            ):
                assert key.dtype == value.dtype == dtype
                assert (key.float() - ref_k.float()).abs().max() < key_limit
                assert (value.float() - ref_v.float()).abs().max() < value_limit
                assert torch.equal(key[..., 12:], src_k[..., 12:])
                assert value is src_v
        for (k, v), (original_k, original_v) in zip(source.layers, original, strict=True):
            assert torch.equal(k, original_k)
            assert torch.equal(v, original_v)


@pytest.mark.cpu
def test_rebase_passes_dense_frequency_tables_to_each_layer(monkeypatch, mocker):
    pipeline, inputs = _donor(monkeypatch)
    source = pipeline.compile_kv_snapshot(**inputs, target_start_frame=0)
    rotate = mocker.spy(kv_rebase, "rebase_key")
    pipeline.rebase_kv_snapshot(source, target_start_frame=9)
    assert rotate.call_count == len(source.layers)
    for call in rotate.call_args_list:
        cos, sin = call.args[1:3]
        assert cos.stride(-1) == sin.stride(-1) == 1


@pytest.mark.cpu
def test_rebase_uses_temporal_patch_units_and_validates_offsets(monkeypatch):
    pipeline, inputs = _donor(monkeypatch, patch_frames=2)
    source = pipeline.compile_kv_snapshot(**inputs, target_start_frame=6)
    expected = pipeline.compile_kv_snapshot(**inputs, target_start_frame=18)
    result = pipeline.rebase_kv_snapshot(source, target_start_frame=18)
    for (key, _), (ref_k, _) in zip(result.layers, expected.layers, strict=True):
        torch.testing.assert_close(key, ref_k, rtol=0, atol=1e-5)
    assert pipeline.rebase_kv_snapshot(source, target_start_frame=6) is source
    for offset in (-2, 3, True, 6.0):
        with pytest.raises(ValueError, match="start_frame"):
            pipeline.rebase_kv_snapshot(source, target_start_frame=offset)
    incompatible = replace(source, sharding=ShardingMetadata(sp_size=2, sp_rank=1))
    with pytest.raises(ValueError, match="sharding mismatch"):
        pipeline.rebase_kv_snapshot(incompatible, target_start_frame=6)


@pytest.mark.cpu
@pytest.mark.parametrize("size", [2, 4])
def test_rebase_commutes_with_ulysses_head_sharding(monkeypatch, size):
    pipeline, inputs = _donor(monkeypatch)
    source = pipeline.compile_kv_snapshot(**inputs, target_start_frame=0)
    full = pipeline.rebase_kv_snapshot(source, target_start_frame=33)
    for rank in range(size):
        sharding = ShardingMetadata(sp_size=size, sp_rank=rank)
        monkeypatch.setattr(pipeline.transformer, "ar_diffusion_sharding", lambda shard=sharding: shard)
        layers = tuple((k.chunk(size, 2)[rank], v.chunk(size, 2)[rank]) for k, v in source.layers)
        shard = replace(source, layers=layers, sharding=sharding)
        result = pipeline.rebase_kv_snapshot(shard, target_start_frame=33, target_device="cpu")
        assert result.sharding == sharding
        for local, complete in zip(result.layers, full.layers, strict=True):
            for actual, expected in zip(local, complete, strict=True):
                assert torch.equal(actual, expected.chunk(size, 2)[rank])


@requires_cuda
@pytest.mark.parametrize(
    "dtype,head_dim",
    [
        pytest.param(torch.float32, 32, marks=hardware_marks(res={"cuda": "L4"})),
        pytest.param(torch.bfloat16, 128, marks=hardware_marks(res={"cuda": "H100"})),
    ],
)
def test_cuda_rebase_matches_native_and_moves_snapshots(monkeypatch, dtype, head_dim):
    pipeline, inputs = _donor(monkeypatch, dtype, head_dim=head_dim)
    source = pipeline.compile_kv_snapshot(**inputs, target_start_frame=18)
    moved = pipeline.rebase_kv_snapshot(source, target_start_frame=18, target_device="cuda")
    for start in (18, 0, 120):
        expected = pipeline.rebase_kv_snapshot(source, target_start_frame=start)
        actual = pipeline.rebase_kv_snapshot(moved, target_start_frame=start)
        for (key, value), (ref_k, ref_v) in zip(actual.layers, expected.layers, strict=True):
            assert key.is_cuda and value.is_cuda
            assert torch.equal(key.cpu(), ref_k)
            assert torch.equal(value.cpu(), ref_v)


@pytest.mark.cpu
def test_capture_reuses_compact_key_and_releases_qkv_storage(monkeypatch):
    pipeline, inputs = _donor(monkeypatch)
    captured = []
    attention = pipeline.transformer.blocks[0].self_attn
    with attention.attn.register_forward_pre_hook(lambda _, args: captured.append(args[1:])):
        snapshot = pipeline.compile_kv_snapshot(**inputs, target_start_frame=0)
    key, value = snapshot.layers[0]
    raw_key, raw_value = captured[0]
    assert key.data_ptr() == raw_key.data_ptr()
    assert raw_value.untyped_storage().nbytes() == 3 * raw_value.nbytes
    assert value.untyped_storage().nbytes() == value.nbytes
    assert value.is_contiguous() and torch.equal(value, raw_value)


class _UnreadableSeqLens(torch.Tensor):
    def __getitem__(self, index):
        raise AssertionError("gather indexed device seq_lens")

    def item(self):
        raise AssertionError("gather read a device scalar")


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("chunk", [BLOCK, RAGGED_CHUNK])
@pytest.mark.parametrize(
    "device",
    [
        pytest.param(CPU, marks=pytest.mark.cpu),
        pytest.param(torch.device("cuda"), marks=[requires_cuda, *hardware_marks(res={"cuda": "L4"})], id="L4"),
        pytest.param(torch.device("cuda"), marks=[requires_cuda, *hardware_marks(res={"cuda": "H100"})], id="H100"),
    ],
)
def test_gather_uses_host_length_without_reading_seq_lens(monkeypatch, staged, chunk, device):
    monkeypatch.setenv(KV_GATHER_ENV, "1")
    kv, state = make_state(chunk_size=chunk, window_chunks=4, reuse_history_staging=staged, device=device)
    history = _commit_video_span(
        kv, state, kv_branch=POS, n_chunks=2, dtype=torch.float32, device=device, chunk_size=chunk
    )
    if staged:
        for buffer in kv.history_staging[0]:
            buffer.fill_(-7)
    for step in range(2):
        context = state.get_kv_caches(POS, seq_len=chunk, commit_current=False)[0]
        context.forward_ctx.prepare(device=device, action_len=0, query_len=chunk)
        inputs = context.to_layer_inputs()
        assert inputs.visible_seq_len == 3 * chunk < inputs.max_seq_len
        assert inputs.reuse_history == (staged and step == 1 and chunk == BLOCK)
        key = torch.randn(1, chunk, N_HEADS, HEAD_DIM, device=device)
        current = (key, torch.randn_like(key))
        guarded = inputs._replace(seq_lens=inputs.seq_lens.as_subclass(_UnreadableSeqLens))
        actual = gather_paged_video_kv(guarded, *current)
        legacy = inputs._replace(visible_seq_len=None, stage_key=None, stage_value=None)
        expected = gather_paged_video_kv(legacy, *current)
        for got, ref, past, new in zip(actual, expected, history, current, strict=True):
            assert torch.equal(got, ref)
            assert torch.equal(got, torch.cat((past, new), dim=1))
        if staged:
            end = ((inputs.visible_seq_len + BLOCK - 1) // BLOCK) * BLOCK
            for buffer in kv.history_staging[0]:
                assert (buffer[end:] == -7).all()
    state.close()
