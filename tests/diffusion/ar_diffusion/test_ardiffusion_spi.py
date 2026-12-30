# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import math
from contextvars import Context
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

from vllm_omni.diffusion.attention import layer
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
from vllm_omni.diffusion.layers.custom_op import CustomOp
from vllm_omni.diffusion.models.lingbot_world import dmd_block
from vllm_omni.diffusion.models.lingbot_world import pipeline as lingbot
from vllm_omni.diffusion.models.lingbot_world import transformer as lingbot_transformer
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.experimental.ar_diffusion import spi
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import paged_write_attn
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.experimental.ar_diffusion.streaming_decode import StreamingDecodeState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CPU = torch.device("cpu")
FRAMES = 3
TOKENS_PER_FRAME = 2
HEADS = 2
HEAD_SIZE = 8
LAYERS = 2
SCHEDULE = tuple(dmd_block.LingBotDMDStep(t, sigma, sigma) for t, sigma in ((4, 0.8), (3, 0.6), (2, 0.4), (1, 0.2)))


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2)).transpose(
        -3, -2
    )


@pytest.mark.parametrize("batched", [False, True])
def test_lse_merge_matches_concatenated_attention(batched):
    rng = torch.Generator().manual_seed(51)
    q = torch.randn(2, 4, 3, 8, generator=rng)
    k = torch.randn(2, 6, 3, 8, generator=rng)
    v = torch.randn(2, 6, 3, 8, generator=rng)
    d_k = torch.randn(2, 3, 3, 8, generator=rng)
    d_v = torch.randn(2, 3, 3, 8, generator=rng)
    if not batched:
        q, k, v, d_k, d_v = (tensor[0] for tensor in (q, k, v, d_k, d_v))

    native, native_lse = spi.sdpa_with_lse(q, k, v)
    donor, donor_lse = spi.sdpa_with_lse(q, d_k, d_v)
    assert native_lse.dtype == torch.float32
    assert native_lse.shape == ((2, 3, 4) if batched else (4, 3))
    assert spi.merge_lse_attention(native, native_lse, donor, donor_lse, 0) is native
    out = spi.merge_lse_attention(native, native_lse, donor, donor_lse, 1)
    expected = _sdpa(q, torch.cat((k, d_k), dim=-3), torch.cat((v, d_v), dim=-3))
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)
    distances = [
        torch.linalg.vector_norm(spi.merge_lse_attention(native, native_lse, donor, donor_lse, beta) - native)
        for beta in (1.0, 0.5, 0.01, 0.0)
    ]
    assert all(left > right for left, right in zip(distances, distances[1:]))


def test_three_way_lse_merge_matches_weighted_attention_and_converges_to_native():
    rng = torch.Generator().manual_seed(73)
    query = torch.randn(2, 4, 3, 8, generator=rng)
    sizes = (5, 3, 2)
    keys = [torch.randn(2, size, 3, 8, generator=rng) for size in sizes]
    values = [torch.randn(2, size, 3, 8, generator=rng) for size in sizes]
    partials = [spi.sdpa_with_lse(query, key, value) for key, value in zip(keys, values, strict=True)]
    native = _sdpa(query, torch.cat(keys[:2], dim=1), torch.cat(values[:2], dim=1))
    key, value = torch.cat(keys, dim=1), torch.cat(values, dim=1)

    distances = []
    for beta in (1.0, 0.5, 0.1, 0.01, 1e-6, 0.0):
        weights = (1.0, 1.0 - beta, beta)
        actual = spi.merge_lse_components(
            [(*partial, weight) for partial, weight in zip(partials, weights, strict=True)]
        )
        bias = torch.tensor(weights).log().repeat_interleave(torch.tensor(sizes))[None, :]
        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=bias
        ).transpose(1, 2)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        distances.append((actual - native).abs().max().item())

    assert all(left > right for left, right in zip(distances, distances[1:]))
    assert distances[-2] < 1e-5


@pytest.mark.parametrize(
    ("dtype", "head_size", "batched", "flash_error"),
    [
        (torch.bfloat16, 64, True, None),
        (torch.float16, 64, False, None),
        (torch.bfloat16, 264, True, None),
        (torch.float16, 64, True, RuntimeError("unsupported Flash head alignment")),
        (torch.bfloat16, 64, False, NotImplementedError("Flash kernel unavailable")),
    ],
)
def test_sdpa_with_lse_routes_rocm_low_precision_to_fused_aten(monkeypatch, dtype, head_size, batched, flash_error):
    batch = 2 if batched else 1
    query = torch.zeros(batch, 5, 3, head_size, dtype=dtype)
    key = torch.ones(batch, 7, 3, head_size, dtype=dtype)
    value = torch.full_like(key, 2.0)
    expected = torch.full_like(query, 0.5)
    lse = torch.arange(batch * 3 * 5, dtype=torch.float64).reshape(batch, 3, 5)
    flash = Mock(return_value=(expected.transpose(1, 2), lse, *[None] * 7), side_effect=flash_error)
    efficient = Mock(return_value=(expected.transpose(1, 2), F.pad(lse, (0, 27)), None, None))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_flash_attention", flash)
    monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", efficient)

    inputs = (query, key, value) if batched else (query[0], key[0], value[0])
    output, actual_lse = spi.sdpa_with_lse(*inputs, softmax_scale=0.125)
    torch.testing.assert_close(output, expected if batched else expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual_lse, (lse if batched else lse[0].transpose(0, 1)).float(), atol=0, rtol=0)
    assert flash.call_count == (1 if head_size <= 256 else 0)
    assert efficient.call_count == (1 if head_size > 256 or flash_error is not None else 0)
    for kernel, options in (
        (flash, {"return_debug_mask": False}),
        (efficient, {"attn_bias": None, "compute_log_sumexp": True}),
    ):
        if kernel.called:
            assert kernel.call_args.kwargs == dict(dropout_p=0.0, is_causal=False, scale=0.125, **options)
            for actual, original in zip(kernel.call_args.args, (query, key, value), strict=True):
                assert actual.is_contiguous()
                torch.testing.assert_close(actual, original.transpose(1, 2), atol=0, rtol=0)


def test_attention_with_donor_passes_query_dtype_to_sdpa(monkeypatch):
    query = torch.zeros(3, 2, 8, dtype=torch.bfloat16)
    key = torch.zeros(4, 2, 8)
    value = torch.zeros_like(key, dtype=query.dtype)
    donor_key = key[:2].to(query.dtype)
    donor_value = torch.full_like(donor_key, 5.0, dtype=torch.float32)
    sdpa = Mock(wraps=spi.sdpa_with_lse)
    monkeypatch.setattr(spi, "sdpa_with_lse", sdpa)

    output = spi.attention_with_donor(query, key, value, (donor_key, donor_value), 0.5)
    assert sdpa.call_count == 2
    for call, (expected_key, expected_value) in zip(
        sdpa.call_args_list, ((key, value), (donor_key, donor_value)), strict=True
    ):
        actual_query, actual_key, actual_value, _ = call.args
        assert actual_query is query
        torch.testing.assert_close(actual_key, expected_key.to(query.dtype), atol=0, rtol=0)
        torch.testing.assert_close(actual_value, expected_value.to(query.dtype), atol=0, rtol=0)
    torch.testing.assert_close(output, torch.ones_like(query), atol=0, rtol=0)


@pytest.mark.parametrize("beta", [-1.0, float("nan"), float("inf")])
def test_invalid_attention_weight_is_rejected(beta):
    value = torch.ones(1, 1, 1)
    lse = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="finite and non-negative"):
        spi.merge_lse_attention(value, lse, value, lse, beta)
    snapshot = spi.BlockKVSnapshot((), 0, 1, 1, spi.ShardingMetadata(), torch.float32)
    with pytest.raises(ValueError, match="finite and non-negative"):
        spi.BlockExecutionDirective(donor_kv=snapshot, step_attention_weights={0: beta}).weight_for_step(0)


def test_block_execution_directive_step_gating():
    donor = spi.BlockKVSnapshot((), 0, 1, 1, spi.ShardingMetadata(), torch.float32)
    assert spi.BlockExecutionDirective(step_attention_weights={0: 1}).weight_for_step(0) is None
    assert spi.BlockExecutionDirective(donor_kv=donor).weight_for_step(0) == 1
    step_weights = {0: 0.25, 1: 0.0, 3: 0.75}
    with_weights = spi.BlockExecutionDirective(donor_kv=donor, step_attention_weights=step_weights)
    gated = replace(with_weights, overlay_steps=frozenset({0, 1, 2}))
    assert [with_weights.weight_for_step(step) for step in range(4)] == [0.25, None, None, 0.75]
    assert [gated.weight_for_step(step) for step in range(4)] == [0.25, None, 1.0, None]


def _make_cache(*, heads=HEADS, chunk_size=TOKENS_PER_FRAME, block_size=TOKENS_PER_FRAME, window_chunks=6):
    return ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=chunk_size, window_chunks=window_chunks, sink_chunks=1),
        num_layers=LAYERS,
        num_kv_heads=heads,
        head_size=HEAD_SIZE,
        dtype=torch.float32,
        block_size=block_size,
        max_model_len=128,
        available_bytes=4 << 20,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=3,
        frames_per_block=FRAMES,
        device=CPU,
    )


def _make_state(cache: ARDiffusionKVCache, name: str) -> ARDiffusionKVState:
    return ARDiffusionKVState(cache, name, {"main": cache.begin_request(name)}, num_layers=LAYERS)


def _write_paged(state: ARDiffusionKVState, rows: torch.Tensor) -> None:
    for index, context in enumerate(state.get_kv_caches("main", rows.shape[0], commit_current=True)):
        context.forward_ctx.prepare(CPU, action_len=0, query_len=rows.shape[0])
        paged_write_attn(context.to_layer_inputs(), rows, rows + index, -rows, None, None, HEAD_SIZE**-0.5)
    state.commit_paged_context("main")


def _assert_window_equal(actual: spi.WindowKVSnapshot, expected: spi.WindowKVSnapshot) -> None:
    assert replace(actual, layers=()) == replace(expected, layers=())
    for (actual_key, actual_value), (expected_key, expected_value) in zip(actual.layers, expected.layers, strict=True):
        assert torch.equal(actual_key, expected_key)
        assert torch.equal(actual_value, expected_value)


def test_window_snapshot_restores_compaction_and_resident_rows():
    cache = _make_cache(chunk_size=6, block_size=4, window_chunks=3)
    source = _make_state(cache, "source")
    target = _make_state(cache, "target")
    sharding = spi.ShardingMetadata(sp_size=2, sp_rank=1)
    rows = torch.arange(6 * HEADS * HEAD_SIZE, dtype=torch.float32).reshape(6, HEADS, HEAD_SIZE)
    for step in range(13):
        _write_paged(source, rows + step * 100)
    snapshot = source.snapshot_window_kv("main", sharding=sharding)
    assert snapshot.compacted_tokens > 0
    assert snapshot.completed_chunks == 13
    assert snapshot.num_computed_tokens + snapshot.compacted_tokens == 13 * 6
    assert snapshot.committed_tokens == 13 * 6
    with pytest.raises(ValueError, match="sharding mismatch"):
        target.restore_window_kv("main", snapshot, expected_sharding=replace(sharding, sp_rank=0))
    assert target.adapter("main").completed_chunks == 0
    target.restore_window_kv("main", snapshot, expected_sharding=sharding)
    _assert_window_equal(target.snapshot_window_kv("main", sharding=sharding), snapshot)
    for state in (source, target):
        _write_paged(state, rows + 1700)
    _assert_window_equal(
        target.snapshot_window_kv("main", sharding=sharding),
        source.snapshot_window_kv("main", sharding=sharding),
    )
    source.close()
    target.close()


def test_restore_checks_partial_pages_and_invalidates_staged_history():
    cache = _make_cache(chunk_size=6, block_size=4, window_chunks=3)
    state = _make_state(cache, "restore")
    _write_paged(state, torch.ones(6, HEADS, HEAD_SIZE))
    snapshot = state.snapshot_window_kv("main")
    partial = replace(
        snapshot,
        resident_block_indices=(0,),
        layers=tuple((key[:4], value[:4]) for key, value in snapshot.layers),
    )
    free = cache.manager.block_pool.get_num_free_blocks()
    cache.history_staging_state.signature = ("old",)
    with pytest.raises(ValueError, match="resident pages"):
        state.restore_window_kv("main", partial)
    assert cache.manager.block_pool.get_num_free_blocks() == free
    _assert_window_equal(state.snapshot_window_kv("main"), snapshot)
    assert cache.history_staging_state.signature == ("old",)
    state.restore_window_kv("main", snapshot)
    assert cache.history_staging_state.signature is None
    state.close()


def test_window_snapshot_rejects_oversized_capacity_cap():
    cache = _make_cache(chunk_size=6, block_size=4, window_chunks=3)
    source = _make_state(cache, "source")
    target = _make_state(cache, "target")
    rows = torch.arange(6 * HEADS * HEAD_SIZE, dtype=torch.float32).reshape(6, HEADS, HEAD_SIZE)
    for step in range(8):
        _write_paged(source, rows + step * 100)
    snapshot = source.snapshot_window_kv("main")
    max_blocks = source._max_window_blocks()
    assert len(snapshot.resident_block_indices or ()) <= max_blocks

    step = math.lcm(cache.block_size, 6) // cache.block_size
    extra_blocks = ((max_blocks // step) + 1) * step
    assert extra_blocks > max_blocks
    oversized_count = extra_blocks * cache.block_size
    extra_layer = tuple(
        (
            torch.zeros((oversized_count, HEADS, HEAD_SIZE), dtype=torch.float32),
            torch.zeros((oversized_count, HEADS, HEAD_SIZE), dtype=torch.float32),
        )
        for _ in range(LAYERS)
    )
    oversized = replace(
        snapshot,
        num_computed_tokens=oversized_count,
        completed_chunks=oversized_count // 6,
        compacted_tokens=0,
        committed_tokens=oversized_count,
        resident_block_indices=tuple(range(extra_blocks)),
        layers=extra_layer,
    )
    with pytest.raises(ValueError, match="capacity cap"):
        target.restore_window_kv("main", oversized)
    assert target.adapter("main").completed_chunks == 0
    source.close()
    target.close()


def test_window_snapshot_rejects_forged_compacted_tokens_before_eviction():
    cache = _make_cache(chunk_size=2, block_size=2, window_chunks=6)
    state = _make_state(cache, "target")
    _write_paged(state, torch.ones(2, HEADS, HEAD_SIZE))
    base = state.snapshot_window_kv("main")
    forged = replace(
        base,
        num_computed_tokens=2,
        completed_chunks=3,
        compacted_tokens=4,
        committed_tokens=6,
        resident_block_indices=(0,),
    )
    with pytest.raises(ValueError, match="eviction state"):
        state.restore_window_kv("main", forged)
    assert state.adapter("main").completed_chunks == 1
    assert state.adapter("main").compacted_tokens == 0
    state.close()


def test_prepare_window_restore_three_phase_abort_and_commit():
    cache = _make_cache(chunk_size=2, block_size=2, window_chunks=6)
    source = _make_state(cache, "source")
    target = _make_state(cache, "target")
    _write_paged(source, torch.full((2, HEADS, HEAD_SIZE), 3.0))
    _write_paged(source, torch.full((2, HEADS, HEAD_SIZE), 5.0))
    new_snap = source.snapshot_window_kv("main")

    _write_paged(target, torch.full((2, HEADS, HEAD_SIZE), 9.0))
    old_snap = target.snapshot_window_kv("main")
    old_blocks = list(cache.block_table(target.adapter("main")))
    free_before = cache.manager.block_pool.get_num_free_blocks()

    # Phase 1 + 2: prepare allocates new blocks and stages K/V without mutating live target state.
    staged = target.prepare_window_restore("main", new_snap)
    assert cache.manager.block_pool.get_num_free_blocks() == free_before - 2
    assert cache.block_table(target.adapter("main")) == old_blocks
    assert target.adapter("main").completed_chunks == 1
    _assert_window_equal(target.snapshot_window_kv("main"), old_snap)

    # Abort releases only staged blocks and leaves target 100% intact.
    staged.abort()
    staged.abort()
    with pytest.raises(RuntimeError, match="aborted"):
        staged.commit()
    assert cache.manager.block_pool.get_num_free_blocks() == free_before
    assert cache.block_table(target.adapter("main")) == old_blocks
    _assert_window_equal(target.snapshot_window_kv("main"), old_snap)

    # Re-prepare and commit swaps atomically and releases old blocks.
    staged2 = target.prepare_window_restore("main", new_snap)
    staged2.commit()
    staged2.commit()
    assert target.adapter("main").completed_chunks == 2
    assert cache.manager.block_pool.get_num_free_blocks() == free_before + 1 - 2
    _assert_window_equal(target.snapshot_window_kv("main"), new_snap)

    # W1: insufficient swap headroom fails atomically before mutating live state.
    exhaust_count = cache.manager.block_pool.get_num_free_blocks()
    if exhaust_count > 0:
        filler = cache.manager.block_pool.get_new_blocks(exhaust_count)
        try:
            with pytest.raises(RuntimeError, match="Insufficient free KV blocks"):
                target.prepare_window_restore("main", old_snap)
            assert target.adapter("main").completed_chunks == 2
            _assert_window_equal(target.snapshot_window_kv("main"), new_snap)
        finally:
            cache.manager.block_pool.free_blocks(filler)

    source.close()
    target.close()


def test_donor_handler_is_scoped_and_restored_on_failure():
    q = torch.ones(1, HEADS, HEAD_SIZE)
    native = spi.sdpa_with_lse(q, q, q)
    handler = Mock(return_value=-q)

    def merge():
        return spi.merge_donor_attention(q, native, (q, q), 1.0)

    with pytest.raises(RuntimeError, match="provider failed"), spi.donor_merge_context(handler):
        torch.testing.assert_close(merge(), -q)
        torch.testing.assert_close(Context().run(merge), q)
        with spi.donor_merge_context(None):
            torch.testing.assert_close(merge(), q)
        torch.testing.assert_close(merge(), -q)
        raise RuntimeError("provider failed")
    torch.testing.assert_close(merge(), q)
    assert handler.call_count == 2


def test_bounded_replay_manifest_and_storage_position():
    indices = spi.constant_window_replay_indices(
        101, block_frames=3, sink_frames=3, window_frames=6, tokens_per_frame=2, block_size=4
    )
    assert indices == (0, 99, 100)
    sharding = spi.ShardingMetadata()
    blob = spi.ARDiffusionSessionStateBlob(
        model="test",
        session_id="s",
        chunk_index=101,
        commit_epoch=101,
        rng_state=torch.get_rng_state(),
        sharding=sharding,
        mode="cold",
        replay_chunk_indices=indices,
        manifest_block_count=101,
        canonical_latents_by_chunk={i: torch.ones(1, 1, 3, 1, 1) for i in indices},
        canonical_inputs_by_chunk={i: spi.CanonicalBlockInputs(torch.ones(1)) for i in indices},
    )
    blob.validate("test", sharding, 3)
    with pytest.raises(ValueError, match="missing working-set chunk"):
        replace(blob, canonical_inputs_by_chunk={}).validate("test", sharding, 3)
    state = _make_state(_make_cache(block_size=4), "s")
    for i in indices:
        _write_paged(state, torch.full((6, HEADS, HEAD_SIZE), float(i)))
    before = state.snapshot_window_kv("main")
    with pytest.raises(ValueError, match="align"):
        state.advance_replay_position("main", 6)
    state.advance_replay_position("main", 98 * 6)
    after = state.snapshot_window_kv("main")
    assert after.num_computed_tokens == before.num_computed_tokens
    assert after.completed_chunks == 101 * 3
    assert after.committed_tokens == 101 * 6
    state.close()


def test_fov21_dump_validates_bank_and_cursor():
    sharding = spi.ShardingMetadata()
    rows = torch.zeros(1, 6, HEADS, HEAD_SIZE)
    dump = spi.FoV21DumpSnapshot(
        baseline_name="FoV21",
        chunk_index=2,
        commit_epoch=2,
        next_frame=6,
        evicted_chunks=0,
        num_layers=1,
        tokens_per_frame=2,
        config={},
        pose=torch.eye(4),
        active_history=((rows, rows),),
        bank_chunks=({"pose": torch.eye(4), "layers": ((rows, rows),)},),
        selector_state={},
        rng_state=torch.get_rng_state(),
        sharding=sharding,
    )
    dump.validate(2, 3, sharding)
    with pytest.raises(ValueError, match="cursor mismatch"):
        dump.validate(1, 3, sharding)
    with pytest.raises(ValueError, match="bank chunk layer count"):
        replace(dump, bank_chunks=({},)).validate(2, 3, sharding)


@dataclass(frozen=True)
class _FakeSPGroup:
    ulysses_world_size: int
    ulysses_rank: int
    ulysses_group: Any


@dataclass(frozen=True)
class _FakeODConfig:
    enforce_eager: bool = True


def _set_cpu_parallel(monkeypatch: pytest.MonkeyPatch, *, size: int = 1, rank: int = 0, group=None) -> None:
    for module in (linear, parameter, lingbot_transformer):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(layer, "get_attn_backend_for_role", lambda **kwargs: (SDPABackend, None))
    monkeypatch.setattr(CustomOp, "dispatch_forward", lambda op: op.forward_native)
    monkeypatch.setattr(
        lingbot_transformer,
        "get_sp_group",
        lambda: _FakeSPGroup(ulysses_world_size=size, ulysses_rank=rank, ulysses_group=group),
    )


@torch.no_grad()
def _make_model():
    model = lingbot_transformer.CausalLingBotWorldTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=HEADS,
        attention_head_dim=HEAD_SIZE,
        in_channels=4,
        out_channels=2,
        text_dim=8,
        freq_dim=8,
        ffn_dim=16,
        num_layers=LAYERS,
        num_frames_per_block=FRAMES,
        sliding_window_num_frames=6,
        sink_size=1,
        rope_max_seq_len=32,
    )
    rng = torch.Generator().manual_seed(13)
    for weight in model.parameters():
        weight.uniform_(-0.25, 0.25, generator=rng)
    for module in model.modules():
        if isinstance(module, linear.LinearBase):
            module.cpu_linear = F.linear
    return model.eval()


def _make_pipeline(model):
    pipeline_cls = lingbot.LingBotWorldCausalDMDPipeline
    pipeline = pipeline_cls.__new__(pipeline_cls)
    nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline.device = CPU
    pipeline.od_config = _FakeODConfig(enforce_eager=True)
    pipeline._ar_diffusion_kv_state = None
    pipeline._streaming_decode_states = {}
    pipeline._ar_text_caches = lambda *args, **kwargs: [None] * LAYERS
    pipeline._ar_sessions = {}
    pipeline._first_block_kv_cpu_limit_bytes = 0
    pipeline._reuse_last_step_kv = False
    return pipeline


def _block_inputs(model) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(31)
    return (
        torch.randn(1, model.config.out_channels, FRAMES, 2, 4, generator=rng),
        torch.randn(1, 2, FRAMES, 2, 4, generator=rng),
        torch.randn(1, 384, FRAMES, 2, 4, generator=rng),
        torch.randn(1, 5, 8, generator=rng),
    )


def _allocate_direct(model):
    return model.allocate_cache(batch_size=1, latent_height=2, latent_width=4, device=CPU, dtype=torch.float32)


class _Hook(spi.ARDiffusionSessionHook):
    def __init__(self, directive: spi.BlockExecutionDirective | None = None) -> None:
        self.directive = directive
        self.plans: list[spi.BlockPlannedEvent] = []
        self.begins: list[spi.BlockDenoiseStepEvent] = []
        self.ends: list[spi.BlockDenoiseStepEvent] = []
        self.commits: list[spi.BlockCleanCommitEvent] = []

    def on_block_planned(self, event: spi.BlockPlannedEvent) -> spi.BlockExecutionDirective | None:
        self.plans.append(event)
        return self.directive

    def on_denoise_step_begin(self, event: spi.BlockDenoiseStepEvent) -> None:
        self.begins.append(event)

    def on_denoise_step_end(self, event: spi.BlockDenoiseStepEvent) -> None:
        self.ends.append(event)

    def on_clean_commit(self, event: spi.BlockCleanCommitEvent) -> None:
        self.commits.append(event)


def _make_step_request(pipeline, name, clean, condition, camera, text) -> StepRequestState:
    generator = torch.Generator().manual_seed(5)
    request = StepRequestState(
        request_id=name,
        sampling=OmniDiffusionSamplingParams(generator=generator),
        prompt_embeds=text,
        total_chunks=4,
        chunk_num_steps=len(SCHEDULE),
    )
    request.extra.update(
        inputs=lingbot._LingBotRequestInputs(
            prompt="world",
            image=clean,
            camera_trajectory=None,
            camera_actions=None,
            camera_action_script=None,
            height=2,
            width=4,
            num_frames=FRAMES * 8,
            num_latent_frames=FRAMES * 8,
            output_type="latent",
            max_sequence_length=text.shape[1],
            flow_shift=5.0,
            generator=generator,
        ),
        schedule=SCHEDULE,
        dtype=torch.float32,
    )
    pipeline._ar_sessions[name] = lingbot._LingBotARSessionState()
    pipeline._next_condition_chunk = lambda *args, **kwargs: (condition, [condition[:, :, -1:].clone()])
    request.extra.update(
        block_frames=FRAMES,
        camera_pitch=0.25,
        initial_noise_rng_state=generator.get_state(),
        initial_noise=torch.randn(1, 2, FRAMES * 8, 2, 4, generator=generator),
        camera_trajectory_cache=lingbot.CameraTrajectory(
            torch.eye(4).expand(FRAMES * 4, 4, 4), torch.ones(FRAMES * 4, 4)
        ),
        camera_embedding_cache=camera.repeat(1, 1, 4, 1, 1),
    )
    return request


def _run_stepwise(pipeline, request: StepRequestState) -> torch.Tensor:
    pipeline.prepare_next_chunk(request)
    for _ in SCHEDULE:
        pred = pipeline.denoise_step(None, states=[request])
        pipeline.step_scheduler(request, pred)
    pipeline.post_decode(request)
    assert request.latents is not None
    return request.latents


@pytest.mark.parametrize("stepwise", [False, True])
@torch.no_grad()
def test_pipeline_no_hook_creates_no_events_and_keeps_native_output(monkeypatch, stepwise):
    _set_cpu_parallel(monkeypatch)
    model = _make_model()
    pipeline = _make_pipeline(model)
    clean, condition, camera, text = _block_inputs(model)

    def run():
        if stepwise:
            kv = _make_state(_make_cache(), "stepwise")
            request = _make_step_request(pipeline, kv.session_id, clean, condition, camera, text)
            with pipeline.bind_ar_diffusion_state(kv.session_id, kv):
                result = _run_stepwise(pipeline, request)
            kv.close()
            return result
        kwargs: dict[str, Any] = {
            "prompt_embeds": text,
            "cache": _allocate_direct(model),
            "start_frame": 0,
            "schedule": SCHEDULE,
            "generator": torch.Generator().manual_seed(5),
            "progress_bar": Mock(),
        }
        return pipeline._generate_block(condition=condition, camera=camera, **kwargs)

    forbidden = Mock(side_effect=AssertionError("native execution created an SPI event"))
    with monkeypatch.context() as patch:
        for module in (lingbot, dmd_block):
            patch.setattr(module, "BlockPlannedEvent", forbidden)
        patch.setattr(spi, "BlockDenoiseStepEvent", forbidden)
        patch.setattr(spi, "BlockCleanCommitEvent", forbidden)
        native = run()
    assert forbidden.call_count == 0
    hook = _Hook()
    pipeline.set_ar_diffusion_hook(hook)
    assert torch.equal(run(), native)
    assert len(hook.plans) == len(hook.commits) == 1
    assert len(hook.begins) == len(hook.ends) == len(SCHEDULE)
    assert hook.commits[0].commit_epoch == 1
    assert all(event.pred is not None for event in hook.ends)


def _project(attention, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = attention.qkv(hidden)[0].chunk(3, dim=-1)
    heads = (HEADS, HEAD_SIZE)
    return attention.norm_q(q).unflatten(2, heads), attention.norm_k(k).unflatten(2, heads), v.unflatten(2, heads)


@pytest.mark.parametrize("paged", [False, True])
@torch.no_grad()
def test_self_attention_merges_donor_with_the_native_window(monkeypatch, paged):
    _set_cpu_parallel(monkeypatch)
    model = _make_model()
    attention = model.blocks[0].self_attn
    rng = torch.Generator().manual_seed(29)
    history = torch.randn(1, FRAMES * TOKENS_PER_FRAME, HEADS * HEAD_SIZE, generator=rng)
    current = torch.randn(1, FRAMES * TOKENS_PER_FRAME, HEADS * HEAD_SIZE, generator=rng)
    _, old_key, old_value = _project(attention, history)
    if paged:
        owner = _make_state(_make_cache(), "donor")
        commit = owner.get_kv_caches("main", history.shape[1], commit_current=True)[0]
        commit.forward_ctx.prepare(CPU, action_len=0, query_len=history.shape[1])
        attention(history, cache=commit.to_layer_inputs(), current_start=0, sink_tokens=TOKENS_PER_FRAME)
        owner.commit_paged_context("main")
        probe = owner.get_kv_caches("main", current.shape[1])[0]
        probe.forward_ctx.prepare(CPU, action_len=0, query_len=current.shape[1])
        cache = probe.to_layer_inputs()
    else:
        cache = _allocate_direct(model).self_attention[0]
        attention(history, cache=cache, current_start=0, sink_tokens=TOKENS_PER_FRAME)
    q, k, v = _project(attention, current)
    donor_key = torch.randn(1, 3, HEADS, HEAD_SIZE, generator=rng)
    donor_value = torch.randn(1, 3, HEADS, HEAD_SIZE, generator=rng) + 1
    kwargs = dict(cache=cache, current_start=history.shape[1], sink_tokens=TOKENS_PER_FRAME, update_cache=False)
    native = attention(current, **kwargs)
    with_donor = dict(donor_kv=(donor_key, donor_value), **kwargs)
    assert torch.equal(attention(current, donor_weight=0, **with_donor), native)
    full = attention(current, donor_weight=1, **with_donor)
    expected = _sdpa(q, torch.cat((old_key, k, donor_key), dim=1), torch.cat((old_value, v, donor_value), dim=1))
    torch.testing.assert_close(full, attention.o(expected.flatten(2)), atol=1e-5, rtol=0)
    blended = attention(current, donor_weight=0.1, **with_donor)
    assert 0 < torch.linalg.vector_norm(blended - native) < torch.linalg.vector_norm(full - native)
    assert torch.equal(attention(current, **kwargs), native)
    if paged:
        owner.close()


@torch.no_grad()
def test_stepwise_hook_uses_donor_only_on_selected_steps(monkeypatch):
    _set_cpu_parallel(monkeypatch)
    model = _make_model()
    pipeline = _make_pipeline(model)
    clean, condition, camera, text = _block_inputs(model)
    donor = pipeline.compile_kv_snapshot(
        clean, prompt_embeds=text, target_start_frame=0, condition=condition, camera=camera
    )
    override = torch.zeros_like(clean)
    directive = spi.BlockExecutionDirective(donor, frozenset({0, 1}), {0: 1.0, 1: 0.25}, latents_override=override)
    hook = _Hook(directive)
    pipeline.set_ar_diffusion_hook(hook)
    kv = _make_state(_make_cache(), "gated")
    request = _make_step_request(pipeline, kv.session_id, clean, condition, camera, text)
    with pipeline.bind_ar_diffusion_state(kv.session_id, kv):
        pipeline.prepare_next_chunk(request)
        assert request.latents is override
        for step in range(len(SCHEDULE)):
            pred = pipeline.denoise_step(None, states=[request])
            assert hook.ends[-1].pred is pred
            pipeline.set_ar_diffusion_hook(None)
            native = pipeline.denoise_step(None, states=[request])
            pipeline.set_ar_diffusion_hook(hook)
            assert torch.equal(pred, native) == (step >= 2)
            pipeline.step_scheduler(request, pred)
        pipeline.post_decode(request)
    assert [event.donor_weight for event in hook.begins] == [1.0, 0.25, None, None]
    assert kv.adapter("main").completed_chunks == FRAMES
    assert hook.commits[0].kv_state is kv
    kv.close()


@pytest.mark.parametrize("checkpoint_stream", [False, True])
@torch.no_grad()
def test_checkpoint_stream_commits_clean_kv_with_last_step_reuse(monkeypatch, checkpoint_stream):
    _set_cpu_parallel(monkeypatch)
    model = _make_model()
    pipeline = _make_pipeline(model)
    pipeline._reuse_last_step_kv = True
    kv = _make_state(_make_cache(), "checkpoint")
    request = _make_step_request(pipeline, kv.session_id, *_block_inputs(model))
    if checkpoint_stream:
        request.sampling.extra_args["stream_request_id"] = "wmh"
    writes = []

    def capture(module, args, kwargs):
        if kwargs["update_cache"]:
            writes.append(kwargs["timestep"].item())

    with (
        model.register_forward_pre_hook(capture, with_kwargs=True),
        pipeline.bind_ar_diffusion_state(kv.session_id, kv),
    ):
        _run_stepwise(pipeline, request)
    assert writes == [0 if checkpoint_stream else SCHEDULE[-1].timestep]
    assert kv.adapter("main").completed_chunks == FRAMES
    kv.close()


@pytest.mark.parametrize("mode", ["warm", "hybrid", "cold"])
@torch.no_grad()
def test_commit_epoch_checkpoint_resumes_stepwise_rollout(monkeypatch, mode):
    _set_cpu_parallel(monkeypatch)
    model = _make_model()
    pipeline = _make_pipeline(model)
    clean, condition, camera, text = _block_inputs(model)
    source = _make_state(_make_cache(), "source")
    target = _make_state(source.kv_cache, "target")
    before = _make_step_request(pipeline, source.session_id, clean, condition, camera, text)
    after = _make_step_request(pipeline, target.session_id, clean, condition, camera, text)
    after.extra["initial_noise"].zero_()
    sharding = spi.ShardingMetadata(sp_size=2, sp_rank=1)
    monkeypatch.setattr(model, "ar_diffusion_sharding", lambda: sharding)
    pipeline._vae_shard_split_dim = "width"
    pipeline._ar_sessions[source.session_id].condition_fixed_point = condition
    with pipeline.bind_ar_diffusion_state(source.session_id, source):
        committed = _run_stepwise(pipeline, before)
    feature = torch.ones(1, 3, 2, 4, 2)
    pipeline._streaming_decode_states[source.session_id] = StreamingDecodeState(
        source.session_id, [feature, "first"], frames_decoded=9, chunks_decoded=1
    )
    canonical = spi.CanonicalBlockInputs(text, condition=condition, camera=camera)
    blob = pipeline.export_session_state(
        step_state=before, kv_state=source, mode=mode, canonical_latents=committed, canonical_inputs=(canonical,)
    )
    assert blob.commit_epoch == blob.chunk_index == 1
    assert (blob.window_kv is None) == (mode == "cold")
    assert blob.decoder_state is not None
    assert blob.decoder_state.sharding == spi.ShardingMetadata(2, 1, 1, 0, True, "width")
    for invalid in (replace(blob.sharding, sp_rank=0), replace(blob.sharding, vae_shard_axis="height")):
        bad_decoder = replace(blob.decoder_state, sharding=invalid)
        with pytest.raises(ValueError, match="sharding mismatch"):
            pipeline.restore_session_state(replace(blob, decoder_state=bad_decoder), step_state=after, kv_state=target)
        assert target.adapter("main").completed_chunks == 0
    with pytest.raises(ValueError, match="sharding mismatch"):
        pipeline.restore_session_state(
            replace(blob, sharding=replace(blob.sharding, tp_size=2)), step_state=after, kv_state=target
        )
    pipeline.restore_session_state(blob, step_state=after, kv_state=target)
    assert after.chunk_index == 1
    assert torch.equal(after.extra["initial_noise"], before.extra["initial_noise"])
    assert torch.equal(after.extra["inputs"].generator.get_state(), blob.rng_state)
    decoder = pipeline._streaming_decode_states[target.session_id]
    assert (decoder.frames_decoded, decoder.chunks_decoded) == (9, 1)
    assert decoder.feat_map[1] == "first"
    assert torch.equal(decoder.feat_map[0], feature)
    assert decoder.feat_map[0].data_ptr() != feature.data_ptr()
    saved = pipeline._ar_sessions[target.session_id]
    assert torch.equal(saved.encoder_cache[0], condition[:, :, -1:])
    assert torch.equal(saved.condition_fixed_point, condition)
    assert saved.camera_pitch == 0.25
    assert torch.equal(saved.camera_tail.poses, blob.camera_tail.poses)
    _assert_window_equal(target.snapshot_window_kv("main"), source.snapshot_window_kv("main"))
    with pipeline.bind_ar_diffusion_state(source.session_id, source):
        expected = _run_stepwise(pipeline, before)
    with pipeline.bind_ar_diffusion_state(target.session_id, target):
        actual = _run_stepwise(pipeline, after)
    assert torch.equal(actual, expected)
    source.close()
    target.close()


@torch.no_grad()
def _sp_capture_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", world_size=2, rank=rank, timeout=timedelta(seconds=45)
    )
    try:
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with pytest.MonkeyPatch.context() as patch, set_current_vllm_config(config):
            _set_cpu_parallel(patch)
            reference = _make_pipeline(_make_model())
            clean, condition, camera, text = _block_inputs(reference.transformer)
            kwargs = dict(condition=condition, camera=camera, prompt_embeds=text, target_start_frame=FRAMES)
            full = reference.compile_kv_snapshot(clean, **kwargs)

            _set_cpu_parallel(patch, size=2, rank=rank, group=dist.group.WORLD)
            model = _make_model()
            model.load_state_dict(reference.transformer.state_dict())
            pipeline = _make_pipeline(model)

            def split(_module, _inputs, output):
                return tuple(tensor.chunk(2, dim=1 if index < 3 else 0)[rank] for index, tensor in enumerate(output))

            def gather(_module, _inputs, output):
                shards = [torch.empty_like(output), torch.empty_like(output)]
                dist.all_gather(shards, output.contiguous())
                return torch.cat(shards, dim=1)

            model.sp_prepare.register_forward_hook(split)
            model.sp_output_gather.register_forward_hook(gather)
            kv = _make_state(_make_cache(heads=1), f"sp-{rank}")
            _write_paged(kv, torch.ones(FRAMES * TOKENS_PER_FRAME, 1, HEAD_SIZE))
            before = kv.snapshot_window_kv("main")
            pools = [tensor.view(torch.uint8).clone() for tensor in (*kv.kv_cache._k_pools, *kv.kv_cache._v_pools)]
            with pipeline.bind_ar_diffusion_state(kv.session_id, kv):
                shard = pipeline.compile_kv_snapshot(clean, **kwargs)
            assert shard.sharding == spi.ShardingMetadata(sp_size=2, sp_rank=rank)
            assert shard.start_frame == FRAMES and shard.tokens_per_frame == TOKENS_PER_FRAME
            assert len(shard.layers) == LAYERS
            for local, complete in zip(shard.layers, full.layers, strict=True):
                for actual, expected in zip(local, complete, strict=True):
                    assert actual.shape == (1, FRAMES * TOKENS_PER_FRAME, 1, HEAD_SIZE)
                    assert actual.is_contiguous() and actual.untyped_storage().nbytes() == actual.nbytes
                    torch.testing.assert_close(actual, expected[:, :, rank : rank + 1], atol=1e-6, rtol=1e-5)
            _assert_window_equal(kv.snapshot_window_kv("main"), before)
            for tensor, previous in zip((*kv.kv_cache._k_pools, *kv.kv_cache._v_pools), pools, strict=True):
                assert torch.equal(tensor.view(torch.uint8), previous)
            with pytest.raises(ValueError, match="sharding mismatch"):
                model(
                    torch.cat((clean, condition), dim=1),
                    torch.zeros(1),
                    text,
                    camera,
                    cache=None,
                    start_frame=FRAMES,
                    update_cache=False,
                    donor_kv=full,
                    donor_weight=1.0,
                )
            with patch.context() as sp_sync_patch:
                from types import SimpleNamespace

                import vllm.distributed as vllm_distributed

                from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state

                sync_sp_group = SimpleNamespace(
                    world_size=2,
                    rank=rank,
                    ulysses_world_size=2,
                    ulysses_rank=rank,
                    ulysses_group=dist.group.WORLD,
                    device_group=dist.group.WORLD,
                    cpu_group=dist.group.WORLD,
                )
                single_tp_group = SimpleNamespace(world_size=1, rank=0, device_group=None, cpu_group=None)
                sp_sync_patch.setattr(lingbot_transformer, "get_sp_group", lambda: sync_sp_group)
                sp_sync_patch.setattr(omni_parallel_state, "get_sp_group", lambda: sync_sp_group)
                sp_sync_patch.setattr(vllm_distributed, "get_tp_group", lambda: single_tp_group)

                with patch.context() as prep_patch:
                    model_calls = [0]
                    orig_forward = model.forward

                    def _counted_forward(*args: Any, **kwargs: Any) -> Any:
                        model_calls[0] += 1
                        return orig_forward(*args, **kwargs)

                    prep_patch.setattr(model, "forward", _counted_forward)
                    orig_zeros = torch.zeros
                    if rank == 0:

                        def _fail_compile_zeros(*args: Any, **kwargs: Any) -> torch.Tensor:
                            if args == (1,) and kwargs.get("dtype") == torch.float32:
                                raise RuntimeError("CUDA out of memory")
                            return orig_zeros(*args, **kwargs)

                        prep_patch.setattr(dmd_block.torch, "zeros", _fail_compile_zeros)
                    try:
                        pipeline.compile_kv_snapshot(clean, **kwargs)
                        raise AssertionError("expected compile_kv_snapshot preparation failure")
                    except BaseException as exc:
                        if rank == 0:
                            assert type(exc) is RuntimeError and "CUDA out of memory" in str(exc)
                        else:
                            assert isinstance(exc, lingbot_transformer._LingBotSyncedFailureError)
                            assert "another rank" in str(exc)
                    assert model_calls[0] == 0

                with patch.context() as copy_patch:
                    copy_patch.setattr(pipeline._dmd_blocks, "enforce_eager", False)
                    if rank == 0:
                        copy_patch.setattr(
                            dmd_block, "copy_tensor", Mock(side_effect=RuntimeError("CUDA out of memory"))
                        )
                    try:
                        pipeline.compile_kv_snapshot(clean, **kwargs)
                        raise AssertionError("expected compile_kv_snapshot copy_tensor failure")
                    except BaseException as exc:
                        if rank == 0:
                            assert type(exc) is RuntimeError and "CUDA out of memory" in str(exc)
                        else:
                            assert isinstance(exc, lingbot_transformer._LingBotSyncedFailureError)
                            assert "another rank" in str(exc)

                with patch.context() as head_patch:
                    if rank == 0:
                        head_patch.setattr(model.head, "forward", Mock(side_effect=RuntimeError("CUDA out of memory")))
                    try:
                        pipeline.compile_kv_snapshot(clean, **kwargs)
                        raise AssertionError("expected compile_kv_snapshot model.head failure")
                    except BaseException as exc:
                        if rank == 0:
                            assert type(exc) is RuntimeError and "CUDA out of memory" in str(exc)
                        else:
                            assert isinstance(exc, lingbot_transformer._LingBotSyncedFailureError)
                            assert "another rank" in str(exc)
            kv.close()
    finally:
        dist.destroy_process_group()


def test_sp2_compile_captures_rank_local_post_exchange_kv(tmp_path: Path):
    torch.multiprocessing.spawn(_sp_capture_worker, args=(str(tmp_path / "gloo"),), nprocs=2)


@torch.no_grad()
def test_constant_window_local_replay_preserves_cursors_and_validates_bounds(monkeypatch):
    _set_cpu_parallel(monkeypatch)
    model = lingbot_transformer.CausalLingBotWorldTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=HEADS,
        attention_head_dim=HEAD_SIZE,
        in_channels=4,
        out_channels=2,
        text_dim=8,
        freq_dim=8,
        ffn_dim=16,
        num_layers=LAYERS,
        num_frames_per_block=FRAMES,
        sliding_window_num_frames=6,
        sink_size=3,
        rope_max_seq_len=64,
    ).eval()
    rng = torch.Generator().manual_seed(13)
    for weight in model.parameters():
        weight.uniform_(-0.25, 0.25, generator=rng)
    for module in model.modules():
        if isinstance(module, linear.LinearBase):
            module.cpu_linear = F.linear
    pipeline = _make_pipeline(model)
    pipeline.vae_scale_factor_spatial = 1
    pipeline._ar_height = 2
    pipeline._ar_width = 4

    cache = ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=TOKENS_PER_FRAME, window_chunks=3, sink_chunks=3),
        num_layers=LAYERS,
        num_kv_heads=HEADS,
        head_size=HEAD_SIZE,
        dtype=torch.float32,
        block_size=4,
        max_model_len=128,
        available_bytes=8 << 20,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=3,
        frames_per_block=FRAMES,
        device=CPU,
    )
    source = _make_state(cache, "source")
    target = _make_state(cache, "target")
    clean, condition, camera, text = _block_inputs(model)
    total_prefix = 6
    request = _make_step_request(pipeline, source.session_id, clean, condition, camera, text)
    request.total_chunks = total_prefix + 2
    request.extra["camera_trajectory_cache"] = lingbot.CameraTrajectory(
        torch.eye(4).expand(FRAMES * (total_prefix + 2), 4, 4), torch.ones(FRAMES * (total_prefix + 2), 4)
    )
    request.extra["camera_embedding_cache"] = camera.repeat(1, 1, total_prefix + 2, 1, 1)

    committed_blocks = []
    canonical_inputs = []
    with pipeline.bind_ar_diffusion_state(source.session_id, source):
        for _ in range(total_prefix):
            lat = _run_stepwise(pipeline, request)
            committed_blocks.append(lat.clone())
            canonical_inputs.append(spi.CanonicalBlockInputs(text, condition=condition, camera=camera))

    replay_indices = pipeline.constant_window_replay_indices(total_prefix, block_size=cache.block_size)
    assert replay_indices[0] == 0
    assert replay_indices[-1] == total_prefix - 1
    assert len(replay_indices) < total_prefix

    blob = pipeline.export_session_state(
        step_state=request,
        kv_state=source,
        mode="cold",
        canonical_latents=torch.cat(committed_blocks, dim=2),
        canonical_inputs=tuple(canonical_inputs),
    )
    local_blob = replace(
        blob,
        replay_chunk_indices=replay_indices,
        canonical_latents=None,
        canonical_inputs=(),
        canonical_latents_by_chunk={i: committed_blocks[i] for i in replay_indices},
        canonical_inputs_by_chunk={i: canonical_inputs[i] for i in replay_indices},
        manifest_block_count=total_prefix,
    )

    after = _make_step_request(pipeline, target.session_id, clean, condition, camera, text)
    after.total_chunks = total_prefix + 2
    after.extra["camera_trajectory_cache"] = request.extra["camera_trajectory_cache"]
    after.extra["camera_embedding_cache"] = request.extra["camera_embedding_cache"]

    pipeline.restore_session_state(local_blob, step_state=after, kv_state=target)
    assert after.chunk_index == total_prefix
    assert target.adapter("main").completed_chunks == total_prefix * FRAMES
    assert target.adapter("main").compacted_tokens % cache.block_size == 0
    assert target.adapter("main").compacted_tokens % cache.spec.chunk_size == 0

    snap = target.snapshot_window_kv("main")
    assert snap.completed_chunks == total_prefix * FRAMES
    with pipeline.bind_ar_diffusion_state(target.session_id, target):
        next_out = _run_stepwise(pipeline, after)
        assert next_out.shape == clean.shape
        reexported = pipeline.export_session_state(
            step_state=after,
            kv_state=target,
            mode="cold",
            canonical_latents=torch.cat([*committed_blocks, next_out], dim=2),
            canonical_inputs=(*canonical_inputs, spi.CanonicalBlockInputs(text, condition=condition, camera=camera)),
        )
        assert reexported.chunk_index == total_prefix + 1

    bad_target = _make_state(cache, "bad")
    with pytest.raises(ValueError, match="sink prefix"):
        pipeline.restore_session_state(replace(blob, replay_chunk_indices=(1, 5)), kv_state=bad_target)
    with pytest.raises(ValueError, match="contiguous recent tail"):
        pipeline.restore_session_state(replace(blob, replay_chunk_indices=(0, 2, 5)), kv_state=bad_target)
    with pytest.raises(ValueError, match="align"):
        pipeline.restore_session_state(replace(blob, replay_chunk_indices=(0, 2, 3, 4, 5)), kv_state=bad_target)
    with pytest.raises(ValueError, match="Invalid replay_chunk_indices"):
        local_blob_bad = replace(blob, replay_chunk_indices=(0, 4))
        local_blob_bad.validate("lingbot_world", model.ar_diffusion_sharding(), FRAMES)

    source.close()
    target.close()
    bad_target.close()


@torch.no_grad()
def test_batched_camera_folding_matches_sequential(monkeypatch):
    _set_cpu_parallel(monkeypatch)
    pipeline = _make_pipeline(_make_model())
    trajectories = []
    for idx in range(5):
        poses = torch.eye(4).repeat(3, 1, 1)
        poses[:, 0, 3] = torch.tensor([0.1 * (3 * idx + k) for k in range(3)])
        poses[:, 1, 3] = 0.05 * idx
        intrinsics = torch.tensor([[500.0, 500.0, 416.0, 240.0]]).repeat(3, 1)
        trajectories.append(lingbot.CameraTrajectory(poses=poses, intrinsics=intrinsics))
    inputs = lingbot._LingBotRequestInputs(
        prompt="world",
        image=torch.zeros(1),
        camera_trajectory=None,
        camera_actions=None,
        camera_action_script=None,
        height=16,
        width=32,
        num_frames=3,
        num_latent_frames=3,
        output_type="latent",
        max_sequence_length=8,
        flow_shift=5.0,
        generator=torch.Generator(),
    )
    previous = None
    sequential = []
    for traj in trajectories:
        folded, previous = pipeline._prepare_camera(
            replace(inputs, camera_trajectory=traj),
            dtype=torch.float32,
            previous=previous,
            latent_aligned=True,
        )
        sequential.append(folded)
    batched_all = pipeline._prepare_camera_blocks_batched(inputs, trajectories, dtype=torch.float32)
    assert len(batched_all) == len(sequential)
    for actual, expected in zip(batched_all, sequential, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    subset = [0, 3, 4]
    batched_subset = pipeline._prepare_camera_blocks_batched(inputs, trajectories, indices=subset, dtype=torch.float32)
    for actual, idx in zip(batched_subset, subset, strict=True):
        torch.testing.assert_close(actual, sequential[idx], atol=1e-5, rtol=1e-5)
