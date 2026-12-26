# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import math
from contextvars import Context
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.experimental.ar_diffusion import spi
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVCache, ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import paged_write_attn
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CPU = torch.device("cpu")
FRAMES = 3
TOKENS_PER_FRAME = 2
HEADS = 2
HEAD_SIZE = 8
LAYERS = 2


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
