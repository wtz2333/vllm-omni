# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import unittest
from dataclasses import dataclass
from functools import partial

import pytest
import torch

from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionSegmentedKVSpec
from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import (
    ReadOverlaySpec,
    SegmentHandle,
    SegmentSnapshot,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SPEC = ARDiffusionSegmentedKVSpec(
    block_size=16,
    max_retained_tokens=64,
    max_retained_segments=6,
    max_pending_tokens=24,
    max_pending_segments=3,
    initial_staging_tokens=96,
)


def make_cache(**kwargs):
    options = dict(
        num_layers=3,
        num_kv_heads=2,
        head_size=4,
        dtype=torch.float32,
        block_size=16,
        max_model_len=128,
        available_bytes=2 << 20,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=2,
        device=torch.device("cpu"),
        segmented=SPEC,
    )
    options.update(kwargs)
    return ARDiffusionKVCache(ARDiffusionKVConfig(enable=True, chunk_size=16, window_chunks=2), **options)


def make_state(cache, name="session"):
    return ARDiffusionKVState(cache, name, {"main": cache.begin_request(name)}, num_layers=cache.num_layers)


def rows(count, offset=0, *, device="cpu", dtype=torch.float32):
    return (torch.arange(count * 8, dtype=torch.float32, device=device).reshape(count, 2, 4) / 13.0 + offset).to(dtype)


def append(state, lengths, offset=0, retain=None):
    row = partial(rows, device=state.cache.device, dtype=state.cache.dtype)
    count = sum(lengths)
    state.prepare_layer_views(count, 2)
    handles = state.begin_commit(lengths)
    for layer in range(state.cache.num_layers):
        media = row(count, offset + 100 * layer)
        condition = row(2, -50)
        state.assemble(layer, condition, -condition, media, -media)
        state.stage(layer)
    state.commit(retain=handles if retain is None else retain(handles))
    return handles


def test_import_failure_keeps_prior_history(monkeypatch):
    cache = make_cache()
    owner = make_state(cache)
    state = owner.segmented("main")
    handles = append(state, (3, 5), offset=1)
    snapshots = state.snapshot_segments(handles)
    free = cache.manager.block_pool.get_num_free_blocks()
    begin = cache.begin_segment

    def fail_second(request_id, length):
        if length == 5:
            raise RuntimeError("allocation failed")
        return begin(request_id, length)

    monkeypatch.setattr(cache, "begin_segment", fail_second)
    with pytest.raises(RuntimeError, match="allocation failed"):
        state.import_segments(snapshots)
    assert state.handles == handles
    assert cache.manager.block_pool.get_num_free_blocks() == free
    for current, expected in zip(state.snapshot_segments(handles), snapshots, strict=True):
        torch.testing.assert_close(current.layers, expected.layers)
    owner.close()


class TestSegmentedKVSPI(unittest.TestCase):
    def test_snapshot_segments_copy_on_write_protection(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 5), offset=10)
        (h2,) = append(state, (4,), offset=30, retain=lambda new: (h0, h1, *new))

        snaps = state.snapshot_segments((h0, h2), target_device="cpu")
        self.assertEqual(len(snaps), 2)
        self.assertEqual(snaps[0].num_tokens, 3)
        self.assertEqual(snaps[1].num_tokens, 4)

        expected_h0 = [
            (rows(8, 10 + 100 * layer)[:3], -rows(8, 10 + 100 * layer)[:3]) for layer in range(cache.num_layers)
        ]
        expected_h2 = [(rows(4, 30 + 100 * layer), -rows(4, 30 + 100 * layer)) for layer in range(cache.num_layers)]

        state.retain((h1,))
        for pool in cache._k_pools + cache._v_pools:
            pool.fill_(999.0)
        append(state, (6, 6), offset=-77, retain=lambda new: (h1, *new))

        for layer in range(cache.num_layers):
            torch.testing.assert_close(snaps[0].layers[layer][0], expected_h0[layer][0], rtol=0, atol=0)
            torch.testing.assert_close(snaps[0].layers[layer][1], expected_h0[layer][1], rtol=0, atol=0)
            torch.testing.assert_close(snaps[1].layers[layer][0], expected_h2[layer][0], rtol=0, atol=0)
            torch.testing.assert_close(snaps[1].layers[layer][1], expected_h2[layer][1], rtol=0, atol=0)

        owner.close()

    def test_snapshot_segments_rejects_uncommitted_and_unknown_handles(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        committed = append(state, (3,))

        with self.assertRaisesRegex(ValueError, "committed segment handles"):
            state.snapshot_segments((SegmentHandle(3),))

        state.prepare_layer_views(4, 0)
        pending = state.begin_commit((4,))
        with self.assertRaisesRegex(ValueError, "committed segment handles"):
            state.snapshot_segments(pending)
        state.rollback()

        other = make_state(cache, "other")
        foreign = append(other.segmented("main"), (2,))
        with self.assertRaisesRegex(ValueError, "committed segment handles"):
            state.snapshot_segments((committed[0], foreign[0]))

        other.close()
        owner.close()

    def test_read_overlay_sham_is_elementwise_identical(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 5), offset=5)
        (h2,) = append(state, (4,), offset=25, retain=lambda new: (h0, h1, *new))

        media = rows(3, 50)
        cond = rows(1, -5)
        state.prepare_layer_views(3, 1)
        native_out = [
            tuple(t.clone() for t in state.assemble(layer, cond, -cond, media, -media))
            for layer in range(cache.num_layers)
        ]

        with state.read_overlay(ReadOverlaySpec(refresh=(h0, h2))) as overlay:
            self.assertTrue(overlay.active and overlay.applied and state.overlay_active)
            self.assertEqual(overlay.skip_tokens, 0)
            for layer in range(cache.num_layers):
                k, v = state.assemble(layer, cond, -cond, media, -media)
                torch.testing.assert_close(k, native_out[layer][0], rtol=0, atol=0)
                torch.testing.assert_close(v, native_out[layer][1], rtol=0, atol=0)
            self.assertEqual(overlay.layers_read, frozenset(range(cache.num_layers)))
            self.assertEqual(overlay.effective_rows, 16)
        self.assertTrue(overlay.restored and not overlay.active and not state.overlay_active)

        (snap_h1,) = state.snapshot_segments((h1,))
        with state.read_overlay(ReadOverlaySpec(replace={h1: snap_h1})) as overlay2:
            for layer in range(cache.num_layers):
                k, v = state.assemble(layer, cond, -cond, media, -media)
                torch.testing.assert_close(k, native_out[layer][0], rtol=0, atol=0)
                torch.testing.assert_close(v, native_out[layer][1], rtol=0, atol=0)
        self.assertTrue(overlay2.restored)

        owner.close()

    def test_read_overlay_drop_middle_head_noncontiguous_and_all(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (2, 3), offset=1)
        h2, h3 = append(state, (4, 5), offset=20, retain=lambda new: (h0, h1, *new))
        native_snaps = state.snapshot_segments((h0, h1, h2, h3))
        media = rows(2, 90)
        cond = rows(1, -9)

        cases = [
            ((h0,), (1, 2, 3)),
            ((h1,), (0, 2, 3)),
            ((h1, h3), (0, 2)),
            ((h0, h1, h2, h3), ()),
        ]
        for drop_handles, keep_indices in cases:
            state.prepare_layer_views(2, 1)
            staging_before = [
                (k[: state.history_tokens].clone(), v[: state.history_tokens].clone())
                for k, v in state._staging().layers
            ]
            with state.read_overlay(ReadOverlaySpec(drop=drop_handles)) as overlay:
                expected_skip = sum(h.num_tokens for h in drop_handles)
                self.assertEqual(overlay.skip_tokens, expected_skip)
                for layer in range(cache.num_layers):
                    k, v = state.assemble(layer, cond, -cond, media, -media)
                    expected_parts_k = [native_snaps[idx].layers[layer][0] for idx in keep_indices] + [media, cond]
                    expected_parts_v = [native_snaps[idx].layers[layer][1] for idx in keep_indices] + [-media, -cond]
                    torch.testing.assert_close(k, torch.cat(expected_parts_k, dim=0), rtol=0, atol=0)
                    torch.testing.assert_close(v, torch.cat(expected_parts_v, dim=0), rtol=0, atol=0)
                self.assertEqual(overlay.effective_rows, state.history_tokens - expected_skip + 3)

            for layer, (k_buf, v_buf) in enumerate(state._staging().layers):
                torch.testing.assert_close(k_buf[: state.history_tokens], staging_before[layer][0], rtol=0, atol=0)
                torch.testing.assert_close(v_buf[: state.history_tokens], staging_before[layer][1], rtol=0, atol=0)

        owner.close()

    def test_read_overlay_replace_and_combined_drop_replace(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 4), offset=1)
        h2, h3 = append(state, (4, 2), offset=20, retain=lambda new: (h0, h1, *new))
        native_snaps = state.snapshot_segments((h0, h1, h2, h3))

        donor_layers = tuple(
            (rows(4, 500 + 10 * layer), -rows(4, 600 + 10 * layer)) for layer in range(cache.num_layers)
        )
        donor = SegmentSnapshot(num_tokens=4, layers=donor_layers)

        state.prepare_layer_views(2, 0)
        staging_before = [
            (k[: state.history_tokens].clone(), v[: state.history_tokens].clone()) for k, v in state._staging().layers
        ]
        media = rows(2, 77)
        empty = rows(0)

        with state.read_overlay(ReadOverlaySpec(drop=(h1,), replace={h2: donor})) as overlay:
            self.assertEqual(overlay.skip_tokens, 4)
            self.assertEqual(overlay.replaced_row_spans, ((3, 7),))
            for layer in range(cache.num_layers):
                k, v = state.assemble(layer, empty, empty, media, -media)
                torch.testing.assert_close(overlay.replaced_native_kv(layer), native_snaps[2].layers[layer])
                expected_k = torch.cat(
                    (native_snaps[0].layers[layer][0], donor.layers[layer][0], native_snaps[3].layers[layer][0], media)
                )
                expected_v = torch.cat(
                    (native_snaps[0].layers[layer][1], donor.layers[layer][1], native_snaps[3].layers[layer][1], -media)
                )
                torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
                torch.testing.assert_close(v, expected_v, rtol=0, atol=0)
        self.assertTrue(overlay.restored)

        for layer, (k_buf, v_buf) in enumerate(state._staging().layers):
            torch.testing.assert_close(k_buf[: state.history_tokens], staging_before[layer][0], rtol=0, atol=0)
            torch.testing.assert_close(v_buf[: state.history_tokens], staging_before[layer][1], rtol=0, atol=0)

        owner.close()

    def test_read_overlay_appends_donors_after_history_and_restores_native_rows(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        handles = append(state, (3, 5), offset=11)
        native = state.snapshot_segments(handles)
        donors = native[::-1]
        pool = cache.manager.block_pool
        free_blocks = pool.get_num_free_blocks()
        media, condition = rows(2, 90), rows(1, -9)

        state.prepare_layer_views(2, 1)
        with state.read_overlay(ReadOverlaySpec(append=donors)) as overlay:
            self.assertTrue(overlay.applied)
            self.assertEqual(overlay.appended_row_spans, ((8, 13), (13, 16)))
            self.assertEqual(overlay.replaced_row_spans, ())
            self.assertEqual(state.handles, handles)
            self.assertEqual(pool.get_num_free_blocks(), free_blocks)
            for layer in range(cache.num_layers):
                keys, values = state.assemble(layer, condition, -condition, media, -media)
                expected_keys, expected_values = zip(*(snap.layers[layer] for snap in (*native, *donors)))
                torch.testing.assert_close(keys, torch.cat((*expected_keys, media, condition)), rtol=0, atol=0)
                torch.testing.assert_close(values, torch.cat((*expected_values, -media, -condition)), rtol=0, atol=0)
            self.assertEqual(overlay.effective_rows, 19)

        self.assertTrue(overlay.restored)
        self.assertFalse(state.overlay_active)
        self.assertEqual(state.handles, handles)
        self.assertEqual(pool.get_num_free_blocks(), free_blocks)
        for expected, actual in zip(native, state.snapshot_segments(handles), strict=True):
            torch.testing.assert_close(actual.layers, expected.layers, rtol=0, atol=0)
        media_snapshot = state.snapshot_assembled_media()
        for layer in range(cache.num_layers):
            torch.testing.assert_close(media_snapshot.layers[layer], (media, -media), rtol=0, atol=0)
            keys, values = state.assemble(layer, condition, -condition, media, -media)
            expected_keys, expected_values = zip(*(snap.layers[layer] for snap in native))
            torch.testing.assert_close(keys, torch.cat((*expected_keys, media, condition)), rtol=0, atol=0)
            torch.testing.assert_close(values, torch.cat((*expected_values, -media, -condition)), rtol=0, atol=0)
        owner.close()

    def test_read_overlay_restores_native_staging_on_exception(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 5), offset=7)
        (h2,) = append(state, (4,), offset=33, retain=lambda new: (h0, h1, *new))

        donor_layers = tuple((rows(5, 888 + layer), -rows(5, 999 + layer)) for layer in range(cache.num_layers))
        donor = SegmentSnapshot(num_tokens=5, layers=donor_layers)

        state.prepare_layer_views(2, 0)
        staging_before = [
            (k[: state.history_tokens].clone(), v[: state.history_tokens].clone()) for k, v in state._staging().layers
        ]

        free_blocks = cache.manager.block_pool.get_num_free_blocks()
        with self.assertRaisesRegex(RuntimeError, "simulated denoise failure"):
            with state.read_overlay(ReadOverlaySpec(drop=(h0,), replace={h1: donor}, append=(donor,))) as overlay:
                self.assertEqual(overlay.appended_row_spans, ((9, 14),))
                state.assemble(0, rows(0), rows(0), rows(2, 1), -rows(2, 1))
                raise RuntimeError("simulated denoise failure")

        self.assertFalse(state.overlay_active)
        self.assertTrue(overlay.restored)
        self.assertEqual(cache.manager.block_pool.get_num_free_blocks(), free_blocks)
        for layer, (k_buf, v_buf) in enumerate(state._staging().layers):
            torch.testing.assert_close(k_buf[: state.history_tokens], staging_before[layer][0], rtol=0, atol=0)
            torch.testing.assert_close(v_buf[: state.history_tokens], staging_before[layer][1], rtol=0, atol=0)

        new_handles = append(state, (2,), offset=44, retain=lambda new: (h0, h1, h2, *new))
        self.assertEqual(state.handles, (h0, h1, h2, *new_handles))
        owner.close()

    def test_read_overlay_forbids_commit_and_mutation_fast_fail(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 5), offset=4)
        (snap,) = state.snapshot_segments((h0,))

        state.prepare_layer_views(4, 0)
        with state.read_overlay(ReadOverlaySpec(replace={h0: snap})):
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.begin_commit((4,))
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.stage(0)
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.validate_commit(retain=(h0, h1))
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.commit(retain=(h0, h1))
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.retain((h1,))
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.import_segments((snap,))
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                state.stage_replacement((snap.num_tokens,), snap.layers)
            with self.assertRaisesRegex(RuntimeError, "already active"):
                with state.read_overlay(ReadOverlaySpec(drop=(h1,))):
                    pass

        state.prepare_layer_views(4, 0)
        state.begin_commit((4,))
        with self.assertRaisesRegex(RuntimeError, "commit is active"):
            with state.read_overlay(ReadOverlaySpec(drop=(h0,))):
                pass
        state.rollback()
        owner.close()

    def test_read_overlay_handles_staging_growth_inside_scope(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 5), offset=12)
        donor_layers = tuple((rows(3, 300 + layer), -rows(3, 400 + layer)) for layer in range(cache.num_layers))
        donor = SegmentSnapshot(num_tokens=3, layers=donor_layers)
        old_staging = state._staging()

        with state.read_overlay(ReadOverlaySpec(replace={h0: donor})) as overlay:
            state.prepare_layer_views(4, 200)
            self.assertIsNot(state._staging(), old_staging)
            k, v = state.assemble(0, rows(200), -rows(200), rows(4), -rows(4))
            torch.testing.assert_close(k[:3], donor.layers[0][0], rtol=0, atol=0)
            torch.testing.assert_close(v[:3], donor.layers[0][1], rtol=0, atol=0)
        self.assertTrue(overlay.restored)
        k_after, _ = state.assemble(0, rows(200), -rows(200), rows(4), -rows(4))
        torch.testing.assert_close(k_after[:3], rows(8, 12)[:3], rtol=0, atol=0)
        owner.close()

    def test_import_segments_round_trip_preserves_exact_data_and_free_blocks(self):
        cache = make_cache()
        free_initial = cache.manager.block_pool.get_num_free_blocks()
        src_owner = make_state(cache, "src")
        src = src_owner.segmented("main")
        h0, h1 = append(src, (3, 5), offset=11)
        (h2,) = append(src, (4,), offset=29, retain=lambda new: (h0, h1, *new))
        snapshots = src.snapshot_segments(src.handles, target_device="cpu")
        src_owner.close()
        self.assertEqual(cache.manager.block_pool.get_num_free_blocks(), free_initial)

        dst_owner = make_state(cache, "dst")
        dst = dst_owner.segmented("main")
        restored_handles = dst.import_segments(snapshots)
        self.assertEqual([h.num_tokens for h in restored_handles], [3, 5, 4])
        dst.prepare_layer_views(2, 0)
        for layer in range(cache.num_layers):
            k, v = dst.assemble(layer, rows(0), rows(0), rows(2, 1), -rows(2, 1))
            expected_k = torch.cat([snap.layers[layer][0] for snap in snapshots], dim=0)
            expected_v = torch.cat([snap.layers[layer][1] for snap in snapshots], dim=0)
            torch.testing.assert_close(k[:12], expected_k, rtol=0, atol=0)
            torch.testing.assert_close(v[:12], expected_v, rtol=0, atol=0)
        dst_owner.close()
        self.assertEqual(cache.manager.block_pool.get_num_free_blocks(), free_initial)

    def test_read_overlay_spec_validation_rejects_malformed_specs(self):
        cache = make_cache()
        owner = make_state(cache)
        state = owner.segmented("main")
        h0, h1 = append(state, (3, 5), offset=1)
        (snap0,) = state.snapshot_segments((h0,))
        (snap1,) = state.snapshot_segments((h1,))

        with self.assertRaisesRegex(ValueError, "duplicate handles"):
            with state.read_overlay(ReadOverlaySpec(drop=(h0, h0))):
                pass
        with self.assertRaisesRegex(ValueError, "disjoint"):
            with state.read_overlay(ReadOverlaySpec(drop=(h0,), replace={h0: snap0})):
                pass
        with self.assertRaisesRegex(ValueError, "not currently retained"):
            with state.read_overlay(ReadOverlaySpec(drop=(SegmentHandle(3),))):
                pass
        with self.assertRaisesRegex(ValueError, "token count"):
            with state.read_overlay(ReadOverlaySpec(replace={h0: snap1})):
                pass
        wrong_dtype = SegmentSnapshot(
            num_tokens=3,
            layers=tuple((k.to(torch.float16), v.to(torch.float16)) for k, v in snap0.layers),
        )
        with self.assertRaisesRegex(ValueError, "dtype"):
            with state.read_overlay(ReadOverlaySpec(replace={h0: wrong_dtype})):
                pass
        with self.assertRaisesRegex(ValueError, "dtype"):
            with state.read_overlay(ReadOverlaySpec(append=(wrong_dtype,))):
                pass
        self.assertFalse(state.overlay_active)
        owner.close()


def test_read_overlay_enforces_append_and_total_token_budget():
    cache = make_cache()
    owner = make_state(cache)
    state = owner.segmented("main")
    (h0,) = append(state, (16,), offset=1)
    (h1,) = append(state, (16,), offset=17, retain=lambda new: (h0, *new))
    (h2,) = append(state, (16,), offset=33, retain=lambda new: (h0, h1, *new))  # 48 retained tokens
    big_donor = SegmentSnapshot(
        num_tokens=25,  # > SPEC.max_pending_tokens (24)
        layers=tuple((rows(25, layer), -rows(25, layer)) for layer in range(cache.num_layers)),
    )
    with pytest.raises(ValueError, match="max_pending_tokens"):
        with state.read_overlay(ReadOverlaySpec(append=(big_donor,))):
            pass

    (h3,) = append(state, (16,), offset=49, retain=lambda new: (h0, h1, h2, *new))  # 64 retained tokens
    snap_12 = SegmentSnapshot(
        num_tokens=12,
        layers=tuple((rows(12, layer), -rows(12, layer)) for layer in range(cache.num_layers)),
    )
    # 12 + 12 = 24 <= max_pending_tokens, 64 + 24 = 88 == max_retained + max_pending -> fits.
    with state.read_overlay(ReadOverlaySpec(append=(snap_12, snap_12))):
        pass
    # Adding one more token pushes append to 25 > max_pending_tokens.
    snap_1 = SegmentSnapshot(
        num_tokens=1,
        layers=tuple((rows(1, layer), -rows(1, layer)) for layer in range(cache.num_layers)),
    )
    with pytest.raises(ValueError, match="max_pending_tokens"):
        with state.read_overlay(ReadOverlaySpec(append=(snap_12, snap_12, snap_1))):
            pass
    owner.close()


def test_segment_snapshot_sp_identity_validation(monkeypatch):
    from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state

    @dataclass(frozen=True)
    class _FakeGroup:
        world_size: int = 1
        rank_in_group: int = 0

    monkeypatch.setattr(
        omni_parallel_state,
        "get_sp_group",
        lambda: _FakeGroup(world_size=2, rank_in_group=0),
    )
    cache = make_cache()
    owner = make_state(cache)
    state = owner.segmented("main")
    handles = append(state, (3, 5), offset=1)
    snaps = state.snapshot_segments(handles)
    assert all((s.sp_rank, s.sp_size) == (0, 2) for s in snaps)

    state.prepare_layer_views(2, 0)
    for layer in range(cache.num_layers):
        state.assemble(layer, rows(0), rows(0), rows(2, layer), -rows(2, layer))
    assembled_snap = state.snapshot_assembled_media()
    assert (assembled_snap.sp_rank, assembled_snap.sp_size) == (0, 2)

    wrong_rank = SegmentSnapshot(num_tokens=3, layers=snaps[0].layers, sp_rank=1, sp_size=2)
    with pytest.raises(ValueError, match="SP identity"):
        state.import_segments((wrong_rank,))
    assert state.handles == handles

    with pytest.raises(ValueError, match="SP identity"):
        state.stage_replacement((3,), snaps[0].layers, sp_rank=1, sp_size=2)
    assert state.handles == handles

    with pytest.raises(ValueError, match="SP identity"):
        with state.read_overlay(ReadOverlaySpec(replace={handles[0]: wrong_rank})):
            pass
    with pytest.raises(ValueError, match="SP identity"):
        with state.read_overlay(ReadOverlaySpec(append=(wrong_rank,))):
            pass
    owner.close()


def test_segmented_release_retains_handle_on_failure_for_retry(monkeypatch):
    cache = make_cache()
    owner = make_state(cache)
    state = owner.segmented("main")
    free_before = cache.manager.block_pool.get_num_free_blocks()
    (h0,) = append(state, (4,), offset=1)
    assert h0 in state._allocations

    orig_release = cache.release_history
    seg_calls = {"count": 0}

    def flaky_release(adapter):
        if "__segment_" in adapter.request_id:
            seg_calls["count"] += 1
            if seg_calls["count"] == 1:
                raise RuntimeError("transient segment release failure")
        orig_release(adapter)

    monkeypatch.setattr(cache, "release_history", flaky_release)
    with pytest.raises(RuntimeError, match="transient segment release failure"):
        state._release(h0)
    assert h0 in state._allocations
    assert not state._closed

    # Subsequent close retries the retained handle and frees all blocks cleanly.
    owner.close()
    assert seg_calls["count"] == 2
    assert not state._allocations
    assert cache.manager.block_pool.get_num_free_blocks() == free_before


def test_segmented_multi_segment_import_and_rollback_partial_release_failure(monkeypatch):
    cache = make_cache()
    owner = make_state(cache)
    state = owner.segmented("main")
    free_before = cache.manager.block_pool.get_num_free_blocks()

    h1, h2 = append(state, (3, 5), offset=1)
    new_snaps = state.snapshot_segments((h1, h2))

    # 1) Partial release failure during import_segments (replace_retained=True):
    # h1 succeeds, h2 fails. _retained must point to the newly imported handles
    # (never stale freed h1), and h2 must remain in _allocations for retry.
    orig_release = cache.release_history
    h2_id = state._allocations[h2].adapter.request_id
    fail_targets = {h2_id}

    def flaky_release(adapter):
        if adapter.request_id in fail_targets:
            fail_targets.remove(adapter.request_id)
            raise RuntimeError("h2 release failed")
        orig_release(adapter)

    monkeypatch.setattr(cache, "release_history", flaky_release)
    with pytest.raises(RuntimeError, match="h2 release failed"):
        state.import_segments(new_snaps, replace_retained=True)
    # _retained must already reflect imported handles, not freed h1.
    assert h1 not in state.handles and h2 not in state.handles
    assert h1 not in state._allocations and h2 in state._allocations
    assert len(state.handles) == 2
    # Snapshotting state.handles must NOT raise KeyError for freed h1.
    imported_snaps = state.snapshot_segments(state.handles)
    for got, expected in zip(imported_snaps, new_snaps, strict=True):
        torch.testing.assert_close(got.layers, expected.layers)

    # 2) Partial release failure during multi-segment rollback:
    # p1 succeeds, p2 fails. _pending must drop p1 and keep only p2 for retry.
    state.prepare_layer_views(6, 0)
    p1, p2 = state.begin_commit((2, 4))
    p2_id = state._allocations[p2].adapter.request_id
    fail_targets.add(p2_id)
    with pytest.raises(RuntimeError, match="h2 release failed"):
        state.rollback()
    assert p1 not in state._allocations and p2 in state._allocations
    assert state._pending is not None and state._pending.handles == (p2,)

    # Retry close releases remaining h2, p2, and imported handles cleanly without KeyError.
    owner.close()
    assert not state._allocations
    assert state._pending is None
    assert cache.manager.block_pool.get_num_free_blocks() == free_before


if __name__ == "__main__":
    unittest.main()
