# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import unittest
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


if __name__ == "__main__":
    unittest.main()
