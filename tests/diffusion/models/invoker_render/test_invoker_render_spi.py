# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import unittest
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import vllm_omni.diffusion.models.invoker_render.pipeline as invoker_pipeline
from vllm_omni.diffusion.models.invoker_render.causal import (
    CausalSession,
    InvokerRenderAttention,
    _CausalContext,
    euler_step,
)
from vllm_omni.diffusion.models.invoker_render.codec import DecodeState
from vllm_omni.diffusion.models.invoker_render.proxy import ProxyPacket
from vllm_omni.diffusion.models.invoker_render.schedule import Window
from vllm_omni.diffusion.models.invoker_render.spi import (
    ChunkDecodedEvent,
    CleanCommitEvent,
    DenoiseStepEvent,
    ProxyPacketEncodedEvent,
    SessionLifecycleHook,
    WindowExecutionDirective,
    WindowPlannedEvent,
    latent_to_frame_index,
    snapshot_decode_state,
)
from vllm_omni.diffusion.models.invoker_render.tae import TAEStreamState
from vllm_omni.diffusion.models.taomate_h3.attention import _STREAM_CONTEXT, StreamMode
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionSegmentedKVSpec
from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ReadOverlaySpec, SegmentHandle, SegmentSnapshot
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

LATENT_C = 2
LATENT_H = 2
LATENT_W = 2
TOKEN_DIM = LATENT_C * 4
NUM_LAYERS = 2
NUM_KV_HEADS = 2
HEAD_SIZE = 4
TEXT_ROWS = 2


class _DeterministicStreamingDiT:
    def __init__(self, *, fail_on_call: int | None = None, real_attention: bool = False):
        self.arch = SimpleNamespace(audio_latents_dim=1)
        self.fail_on_call = fail_on_call
        self.calls = 0
        self.last_layer_rows: dict[int, int] = {}
        self.attention = None
        if real_attention:
            attention = InvokerRenderAttention.__new__(InvokerRenderAttention)
            torch.nn.Module.__init__(attention)
            attention.attention = SimpleNamespace(
                softmax_scale=HEAD_SIZE**-0.5,
                _with_kv_cache_dtype=lambda metadata: metadata,
                _run_local_attention=lambda q, k, v, metadata: F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2),
            )
            self.attention = attention

    def __call__(self, **kwargs):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("injected DiT forward failure")
        context = _STREAM_CONTEXT.get()
        assert context is not None and context.media_span is not None
        x = kwargs["x"][0].float()
        pos = kwargs["img_position_ids"][0].float()
        outputs = kwargs["img_pos_for_infer_output_info"]["position_ids"]
        _, used = context.media_span
        proxy_tokens = context.proxy_tokens
        staged_tokens = proxy_tokens or used

        pos_bias = pos[:used, :1] * 0.01
        hidden = x[:used] + pos_bias
        self.last_layer_rows = {}
        for layer_idx in range(NUM_LAYERS):
            base = hidden.reshape(used, NUM_KV_HEADS, HEAD_SIZE)
            k = base * (1.0 + 0.1 * layer_idx) + 0.05 * layer_idx
            v = -base * (0.5 + 0.1 * layer_idx) + 0.02 * layer_idx
            if self.attention is not None:
                self.attention.layer_index = layer_idx
                hidden = hidden + self.attention._streaming_attention(base, k, v, context).reshape(used, TOKEN_DIM)
                continue
            keys, values = context.cache.assemble(
                layer_idx,
                k[staged_tokens:used],
                v[staged_tokens:used],
                k[:staged_tokens],
                v[:staged_tokens],
            )
            if not context.read_history:
                keys, values = keys[-used:], values[-used:]
            self.last_layer_rows[layer_idx] = keys.shape[0]
            if context.mode is StreamMode.CLEAN_COMMIT:
                context.cache.stage(layer_idx)
            # Attention-like summary sensitive to history row count, keys, and values.
            kv_summary = (keys.mean(dim=0) + 0.5 * values.mean(dim=0)).reshape(1, TOKEN_DIM)
            row_scale = torch.tensor(float(keys.shape[0]) / 16.0, dtype=hidden.dtype)
            hidden = hidden + 0.1 * kv_summary + 0.01 * row_scale

        logits = hidden.index_select(0, outputs) if outputs.numel() else hidden[:0]
        return logits, None


def make_segmented_cache():
    spec = ARDiffusionSegmentedKVSpec(
        block_size=16,
        max_retained_tokens=64,
        max_retained_segments=32,
        max_pending_tokens=32,
        max_pending_segments=12,
        initial_staging_tokens=128,
    )
    return ARDiffusionKVCache(
        ARDiffusionKVConfig(enable=True, chunk_size=16, window_chunks=2),
        num_layers=NUM_LAYERS,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=torch.float32,
        block_size=16,
        max_model_len=256,
        available_bytes=4 << 20,
        kv_branches=(ARDiffusionKVBranchSpec("video", 0),),
        session_capacity=2,
        device=torch.device("cpu"),
        segmented=spec,
    )


def make_kv_state(kv_cache, session_id="invoker-test"):
    return ARDiffusionKVState(
        kv_cache,
        session_id,
        {"video": kv_cache.begin_request(session_id)},
        num_layers=NUM_LAYERS,
    )


def make_session(
    model=None,
    *,
    seed=42,
    world_seed=None,
    recent_latents=4,
    fuse_proxy_prefill=False,
    lifecycle_hook=None,
):
    rng = torch.Generator().manual_seed((seed if world_seed is None else world_seed) + 1000)
    features = torch.randn(TEXT_ROWS, TOKEN_DIM, generator=rng)
    tags = torch.ones(TEXT_ROWS, dtype=torch.long)
    image = torch.randn(LATENT_C, 1, LATENT_H, LATENT_W, generator=rng)
    return CausalSession(
        model if model is not None else _DeterministicStreamingDiT(),
        features=features,
        tags=tags,
        image=image,
        seed=seed,
        ulysses=1,
        fuse_proxy_prefill=fuse_proxy_prefill,
        recent_latents=recent_latents,
        lifecycle_hook=lifecycle_hook,
    )


def make_proxy_packets(count, *, eos_tail=False, seed=7):
    rng = torch.Generator().manual_seed(seed)
    packets = [torch.randn(LATENT_C, 5, LATENT_H, LATENT_W, generator=rng) for _ in range(count)]
    if eos_tail:
        packets.append(torch.randn(LATENT_C, 2, LATENT_H, LATENT_W, generator=rng))
    return packets


def run_window(session, kv, window):
    latents = session.prepare(kv, window)
    velocities = []
    for step in range(4):
        velocity = session.predict(kv, window, latents, step)
        velocities.append(velocity.clone())
        latents = euler_step(latents, velocity, session.sigmas[step], session.sigmas[step + 1])
    session.commit(kv, window, latents)
    return latents, velocities


class _NoOpHook(SessionLifecycleHook):
    pass


class _RecordingHook(SessionLifecycleHook):
    def __init__(self, *, directive_fn=None, proxy_override_fn=None):
        self.events: list[tuple[str, object]] = []
        self.directive_fn = directive_fn
        self.proxy_override_fn = proxy_override_fn

    def on_proxy_packet_encoded(self, event: ProxyPacketEncodedEvent):
        self.events.append(("proxy", event))
        if self.proxy_override_fn is not None:
            return self.proxy_override_fn(event)
        return None

    def on_window_planned(self, event: WindowPlannedEvent):
        self.events.append(("planned", event))
        if self.directive_fn is not None:
            return self.directive_fn(event)
        return None

    def on_denoise_step_begin(self, event: DenoiseStepEvent):
        self.events.append(("step_begin", event))

    def on_denoise_step_end(self, event: DenoiseStepEvent):
        self.events.append(("step_end", event))

    def on_clean_commit(self, event: CleanCommitEvent):
        self.events.append(("clean_commit", event))

    def on_chunk_decoded(self, event: ChunkDecodedEvent):
        self.events.append(("decoded", event))


class TestInvokerRenderSPI(unittest.TestCase):
    def test_chunk_event_identifies_non_pixel_decoder_rank(self):
        pipeline = object.__new__(invoker_pipeline.InvokerRenderPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline._ar_state = None
        pipeline._decoder_stream = None
        pipeline._cache = Mock()
        pipeline.decoder = Mock()
        pipeline.decoder.decode.return_value = torch.empty((9, 0, 0, 3), dtype=torch.uint8)
        hook = _RecordingHook()
        causal = Mock(lifecycle_hook=hook, committed_epoch=1)
        session = invoker_pipeline._Session(causal, DecodeState([], []), active=Window(0, 3, False))
        request = StepRequestState(
            request_id="non-pixel-rank",
            sampling=OmniDiffusionSamplingParams(),
            latents=torch.zeros(LATENT_C, 3, LATENT_H, LATENT_W),
            extra={
                "invoker_session": session,
                invoker_pipeline.PROXY_MODALITY: invoker_pipeline.ProxyQueue((4, 4)),
            },
        )
        pipeline.post_decode(request)
        [(name, value)] = hook.events
        event = cast(ChunkDecodedEvent, value)
        self.assertEqual(name, "decoded")
        self.assertFalse(event.pixel_output)
        self.assertEqual((event.chunk_frames, event.delivered_frames), (9, 9))

    def _probe_weighted_overlay(self, make_overlay=None, weights=None):
        owner = make_kv_state(make_segmented_cache())
        kv = owner.segmented("video")
        session = make_session(_DeterministicStreamingDiT(real_attention=True))
        packets = make_proxy_packets(3)
        assert session.append(packets[0], eos=False) == ()
        (opening,) = session.append(packets[1], eos=False)
        run_window(session, kv, opening)

        def directive(event):
            handle = event.handles[-1][1]
            (original,) = event.cache.snapshot_segments((handle,))
            donor = replace(original, layers=tuple((key, value + 1) for key, value in original.layers))
            return WindowExecutionDirective(read_overlay=make_overlay(handle, donor), overlay_step_weights=weights)

        hook = _RecordingHook(directive_fn=directive)
        if make_overlay is not None:
            session.set_lifecycle_hook(hook)
        try:
            (window,) = session.append(packets[2], eos=False)
            latents = session.prepare(kv, window)
            output = session.predict(kv, window, latents, 0)
            overlays = [cast(DenoiseStepEvent, ev).overlay for name, ev in hook.events if name == "step_begin"]
            return output, bool(overlays and overlays[0] is not None)
        finally:
            session.set_lifecycle_hook(None)
            owner.close()

    def _assert_overlay_weight_converges(self, make_overlay):
        native, _ = self._probe_weighted_overlay()
        unweighted, active = self._probe_weighted_overlay(make_overlay)
        self.assertTrue(active)
        distances = []
        for beta in (1.0, 0.5, 0.1, 0.01, 0.0):
            output, active = self._probe_weighted_overlay(make_overlay, {0: beta})
            self.assertEqual(active, beta > 0.0)
            if beta == 1.0:
                torch.testing.assert_close(output, unweighted, atol=1e-5, rtol=0)
            elif beta == 0.0:
                self.assertTrue(torch.equal(output, native))
            distances.append((output - native).abs().max().item())
        self.assertTrue(all(left > right for left, right in zip(distances, distances[1:])), distances)
        near_native, active = self._probe_weighted_overlay(make_overlay, {0: 1e-6})
        self.assertTrue(active)
        torch.testing.assert_close(near_native, native, atol=1e-5, rtol=0)
        return native

    def test_overlay_step_weights_gate_exact_lse_merge(self):
        def make_overlay(handle, donor):
            return ReadOverlaySpec(replace={handle: donor})

        native = self._assert_overlay_weight_converges(make_overlay)
        bypass, active = self._probe_weighted_overlay(make_overlay, {1: 1.0})
        self.assertFalse(active)
        self.assertTrue(torch.equal(bypass, native))
        for beta in (-1.0, float("nan"), float("inf")):
            directive = WindowExecutionDirective(read_overlay=ReadOverlaySpec(), overlay_step_weights={0: beta})
            with self.assertRaisesRegex(ValueError, "finite and non-negative"):
                directive.weight_for_step(0)

    def test_append_overlay_step_weights_converge_to_native(self):
        self._assert_overlay_weight_converges(lambda _, donor: ReadOverlaySpec(append=(donor,)))

    def test_overlay_weights_combine_append_replace_and_drop(self):
        owner = make_kv_state(make_segmented_cache())
        kv = owner.segmented("video")
        attention = _DeterministicStreamingDiT(real_attention=True).attention
        assert attention is not None
        attention.layer_index = 0
        rng = torch.Generator().manual_seed(139)

        def rows(count):
            return torch.randn(count, NUM_KV_HEADS, HEAD_SIZE, generator=rng)

        def snapshot(count):
            return SegmentSnapshot(count, tuple((rows(count), rows(count)) for _ in range(NUM_LAYERS)))

        dropped, original, retained, replacement, appended = (snapshot(count) for count in (2, 3, 4, 3, 5))
        drop_handle, replace_handle, _ = kv.import_segments((dropped, original, retained))
        query, key, value = (rows(2) for _ in range(3))
        empty = torch.empty(0, dtype=torch.long)
        beta = 0.25
        context = _CausalContext(kv, StreamMode.NOISY, empty, empty, 2, media_span=(0, 2), overlay_weight=beta)
        spec = ReadOverlaySpec(drop=(drop_handle,), replace={replace_handle: replacement}, append=(appended,))
        try:
            with kv.read_overlay(spec):
                kv.prepare_layer_views(2, 0)
                actual = attention._streaming_attention(query, key, value, context)
        finally:
            owner.close()

        parts = (original.layers[0], retained.layers[0], replacement.layers[0], appended.layers[0], (key, value))
        weights = torch.tensor((1.0 - beta, 1.0, beta, beta, 1.0))
        bias = weights.log().repeat_interleave(torch.tensor([k.shape[0] for k, _ in parts]))[None, :]
        expected = F.scaled_dot_product_attention(
            query.transpose(0, 1),
            torch.cat([k for k, _ in parts]).transpose(0, 1),
            torch.cat([v for _, v in parts]).transpose(0, 1),
            attn_mask=bias,
        ).transpose(0, 1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

    def test_no_hook_and_noop_hook_match_elementwise(self):
        kv_cache = make_segmented_cache()
        owner_a = make_kv_state(kv_cache, "no-hook")
        owner_b = make_kv_state(kv_cache, "noop-hook")
        kv_a = owner_a.segmented("video")
        kv_b = owner_b.segmented("video")

        sess_a = make_session(recent_latents=4, lifecycle_hook=None)
        sess_b = make_session(recent_latents=4, lifecycle_hook=_NoOpHook())
        packets = make_proxy_packets(4, eos_tail=True)

        outputs_a, outputs_b = [], []
        for idx, pkt in enumerate(packets):
            eos = idx == len(packets) - 1
            wins_a = sess_a.append(pkt, eos=eos)
            wins_b = sess_b.append(pkt, eos=eos)
            self.assertEqual(wins_a, wins_b)
            for w in wins_a:
                lat_a, vel_a = run_window(sess_a, kv_a, w)
                lat_b, vel_b = run_window(sess_b, kv_b, w)
                outputs_a.append((lat_a, vel_a))
                outputs_b.append((lat_b, vel_b))

        self.assertEqual(len(outputs_a), 4)
        for (lat_a, vel_a), (lat_b, vel_b) in zip(outputs_a, outputs_b, strict=True):
            torch.testing.assert_close(lat_a, lat_b, rtol=0, atol=0)
            for va, vb in zip(vel_a, vel_b, strict=True):
                torch.testing.assert_close(va, vb, rtol=0, atol=0)

        owner_a.close()
        owner_b.close()

    def test_lifecycle_hook_order_and_eos_skips_clean_commit(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "order")
        kv = owner.segmented("video")
        hook = _RecordingHook()
        sess = make_session(recent_latents=4, lifecycle_hook=hook)
        packets = make_proxy_packets(3, eos_tail=True)

        for idx, pkt in enumerate(packets):
            eos = idx == len(packets) - 1
            windows = sess.append(pkt, eos=eos, input_seq=idx, frame_start=idx * 17, frame_count=5 if eos else 17)
            for window in windows:
                run_window(sess, kv, window)

        names = [name for name, _ in hook.events]
        # 4 packets (0, 1 -> window [0,9); 2 -> window [9,14); 3(eos) -> window [14,17) eos).
        expected_window_seq = [
            "planned",
            "step_begin",
            "step_end",
            "step_begin",
            "step_end",
            "step_begin",
            "step_end",
            "step_begin",
            "step_end",
            "clean_commit",
        ]
        expected_eos_seq = expected_window_seq[:-1]  # No clean_commit on EOS.
        self.assertEqual(
            names,
            ["proxy", "proxy", *expected_window_seq, "proxy", *expected_window_seq, "proxy", *expected_eos_seq],
        )

        commits = [cast(CleanCommitEvent, event) for name, event in hook.events if name == "clean_commit"]
        self.assertEqual(len(commits), 2)
        self.assertEqual(commits[0].commit_epoch, 1)
        self.assertEqual(commits[0].latent_range, (0, 9))
        self.assertEqual(commits[0].frame_range, (latent_to_frame_index(0), latent_to_frame_index(9)))
        self.assertFalse(commits[0].kv_committed)
        self.assertEqual(commits[0].committed_handles, ())

        self.assertEqual(commits[1].commit_epoch, 2)
        self.assertEqual(commits[1].latent_range, (9, 14))
        self.assertEqual(commits[1].frame_range, (latent_to_frame_index(9), latent_to_frame_index(14)))
        self.assertTrue(commits[1].kv_committed)
        self.assertEqual([pos for pos, _ in commits[1].committed_handles], [9, 10, 11, 12, 13])

        proxy_events = [cast(ProxyPacketEncodedEvent, event) for name, event in hook.events if name == "proxy"]
        self.assertEqual([e.input_seq for e in proxy_events], [0, 1, 2, 3])
        self.assertEqual([e.latent_start for e in proxy_events], [0, 5, 10, 15])
        self.assertEqual([e.latent_stop for e in proxy_events], [5, 10, 15, 17])

        owner.close()

    def test_window_directive_overlay_sham_drop_replace_and_step_subset(self):
        kv_cache = make_segmented_cache()
        packets = make_proxy_packets(5, eos_tail=False)

        def run_arm(mode: str):
            owner = make_kv_state(kv_cache, f"arm-{mode}")
            kv = owner.segmented("video")
            captured = {}
            receipts = {}

            def on_commit(event: CleanCommitEvent):
                if event.window.start == 9:
                    # Capture position 9 committed clean handle before it is evicted at window [19, 24).
                    pos9 = [h for pos, h in event.committed_handles if pos == 9]
                    self.assertEqual(len(pos9), 1)
                    (captured["pos9"],) = event.cache.snapshot_segments(pos9, target_device="cpu")

            def directive_fn(event: WindowPlannedEvent):
                if event.window.start != 19:
                    return None
                target_handles = [h for pos, h in event.handles if pos == event.window.recent_start]
                self.assertEqual(len(target_handles), 2)
                if mode == "native":
                    return None
                if mode == "sham":
                    return WindowExecutionDirective(read_overlay=ReadOverlaySpec(refresh=tuple(target_handles)))
                if mode == "drop":
                    return WindowExecutionDirective(read_overlay=ReadOverlaySpec(drop=tuple(target_handles)))
                if mode == "replace":
                    return WindowExecutionDirective(
                        read_overlay=ReadOverlaySpec(replace={target_handles[1]: captured["pos9"]})
                    )
                if mode == "subset":
                    return WindowExecutionDirective(
                        read_overlay=ReadOverlaySpec(drop=tuple(target_handles)),
                        overlay_steps=frozenset({0, 2}),
                    )
                raise AssertionError(mode)

            class _ArmHook(_RecordingHook):
                def on_clean_commit(self, event: CleanCommitEvent):
                    super().on_clean_commit(event)
                    on_commit(event)

                def on_denoise_step_end(self, event: DenoiseStepEvent):
                    super().on_denoise_step_end(event)
                    if event.window.start == 19:
                        receipts[event.step] = (
                            event.overlay is not None,
                            None if event.overlay is None else event.overlay.effective_rows,
                            None if event.overlay is None else event.overlay.restored,
                            event.cache.overlay_active,
                        )

            hook = _ArmHook(directive_fn=directive_fn)
            sess = make_session(recent_latents=4, lifecycle_hook=hook)
            target_out = None
            for pkt in packets:
                for window in sess.append(pkt, eos=False):
                    latents, _ = run_window(sess, kv, window)
                    if window.start == 19:
                        target_out = latents.clone()
            self.assertFalse(kv.overlay_active)
            owner.close()
            return target_out, receipts

        native_out, _ = run_arm("native")
        sham_out, sham_receipts = run_arm("sham")
        drop_out, drop_receipts = run_arm("drop")
        replace_out, replace_receipts = run_arm("replace")
        subset_out, subset_receipts = run_arm("subset")

        # Sham matches native bit-for-bit, and restores on step 3.
        torch.testing.assert_close(sham_out, native_out, rtol=0, atol=0)
        self.assertTrue(sham_receipts[3][2])
        self.assertFalse(sham_receipts[3][3])

        # Drop removes 2 tokens (proxy + clean at recent_start) and changes output.
        self.assertEqual(drop_receipts[0][1], sham_receipts[0][1] - 2)
        self.assertTrue(drop_receipts[3][2])
        self.assertFalse(torch.allclose(drop_out, native_out))

        # Replace keeps identical row count as sham, changes output, and restores cleanly before commit.
        self.assertEqual(replace_receipts[0][1], sham_receipts[0][1])
        self.assertTrue(replace_receipts[3][2])
        self.assertFalse(torch.allclose(replace_out, native_out))

        # Subset {0, 2}: active & restored immediately on steps 0 and 2, inactive on steps 1 and 3.
        self.assertTrue(subset_receipts[0][0] and subset_receipts[0][2] and not subset_receipts[0][3])
        self.assertFalse(subset_receipts[1][0])
        self.assertTrue(subset_receipts[2][0] and subset_receipts[2][2] and not subset_receipts[2][3])
        self.assertFalse(subset_receipts[3][0])
        self.assertFalse(torch.allclose(subset_out, native_out))
        self.assertFalse(torch.allclose(subset_out, drop_out))

    def test_exception_during_overlaid_denoise_restores_staging(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "exc-restore")
        kv = owner.segmented("video")
        # Fail on the 2nd denoise step of window [9, 14).
        # Calls before that: window [0,9) has 4 predict calls; window [9,14) prepare has 1 prefix + 1 boot + 1 proxy = 3 calls.
        # So predict step 0 is call 8, predict step 1 is call 9.
        model = _DeterministicStreamingDiT(fail_on_call=9)

        def directive_fn(event: WindowPlannedEvent):
            if event.window.start == 9:
                drop_h = [h for pos, h in event.handles if pos == event.window.recent_start]
                return WindowExecutionDirective(read_overlay=ReadOverlaySpec(drop=tuple(drop_h)))
            return None

        sess = make_session(model=model, recent_latents=4, lifecycle_hook=_RecordingHook(directive_fn=directive_fn))
        packets = make_proxy_packets(3)
        for pkt in packets[:2]:
            for w in sess.append(pkt, eos=False):
                run_window(sess, kv, w)
        (w2,) = sess.append(packets[2], eos=False)
        latents = sess.prepare(kv, w2)
        kv.prepare_layer_views(5, 0)
        staging_before = [
            (k[: kv.history_tokens].clone(), v[: kv.history_tokens].clone()) for k, v in kv._staging().layers
        ]

        v0 = sess.predict(kv, w2, latents, 0)
        self.assertTrue(kv.overlay_active)
        latents = euler_step(latents, v0, sess.sigmas[0], sess.sigmas[1])
        with self.assertRaisesRegex(RuntimeError, "injected DiT forward failure"):
            sess.predict(kv, w2, latents, 1)

        self.assertFalse(kv.overlay_active)
        for layer, (k_buf, v_buf) in enumerate(kv._staging().layers):
            torch.testing.assert_close(k_buf[: kv.history_tokens], staging_before[layer][0], rtol=0, atol=0)
            torch.testing.assert_close(v_buf[: kv.history_tokens], staging_before[layer][1], rtol=0, atol=0)
        owner.close()

    def test_fused_proxy_commit_step_rejects_read_overlay(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "fused-reject")
        kv = owner.segmented("video")

        def directive_fn(event: WindowPlannedEvent):
            if event.window.start == 9:
                drop_h = [h for pos, h in event.handles if pos == event.window.recent_start]
                return WindowExecutionDirective(read_overlay=ReadOverlaySpec(drop=tuple(drop_h)))
            return None

        sess = make_session(
            recent_latents=4, fuse_proxy_prefill=True, lifecycle_hook=_RecordingHook(directive_fn=directive_fn)
        )
        packets = make_proxy_packets(3)
        for pkt in packets[:2]:
            for w in sess.append(pkt, eos=False):
                run_window(sess, kv, w)
        (w2,) = sess.append(packets[2], eos=False)
        latents = sess.prepare(kv, w2)
        with self.assertRaisesRegex(RuntimeError, "fused proxy commit"):
            sess.predict(kv, w2, latents, 0)
        self.assertFalse(kv.overlay_active)
        owner.close()

    def test_proxy_and_latents_overrides_and_planner_rollback_on_hook_error(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "overrides")
        kv = owner.segmented("video")

        def bad_proxy_hook(_event: ProxyPacketEncodedEvent):
            raise RuntimeError("hook rejected packet")

        sess = make_session(recent_latents=4, lifecycle_hook=_RecordingHook(proxy_override_fn=bad_proxy_hook))
        pkt0 = make_proxy_packets(1)[0]
        with self.assertRaisesRegex(RuntimeError, "hook rejected packet"):
            sess.append(pkt0, eos=False)
        self.assertEqual(sess.planner.available, 0)
        self.assertEqual(sess.planner.position, 0)

        # Valid proxy override and latents override.
        custom_proxy = torch.full_like(pkt0, 0.25)
        custom_latents = torch.full((LATENT_C, 9, LATENT_H, LATENT_W), -0.5)
        hook = _RecordingHook(
            proxy_override_fn=lambda ev: custom_proxy if ev.latent_start == 0 else None,
            directive_fn=lambda ev: WindowExecutionDirective(latents_override=custom_latents)
            if ev.window.start == 0
            else None,
        )
        sess.set_lifecycle_hook(hook)
        sess.append(pkt0, eos=False)
        torch.testing.assert_close(sess.frames[0].proxy, custom_proxy[:, :1], rtol=0, atol=0)
        (w0,) = sess.append(pkt0, eos=False)
        latents = sess.prepare(kv, w0)
        torch.testing.assert_close(latents, custom_latents, rtol=0, atol=0)
        owner.close()

    def test_export_and_restore_session_state_cpu_roundtrip_matches_continuous(self):
        kv_cache = make_segmented_cache()
        free_initial = kv_cache.manager.block_pool.get_num_free_blocks()
        # 10 full packets + 1 EOS tail crosses the RoPE shift boundary at window 45!
        packets = make_proxy_packets(10, eos_tail=True, seed=123)
        checkpoint_after_packet = 4  # After packet 4 (available=25), windows [0,9),[9,14),[14,19),[19,24) committed.

        # Continuous reference run.
        cont_owner = make_kv_state(kv_cache, "continuous")
        cont_kv = cont_owner.segmented("video")
        cont_sess = make_session(recent_latents=4, seed=77)
        cont_results = {}
        for idx, pkt in enumerate(packets):
            eos = idx == len(packets) - 1
            for window in cont_sess.append(pkt, eos=eos):
                lat, vels = run_window(cont_sess, cont_kv, window)
                cont_results[(window.start, window.stop, window.eos)] = (lat.clone(), vels)
        cont_owner.close()
        self.assertEqual(kv_cache.manager.block_pool.get_num_free_blocks(), free_initial)

        # Prefix run + export at non-EOS clean commit boundary.
        src_owner = make_kv_state(kv_cache, "source")
        src_kv = src_owner.segmented("video")
        src_sess = make_session(recent_latents=4, seed=77)
        for idx in range(checkpoint_after_packet + 1):
            for window in src_sess.append(packets[idx], eos=False):
                run_window(src_sess, src_kv, window)

        dec_state = DecodeState(
            keys=[torch.randn(1, 4, 2, 4)],
            values=[torch.randn(1, 4, 2, 4)],
            position=24,
            pending=torch.randn(1, 1, LATENT_C, LATENT_H, LATENT_W),
            finished=False,
        )
        blob = src_sess.export_session_state(
            src_kv,
            target_device="cpu",
            decoder_state=snapshot_decode_state(dec_state, target_device="cpu"),
            metadata={"world_id": "w-1"},
        )
        self.assertEqual(blob.commit_epoch, 4)
        self.assertEqual(blob.last_window, Window(19, 24, False, 4))
        self.assertEqual(blob.metadata, {"world_id": "w-1"})
        # Completely close and release source session and KV pool pages.
        src_owner.close()
        self.assertEqual(kv_cache.manager.block_pool.get_num_free_blocks(), free_initial)

        # Restore into a brand-new session & KV state (same world prompt/image, different initial seed).
        dst_owner = make_kv_state(kv_cache, "restored")
        dst_kv = dst_owner.segmented("video")
        dst_sess = make_session(recent_latents=4, seed=999, world_seed=77)
        dst_sess.restore_session_state(dst_kv, blob)
        self.assertEqual(dst_sess.seed, 77)
        self.assertEqual(dst_sess.committed_epoch, 4)
        self.assertEqual(dst_sess.planner.available, 25)
        self.assertEqual(dst_sess.planner.position, 24)
        self.assertEqual(dst_sess.planner.next_stop, 29)

        # Continue remaining packets (including RoPE shift at 45 and final EOS) and verify exact match!
        restored_results = {}
        for idx in range(checkpoint_after_packet + 1, len(packets)):
            eos = idx == len(packets) - 1
            for window in dst_sess.append(packets[idx], eos=eos):
                lat, vels = run_window(dst_sess, dst_kv, window)
                restored_results[(window.start, window.stop, window.eos)] = (lat.clone(), vels)

        self.assertTrue(len(restored_results) >= 5)
        for key, (lat_res, vels_res) in restored_results.items():
            lat_ref, vels_ref = cont_results[key]
            torch.testing.assert_close(lat_res, lat_ref, rtol=0, atol=0)
            for vr, vc in zip(vels_res, vels_ref, strict=True):
                torch.testing.assert_close(vr, vc, rtol=0, atol=0)
        dst_owner.close()
        self.assertEqual(kv_cache.manager.block_pool.get_num_free_blocks(), free_initial)

    def test_export_session_state_rejects_unsafe_and_eos_boundaries(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "reject-export")
        kv = owner.segmented("video")
        sess = make_session(recent_latents=4)
        packets = make_proxy_packets(3, eos_tail=True)

        # Before first clean commit.
        with self.assertRaisesRegex(RuntimeError, "before the first clean commit"):
            sess.export_session_state(kv)

        # Mid-window (after prepare, before commit).
        sess.append(packets[0], eos=False)
        (w0,) = sess.append(packets[1], eos=False)
        lat0 = sess.prepare(kv, w0)
        with self.assertRaisesRegex(RuntimeError, "before the active window completes clean commit"):
            sess.export_session_state(kv)
        for step in range(4):
            v = sess.predict(kv, w0, lat0, step)
            lat0 = euler_step(lat0, v, sess.sigmas[step], sess.sigmas[step + 1])
        sess.commit(kv, w0, lat0)

        # Non-EOS clean commit boundary succeeds.
        blob0 = sess.export_session_state(kv)
        self.assertEqual(blob0.commit_epoch, 1)

        # Active overlay or active commit rejected.
        (w1,) = sess.append(packets[2], eos=False)
        run_window(sess, kv, w1)
        kv.prepare_layer_views(2, 0)
        kv.begin_commit((2,))
        with self.assertRaisesRegex(RuntimeError, "KV commit is active"):
            sess.export_session_state(kv)
        kv.rollback()

        with kv.read_overlay(ReadOverlaySpec(drop=(kv.handles[0],))):
            with self.assertRaisesRegex(RuntimeError, "read overlay is active"):
                sess.export_session_state(kv)

        # Finished decoder snapshot rejected.
        finished_dec = snapshot_decode_state(DecodeState([None], [None], position=14, finished=True))
        with self.assertRaisesRegex(RuntimeError, "finished EOS decoder"):
            sess.export_session_state(kv, decoder_state=finished_dec)

        # EOS boundary explicitly rejected.
        (w_eos,) = sess.append(packets[3], eos=True)
        run_window(sess, kv, w_eos)
        with self.assertRaisesRegex(RuntimeError, "EOS boundary"):
            sess.export_session_state(kv)

        owner.close()

    def test_pipeline_export_restore_and_hook_metadata_wiring(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "pipe-spi")
        pipeline = object.__new__(invoker_pipeline.InvokerRenderPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.device = torch.device("cpu")
        pipeline._ar_state = owner
        pipeline._lifecycle_hook = None
        pipeline.tp_world_size = 4
        pipeline.tp_rank = 2
        pipeline.decoder_tp = True
        pipeline.assets = SimpleNamespace(proxy_resize=None)
        pipeline.proxy_encoder = lambda rgb, *, eos: torch.zeros(LATENT_C, 2 if eos else 5, LATENT_H, LATENT_W)

        hook = _RecordingHook()
        pipeline.set_lifecycle_hook(hook)
        self.assertIs(pipeline.lifecycle_hook, hook)

        causal = make_session(recent_latents=4, lifecycle_hook=pipeline.lifecycle_hook)
        session = invoker_pipeline._Session(
            causal=causal,
            decoder=DecodeState([torch.ones(1, 2, 2, 4)], [torch.full((1, 2, 2, 4), 2.0)], position=9),
            delivered=30,
            windows=deque(),
            tae_state=TAEStreamState(block_frames=4, memory=[torch.full((1, 2, 2, 2), 3.0)]),
        )
        pkt0 = ProxyPacket(
            input_seq=0,
            frame_start=0,
            capture_ms=tuple(float(i) for i in range(17)),
            eos=False,
            rgb=bytes(17 * 4 * 4 * 3),
            num_frames=17,
        )
        pkt1 = ProxyPacket(
            input_seq=1,
            frame_start=17,
            capture_ms=tuple(float(17 + i) for i in range(17)),
            eos=False,
            rgb=bytes(17 * 4 * 4 * 3),
            num_frames=17,
        )
        zeros_rgb: np.ndarray = np.zeros((17, 4, 4, 3), dtype=np.uint8)
        self.assertEqual(pipeline._append(session, zeros_rgb, eos=False, source_packet=pkt0), ())
        (w0,) = pipeline._append(session, zeros_rgb, eos=False, source_packet=pkt1)
        run_window(session.causal, pipeline._cache(), w0)

        proxy_events = [cast(ProxyPacketEncodedEvent, ev) for name, ev in hook.events if name == "proxy"]
        self.assertEqual(len(proxy_events), 2)
        self.assertIs(proxy_events[1].source_packet, pkt1)
        self.assertEqual(
            (proxy_events[1].input_seq, proxy_events[1].frame_start, proxy_events[1].frame_count), (1, 17, 17)
        )

        # Pending deferred history commit must block export.
        session.pending_history_commit = (w0, torch.zeros(LATENT_C, 9, LATENT_H, LATENT_W))
        with self.assertRaisesRegex(RuntimeError, "deferred history commit is pending"):
            pipeline.export_session_state(session)
        session.pending_history_commit = None
        session.proxy_prefix = zeros_rgb[:2]

        blob = pipeline.export_session_state(session, metadata={"epoch_tag": "boot"})
        self.assertEqual(blob.delivered_frames, 30)
        self.assertIsNotNone(blob.decoder_state)
        self.assertIsNotNone(blob.tae_state)
        self.assertEqual((blob.tp_world_size, blob.tp_rank, blob.decoder_tp), (4, 2, True))

        fresh_session = invoker_pipeline._Session(
            causal=make_session(recent_latents=4),
            decoder=DecodeState([None], [None], position=0),
            delivered=0,
        )
        for mismatch in (replace(blob, tp_world_size=2), replace(blob, tp_rank=0), replace(blob, decoder_tp=False)):
            with self.assertRaisesRegex(ValueError, "decoder TP mismatch"):
                pipeline.restore_session_state(fresh_session, mismatch)
            self.assertEqual(fresh_session.decoder.position, 0)
        pipeline.restore_session_state(fresh_session, blob)
        self.assertEqual(fresh_session.delivered, 30)
        self.assertEqual(fresh_session.decoder.position, 9)
        torch.testing.assert_close(fresh_session.decoder.keys[0], torch.ones(1, 2, 2, 4), rtol=0, atol=0)
        torch.testing.assert_close(fresh_session.decoder.values[0], torch.full((1, 2, 2, 4), 2.0), rtol=0, atol=0)
        assert fresh_session.tae_state is not None
        self.assertEqual(fresh_session.tae_state.block_frames, 4)
        torch.testing.assert_close(fresh_session.tae_state.memory[0], torch.full((1, 2, 2, 2), 3.0), rtol=0, atol=0)
        self.assertTrue(np.array_equal(fresh_session.proxy_prefix, session.proxy_prefix))
        self.assertIsNot(fresh_session.proxy_prefix, session.proxy_prefix)

        # EOS decoder blocks export.
        fresh_session.decoder.finished = True
        with self.assertRaisesRegex(RuntimeError, "EOS boundary"):
            pipeline.export_session_state(fresh_session)

        owner.close()

    def test_session_state_blob_serialization_and_restore_validation(self):
        kv_cache = make_segmented_cache()
        owner = make_kv_state(kv_cache, "serde")
        kv = owner.segmented("video")
        sess = make_session(recent_latents=4, seed=55)
        packets = make_proxy_packets(3)
        for pkt in packets:
            for window in sess.append(pkt, eos=False):
                run_window(sess, kv, window)

        blob = sess.export_session_state(kv, target_device="cpu", metadata={"tag": "disk-roundtrip"})
        buf = io.BytesIO()
        torch.save(blob, buf)
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        self.assertEqual(loaded.commit_epoch, blob.commit_epoch)
        self.assertEqual(loaded.metadata, {"tag": "disk-roundtrip"})

        # Reject EOS blob on restore.
        eos_blob = replace(loaded, planner_ended=True)
        with self.assertRaisesRegex(RuntimeError, "EOS boundary"):
            sess.restore_session_state(kv, eos_blob)

        # Reject incompatible session configuration on restore.
        wrong_recent = make_session(recent_latents=6, seed=55, world_seed=55)
        with self.assertRaisesRegex(ValueError, "recent_latents"):
            wrong_recent.restore_session_state(kv, loaded)

        # Restore into compatible session succeeds.
        dst = make_session(recent_latents=4, seed=1, world_seed=55)
        dst.restore_session_state(kv, loaded)
        self.assertEqual(dst.seed, 55)
        self.assertEqual(dst.committed_epoch, loaded.commit_epoch)
        owner.close()

    def test_partial_duck_typed_hook_and_mock_cache_compatibility(self):
        class _CommitOnlyHook:
            def __init__(self):
                self.epochs = []

            def on_clean_commit(self, event: CleanCommitEvent):
                self.epochs.append(event.commit_epoch)

        def forward(**kwargs):
            target_rows = kwargs["img_pos_for_infer_output_info"]["position_ids"]
            return torch.zeros(len(target_rows), TOKEN_DIM), None

        model = Mock(side_effect=forward)
        model.arch.audio_latents_dim = 1
        hook = _CommitOnlyHook()
        sess = make_session(model=model, recent_latents=4, lifecycle_hook=hook)
        cache = Mock()
        cache.begin_commit.side_effect = lambda lengths: tuple(SegmentHandle(n) for n in lengths)
        packets = make_proxy_packets(3)
        for pkt in packets:
            for window in sess.append(pkt, eos=False):
                latents = sess.prepare(cache, window)
                for step in range(4):
                    vel = sess.predict(cache, window, latents, step)
                    latents = euler_step(latents, vel, sess.sigmas[step], sess.sigmas[step + 1])
                sess.commit(cache, window, latents)
        self.assertEqual(hook.epochs, [1, 2])


if __name__ == "__main__":
    unittest.main()
