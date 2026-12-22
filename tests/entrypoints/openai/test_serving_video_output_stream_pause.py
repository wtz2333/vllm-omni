# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import hashlib
import importlib.util
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import av
import numpy as np
import torch
from fastapi import WebSocketDisconnect

from vllm_omni.diffusion.models.interface import ProxyStreamSpec
from vllm_omni.diffusion.models.invoker_render.codec import DecodeState
from vllm_omni.diffusion.models.invoker_render.interaction import ProxyQueue
from vllm_omni.diffusion.models.invoker_render.pipeline import InvokerRenderPipeline, _Session
from vllm_omni.diffusion.models.invoker_render.proxy import BOOTSTRAP_KEY, PROXY_MODALITY
from vllm_omni.diffusion.models.invoker_render.schedule import WindowPlanner
from vllm_omni.diffusion.worker.utils import StepRequestState, StepWait
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler

if importlib.util.find_spec("pytest"):
    import pytest

    pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


class Socket:
    def __init__(self, action="ack", reconnect=None):
        self.action = action
        self.messages = []
        self.media = bytearray()
        self.inbox = asyncio.Queue()
        if reconnect:
            self.enqueue(type="session.reconnect", **reconnect)
        else:
            self.enqueue(type="session.start", world_id="race", prompt="track")
            self.enqueue(
                type="session.proxy.append", input_seq=0, frame_start=0, num_frames=1, eos=False, capture_ms=[0]
            )

    def enqueue(self, **data):
        self.inbox.put_nowait(json.dumps(data))

    async def accept(self):
        pass

    async def receive_text(self):
        return await self.inbox.get()

    async def receive_bytes(self):
        return bytes(12)

    async def send_json(self, msg):
        self.messages.append(msg)
        if msg["type"] == "pause_drained_pending_ack" and self.action == "invalid":
            self.enqueue(type="client.present_ack", last_frame_index=114, rgba_sha256="0" * 64)
            self.enqueue(type="client.present_ack", last_frame_index=115, rgba_sha256="0" * 64)
            self.enqueue(type="client.present_ack", last_frame_index=114, rgba_sha256="bad")
        if msg["type"] == "pause_drained_pending_ack" and self.action == "ack":
            with av.open(io.BytesIO(self.media)) as stream:
                frames = list(stream.decode(video=0))
            self.enqueue(
                type="client.present_ack",
                last_frame_index=len(frames) - 1,
                rgba_sha256=hashlib.sha256(frames[-1].to_ndarray(format="rgba")).hexdigest(),
            )

    async def send_bytes(self, data):
        if not self.media and self.messages[0]["type"] == "video.start":
            if self.action == "stop":
                self.enqueue(type="session.stop")
            else:
                if self.action == "partial":
                    with av.open(io.BytesIO(data)) as stream:
                        pixels = list(stream.decode(video=0))[-1].to_ndarray(format="rgba")
                    self.enqueue(
                        type="client.present_ack", last_frame_index=113, rgba_sha256=hashlib.sha256(pixels).hexdigest()
                    )
                self.enqueue(type="session.pause", drain=True, ack_timeout_s=0.1)
        elif self.action == "disconnect":
            raise WebSocketDisconnect()
        self.media.extend(data)


class Handler(OmniStreamingVideoOutputHandler):
    async def _build_prompt_and_sampling_params(self, request):
        return {}, SimpleNamespace(), SimpleNamespace(fps=24)

    async def _iter_generation_outputs(self, prompt, gen_params, request_id, progress):
        metadata = dict(
            source_frame_start=0,
            source_frame_count=115,
            source_frames_consumed=1,
            model_commit_cursor=115,
            accepted_control_cursor=119,
            commit_epoch=6,
            pause_boundary=True,
        )
        yield SimpleNamespace(
            error=None,
            images=None,
            multimodal_output={"video": np.zeros((115, 16, 16, 3), dtype=np.uint8), "metadata": {"stream": metadata}},
        )
        await self._engine_client.aborted.wait()


class PauseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.backend = AsyncMock()
        self.backend.stage.return_value = "unpublished"
        aborted = asyncio.Event()
        self.engine = SimpleNamespace(aborted=aborted, abort=AsyncMock(side_effect=lambda *a, **kw: aborted.set()))
        self.handler = Handler(
            self.engine, proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"), pause_backend=self.backend
        )

    async def run_session(self, socket):
        await asyncio.wait_for(self.handler.handle_session(socket), timeout=5)
        self.assertFalse([m for m in socket.messages if m["type"] == "error"], socket.messages)

    async def test_paired_resume_pause_at_clean_boundary(self):
        await self._paired_resume(partial=False)

    async def test_paired_resume_rejects_pause_during_step_wait_then_drains(self):
        await self._paired_resume(partial=True)

    async def _paired_resume(self, *, partial):
        queue = ProxyQueue((16, 16), paired_packets=True)
        planner = WindowPlanner(paired_windows=True)
        planner.append()
        planner.append()
        planner.append(paired_packet=True)
        causal = Mock(planner=planner, committed_epoch=3, lifecycle_hook=None)
        session = _Session(
            causal,
            DecodeState([], [], position=12),
            delivered=39,
            restored_source_frames=39,
            paired_packets=True,
            proxy_spec=dict(width=16, height=16),
        )
        self.backend.restore_boundary = Mock(
            return_value=dict(generation=1, commit_epoch=3, client_presented_cursor=39, accepted_control_cursor=39)
        )
        self.backend.stage.return_value = dict(generation=2)
        handler = Handler(self.engine, proxy_spec=queue.spec, pause_backend=self.backend)
        inbox, rgb, interactions = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
        media = bytearray()
        ws = AsyncMock(scope={})
        ws.receive_text.side_effect = inbox.get
        ws.receive_bytes.side_effect = rgb.get
        ws.send_bytes.side_effect = media.extend

        def send(kind, **fields):
            inbox.put_nowait(json.dumps(dict(type=kind, **fields)))

        def append(seq, start, count):
            send(
                "session.proxy.append",
                input_seq=seq,
                frame_start=start,
                num_frames=count,
                eos=False,
                capture_ms=list(range(start, start + count)),
            )
            rgb.put_nowait(bytes(count * 16 * 16 * 3))

        rejection = "Append more proxy frames before pausing a partial paired packet"

        def receive(msg):
            if msg.get("message") == rejection:
                append(3, 39, 8)
            if msg.get("model_commit_cursor") == 81:
                # The remaining five frames of the accepted input must still drain.
                send("session.pause", drain=True)
            if msg["type"] == "pause_drained_pending_ack":
                with av.open(io.BytesIO(media)) as stream:
                    frames = list(stream.decode(video=0))
                send(
                    "client.present_ack",
                    last_frame_index=39 + len(frames) - 1,
                    rgba_sha256=hashlib.sha256(frames[-1].to_ndarray(format="rgba")).hexdigest(),
                )

        ws.send_json.side_effect = receive
        self.engine.submit_interaction_async = AsyncMock(
            side_effect=lambda _, interaction, **kw: interactions.put_nowait(
                interaction["event"]["multi_modal_data"][PROXY_MODALITY]
            )
        )

        # Keep the real re-packetization, window scheduling, StepWait and stream metadata.
        pipe = object.__new__(InvokerRenderPipeline)
        torch.nn.Module.__init__(pipe)
        pipe._decoder_stream = None
        pipe._cache = Mock()
        pipe.decoder = Mock()
        pipe.apply_interaction_at_chunk_boundary = Mock()
        pipe._append = lambda *args, **kw: planner.append(paired_packet=kw["paired_packet"])

        async def outputs(prompt, gen_params, request_id, progress):
            state = StepRequestState(
                request_id=request_id,
                sampling=SimpleNamespace(extra_args={"stream_request_id": request_id}),
                extra={"invoker_session": session, PROXY_MODALITY: queue},
                chunk_index=0,
            )
            for payload in prompt["multi_modal_data"][BOOTSTRAP_KEY]:
                queue.append(queue.packet(payload))
            pipe.prepare_next_chunk(state)
            while session.active is not None:
                count = pipe.peek_chunk_media(state).num_media_frames
                pipe.decoder.decode.return_value = np.zeros((count, 16, 16, 3), np.uint8)
                causal.committed_epoch += 1
                output = pipe.post_decode(state).output
                yield SimpleNamespace(
                    error=None,
                    images=None,
                    multimodal_output={
                        "video": output["payload"]["video"],
                        "metadata": output["metadata"],
                    },
                )
                if session.delivered == 81:
                    await progress.pause.requested.wait()
                pipe.prepare_next_chunk(state)
                if partial and session.delivered == 73:
                    append(2, 34, 5)
                    queue.append(queue.packet(await interactions.get()))
                    self.assertEqual(pipe.ar_diffusion_resume_step(state, "interaction"), StepWait())
                    send("session.pause", drain=True)
                    queue.append(queue.packet(await asyncio.wait_for(interactions.get(), 1)))
                    self.assertFalse(progress.pause.requested.is_set())
                    self.assertIsNone(pipe.ar_diffusion_resume_step(state, "interaction"))
            if not partial:
                send("session.pause", drain=True)
            await self.engine.aborted.wait()

        handler._iter_generation_outputs = outputs
        send("session.start", world_id="race", prompt="track", extra_params={"restore": True})
        append(0, 0, 17)
        append(1, 17, 17)
        await asyncio.wait_for(handler.handle_session(ws), 5)
        messages = [call.args[0] for call in ws.send_json.await_args_list]
        errors = [msg["message"] for msg in messages if msg["type"] == "error"]
        self.assertEqual(errors, [rejection] if partial else [])
        if partial:
            self.assertTrue(any(m.get("accepted_frames") == 39 and m["consumed_frames"] == 34 for m in messages))
        self.assertTrue(messages[-1]["paused"])
        self.assertEqual(messages[-1]["client_presented_cursor"], 86 if partial else 73)
        self.assertEqual(messages[-1]["accepted_control_cursor"], 86 if partial else 73)
        self.backend.stage.assert_awaited_once()
        self.backend.publish.assert_awaited_once()
        self.assertEqual(self.backend.publish.await_args.args[0]["generation"], 2)
        self.engine.abort.assert_not_awaited()

    async def test_drain_real_muxer_f114(self):
        ws = Socket()
        await self.run_session(ws)
        media, trailer = [m for m in ws.messages if m["type"] == "video.chunk_metadata"]
        self.assertEqual(media["encoder_submitted_cursor"], 115)
        self.assertEqual(media["encoder_flushed_cursor"], 114)
        self.assertEqual(trailer["kind"], "trailer")
        self.assertEqual(trailer["encoder_flushed_cursor"], 115)
        self.assertEqual(trailer["client_presented_cursor"], 0)
        self.assertEqual(ws.messages[-1]["client_presented_cursor"], 115)
        self.backend.start_controls.assert_awaited_once_with("race")
        self.backend.validate_controls.assert_awaited_once_with(
            "race", 1, frame_start=0, frame_sha256=hashlib.sha256(bytes(12)).hexdigest()
        )
        self.backend.commit_controls.assert_awaited_once_with(
            "race", 1, frame_start=0, frame_sha256=hashlib.sha256(bytes(12)).hexdigest()
        )
        self.backend.publish.assert_awaited_once()
        self.engine.abort.assert_not_awaited()

    async def test_rejected_proxy_retries_same_slot_before_control_commit(self):
        ws = Socket()
        header = json.loads(ws.inbox.get_nowait())
        append = json.loads(ws.inbox.get_nowait())
        ws.enqueue(**header)
        ws.enqueue(**dict(append, frame_start=1))
        ws.enqueue(**append)
        ws.enqueue(**append)
        self.backend.validate_controls.side_effect = [ValueError("Proxy history changed"), None]
        await asyncio.wait_for(self.handler.handle_session(ws), timeout=5)
        errors = [msg["message"] for msg in ws.messages if msg["type"] == "error"]
        self.assertEqual(errors, ["Proxy packet is out of sequence", "Proxy history changed"])
        self.assertEqual(self.backend.validate_controls.await_count, 2)
        self.backend.commit_controls.assert_awaited_once_with(
            "race", 1, frame_start=0, frame_sha256=hashlib.sha256(bytes(12)).hexdigest()
        )
        self.backend.publish.assert_awaited_once()

    async def check_reconnect(self, action):
        ws = Socket(action)
        await self.run_session(ws)
        self.backend.publish.assert_not_awaited()
        start = ws.messages[0]
        key = dict(world_id=start["world_id"], session_token=start["session_token"])
        wrong = Socket(reconnect={**key, "world_id": "other"})
        await self.handler.handle_session(wrong)
        self.assertEqual(wrong.messages[-1]["type"], "error")
        replay = Socket(reconnect=key)
        await self.run_session(replay)
        self.assertEqual(replay.messages[0]["client_presented_cursor"], 0)
        self.assertTrue(replay.messages[0]["worker_resident"])
        self.assertEqual(replay.messages[-1]["client_presented_cursor"], 115)
        self.backend.start_controls.assert_awaited_once_with("race")
        self.backend.stage.assert_awaited_once()
        self.backend.publish.assert_awaited_once()
        self.assertFalse(self.handler._pending)

    async def test_lost_ack(self):
        await self.check_reconnect("timeout")

    async def test_retry_same_ticket_after_publish_failure(self):
        self.backend.publish.side_effect = [OSError("directory switch failed"), None]
        ws = Socket()
        await self.handler.handle_session(ws)
        self.assertTrue(self.handler.is_draining("race"))
        self.assertEqual(ws.messages[-1]["type"], "error")
        replay = Socket("timeout", reconnect=dict(world_id="race", session_token=ws.messages[0]["session_token"]))
        await self.run_session(replay)
        self.assertTrue(replay.messages[-1]["paused"])
        self.backend.stage.assert_awaited_once()
        self.assertEqual(self.backend.publish.await_count, 2)
        self.assertEqual(*self.backend.publish.await_args_list)
        self.assertFalse(self.handler.is_draining("race"))

    async def test_skip_unconfirmed_fragments(self):
        ws = Socket("timeout")
        await self.run_session(ws)
        key = dict(world_id="race", session_token=ws.messages[0]["session_token"])
        for first in (1, 2):
            replay = Socket("invalid", reconnect=dict(key, first_chunk=first))
            await self.handler.handle_session(replay)
            self.assertEqual(replay.messages[-1]["type"], "error")
            self.assertFalse(replay.media)
            self.assertEqual(next(iter(self.handler._pending.values())).presented, 0)
            self.backend.publish.assert_not_awaited()
        await self.run_session(Socket(reconnect=key))
        self.backend.publish.assert_awaited_once()

    async def test_disconnect_in_trailer(self):
        await self.check_reconnect("disconnect")

    async def test_replay_only_unconfirmed_trailer_with_cached_prefix(self):
        ws = Socket("partial")
        await self.run_session(ws)
        self.backend.publish.assert_not_awaited()
        self.assertTrue(ws.messages[-1]["ack_timeout"])
        self.assertEqual(ws.messages[-1]["client_presented_cursor"], 114)
        replay = Socket(reconnect=dict(world_id="race", session_token=ws.messages[0]["session_token"], first_chunk=1))
        prefix = next(m["byte_length"] for m in ws.messages if m.get("kind") == "media")
        replay.media.extend(ws.media[:prefix])
        await self.run_session(replay)
        self.assertEqual([m["kind"] for m in replay.messages if "kind" in m], ["trailer"])
        self.backend.publish.assert_awaited_once()

    async def test_invalid_ack_does_not_publish(self):
        ws = Socket("invalid")
        await asyncio.wait_for(self.handler.handle_session(ws), 5)
        self.assertTrue(any(m["type"] == "error" for m in ws.messages))
        self.assertEqual(ws.messages[-1]["client_presented_cursor"], 0)
        self.backend.publish.assert_not_awaited()

    async def test_stop_is_immediate(self):
        ws = Socket("stop")
        await self.run_session(ws)
        self.engine.abort.assert_awaited()
        self.backend.stage.assert_not_awaited()
        self.assertTrue(ws.messages[-1]["stopped"])


if __name__ == "__main__":
    unittest.main()
