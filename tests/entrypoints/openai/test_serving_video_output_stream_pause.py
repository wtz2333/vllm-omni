# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import hashlib
import importlib.util
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import av
import numpy as np
from fastapi import WebSocketDisconnect

from vllm_omni.diffusion.models.interface import ProxyStreamSpec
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
                    self.enqueue(type="client.present_ack", last_frame_index=113, rgba_sha256="f" * 64)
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
        self.backend.publish.assert_awaited_once()
        self.engine.abort.assert_not_awaited()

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
        self.backend.stage.assert_awaited_once()
        self.backend.publish.assert_awaited_once()
        self.assertFalse(self.handler._pending)

    async def test_lost_ack(self):
        await self.check_reconnect("timeout")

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
