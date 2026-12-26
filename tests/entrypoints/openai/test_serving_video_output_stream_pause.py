# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import hashlib
import io
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import av
import numpy as np
import pytest
from fastapi import WebSocketDisconnect

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, _RpcTask
from vllm_omni.diffusion.interaction.proxy import ProxyStreamSpec
from vllm_omni.entrypoints.async_omni_base import AsyncOmniBase
from vllm_omni.entrypoints.client_request_state import ClientRequestState
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler, _PauseSession
from vllm_omni.entrypoints.openai.video.proxy_ingress import ProxyIngress

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


class Socket:
    def __init__(self, action="ack", reconnect=None, *, proxy=True):
        self.action = action
        self.messages = []
        self.media = bytearray()
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        if reconnect:
            self.enqueue(type="session.reconnect", **reconnect)
        else:
            self.enqueue(type="session.start", world_id="race", prompt="track")
            if proxy:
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
        if msg["type"] == "pause_drained_pending_ack" and self.action == "stop_after_drain":
            self.enqueue(type="session.stop")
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

    async def test_stop_after_drain_waits_for_abort(self):
        finished = asyncio.Event()

        async def abort(request_id, *, timeout):
            await asyncio.sleep(0.02)
            finished.set()

        self.engine.abort.side_effect = abort
        ws = Socket("stop_after_drain")
        await self.run_session(ws)
        self.assertTrue(finished.is_set())
        self.engine.abort.assert_awaited_once()
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.backend.publish.assert_not_awaited()
        self.assertTrue(ws.messages[-1]["stopped"])

    async def test_stop_while_sending_trailer_waits_for_abort_and_discards(self):
        started, finished = asyncio.Event(), asyncio.Event()

        async def abort(request_id, *, timeout):
            started.set()
            await asyncio.sleep(0.02)
            finished.set()

        class StopOnTrailer(Socket):
            async def send_bytes(self, data):
                await super().send_bytes(data)
                if self.messages[-1].get("kind") == "trailer":
                    self.enqueue(type="session.stop")
                    await started.wait()

        self.engine.abort.side_effect = abort
        ws = StopOnTrailer("timeout")
        await self.run_session(ws)
        self.assertTrue(finished.is_set())
        self.engine.abort.assert_awaited_once()
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.backend.publish.assert_not_awaited()
        self.assertFalse(self.handler.is_draining("race"))
        self.assertTrue(ws.messages[-1]["stopped"])

    async def test_failed_abort_after_drain_is_not_reported_as_stopped(self):
        self.engine.abort.side_effect = RuntimeError("abort failed")
        ws = Socket("stop_after_drain")
        await asyncio.wait_for(self.handler.handle_session(ws), timeout=5)
        self.assertEqual(ws.messages[-1]["type"], "error")
        self.assertIn("abort failed", ws.messages[-1]["message"])
        self.engine.abort.assert_awaited_once()
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.backend.publish.assert_not_awaited()
        self.assertFalse(self.handler.is_draining("race"))

    async def test_failed_control_commit_never_releases_bootstrap(self):
        self.backend.commit_controls.side_effect = RuntimeError("commit failed")
        ws = Socket()
        self.handler._stall_timeout = 0.5
        await asyncio.wait_for(self.handler.handle_session(ws), timeout=2)
        self.assertTrue(any(m["type"] == "error" and "commit failed" in m["message"] for m in ws.messages))
        self.assertFalse(ws.media)
        self.backend.stage.assert_not_awaited()
        self.engine.abort.assert_awaited()
        self.assertFalse(self.handler._active)

    async def test_pause_stages_before_consuming_another_ready_chunk(self):
        pause = _PauseSession(self.backend, "world", "request")
        pause.requested.set()
        advanced = []

        async def chunks():
            yield 1
            advanced.append(2)
            yield 2

        received = []
        async for chunk in self.handler._until_pause(chunks(), pause, None):
            received.append(chunk)
            pause.committed = chunk
            pause.boundary = {"pause_boundary": True, "commit_epoch": chunk}
        self.assertEqual(received, [1])
        self.assertFalse(advanced)
        self.backend.stage.assert_awaited_once()
        self.assertEqual(self.backend.stage.await_args.args[2]["commit_epoch"], 1)

    async def test_partial_input_is_not_a_clean_checkpoint(self):
        pause = _PauseSession(self.backend, "world", "request")
        pause.requested.set()
        pause.committed = 1
        pause.boundary = {"pause_boundary": True}
        proxy = ProxyIngress(ProxyStreamSpec(2, 2, 24, 1, 1, 4, 1, "proxy", "boot", (2, 3)))
        proxy.sequence.accepted = 2
        self.assertTrue(pause.needs_proxy_input(proxy))
        self.assertFalse(await pause.stage_if_ready(proxy))
        proxy.sequence.consume(2)
        pause.boundary["proxy_packet_incomplete"] = True
        with self.assertRaisesRegex(ValueError, "inside a paired proxy packet"):
            await pause.stage_if_ready(proxy)
        self.backend.stage.assert_not_awaited()
        proxy.sequence.accepted = 3
        proxy.sequence.consume(3)
        pause.boundary["proxy_packet_incomplete"] = False
        self.assertFalse(pause.needs_proxy_input(proxy))
        self.assertTrue(await pause.stage_if_ready(proxy))
        self.backend.stage.assert_awaited_once()

    async def test_incomplete_drain_discards_ticket_and_aborts(self):
        ws = Socket()
        with unittest.mock.patch(
            "vllm_omni.entrypoints.openai.serving_video_output_stream._rgba_digests", return_value=[]
        ):
            await asyncio.wait_for(self.handler.handle_session(ws), timeout=5)
        self.assertIn("Incomplete checkpoint", ws.messages[-1]["message"])
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.backend.publish.assert_not_awaited()
        self.engine.abort.assert_awaited_once()
        self.assertFalse(self.handler.is_draining("race"))

    async def test_drain_without_proxy_and_stop_after_reconnect(self):
        self.handler = Handler(self.engine, pause_backend=self.backend)
        ws = Socket("timeout", proxy=False)
        await self.run_session(ws)
        start = ws.messages[0]
        self.assertEqual(ws.messages[-1]["encoder_flushed_cursor"], 115)
        self.assertEqual(ws.messages[-1]["client_presented_cursor"], 0)
        replay = Socket("stop", reconnect=dict(world_id=start["world_id"], session_token=start["session_token"]))
        replay.enqueue(type="session.stop")
        await self.run_session(replay)
        self.engine.abort.assert_awaited_once()
        self.assertEqual(self.engine.abort.await_args.args, (start["request_id"],))
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.backend.publish.assert_not_awaited()
        self.assertFalse(self.handler.is_draining(start["world_id"]))
        self.assertTrue(replay.messages[-1]["stopped"])

    async def test_abort_receipt_survives_request_removal(self):
        for error in (None, RuntimeError("abort failed"), TimeoutError()):
            state = ClientRequestState("internal")
            states = {"internal": state}

            async def abort(ids, *, timeout):
                states.pop(ids[0])
                if error is not None:
                    raise error

            client = SimpleNamespace(request_states=states, _abort=abort, _settle_pending_submits=AsyncMock())
            await AsyncOmniBase._abort_internal_requests(client, "internal", timeout=1.0)
            self.assertFalse(states)
            if error is None:
                self.assertIsNone(state.abort_error)
            else:
                self.assertIn("timed out" if isinstance(error, TimeoutError) else "abort failed", state.abort_error)

    def test_release_rpc_drains_pending_aborts_before_reporting(self):
        running = {"internal"}
        scheduler = SimpleNamespace(
            _running=running, _waiting=set(), _kv_draining_requests={}, get_request_state=lambda rid: None
        )
        engine = SimpleNamespace(scheduler=scheduler, _cv=threading.Condition(), _process_aborts_queue=Mock())
        for released in (False, True):
            if released:
                engine._process_aborts_queue.side_effect = running.clear
            task = _RpcTask("check_request_released", ("internal",), {}, None, None)
            DiffusionEngine._run_rpc_task(engine, task)
            self.assertEqual(task.future.result(), {"request_id": "internal", "released": released})
        scheduler._kv_draining_requests["internal"] = object()
        task = _RpcTask("check_request_released", ("internal",), {}, None, None)
        DiffusionEngine._run_rpc_task(engine, task)
        self.assertFalse(task.future.result()["released"])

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
