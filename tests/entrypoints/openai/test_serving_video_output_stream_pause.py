# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import hashlib
import io
import json
import threading
import time
import unittest
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import av
import numpy as np
import pytest
import zmq
from fastapi import WebSocketDisconnect
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion import stage_diffusion_client as stage_diffusion_client_mod
from vllm_omni.diffusion.cancellation import RequestCancellationRegistry
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.diffusion_engine import (
    DiffusionEngine,
    DiffusionExecutionMode,
    _RpcTask,
    _StreamingPlayback,
)
from vllm_omni.diffusion.interaction.proxy import ProxyStreamSpec
from vllm_omni.diffusion.request_streaming import RequestStreamState
from vllm_omni.diffusion.sched.interface import DiffusionRequestStatus
from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
from vllm_omni.engine.membership_controller import MembershipController
from vllm_omni.engine.messages import CollectiveRPCRequestMessage, OutputMessage
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.async_omni_base import AsyncOmniBase
from vllm_omni.entrypoints.client_request_state import ClientRequestState
from vllm_omni.entrypoints.openai.protocol.videos import VideoParams
from vllm_omni.entrypoints.openai.serving_video import _verify_request_released, abort_video_request
from vllm_omni.entrypoints.openai.serving_video_output_stream import (
    OmniStreamingVideoOutputHandler,
    _PauseSession,
    _rgba_digests,
)
from vllm_omni.entrypoints.openai.video.proxy_ingress import ProxyIngress
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


@dataclass
class _StubOdConfig:
    model_class_name: str | None = None


@dataclass
class _StubStageConfig:
    stage_type: str = "diffusion"
    final_output: bool = True
    final_output_type: str = "video"
    od_config: _StubOdConfig = field(default_factory=_StubOdConfig)


@dataclass
class _StubCounter:
    value: int = 0


@dataclass
class _StubEngine:
    aborted: asyncio.Event
    abort: AsyncMock
    fence_pause: AsyncMock | None = None
    unfence_pause: AsyncMock | None = None
    complete_pause_detach: Mock | None = None


@dataclass
class _StubAbortClient:
    request_states: dict[str, ClientRequestState]
    _abort: Callable[..., Any]
    _settle_pending_submits: AsyncMock


@dataclass
class _StubReleaseClient:
    request_states: dict[str, ClientRequestState]
    abort: AsyncMock
    collective_rpc: AsyncMock
    stage_configs: list[_StubStageConfig] | None = None


@dataclass
class _StubScheduler:
    _running: set[str]
    _waiting: set[str] = field(default_factory=set)
    _kv_draining_requests: dict[str, object] = field(default_factory=dict)
    finish_requests: Mock = field(default_factory=Mock)

    def get_request_state(self, rid: str) -> None:
        return None


@dataclass
class _StubExecutor:
    collective_rpc: Mock = field(default_factory=Mock)


@dataclass
class _StubPreLoopEngine:
    scheduler: _StubScheduler
    _cv: threading.Condition
    _process_aborts_queue: Mock
    _loop_started: bool = False
    _closed: bool = False
    _fenced_pause_requests: set[str] | None = None
    _pending_boundary_fences: set[str] | None = None
    executor: _StubExecutor = field(default_factory=_StubExecutor)

    def _clear_pause_fences_locked(self, request_id: str) -> None:
        DiffusionEngine._clear_pause_fences_locked(self, request_id)  # type: ignore[arg-type]

    def _run_pause_barrier(self, timeout: float | None) -> None:
        self.executor.collective_rpc("synchronize_device", timeout=timeout)

    def _run_fence_pause(
        self,
        request_id: str,
        commit_epoch: int | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return DiffusionEngine._run_fence_pause(
            self,  # type: ignore[arg-type]
            request_id,
            commit_epoch=commit_epoch,
            timeout=timeout,
        )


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
        return {}, OmniDiffusionSamplingParams(fps=24, frame_rate=24), VideoParams(fps=24)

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
        yield OmniRequestOutput.from_diffusion(
            request_id=request_id,
            images=None,
            multimodal_output={"video": np.zeros((115, 16, 16, 3), dtype=np.uint8), "metadata": {"stream": metadata}},
            finished=False,
        )
        await self._engine_client.aborted.wait()


class PauseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.backend = AsyncMock()
        self.backend.stage.return_value = "unpublished"
        aborted = asyncio.Event()
        self.engine = _StubEngine(aborted=aborted, abort=AsyncMock(side_effect=lambda *a, **kw: aborted.set()))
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
        assert self.engine.abort.await_args is not None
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

            client = _StubAbortClient(request_states=states, _abort=abort, _settle_pending_submits=AsyncMock())
            await AsyncOmniBase._abort_internal_requests(client, "internal", timeout=1.0)
            self.assertFalse(states)
            if error is None:
                self.assertIsNone(state.abort_error)
            else:
                self.assertIn("timed out" if isinstance(error, TimeoutError) else "abort failed", state.abort_error)

    def test_release_rpc_drains_pending_aborts_before_reporting(self):
        running = {"internal"}
        scheduler = _StubScheduler(_running=running)
        engine = _StubPreLoopEngine(
            scheduler=scheduler,
            _cv=threading.Condition(),
            _process_aborts_queue=Mock(),
            executor=_StubExecutor(collective_rpc=Mock(return_value=[True])),
        )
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

    async def test_unrequested_disconnect_in_send_aborts_immediately(self):
        class DropInMedia(Socket):
            async def send_bytes(self, data):
                raise WebSocketDisconnect()

        ws = DropInMedia(proxy=False)
        self.handler = Handler(self.engine, pause_backend=self.backend)
        await asyncio.wait_for(self.handler.handle_session(ws), timeout=5)
        self.engine.abort.assert_awaited()
        self.backend.stage.assert_not_awaited()
        self.assertFalse(self.handler._pending)
        self.assertFalse(self.handler.is_draining("race"))

    async def test_unrequested_disconnect_in_control_loop_aborts_immediately(self):
        class DropControlSocket(Socket):
            async def receive_text(self):
                if self.inbox.empty():
                    raise WebSocketDisconnect()
                return await super().receive_text()

        class WaitAbortHandler(Handler):
            async def _iter_generation_outputs(self, prompt, gen_params, request_id, progress):
                await self._engine_client.aborted.wait()
                if False:
                    yield None

        handler = WaitAbortHandler(
            self.engine, proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"), pause_backend=self.backend
        )
        ws = DropControlSocket()
        await asyncio.wait_for(handler.handle_session(ws), timeout=5)
        self.engine.abort.assert_awaited()
        self.backend.stage.assert_not_awaited()
        self.assertFalse(handler._pending)

    async def test_unrequested_disconnect_in_control_response_loop_aborts_immediately(self):
        class DropCreditSocket(Socket):
            async def send_json(self, msg):
                if msg.get("type") == "session.proxy.credit":
                    raise WebSocketDisconnect()
                await super().send_json(msg)

        class WaitAbortHandler(Handler):
            async def _iter_generation_outputs(self, prompt, gen_params, request_id, progress):
                await self._engine_client.aborted.wait()
                if False:
                    yield None

        handler = WaitAbortHandler(
            self.engine, proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"), pause_backend=self.backend
        )
        ws = DropCreditSocket()
        await asyncio.wait_for(handler.handle_session(ws), timeout=5)
        self.engine.abort.assert_awaited()
        self.backend.stage.assert_not_awaited()
        self.assertFalse(handler._pending)

    async def test_restore_initializes_sent_to_presented_and_cursors_report_sent(self):
        self.backend.restore_boundary = Mock(
            return_value={
                "generation": 1,
                "commit_epoch": 6,
                "client_presented_cursor": 39,
                "accepted_control_cursor": 40,
            }
        )

        class RestoredHandler(Handler):
            async def _iter_generation_outputs(self, prompt, gen_params, request_id, progress):
                metadata = dict(
                    source_frame_start=39,
                    source_frame_count=115,
                    source_frames_consumed=1,
                    model_commit_cursor=154,
                    accepted_control_cursor=40,
                    commit_epoch=7,
                    pause_boundary=True,
                )
                yield OmniRequestOutput.from_diffusion(
                    request_id=request_id,
                    images=None,
                    multimodal_output={
                        "video": np.zeros((115, 16, 16, 3), dtype=np.uint8),
                        "metadata": {"stream": metadata},
                    },
                    finished=False,
                )
                await self._engine_client.aborted.wait()

        class RestoredSocket(Socket):
            async def send_json(self, msg):
                self.messages.append(msg)
                if msg["type"] == "pause_drained_pending_ack":
                    with av.open(io.BytesIO(self.media)) as stream:
                        frames = list(stream.decode(video=0))
                    self.enqueue(
                        type="client.present_ack",
                        last_frame_index=39 + len(frames) - 1,
                        rgba_sha256=hashlib.sha256(frames[-1].to_ndarray(format="rgba")).hexdigest(),
                    )

        handler = RestoredHandler(self.engine, pause_backend=self.backend)
        ws = RestoredSocket(proxy=False)
        ws.inbox.get_nowait()
        ws.enqueue(
            type="session.start",
            world_id="race",
            prompt="track",
            extra_params={"restore": True, "generation": 1, "commit_epoch": 6},
        )
        await asyncio.wait_for(handler.handle_session(ws), timeout=5)
        self.assertFalse([m for m in ws.messages if m["type"] == "error"], ws.messages)
        self.assertEqual(ws.messages[0]["client_presented_cursor"], 39)
        self.assertEqual(ws.messages[0]["client_sent_cursor"], 39)
        self.assertEqual(ws.messages[-1]["client_sent_cursor"], 154)
        self.assertEqual(ws.messages[-1]["client_presented_cursor"], 154)
        self.backend.publish.assert_awaited_once()

    async def test_replay_sent_cursor_never_moves_backwards_below_presented(self):
        self.backend.publish.side_effect = [OSError("publish failed"), None]
        ws = Socket()
        await self.handler.handle_session(ws)
        pause = next(iter(self.handler._pending.values()))
        self.assertEqual(pause.presented, 115)

        seen_sent_cursors = []

        class InspectReplaySocket(Socket):
            async def send_bytes(self, data):
                seen_sent_cursors.append(pause.sent)
                await super().send_bytes(data)

        replay = InspectReplaySocket(
            reconnect=dict(world_id="race", session_token=ws.messages[0]["session_token"], first_chunk=0)
        )
        await self.run_session(replay)
        self.assertEqual(replay.messages[0]["client_sent_cursor"], 115)
        self.assertEqual(replay.messages[0]["client_presented_cursor"], 115)
        self.assertTrue(all(cursor == 115 for cursor in seen_sent_cursors), seen_sent_cursors)
        self.assertEqual(pause.sent, 115)

    async def test_replay_concurrent_stop_preempts_stalled_send(self):
        ws = Socket("timeout")
        await self.run_session(ws)
        key = dict(world_id="race", session_token=ws.messages[0]["session_token"])
        pause = next(iter(self.handler._pending.values()))
        pause.timeout = 1.0

        class StalledReplaySocket(Socket):
            async def send_bytes(self, data):
                self.enqueue(type="session.stop")
                await asyncio.Future()

        replay = StalledReplaySocket(reconnect=key)
        await asyncio.wait_for(self.handler.handle_session(replay), timeout=2)
        self.engine.abort.assert_awaited_once()
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.assertTrue(replay.messages[-1]["stopped"])
        self.assertFalse(self.handler._pending)

    async def test_stage_receives_complete_rgba_including_trailer_and_prunes_acked_rgba(self):
        staged_rgba = {}

        async def stage(world_id, request_id, boundary):
            staged_rgba.update(boundary["rgba_by_frame"])
            return "unpublished"

        self.backend.stage.side_effect = stage
        ws = Socket()
        await self.run_session(ws)
        self.assertEqual(set(staged_rgba.keys()), set(range(115)))
        full_digests = _rgba_digests([(dict(), bytes(ws.media))], 0)
        self.assertEqual(len(full_digests), 115)
        for idx, digest in enumerate(full_digests):
            self.assertEqual(staged_rgba[idx], digest)
        receipt = self.backend.publish.await_args.args[1]
        self.assertEqual(receipt["rgba_sha256"], full_digests[-1])

        # Verify pause.rgba prunes entries below presented - 1 after acknowledge.
        pause = _PauseSession(self.backend, "race", "req")
        pause.rgba = {i: digest for i, digest in enumerate(full_digests)}
        pause.submitted = pause.committed = pause.flushed = pause.sent = 115
        pause.acknowledge({"last_frame_index": 114, "rgba_sha256": full_digests[114]})
        self.assertEqual(set(pause.rgba.keys()), {114})

    async def test_pause_detach_keeps_async_omni_resident_until_stop_and_discard_failure_still_aborts(self):
        aborted_requests = []
        stage_configs = [_StubStageConfig()]

        class FakeEngine:
            def __init__(self):
                self.stage_configs = stage_configs
                self.stage_vllm_configs = [None]
                self.num_stages = 1
                self.stage_clients = [_StubStageConfig()]
                self._running_counter = _StubCounter()
                self._engines_waiting_counter = _StubCounter()
                self.queues: dict[str, asyncio.Queue] = {}
                self.active_requests: set[str] = set()

            def is_alive(self):
                return True

            def get_stage_metadata(self, stage_id):
                return _StubStageConfig()

            async def add_request_async(self, *, request_id, **kwargs):
                self.active_requests.add(request_id)
                q = self.queues[request_id] = asyncio.Queue()
                metadata = dict(
                    source_frame_start=0,
                    source_frame_count=115,
                    source_frames_consumed=1,
                    model_commit_cursor=115,
                    accepted_control_cursor=119,
                    commit_epoch=6,
                    pause_boundary=True,
                )
                out = OmniRequestOutput.from_diffusion(
                    request_id=request_id,
                    images=None,
                    multimodal_output={
                        "video": np.zeros((115, 16, 16, 3), dtype=np.uint8),
                        "metadata": {"stream": metadata},
                    },
                    finished=False,
                )
                await q.put(
                    OutputMessage(
                        request_id=request_id,
                        stage_id=0,
                        replica_id=0,
                        engine_outputs=out,
                        metrics=None,
                        finished=False,
                    )
                )

            async def abort_async(self, request_ids, *, timeout=None):
                aborted_requests.extend(request_ids)
                for req_id in request_ids:
                    self.active_requests.discard(req_id)
                return []

            async def collective_rpc_async(self, *, method, timeout=None, args=(), kwargs=None, stage_ids=None):
                if method == "check_request_released":
                    req_id = args[0] if args else (kwargs or {})["request_id"]
                    return [{"request_id": req_id, "released": req_id not in self.active_requests}]
                if method == "fence_pause":
                    commit_epoch = args[1] if len(args) >= 2 else (kwargs or {}).get("commit_epoch")
                    return [{"fenced": True, "commit_epoch": commit_epoch}]
                return [None]

        omni = object.__new__(AsyncOmni)
        omni.engine = FakeEngine()
        omni.request_states = {}
        omni.input_processor = None
        omni.io_processor = None
        omni.log_stats = False
        omni.enable_execution_summary = False
        omni.output_modalities = ["video"]
        omni._stage_meta_list = stage_configs
        omni.default_sampling_params_list = [OmniDiffusionSamplingParams(fps=24, frame_rate=24)]
        omni._pause_cond = asyncio.Condition()
        omni._paused = False
        omni._admitting = 0
        omni._pending_submits = {}
        omni._sleeping_tags = set()
        omni._pending_level2_sleeps = set()
        omni._frontend_shutting_down = False
        omni._output_loop = None
        omni._output_loop_lock = threading.Lock()
        omni.final_output_task = None
        omni._interaction_reservations = {}
        omni._idle_timeout_s = None
        omni._idle_error = None
        omni._idle_closed = False
        omni._idle_timer = None
        omni._idle_transition = None
        omni.prom_metrics = None
        omni._check_frontend_admission = lambda: None
        omni._check_weight_readiness = lambda: None
        omni._get_pd_separation_pair = lambda: None
        omni.resolve_sampling_params_list = (
            lambda sp, allow_delta_coercion=True: sp if sp is not None else omni.default_sampling_params_list
        )
        omni._compute_final_stage_id = lambda m: 0
        omni._compute_final_output_stage_ids = lambda m: [0]
        omni._final_output_handler = lambda: None
        omni._arm_idle_sleep = lambda: None

        async def _process_results(req_id, *args):
            q = omni.engine.queues[req_id]
            while True:
                msg = await q.get()
                if msg.finished:
                    break
                msg.engine_outputs.request_id = omni.request_states[req_id].external_request_id
                yield msg.engine_outputs

        omni._process_orchestrator_results = _process_results

        class RealAsyncOmniHandler(OmniStreamingVideoOutputHandler):
            async def _build_prompt_and_sampling_params(self, request):
                return {}, OmniDiffusionSamplingParams(fps=24, frame_rate=24), VideoParams(fps=24)

        handler = RealAsyncOmniHandler(
            omni,
            stage_configs=stage_configs,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
        )
        ws = Socket("timeout")
        await asyncio.wait_for(handler.handle_session(ws), timeout=5)
        self.assertFalse(aborted_requests)
        self.assertEqual(len(omni.request_states), 1)
        state = next(iter(omni.request_states.values()))
        self.assertTrue(state.pause_detached)

        # First stop attempt fails in discard(): abort still runs, _pending retains entry, stopped=True is NOT sent.
        self.backend.discard.side_effect = [RuntimeError("discard failed"), None]
        key = dict(world_id="race", session_token=ws.messages[0]["session_token"])
        replay1 = Socket("stop", reconnect=key)
        replay1.enqueue(type="session.stop")
        await asyncio.wait_for(handler.handle_session(replay1), timeout=5)
        self.assertEqual(aborted_requests, [state.request_id])
        self.assertFalse(omni.request_states)
        self.assertEqual(replay1.messages[-1]["type"], "error")
        self.assertIn("discard failed", replay1.messages[-1]["message"])
        self.assertTrue(handler._pending)

        # Stopped pause cannot be hijacked via session.reconnect; TTL reap finishes discard and clears _pending.
        replay2 = Socket("stop", reconnect=key)
        await asyncio.wait_for(handler.handle_session(replay2), timeout=5)
        self.assertEqual(replay2.messages[-1]["type"], "error")
        self.assertTrue(handler._pending)
        pause = next(iter(handler._pending.values()))
        pause.detached_at = time.monotonic() - handler._pause_ttl_s - 1.0
        await handler._reap_expired_pauses()
        self.assertEqual(self.backend.discard.await_count, 2)
        self.assertFalse(handler._pending)

    async def test_reap_expired_pauses_aborts_and_discards(self):
        handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=0.05,
        )
        ws = Socket("timeout")
        await asyncio.wait_for(handler.handle_session(ws), timeout=5)
        self.assertEqual(len(handler._pending), 1)
        pause = next(iter(handler._pending.values()))
        await asyncio.sleep(0.06)
        await handler._reap_expired_pauses()
        self.engine.abort.assert_awaited_once_with(pause.request_id, timeout=unittest.mock.ANY)
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.assertFalse(handler._pending)
        self.assertIsNone(pause._detached_outputs)

    async def test_check_request_released_before_loop_started_and_abort_error_check(self):
        running = {"internal"}
        scheduler = _StubScheduler(_running=running)
        engine = _StubPreLoopEngine(
            scheduler=scheduler,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(side_effect=running.clear),
            executor=_StubExecutor(collective_rpc=Mock(return_value=[False])),
        )
        res_busy = DiffusionEngine.collective_rpc(engine, "check_request_released", args=("internal",))
        self.assertEqual(res_busy, {"request_id": "internal", "released": False})
        engine.executor.collective_rpc.assert_called_once_with(
            "check_request_released", timeout=None, args=("internal",)
        )

        engine.executor.collective_rpc = Mock(return_value=[True])
        res = DiffusionEngine.collective_rpc(engine, "check_request_released", args=("internal",))
        self.assertEqual(res, {"request_id": "internal", "released": True})

        engine.executor.collective_rpc = Mock(side_effect=AttributeError("no check_request_released"))
        res_stub = DiffusionEngine.collective_rpc(engine, "check_request_released", args=("internal",))
        self.assertEqual(res_stub, {"request_id": "internal", "released": False})

        state = ClientRequestState("internal", external_request_id="ext")
        state.abort_error = "Engine abort timed out"
        client = _StubReleaseClient(
            request_states={},
            abort=AsyncMock(),
            collective_rpc=AsyncMock(return_value=[{"request_id": "internal", "released": False}]),
        )
        with self.assertRaisesRegex(RuntimeError, "Engine abort timed out"):
            await abort_video_request(client, "ext", timeout=0.05, client_states=[state])

        client.collective_rpc.return_value = [{"request_id": "internal", "released": True}]
        await abort_video_request(client, "ext", timeout=0.2, client_states=[state])
        self.assertIsNone(state.abort_error)

    async def test_pause_fences_in_flight_next_output_before_staging(self):
        step2_started = asyncio.Event()
        step2_done = asyncio.Event()
        advanced_past_2 = []

        async def fence_pause(request_id, *, commit_epoch=None, timeout=None):
            step2_done.set()
            return {"fenced": True, "commit_epoch": commit_epoch}

        self.engine.fence_pause = AsyncMock(side_effect=fence_pause)
        pause = _PauseSession(self.backend, "world", "request")

        async def chunks():
            yield 1
            step2_started.set()
            await step2_done.wait()
            yield 2
            advanced_past_2.append(3)
            yield 3

        received = []

        async def trigger_pause():
            await step2_started.wait()
            pause.requested.set()

        trigger_task = asyncio.create_task(trigger_pause())
        try:
            async for chunk in self.handler._until_pause(chunks(), pause, None):
                received.append(chunk)
                pause.committed = chunk
                pause.boundary = {"pause_boundary": True, "commit_epoch": chunk}
        finally:
            await trigger_task

        self.assertEqual(received, [1, 2])
        self.assertFalse(advanced_past_2)
        self.engine.fence_pause.assert_awaited_once()
        self.backend.stage.assert_awaited_once()
        self.assertEqual(self.backend.stage.await_args.args[2]["commit_epoch"], 2)

    async def test_abort_always_verifies_worker_release_and_async_omni_retains_unreleased_state(self):
        state = ClientRequestState("internal", external_request_id="ext")
        state.abort_error = None
        states = {"internal": state}

        async def pop_without_error(ids, *, timeout=None):
            for req_id in ids if isinstance(ids, list) else [ids]:
                states.pop(req_id, None)

        client = _StubReleaseClient(
            request_states=states,
            abort=AsyncMock(side_effect=pop_without_error),
            collective_rpc=AsyncMock(return_value=[{"request_id": "internal", "released": False}]),
        )
        with self.assertRaisesRegex(RuntimeError, "Worker still holds aborted request internal"):
            await abort_video_request(client, "ext", timeout=0.05)
        self.assertGreaterEqual(client.collective_rpc.await_count, 1)

        # Polling succeeds once worker eventually reports released=True.
        client.request_states["internal"] = state
        client.collective_rpc = AsyncMock(
            side_effect=[
                [{"request_id": "internal", "released": False}],
                [{"request_id": "internal", "released": True}],
            ]
        )
        await abort_video_request(client, "ext", timeout=0.5)
        self.assertEqual(client.collective_rpc.await_count, 2)

        # AsyncOmni.abort retains pause_detached state when worker has not released yet.
        omni = object.__new__(AsyncOmni)
        detached_state = ClientRequestState("internal", external_request_id="ext")
        detached_state.pause_detached = True
        omni.request_states = {"internal": detached_state}
        omni.log_stats = False
        omni.engine = AsyncMock()
        omni.engine.stage_configs = [_StubStageConfig()]
        omni.engine.is_alive = Mock(return_value=True)
        omni.engine.abort_async = AsyncMock(return_value=[])
        omni._settle_pending_submits = AsyncMock()
        omni._record_request_failure_once = Mock()
        omni._cancel_input_pump = Mock()
        omni._enqueue_synthetic_abort = AsyncMock()
        omni.collective_rpc = AsyncMock(return_value=[{"request_id": "internal", "released": False}])
        omni._log_summary_and_cleanup = Mock(side_effect=lambda req_id, **kw: omni.request_states.pop(req_id, None))
        omni._arm_idle_sleep = Mock()

        with self.assertRaisesRegex(RuntimeError, "Worker still holds aborted request internal"):
            await AsyncOmni.abort(omni, "ext", timeout=0.05)
        self.assertIn("internal", omni.request_states)
        self.assertIsNotNone(detached_state.abort_error)

        omni.collective_rpc = AsyncMock(return_value=[{"request_id": "internal", "released": True}])
        await AsyncOmni.abort(omni, "ext", timeout=0.2)
        self.assertNotIn("internal", omni.request_states)
        self.assertIsNone(detached_state.abort_error)

    async def test_stage_diffusion_client_abort_raises_on_persistent_zmq_again(self):
        client = object.__new__(StageDiffusionClient)
        client._engine_dead = False
        client._zmq_lock = threading.RLock()
        client._encoder = Mock(encode=Mock(return_value=b"payload"))
        client._request_socket = Mock()
        client._request_socket.send.side_effect = zmq.Again()
        client._proc_manager = Mock()
        client._proc_manager.proc.is_alive.return_value = True

        with patch.object(stage_diffusion_client_mod, "_ABORT_SEND_TIMEOUT_S", 0.02):
            with self.assertRaisesRegex(TimeoutError, "Timed out sending abort"):
                await client.abort_requests_async(["req-busy"])
        self.assertGreater(client._request_socket.send.call_count, 1)

    async def test_reconnect_replay_reports_sent_cursor_and_stop_preempts_publish(self):
        ws = Socket("timeout")
        await self.run_session(ws)
        key = dict(world_id="race", session_token=ws.messages[0]["session_token"])
        replay = Socket("stop_after_drain", reconnect=key)
        await self.run_session(replay)
        drained_msgs = [m for m in replay.messages if m["type"] == "pause_drained_pending_ack"]
        self.assertEqual(len(drained_msgs), 1)
        self.assertEqual(drained_msgs[0]["client_sent_cursor"], 115)
        self.assertEqual(drained_msgs[0]["client_presented_cursor"], 0)
        self.backend.publish.assert_not_awaited()
        self.assertTrue(replay.messages[-1]["stopped"])

        # When presented == committed already on reconnect, session.stop still preempts publish.
        self.engine.aborted.clear()
        self.backend.publish.reset_mock()
        self.backend.discard.reset_mock()
        self.engine.abort.reset_mock()
        self.backend.publish.side_effect = [OSError("transient failure"), None]
        ws2 = Socket()
        await self.handler.handle_session(ws2)
        key2 = dict(world_id="race", session_token=ws2.messages[0]["session_token"])
        pause2 = self.handler._pending[(key2["world_id"], key2["session_token"])]
        self.assertEqual(pause2.presented, pause2.committed)
        stop_replay = Socket("timeout", reconnect=key2)
        stop_replay.enqueue(type="session.stop")
        await self.run_session(stop_replay)
        self.assertEqual(self.backend.publish.await_count, 1)
        self.backend.discard.assert_awaited_once_with("unpublished")
        self.engine.abort.assert_awaited_once()
        self.assertTrue(stop_replay.messages[-1]["stopped"])
        self.assertFalse(self.handler._pending)

    async def test_stop_event_unblocks_until_pause_and_non_pause_abort_failure_surfaces(self):
        stop_event = asyncio.Event()
        gate = asyncio.Event()
        pause = _PauseSession(self.backend, "world", "request")

        async def never_yields():
            await gate.wait()
            yield 1

        async def set_stop():
            await asyncio.sleep(0.01)
            stop_event.set()

        async def collect():
            return [c async for c in self.handler._until_pause(never_yields(), pause, None, stop_event=stop_event)]

        stopper = asyncio.create_task(set_stop())
        try:
            received = await asyncio.wait_for(collect(), timeout=1.0)
        finally:
            await stopper
        self.assertEqual(received, [])

        # Non-pause session: abort failure must surface error rather than session.done(stopped=True).
        failing_abort = AsyncMock(side_effect=RuntimeError("worker stuck"))
        failing_engine = _StubEngine(aborted=asyncio.Event(), abort=failing_abort)
        non_pause_handler = Handler(failing_engine)
        ws = Socket("stop", proxy=False)
        await asyncio.wait_for(non_pause_handler.handle_session(ws), timeout=5)
        self.assertEqual(ws.messages[-1]["type"], "error")
        self.assertIn("worker stuck", ws.messages[-1]["message"])
        self.assertFalse(any(m.get("type") == "session.done" and m.get("stopped") for m in ws.messages))

    async def test_pause_waits_for_first_boundary_before_fencing_and_prunes_stale_fences(self):
        # Case A: pause.requested before chunk 0 must not call fence_pause until chunk 0 arrives.
        chunk0_started = asyncio.Event()
        chunk0_release = asyncio.Event()
        fence_calls: list[int] = []

        async def fence_pause(request_id, *, commit_epoch=None, timeout=None):
            fence_calls.append(pause.committed)
            return {"fenced": True, "commit_epoch": commit_epoch}

        self.engine.fence_pause = AsyncMock(side_effect=fence_pause)
        pause = _PauseSession(self.backend, "world", "request")

        async def chunks():
            chunk0_started.set()
            await chunk0_release.wait()
            yield 1
            yield 2

        async def trigger():
            await chunk0_started.wait()
            pause.requested.set()
            await asyncio.sleep(0.01)
            # fence_pause must still not have been called before chunk 0 committed!
            self.assertEqual(fence_calls, [])
            chunk0_release.set()

        received = []
        trig = asyncio.create_task(trigger())
        try:
            async for chunk in self.handler._until_pause(chunks(), pause, None):
                received.append(chunk)
                pause.committed = chunk
                pause.boundary = {"pause_boundary": True, "commit_epoch": chunk}
        finally:
            await trig

        self.assertEqual(received, [1])
        self.assertEqual(fence_calls, [1])
        self.backend.stage.assert_awaited_once()

        # Gemini W2: _has_active_pause_fence prunes missing/finished request IDs.
        @dataclass
        class _ReqState:
            finished: bool

            def is_finished(self) -> bool:
                return self.finished

        @dataclass
        class _PruningScheduler:
            states: dict[str, _ReqState]

            def get_request_state(self, rid: str) -> _ReqState | None:
                return self.states.get(rid)

        @dataclass
        class _FenceEngine:
            scheduler: _PruningScheduler
            _cv: threading.Condition
            _fenced_pause_requests: set[str]

        sched = _PruningScheduler({"done": _ReqState(True), "live": _ReqState(False)})
        fence_engine = _FenceEngine(
            scheduler=sched,
            _cv=threading.Condition(threading.RLock()),
            _fenced_pause_requests={"missing", "done", "live"},
        )
        self.assertTrue(DiffusionEngine._has_active_pause_fence(fence_engine))  # type: ignore[arg-type]
        self.assertEqual(fence_engine._fenced_pause_requests, {"live"})
        sched.states["live"].finished = True
        self.assertFalse(DiffusionEngine._has_active_pause_fence(fence_engine))  # type: ignore[arg-type]
        self.assertEqual(fence_engine._fenced_pause_requests, set())

    async def test_verify_request_released_filters_diffusion_stages_and_rejects_error_replies(self):
        stage_configs = [
            _StubStageConfig(stage_type="llm", final_output=False, final_output_type="text"),
            _StubStageConfig(stage_type="diffusion", final_output=True, final_output_type="video"),
        ]
        state = ClientRequestState("internal", external_request_id="ext")
        state.abort_error = None
        client = _StubReleaseClient(
            request_states={"internal": state},
            abort=AsyncMock(),
            collective_rpc=AsyncMock(return_value=[{"error": "Worker RPC failed"}]),
            stage_configs=stage_configs,
        )
        with self.assertRaisesRegex(RuntimeError, "Worker still holds aborted request internal"):
            await abort_video_request(client, "ext", timeout=0.05)
        self.assertEqual(client.collective_rpc.await_args_list[0].kwargs["stage_ids"], [1])

        # Missing 'released' key or EngineDeadError must never silently pass.
        client.collective_rpc = AsyncMock(return_value=[{"todo": True}])
        with self.assertRaisesRegex(RuntimeError, "Worker still holds aborted request internal"):
            await abort_video_request(client, "ext", timeout=0.05)

        client.collective_rpc = AsyncMock(side_effect=EngineDeadError("dead worker"))
        with self.assertRaises(EngineDeadError):
            await abort_video_request(client, "ext", timeout=0.05)

        # AsyncOmni.abort must also reject [{"error": ...}] and propagate EngineDeadError.
        omni = object.__new__(AsyncOmni)
        detached_state = ClientRequestState("internal", external_request_id="ext")
        detached_state.pause_detached = True
        omni.request_states = {"internal": detached_state}
        omni.log_stats = False
        omni.engine = AsyncMock()
        omni.engine.stage_configs = stage_configs
        omni.engine.is_alive = Mock(return_value=True)
        omni.engine.abort_async = AsyncMock(return_value=[])
        omni._settle_pending_submits = AsyncMock()
        omni._record_request_failure_once = Mock()
        omni._cancel_input_pump = Mock()
        omni._enqueue_synthetic_abort = AsyncMock()
        omni.collective_rpc = AsyncMock(return_value=[{"error": "stage pool failure"}])
        omni._log_summary_and_cleanup = Mock(side_effect=lambda req_id, **kw: omni.request_states.pop(req_id, None))
        omni._arm_idle_sleep = Mock()

        with self.assertRaisesRegex(RuntimeError, "Worker still holds aborted request internal"):
            await AsyncOmni.abort(omni, "ext", timeout=0.05)
        self.assertIn("internal", omni.request_states)

        omni.collective_rpc = AsyncMock(side_effect=EngineDeadError("dead"))
        with self.assertRaises(EngineDeadError):
            await AsyncOmni.abort(omni, "ext", timeout=0.05)

    async def test_remote_replica_stage_diffusion_client_retries_abort_and_stays_alive(self):
        client = object.__new__(StageDiffusionClient)
        client._engine_dead = False
        client._proc_manager = None
        client._remote_replica = True
        client._zmq_lock = threading.RLock()
        client._encoder = Mock(encode=Mock(return_value=b"payload"))
        client._request_socket = Mock()
        client._request_socket.send.side_effect = zmq.Again()
        client._pending_rpcs = set()
        client._rpc_results = {}
        client._drain_responses = Mock()
        client._send_request = Mock()
        client._response_poller = AsyncMock()
        client.stage_id = 1
        client.replica_id = 0

        with patch.object(stage_diffusion_client_mod, "_ABORT_SEND_TIMEOUT_S", 0.02):
            with self.assertRaisesRegex(TimeoutError, "Timed out sending abort"):
                await client.abort_requests_async(["req-remote"])
        self.assertGreater(client._request_socket.send.call_count, 1)

        with self.assertRaises(TimeoutError):
            await client.collective_rpc_async("check_request_released", timeout=0.02, args=("req-remote",))
        self.assertFalse(client._engine_dead)

    async def test_backend_stage_timeout_bounds_hang(self):
        async def slow_stage(*args, **kwargs):
            await asyncio.Future()

        self.backend.stage.side_effect = slow_stage
        pause = _PauseSession(self.backend, "world", "request", backend_timeout=0.02)
        pause.requested.set()
        pause.committed = 1
        pause.boundary = {"pause_boundary": True}
        with self.assertRaises(asyncio.TimeoutError):
            await pause.stage_if_ready(None)

    async def test_fence_pause_mismatch_blocks_staging_and_unfence_failure_preserves_pending(self):
        # DiffusionEngine._run_fence_pause clears fence and returns fenced=False if verify_pause_boundary fails.
        scheduler = _StubScheduler(_running=set())
        finished_state = Mock()
        finished_state.is_finished.return_value = True
        scheduler.get_request_state = Mock(return_value=finished_state)  # type: ignore[method-assign]
        executor = _StubExecutor(collective_rpc=Mock(side_effect=[None, [False]]))
        engine = _StubPreLoopEngine(
            scheduler=scheduler,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(),
            _fenced_pause_requests=set(),
            executor=executor,
        )
        fence_res = DiffusionEngine.collective_rpc(engine, "fence_pause", args=("internal", 5))
        self.assertEqual(fence_res, {"fenced": False, "commit_epoch": 5})
        self.assertEqual(engine._fenced_pause_requests, set())

        # _until_pause propagates fence mismatch/failure instead of staging an unfenced worker.
        self.engine.fence_pause = AsyncMock(return_value={"fenced": False, "commit_epoch": 1})
        pause = _PauseSession(self.backend, "world", "request")
        pause.committed = 1
        pause.boundary = {"pause_boundary": True, "commit_epoch": 1}
        pause.requested.set()

        async def chunks():
            yield 1
            yield 2

        with self.assertRaisesRegex(RuntimeError, "commit_epoch=1"):
            async for _ in self.handler._until_pause(chunks(), pause, None):
                pass
        self.backend.stage.assert_not_awaited()

        # unfence_pause failure during publish preserves _pending, keeps is_draining True,
        # suppresses paused=True, and retries unfence cleanly on session.reconnect.
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True, "commit_epoch": 6})
        self.engine.unfence_pause = AsyncMock(side_effect=[RuntimeError("unfence rpc failed"), None])
        ws = Socket()
        await asyncio.wait_for(self.handler.handle_session(ws), timeout=5)
        self.assertTrue(any(m["type"] == "error" and "unfence rpc failed" in m["message"] for m in ws.messages))
        self.assertFalse(any(m.get("type") == "session.done" and m.get("paused") is True for m in ws.messages))
        self.assertTrue(self.handler._pending)
        self.assertTrue(self.handler.is_draining("race"))

        key = dict(world_id="race", session_token=ws.messages[0]["session_token"])
        replay = Socket("timeout", reconnect=key)
        await asyncio.wait_for(self.handler.handle_session(replay), timeout=5)
        self.assertTrue(replay.messages[-1].get("paused"))
        self.assertFalse(self.handler._pending)
        self.assertFalse(self.handler.is_draining("race"))
        self.assertEqual(self.engine.unfence_pause.await_count, 2)

    async def test_discard_failure_on_original_connection_never_emits_stopped_true(self):
        self.backend.discard.side_effect = RuntimeError("discard crashed")
        ws = Socket("stop_after_drain")
        await asyncio.wait_for(self.handler.handle_session(ws), timeout=5)
        self.assertEqual(ws.messages[-1]["type"], "error")
        self.assertIn("discard crashed", ws.messages[-1]["message"])
        self.assertFalse(any(m.get("type") == "session.done" and m.get("stopped") is True for m in ws.messages))
        pause = next(iter(self.handler._pending.values()))
        self.assertTrue(pause.stopped)
        self.backend.publish.assert_not_awaited()

    async def test_retry_abort_retains_internal_id_and_async_omni_keeps_failed_abort_state(self):
        state = ClientRequestState("internal-1", external_request_id="ext-1")
        requests = {"internal-1": state}
        collected = []

        async def pop_and_fail(ids, *, timeout=None):
            requests.pop("internal-1", None)
            collected.extend(ids)
            raise RuntimeError("abort boom")

        client = _StubReleaseClient(
            request_states=requests,
            abort=AsyncMock(side_effect=pop_and_fail),
            collective_rpc=AsyncMock(return_value=[{"request_id": "internal-1", "released": True}]),
        )
        from vllm_omni.entrypoints.openai.serving_video_output_stream import _SessionProgress

        sess_progress = _SessionProgress()
        sess_progress.capture_internal_request_ids(client, "ext-1")
        self.assertEqual(sess_progress.internal_request_ids, ["internal-1"])
        handler = Handler(client)
        await handler._abort_request("ext-1", progress=sess_progress)
        self.assertIsNotNone(sess_progress.abort_error)
        self.assertEqual(client.request_states, {})
        # Retry abort after request_states was emptied still targets internal-1, not external id ext-1.
        client.abort = AsyncMock()
        await handler._abort_request("ext-1", progress=sess_progress)
        self.assertIsNone(sess_progress.abort_error)
        self.assertEqual(client.collective_rpc.await_args_list[-1].kwargs["args"], ("internal-1",))

        # Astra R4: non-pause AsyncOmni.generate cleans up request_states even if abort fails.
        stage_configs = [_StubStageConfig()]
        omni = object.__new__(AsyncOmni)
        omni.engine = Mock(
            stage_configs=stage_configs,
            num_stages=1,
            stage_clients=[_StubStageConfig()],
            is_alive=Mock(return_value=True),
            get_stage_metadata=Mock(return_value=_StubStageConfig()),
            _running_counter=_StubCounter(),
            _engines_waiting_counter=_StubCounter(),
        )
        omni.engine.add_request_async = AsyncMock()
        omni.engine.abort_async = AsyncMock(side_effect=RuntimeError("engine stuck"))
        omni.request_states = {}
        omni.input_processor = None
        omni.io_processor = None
        omni.log_stats = False
        omni.enable_execution_summary = False
        omni.output_modalities = ["video"]
        omni._stage_meta_list = stage_configs
        omni.default_sampling_params_list = [OmniDiffusionSamplingParams(fps=24, frame_rate=24)]
        omni._pause_cond = asyncio.Condition()
        omni._paused = False
        omni._admitting = 0
        omni._pending_submits = {}
        omni._sleeping_tags = set()
        omni._pending_level2_sleeps = set()
        omni._frontend_shutting_down = False
        omni._output_loop = None
        omni._output_loop_lock = threading.Lock()
        omni.final_output_task = None
        omni._interaction_reservations = {}
        omni._idle_timeout_s = None
        omni._idle_error = None
        omni._idle_closed = False
        omni._idle_timer = None
        omni._idle_transition = None
        omni.prom_metrics = None
        omni._check_frontend_admission = lambda: None
        omni._check_weight_readiness = lambda: None
        omni._get_pd_separation_pair = lambda: None
        omni.resolve_sampling_params_list = (
            lambda sp, allow_delta_coercion=True: sp if sp is not None else omni.default_sampling_params_list
        )
        omni._compute_final_stage_id = lambda m: 0
        omni._compute_final_output_stage_ids = lambda m: [0]
        omni._final_output_handler = lambda: None
        omni._arm_idle_sleep = lambda: None

        async def _boom_results(req_id, *args):
            raise RuntimeError("stream boom")
            if False:
                yield None

        omni._process_orchestrator_results = _boom_results
        gen = omni.generate(prompt={"prompt": "test"}, request_id="ext-retain")
        with self.assertRaisesRegex(RuntimeError, "stream boom"):
            await anext(gen)
        self.assertEqual(omni.request_states, {})

    async def test_stage_diffusion_client_send_timeout_and_start_controls_timeout(self):
        client = object.__new__(StageDiffusionClient)
        client.stage_id = 0
        client._engine_dead = False
        client._proc_manager = Mock()
        client._proc_manager.proc.is_alive.return_value = True
        client._request_socket = Mock()
        client._request_socket.send.side_effect = zmq.Again()
        client._request_socket.poll = Mock()
        with self.assertRaisesRegex(TimeoutError, "Timed out sending request"):
            client._send_request(b"payload", timeout=0.02)

        async def slow_start_controls(*args, **kwargs):
            await asyncio.Future()

        self.backend.start_controls.side_effect = slow_start_controls
        slow_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            stall_timeout=0.02,
        )
        ws = Socket()
        await asyncio.wait_for(slow_handler.handle_session(ws), timeout=2)
        self.assertEqual(ws.messages[-1]["type"], "error")

    async def test_round5_fence_cancel_timeout_forward_and_r1_r2_lifecycle(self):
        import queue as queue_mod
        import time as time_mod

        # Astra #3: cancelled fence_pause task does not leave request_id in _fenced_pause_requests.
        scheduler = _StubScheduler(_running=set())
        executor = _StubExecutor(collective_rpc=Mock(return_value=[True]))
        engine = _StubPreLoopEngine(
            scheduler=scheduler,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(),
            _fenced_pause_requests=set(),
            executor=executor,
        )
        engine._rpc_queue = queue_mod.Queue()  # type: ignore[attr-defined]
        task = DiffusionEngine._submit_rpc(engine, "fence_pause", 1.0, ("internal-fence",), None, None)  # type: ignore[arg-type]
        self.assertEqual(engine._fenced_pause_requests, set())
        task.future.cancel()
        DiffusionEngine._run_rpc_task(engine, task)  # type: ignore[arg-type]
        self.assertEqual(engine._fenced_pause_requests, set())

        # Astra #6: _run_rpc_task forwards remaining timeout to _check_request_released -> executor.collective_rpc.
        rel_task = _RpcTask(
            "check_request_released",
            ("internal-rel",),
            {},
            time_mod.monotonic() + 2.0,
            None,
        )
        DiffusionEngine._run_rpc_task(engine, rel_task)  # type: ignore[arg-type]
        self.assertEqual(rel_task.future.result(), {"request_id": "internal-rel", "released": True})
        rel_kwargs = executor.collective_rpc.call_args.kwargs
        self.assertGreater(rel_kwargs["timeout"], 0.0)
        self.assertLessEqual(rel_kwargs["timeout"], 2.0)

        # W9: StageDiffusionClient._send_request_async does not call synchronous poll().
        client = object.__new__(StageDiffusionClient)
        client.stage_id = 0
        client._engine_dead = False
        client._proc_manager = Mock()
        client._proc_manager.proc.is_alive.return_value = True
        client._request_socket = Mock()
        client._request_socket.send.side_effect = zmq.Again()
        client._request_socket.poll = Mock()
        with self.assertRaisesRegex(TimeoutError, "Timed out sending request"):
            await client._send_request_async(b"payload", timeout=0.02)
        client._request_socket.poll.assert_not_called()

        # Astra R1: session.stop unblocks stream before post-abort empty terminal output hits encoder.
        class EmptyTerminalHandler(Handler):
            async def _iter_generation_outputs(self, prompt, gen_params, request_id, progress):
                yield OmniRequestOutput.from_diffusion(
                    request_id=request_id,
                    images=None,
                    multimodal_output={"video": np.zeros((4, 16, 16, 3), dtype=np.uint8)},
                    finished=False,
                )
                await self._engine_client.aborted.wait()
                # Post-abort empty terminal result that would fail with "No video outputs" if consumed.
                yield OmniRequestOutput.from_diffusion(request_id=request_id, images=[], finished=True)

        aborted = asyncio.Event()

        async def delayed_abort(req_id, *, timeout):
            await asyncio.sleep(0.02)
            aborted.set()

        r1_engine = _StubEngine(aborted=aborted, abort=AsyncMock(side_effect=delayed_abort))
        r1_handler = EmptyTerminalHandler(r1_engine)
        ws_r1 = Socket("stop", proxy=False)
        await asyncio.wait_for(r1_handler.handle_session(ws_r1), timeout=5)
        self.assertFalse([m for m in ws_r1.messages if m["type"] == "error"], ws_r1.messages)
        self.assertTrue(ws_r1.messages[-1]["stopped"])

        # Astra R2: TTL expiration sets pause.stopped=True before discard, blocking reconnect & publish,
        # and a subsequent reap cleans up _pending once discard recovers.
        self.backend.discard.side_effect = [RuntimeError("discard temp fail"), None]
        ttl_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=0.05,
        )
        ws_r2 = Socket("timeout")
        await asyncio.wait_for(ttl_handler.handle_session(ws_r2), timeout=5)
        pause_r2 = next(iter(ttl_handler._pending.values()))
        await asyncio.sleep(0.06)
        await ttl_handler._reap_expired_pauses()
        self.assertTrue(pause_r2.stopped)
        self.assertTrue(ttl_handler._pending)
        replay_r2 = Socket("ack", reconnect=dict(world_id="race", session_token=ws_r2.messages[0]["session_token"]))
        await asyncio.wait_for(ttl_handler.handle_session(replay_r2), timeout=5)
        self.backend.publish.assert_not_awaited()
        self.assertEqual(replay_r2.messages[-1]["type"], "error")
        pause_r2.detached_at = time.monotonic() - 1.0
        await ttl_handler._reap_expired_pauses()
        self.assertFalse(ttl_handler._pending)

    async def test_round6_fence_future_cancel_abort_timeout_r6_r7_r8_r9_w11_w12(self):
        import concurrent.futures
        import queue as queue_mod
        import time as time_mod

        # Astra #3: future cancelled during verify_pause_boundary clears fence and does not add request_id.
        scheduler = _StubScheduler(_running={"req-cancel"})
        active_cancel_state = Mock()
        active_cancel_state.is_finished.return_value = False
        scheduler.get_request_state = Mock(return_value=active_cancel_state)  # type: ignore[method-assign]
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()

        def cancel_on_verify(method, **kwargs):
            if method == "verify_pause_boundary":
                fut.cancel()
                return [True]
            return None

        executor = _StubExecutor(collective_rpc=Mock(side_effect=cancel_on_verify))
        engine = _StubPreLoopEngine(
            scheduler=scheduler,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(),
            _fenced_pause_requests=set(),
            executor=executor,
        )
        engine._pending_boundary_fences = set()  # type: ignore[attr-defined]
        res = DiffusionEngine._run_fence_pause(engine, "req-cancel", commit_epoch=2, timeout=1.0, future=fut)  # type: ignore[arg-type]
        self.assertEqual(res, {"fenced": False, "commit_epoch": 2})
        self.assertEqual(engine._fenced_pause_requests, set())

        # Astra #6: _check_request_released forwards remaining timeout into _abort_requests -> release_step_requests.
        step_engine = object.__new__(DiffusionEngine)
        step_engine._cv = threading.Condition(threading.RLock())
        step_engine.abort_queue = queue_mod.Queue()
        step_engine.abort_queue.put("req-step")
        step_engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        step_engine._streaming_playback = {}
        step_engine._fenced_pause_requests = set()
        step_engine._pending_boundary_fences = set()
        step_engine._request_chunk_states = {}
        step_engine._poll_native_kv = Mock()  # type: ignore[method-assign]
        step_engine._remove_diffusion_kv_requests = Mock()  # type: ignore[method-assign]
        step_engine.scheduler = _StubScheduler(_running=set())  # type: ignore[assignment]
        step_engine.scheduler.finish_requests = Mock()
        step_engine.executor = Mock()
        step_engine.executor.collective_rpc = Mock(side_effect=[None, [True]])
        rel = DiffusionEngine._check_request_released(step_engine, "req-step", timeout=1.5)
        self.assertEqual(rel, {"request_id": "req-step", "released": True})
        first_call = step_engine.executor.collective_rpc.call_args_list[0]
        self.assertEqual(first_call.args[0], "release_step_requests")
        self.assertGreater(first_call.kwargs["timeout"], 0.0)
        self.assertLessEqual(first_call.kwargs["timeout"], 1.5)

        # Astra R8: awaiting_next_boundary=True promotes fence on next clean chunk boundary without dropping.
        @dataclass
        class _ActiveState:
            finished: bool = False

            def is_finished(self) -> bool:
                return self.finished

        @dataclass
        class _ActiveSched(_StubScheduler):
            active: dict[str, _ActiveState] = field(default_factory=dict)

            def get_request_state(self, rid: str) -> Any:
                return self.active.get(rid)

        r8_sched = _ActiveSched(_running={"req-r8"}, active={"req-r8": _ActiveState()})
        r8_exec = _StubExecutor(collective_rpc=Mock(side_effect=[None, [False]]))
        r8_engine = _StubPreLoopEngine(
            scheduler=r8_sched,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(),
            _fenced_pause_requests=set(),
            executor=r8_exec,
        )
        r8_engine._pending_boundary_fences = set()  # type: ignore[attr-defined]
        r8_engine._streaming_playback = {}  # type: ignore[attr-defined]
        r8_res = DiffusionEngine._run_fence_pause(r8_engine, "req-r8", commit_epoch=1, timeout=1.0)  # type: ignore[arg-type]
        self.assertEqual(r8_res, {"fenced": False, "commit_epoch": 1, "awaiting_next_boundary": True})
        self.assertIn("req-r8", r8_engine._pending_boundary_fences)  # type: ignore[attr-defined]
        DiffusionEngine._promote_pending_boundary_fence_if_clean(
            r8_engine,  # type: ignore[arg-type]
            "req-r8",
            DiffusionOutput(
                finished=False,
                output={"metadata": {"stream": {"pause_boundary": True, "commit_epoch": 2}}},
            ),
        )
        self.assertNotIn("req-r8", r8_engine._pending_boundary_fences)  # type: ignore[attr-defined]
        assert r8_engine._fenced_pause_requests is not None
        self.assertIn("req-r8", r8_engine._fenced_pause_requests)

        # Handler _until_pause handles awaiting_next_boundary=True by yielding chunk 2 before detaching.
        r8_fence = AsyncMock(
            side_effect=[
                {"fenced": False, "commit_epoch": 1, "awaiting_next_boundary": True},
                {"fenced": True, "commit_epoch": 2},
            ]
        )
        self.engine.fence_pause = r8_fence
        pause_r8 = _PauseSession(self.backend, "world", "request")
        pause_r8.committed = 1
        pause_r8.boundary = {"pause_boundary": True, "commit_epoch": 1}
        pause_r8.requested.set()

        async def chunks_r8():
            yield 2
            yield 3

        got_r8 = []
        async for chunk in self.handler._until_pause(chunks_r8(), pause_r8, None):
            got_r8.append(chunk)
            pause_r8.committed = chunk
            pause_r8.boundary = {"pause_boundary": True, "commit_epoch": chunk}
        self.assertEqual(got_r8, [2])
        self.assertEqual(self.backend.stage.await_args.args[2]["commit_epoch"], 2)

        # Astra R9: _expire_streaming_idle skips fenced requests and clears idle_since.
        idle_engine = object.__new__(DiffusionEngine)
        idle_engine._cv = threading.Condition(threading.RLock())
        idle_engine._fenced_pause_requests = {"req-fenced"}
        idle_engine._pending_boundary_fences = set()
        idle_state = _StreamingPlayback(buffer_seconds=2.0, max_output_bytes=1024, idle_timeout_s=0.01)
        idle_state.idle_since = time_mod.monotonic() - 10.0
        idle_engine._streaming_playback = {"req-fenced": idle_state}
        idle_engine.scheduler = Mock()
        DiffusionEngine._expire_streaming_idle(idle_engine)
        idle_engine.scheduler.finish_requests.assert_not_called()
        self.assertIn("req-fenced", idle_engine._streaming_playback)
        self.assertIsNone(idle_state.idle_since)

        # Astra R6: _until_pause registers _pending immediately on detach; abort failure during trailer keeps _pending with stopped=True.
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True, "commit_epoch": 6})
        self.engine.abort.side_effect = [RuntimeError("trailing abort fail"), None]
        self.backend.discard.side_effect = None
        self.backend.publish.reset_mock()

        r6_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
        )

        class FailTrailerSocket(Socket):
            async def send_bytes(self, data):
                if self.messages and self.messages[-1].get("kind") == "trailer":
                    raise RuntimeError("trailer write failed")
                await super().send_bytes(data)

        ws_r6 = FailTrailerSocket("ack")
        await asyncio.wait_for(r6_handler.handle_session(ws_r6), timeout=5)
        self.assertEqual(len(r6_handler._pending), 1)
        p_r6 = next(iter(r6_handler._pending.values()))
        self.assertTrue(p_r6.stopped)
        self.assertFalse(p_r6.attached)

        # Astra R7: concurrent session.stop during publish aborts instead of returning paused=True.
        self.engine.abort.side_effect = None
        self.backend.publish.reset_mock()
        self.backend.discard.reset_mock()
        pub_started = asyncio.Event()
        pub_release = asyncio.Event()

        async def slow_publish(ticket, receipt):
            pub_started.set()
            await pub_release.wait()

        self.backend.publish.side_effect = slow_publish
        r7_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
        )
        ws_r7 = Socket("ack")

        async def stop_during_publish():
            await pub_started.wait()
            ws_r7.enqueue(type="session.stop")
            await asyncio.sleep(0.02)
            pub_release.set()

        stopper = asyncio.create_task(stop_during_publish())
        try:
            await asyncio.wait_for(r7_handler.handle_session(ws_r7), timeout=5)
        finally:
            await stopper
        self.assertFalse(any(m.get("type") == "session.done" and m.get("paused") is True for m in ws_r7.messages))
        self.assertTrue(ws_r7.messages[-1]["stopped"])
        self.backend.discard.assert_awaited_once_with("unpublished")

        # Astra W11: complete_pause_detach marks e2e_done before _log_summary_and_cleanup so failed counter stays 0.
        @dataclass
        class _MetricsStub:
            e2e_done: set[str] = field(default_factory=set)

        w11_state = ClientRequestState("int-w11", external_request_id="ext-w11")
        w11_state.pause_detached = True
        w11_state.metrics = _MetricsStub()  # type: ignore[assignment]
        observed_e2e_done: list[bool] = []
        w11_omni = object.__new__(AsyncOmniBase)
        w11_omni.request_states = {"int-w11": w11_state}
        w11_omni._log_summary_and_cleanup = Mock(
            side_effect=lambda rid, **kw: observed_e2e_done.append(rid in w11_state.metrics.e2e_done)
        )
        AsyncOmniBase.complete_pause_detach(w11_omni, "ext-w11")
        self.assertEqual(observed_e2e_done, [True])

        # Astra W12: AsyncOmni.fence_pause fails closed when request_id is missing.
        w12_omni = object.__new__(AsyncOmni)
        w12_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        w12_omni.request_states = {}
        w12_res = await AsyncOmni.fence_pause(w12_omni, "missing-ext", commit_epoch=1)
        self.assertEqual(w12_res, {"fenced": False, "commit_epoch": 1, "reason": "request_not_found"})

    async def test_round7_b1_b2_b3_r7_w12_and_step_abort_timeout(self):
        # Astra #6: _abort_requests bounds STEP_BATCH release_step_requests with timeout=10.0 default,
        # and _check_request_released returns released=False if _process_aborts_queue times out.
        abort_engine = object.__new__(DiffusionEngine)
        abort_engine._cv = threading.Condition(threading.RLock())
        abort_engine._fenced_pause_requests = set()
        abort_engine._pending_boundary_fences = set()
        abort_engine.scheduler = Mock()
        abort_engine.scheduler.get_request_state.return_value = None
        abort_engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        abort_engine.executor = Mock()
        abort_engine.executor.collective_rpc = Mock(return_value=None)
        abort_engine._out_streams = {}
        abort_engine._request_chunk_states = {}
        abort_engine._request_cancellations = RequestCancellationRegistry()
        abort_engine._streaming_playback = {}
        abort_engine._poll_native_kv = Mock()
        abort_engine._remove_diffusion_kv_requests = Mock()
        abort_engine._release_request_resources = Mock()
        DiffusionEngine._abort_requests(abort_engine, ["req-6"])
        abort_engine.executor.collective_rpc.assert_called_once_with(
            "release_step_requests",
            timeout=10.0,
            args=(["req-6"],),
        )

        timeout_engine = object.__new__(DiffusionEngine)
        timeout_engine._cv = threading.Condition(threading.RLock())
        timeout_engine._process_aborts_queue = Mock(side_effect=TimeoutError("abort queue hung"))
        self.assertEqual(
            DiffusionEngine._check_request_released(timeout_engine, "req-6-t", timeout=0.05),
            {"request_id": "req-6-t", "released": False},
        )

        # Astra B1: stop_event arriving during backend.stage discards ticket and skips pause.detach.
        stage_started = asyncio.Event()
        stage_release = asyncio.Event()

        async def blocking_stage(world, request_id, boundary):
            stage_started.set()
            await stage_release.wait()
            return "unpublished-b1"

        self.backend.stage.side_effect = blocking_stage
        self.backend.discard.reset_mock()
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True, "commit_epoch": 1})
        self.engine.unfence_pause = AsyncMock(return_value={"fenced": False})
        pause_b1 = _PauseSession(self.backend, "world-b1", "req-b1")
        pause_b1.committed = 1
        pause_b1.boundary = {"pause_boundary": True, "commit_epoch": 1}
        pause_b1.detach = Mock(wraps=pause_b1.detach)
        stop_b1 = asyncio.Event()
        pause_b1.requested.set()

        async def chunks_b1():
            yield 2
            yield 3

        async def trigger_stop_during_stage():
            await stage_started.wait()
            stop_b1.set()
            await asyncio.sleep(0.01)
            stage_release.set()

        stopper_b1 = asyncio.create_task(trigger_stop_during_stage())
        try:
            got_b1 = [c async for c in self.handler._until_pause(chunks_b1(), pause_b1, None, stop_event=stop_b1)]
        finally:
            if not stopper_b1.done():
                stage_release.set()
                stopper_b1.cancel()
            await asyncio.gather(stopper_b1, return_exceptions=True)
        self.assertEqual(got_b1, [])
        pause_b1.detach.assert_not_called()
        self.backend.discard.assert_awaited_once_with("unpublished-b1")
        self.assertNotIn(("world-b1", pause_b1.token), self.handler._pending)

        # Astra R7: session.stop arriving during close_detached(complete_publish=True) aborts instead of returning paused=True.
        self.backend.stage.side_effect = None
        self.backend.stage.return_value = "unpublished"
        self.backend.discard.reset_mock()
        self.backend.publish.reset_mock()
        self.backend.publish.side_effect = None
        self.engine.abort.reset_mock()
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True, "commit_epoch": 6})
        unfence_started = asyncio.Event()
        unfence_release = asyncio.Event()

        async def slow_unfence(request_id, *, complete_publish=False, timeout=None):
            unfence_started.set()
            await unfence_release.wait()
            return {"fenced": False}

        self.engine.unfence_pause = AsyncMock(side_effect=slow_unfence)
        r7b_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
        )
        ws_r7b = Socket("ack")

        async def stop_during_close_detached():
            await unfence_started.wait()
            ws_r7b.enqueue(type="session.stop")
            await asyncio.sleep(0.02)
            unfence_release.set()

        stopper_r7b = asyncio.create_task(stop_during_close_detached())
        try:
            await asyncio.wait_for(r7b_handler.handle_session(ws_r7b), timeout=5)
        finally:
            if not stopper_r7b.done():
                unfence_release.set()
                stopper_r7b.cancel()
            await asyncio.gather(stopper_r7b, return_exceptions=True)
        self.assertFalse(any(m.get("type") == "session.done" and m.get("paused") is True for m in ws_r7b.messages))
        self.assertTrue(ws_r7b.messages[-1]["stopped"])
        self.engine.abort.assert_awaited()
        self.backend.publish.assert_awaited_once()
        self.backend.discard.assert_not_awaited()

        # Astra B2: unfence_pause(complete_publish=True) runs before complete_pause_detach and retires engine state without engine.abort.
        call_order: list[str] = []

        async def ordered_unfence(request_id, *, complete_publish=False, timeout=None):
            call_order.append(f"unfence:{complete_publish}")
            return {"fenced": False}

        def ordered_complete_detach(request_id):
            call_order.append("complete_detach")

        b2_engine = _StubEngine(
            aborted=asyncio.Event(),
            abort=AsyncMock(),
            unfence_pause=AsyncMock(side_effect=ordered_unfence),
            complete_pause_detach=Mock(side_effect=ordered_complete_detach),
        )
        b2_pause = _PauseSession(self.backend, "world-b2", "req-b2")
        b2_pause.detach(Mock(aclose=AsyncMock()), b2_engine)
        await b2_pause.close_detached(complete_publish=True)
        self.assertEqual(call_order, ["unfence:True", "complete_detach"])
        b2_engine.abort.assert_not_awaited()

        b2_omni = object.__new__(AsyncOmni)
        b2_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        b2_omni.request_states = {"int-b2": ClientRequestState("int-b2", external_request_id="ext-b2")}
        b2_omni._engine_core_rpc = AsyncMock(return_value=[{"fenced": False}])
        b2_omni.collective_rpc = AsyncMock(return_value=[{"request_id": "int-b2", "released": True}])
        b2_omni._abort = AsyncMock()
        res_b2 = await AsyncOmni.unfence_pause(b2_omni, "ext-b2", complete_publish=True, timeout=0.5)
        self.assertEqual(res_b2, {"unfenced": True, "released": True})
        b2_omni._abort.assert_awaited_once_with(["int-b2"], timeout=0.5)
        b2_omni._engine_core_rpc.assert_awaited_once_with(
            "unfence_pause",
            stage_ids=[0],
            args=("int-b2",),
            kwargs={"complete_publish": True},
            timeout=0.5,
        )

        b2_diff_engine = object.__new__(DiffusionEngine)
        b2_diff_engine._cv = threading.Condition(threading.RLock())
        b2_diff_engine._fenced_pause_requests = {"req-b2"}
        b2_diff_engine._pending_boundary_fences = {"req-b2"}
        b2_diff_engine._streaming_playback = {
            "req-b2": _StreamingPlayback(buffer_seconds=2.0, max_output_bytes=1024, idle_timeout_s=5.0)
        }
        stream_b2: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
        b2_chunk_state = RequestStreamState(max_output_bytes=1024, output_ack=False)
        b2_diff_engine.main_loop = None
        b2_diff_engine._unclaimed_async_outputs = {}
        b2_diff_engine._out_streams = {"req-b2": stream_b2}
        b2_diff_engine._request_chunk_states = {"req-b2": b2_chunk_state}
        b2_diff_engine._request_cancellations = RequestCancellationRegistry()
        b2_diff_engine.scheduler = Mock()
        b2_state = Mock()
        b2_state.is_finished.return_value = False
        b2_diff_engine.scheduler.get_request_state.return_value = b2_state
        b2_diff_engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        b2_diff_engine.executor = Mock()
        b2_diff_engine.executor.collective_rpc = Mock(return_value=None)
        b2_diff_engine._remove_diffusion_kv_requests = Mock()
        DiffusionEngine._run_unfence_pause(b2_diff_engine, "req-b2", complete_publish=True, timeout=0.5)
        b2_terminal = await asyncio.wait_for(stream_b2.get(), timeout=1.0)
        self.assertTrue(b2_terminal.finished)
        self.assertTrue(b2_terminal.aborted)
        self.assertNotIn("req-b2", b2_diff_engine._fenced_pause_requests)
        self.assertNotIn("req-b2", b2_diff_engine._pending_boundary_fences)
        self.assertNotIn("req-b2", b2_diff_engine._streaming_playback)
        self.assertNotIn("req-b2", b2_diff_engine._out_streams)
        self.assertTrue(b2_chunk_state.cancelled)
        b2_diff_engine.scheduler.finish_requests.assert_called_once_with(
            "req-b2",
            DiffusionRequestStatus.FINISHED_COMPLETED,
        )
        b2_diff_engine.scheduler.pop_request_state.assert_called_once_with("req-b2")
        b2_diff_engine.executor.collective_rpc.assert_called_once_with(
            "release_step_requests",
            timeout=0.5,
            args=(["req-b2"],),
        )
        b2_diff_engine._remove_diffusion_kv_requests.assert_called_once_with(["req-b2"])

        # Astra B3: automatic TTL reaper expires detached session without any incoming connection,
        # and handler.close() cancels scheduled reap tasks cleanly.
        self.backend.discard.reset_mock()
        b3_engine = _StubEngine(aborted=asyncio.Event(), abort=AsyncMock())
        b3_handler = Handler(
            b3_engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=0.05,
        )
        b3_pause = _PauseSession(self.backend, "world-b3", "req-b3")
        b3_pause.ticket = "ticket-b3"
        b3_pause.detach(Mock(aclose=AsyncMock()), b3_engine)
        b3_pause.attached = False
        b3_pause.detached_at = time.monotonic()
        b3_key = ("world-b3", b3_pause.token)
        b3_handler._pending[b3_key] = b3_pause
        b3_handler._schedule_pending_reap(b3_key, b3_pause)
        await asyncio.sleep(0.12)
        self.assertEqual(b3_handler._pending, {})
        b3_engine.abort.assert_awaited_once()
        assert b3_engine.abort.await_args is not None
        self.assertEqual(b3_engine.abort.await_args.args, ("req-b3",))
        self.backend.discard.assert_awaited_once_with("ticket-b3")

        b3_long_handler = Handler(
            b3_engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=10.0,
        )
        b3_long_pause = _PauseSession(self.backend, "world-b3-long", "req-b3-long")
        b3_long_pause.attached = False
        b3_long_pause.detached_at = time.monotonic()
        b3_long_key = ("world-b3-long", b3_long_pause.token)
        b3_long_handler._pending[b3_long_key] = b3_long_pause
        b3_long_handler._schedule_pending_reap(b3_long_key, b3_long_pause)
        reap_task = b3_long_handler._reap_tasks[b3_long_key]
        await b3_long_handler.close()
        self.assertEqual(b3_long_handler._reap_tasks, {})
        self.assertTrue(reap_task.done())
        await b3_handler.close()

        # Astra W12: _until_pause fails closed on None / missing fenced / commit_epoch mismatch.
        for bad_reply in (None, {}, {"fenced": False}, {"fenced": True, "commit_epoch": 99}):
            self.engine.fence_pause = AsyncMock(return_value=bad_reply)
            w12_pause = _PauseSession(self.backend, "world-w12", "req-w12")
            w12_pause.committed = 1
            w12_pause.boundary = {"pause_boundary": True, "commit_epoch": 1}
            w12_pause.requested.set()

            async def chunks_w12():
                yield 2

            with self.assertRaisesRegex(RuntimeError, "fence_pause|did not pause cleanly"):
                _ = [c async for c in self.handler._until_pause(chunks_w12(), w12_pause, None)]

    async def test_round8_b2_cleanup_timeout_r8_r7_b3_b1_discard_and_w12(self):
        # Astra #6: _cleanup_stepwise_requests forwards bounded timeout=10.0 default (and explicit timeout).
        cleanup_engine = object.__new__(DiffusionEngine)
        cleanup_engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
        cleanup_engine.executor = Mock()
        cleanup_engine.executor.collective_rpc = Mock(return_value=None)
        DiffusionEngine._cleanup_stepwise_requests(cleanup_engine, {"req-c1"})
        self.assertEqual(cleanup_engine.executor.collective_rpc.call_args.kwargs["timeout"], 10.0)
        cleanup_engine.executor.collective_rpc.reset_mock()
        DiffusionEngine._cleanup_stepwise_requests(cleanup_engine, {"req-c2"}, timeout=2.5)
        self.assertEqual(cleanup_engine.executor.collective_rpc.call_args.kwargs["timeout"], 2.5)

        # Gemini + Astra B2: release_step_requests timeout propagates without popping _out_streams.
        fail_b2 = object.__new__(DiffusionEngine)
        fail_b2._cv = threading.Condition(threading.RLock())
        fail_b2._fenced_pause_requests = {"req-fail-b2"}
        fail_b2._pending_boundary_fences = set()
        fail_b2._streaming_playback = {}
        fail_q: asyncio.Queue[DiffusionOutput] = asyncio.Queue()
        fail_b2.main_loop = None
        fail_b2._unclaimed_async_outputs = {}
        fail_b2._out_streams = {"req-fail-b2": fail_q}
        fail_b2._request_chunk_states = {}
        fail_b2._request_cancellations = RequestCancellationRegistry()
        fail_b2.scheduler = Mock()
        fail_b2.scheduler.get_request_state.return_value = None
        fail_b2.execution_mode = DiffusionExecutionMode.STEP_BATCH
        fail_b2.executor = Mock()
        fail_b2.executor.collective_rpc = Mock(side_effect=TimeoutError("release hung"))
        fail_b2._remove_diffusion_kv_requests = Mock()
        with self.assertRaisesRegex(TimeoutError, "release hung"):
            DiffusionEngine._run_unfence_pause(fail_b2, "req-fail-b2", complete_publish=True, timeout=0.5)
        self.assertNotIn("req-fail-b2", fail_b2._out_streams)
        fail_terminal = await asyncio.wait_for(fail_q.get(), timeout=1.0)
        self.assertTrue(fail_terminal.finished)
        self.assertTrue(fail_terminal.aborted)

        # Astra R8: backlogged epochs preserve an already-active fence in _fenced_pause_requests.
        r8_back_sched = _StubScheduler(_running=set())
        r8_state = Mock()
        r8_state.is_finished.return_value = False
        r8_back_sched.get_request_state = Mock(return_value=r8_state)  # type: ignore[method-assign]
        r8_back_exec = _StubExecutor(collective_rpc=Mock(side_effect=[None, [False]]))
        r8_back_engine = _StubPreLoopEngine(
            scheduler=r8_back_sched,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(),
            _fenced_pause_requests={"req-r8-back"},
            executor=r8_back_exec,
        )
        r8_back_engine._pending_boundary_fences = set()  # type: ignore[attr-defined]
        r8_back_res = DiffusionEngine._run_fence_pause(
            r8_back_engine,  # type: ignore[arg-type]
            "req-r8-back",
            commit_epoch=2,
            timeout=1.0,
        )
        self.assertEqual(r8_back_res, {"fenced": False, "commit_epoch": 2, "awaiting_next_boundary": True})
        assert r8_back_engine._fenced_pause_requests is not None
        self.assertIn("req-r8-back", r8_back_engine._fenced_pause_requests)
        self.assertEqual(r8_back_engine._pending_boundary_fences, set())  # type: ignore[attr-defined]

        # Astra R7 (reconnect path): session.stop arriving during backend.publish on reconnect
        # aborts and discards instead of returning paused=True.
        self.backend.stage.side_effect = None
        self.backend.stage.return_value = "unpublished"
        self.backend.publish.side_effect = None
        self.backend.discard.reset_mock()
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True, "commit_epoch": 6})
        self.engine.unfence_pause = AsyncMock(return_value={"fenced": False})
        r7_reconn_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
        )
        ws_init = Socket("timeout")
        await asyncio.wait_for(r7_reconn_handler.handle_session(ws_init), timeout=5)
        reconn_pub_started = asyncio.Event()
        reconn_pub_release = asyncio.Event()

        async def slow_reconn_publish(ticket, receipt):
            reconn_pub_started.set()
            await reconn_pub_release.wait()

        self.backend.publish.side_effect = slow_reconn_publish
        self.backend.discard.reset_mock()
        self.engine.abort.reset_mock()
        ws_reconn = Socket(
            "ack",
            reconnect=dict(world_id="race", session_token=ws_init.messages[0]["session_token"], first_chunk=0),
        )

        async def stop_during_reconn_publish():
            await reconn_pub_started.wait()
            ws_reconn.enqueue(type="session.stop")
            await asyncio.sleep(0.02)
            reconn_pub_release.set()

        reconn_stopper = asyncio.create_task(stop_during_reconn_publish())
        try:
            await asyncio.wait_for(r7_reconn_handler.handle_session(ws_reconn), timeout=5)
        finally:
            if not reconn_stopper.done():
                reconn_pub_release.set()
                reconn_stopper.cancel()
            await asyncio.gather(reconn_stopper, return_exceptions=True)
        self.assertFalse(any(m.get("type") == "session.done" and m.get("paused") is True for m in ws_reconn.messages))
        self.assertTrue(ws_reconn.messages[-1]["stopped"])
        self.engine.abort.assert_awaited()
        self.backend.discard.assert_awaited_once_with("unpublished")

        # Astra B3: failed published_unfence_pending retry on reconnect re-arms _reap_tasks[key].
        self.backend.publish.side_effect = None
        b3_unfence_engine = _StubEngine(
            aborted=asyncio.Event(),
            abort=AsyncMock(),
            fence_pause=AsyncMock(return_value={"fenced": True, "commit_epoch": 6}),
            unfence_pause=AsyncMock(side_effect=RuntimeError("unfence failed twice")),
        )
        b3_reconn_handler = Handler(
            b3_unfence_engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=10.0,
        )
        ws_b3_init = Socket("ack")
        await asyncio.wait_for(b3_reconn_handler.handle_session(ws_b3_init), timeout=5)
        b3_reconn_key = ("race", ws_b3_init.messages[0]["session_token"])
        self.assertIn(b3_reconn_key, b3_reconn_handler._reap_tasks)
        await b3_reconn_handler.close()
        self.assertNotIn(b3_reconn_key, b3_reconn_handler._reap_tasks)

        ws_b3_retry = Socket("timeout", reconnect=dict(world_id="race", session_token=b3_reconn_key[1]))
        await asyncio.wait_for(b3_reconn_handler.handle_session(ws_b3_retry), timeout=5)
        self.assertIn(b3_reconn_key, b3_reconn_handler._pending)
        self.assertIn(b3_reconn_key, b3_reconn_handler._reap_tasks)
        await b3_reconn_handler.close()

        # Astra B1: discard failure after stop-during-stage_if_ready retains ticket in _pending with stopped=True + TTL reap.
        b1_stage_started = asyncio.Event()
        b1_stage_release = asyncio.Event()

        async def b1_stage(world, request_id, boundary):
            b1_stage_started.set()
            await b1_stage_release.wait()
            return "ticket-b1-fail"

        self.backend.stage.side_effect = b1_stage
        self.backend.discard.reset_mock()
        self.backend.discard.side_effect = RuntimeError("discard failed mid-stage")
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True, "commit_epoch": 1})
        self.engine.unfence_pause = AsyncMock(return_value={"fenced": False})
        b1_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=10.0,
        )
        pause_b1_fail = _PauseSession(self.backend, "world-b1-fail", "req-b1-fail")
        pause_b1_fail.committed = 1
        pause_b1_fail.boundary = {"pause_boundary": True, "commit_epoch": 1}
        pause_b1_fail.requested.set()
        stop_b1_fail = asyncio.Event()

        async def chunks_b1_fail():
            yield 2

        async def stop_during_b1_stage():
            await b1_stage_started.wait()
            stop_b1_fail.set()
            await asyncio.sleep(0.01)
            b1_stage_release.set()

        b1_fail_task = asyncio.create_task(stop_during_b1_stage())
        try:
            with self.assertRaisesRegex(RuntimeError, "discard failed mid-stage"):
                _ = [
                    c
                    async for c in b1_handler._until_pause(
                        chunks_b1_fail(), pause_b1_fail, None, stop_event=stop_b1_fail
                    )
                ]
        finally:
            if not b1_fail_task.done():
                b1_stage_release.set()
                b1_fail_task.cancel()
            await asyncio.gather(b1_fail_task, return_exceptions=True)
        b1_fail_key = ("world-b1-fail", pause_b1_fail.token)
        self.assertIn(b1_fail_key, b1_handler._pending)
        self.assertEqual(pause_b1_fail.ticket, "ticket-b1-fail")
        self.assertTrue(pause_b1_fail.stopped)
        self.assertEqual(pause_b1_fail.discard_error, "discard failed mid-stage")
        self.assertFalse(pause_b1_fail.attached)
        self.assertIn(b1_fail_key, b1_handler._reap_tasks)
        await b1_handler.close()

        # Astra W12: missing commit_epoch is rejected by both AsyncOmni.fence_pause and _until_pause.
        w12_omni = object.__new__(AsyncOmni)
        w12_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        w12_omni.request_states = {"int-w12": ClientRequestState("int-w12", external_request_id="ext-w12")}
        w12_omni._engine_core_rpc = AsyncMock(return_value=[[{"fenced": True}]])
        w12_omni_res = await AsyncOmni.fence_pause(w12_omni, "ext-w12", commit_epoch=3)
        self.assertEqual(w12_omni_res, {"fenced": False})

        self.backend.stage.side_effect = None
        self.backend.discard.side_effect = None
        self.engine.fence_pause = AsyncMock(return_value={"fenced": True})
        w12_missing_epoch_pause = _PauseSession(self.backend, "world-w12-miss", "req-w12-miss")
        w12_missing_epoch_pause.committed = 1
        w12_missing_epoch_pause.boundary = {"pause_boundary": True, "commit_epoch": 3}
        w12_missing_epoch_pause.requested.set()

        async def chunks_w12_miss():
            yield 2

        with self.assertRaisesRegex(RuntimeError, "commit_epoch mismatch"):
            _ = [c async for c in self.handler._until_pause(chunks_w12_miss(), w12_missing_epoch_pause, None)]

    async def test_round9_b2_orchestrator_wake_verify_b3_finally_and_multi_replica_fence(self):
        # Astra #1: AsyncOmni.unfence_pause(..., complete_publish=True) marks e2e_done and aborts orchestrator IDs.
        @dataclass
        class _R9Metrics:
            e2e_done: set[str] = field(default_factory=set)

        r9_state = ClientRequestState("int-1", external_request_id="ext-1")
        r9_state.metrics = _R9Metrics()  # type: ignore[assignment]
        r9_omni = object.__new__(AsyncOmni)
        r9_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        r9_omni.request_states = {"int-1": r9_state}
        r9_omni._engine_core_rpc = AsyncMock(return_value=[None])
        r9_omni.collective_rpc = AsyncMock(return_value=[{"request_id": "int-1", "released": True}])
        r9_abort_observed_done: list[bool] = []

        async def _fake_abort(req_ids, *, timeout=None):
            r9_abort_observed_done.append("int-1" in r9_state.metrics.e2e_done)

        r9_omni._abort = AsyncMock(side_effect=_fake_abort)
        await AsyncOmni.unfence_pause(r9_omni, "ext-1", complete_publish=True, timeout=0.75)
        r9_omni._abort.assert_awaited_once_with(["int-1"], timeout=0.75)
        self.assertEqual(r9_abort_observed_done, [True])

        # Astra #2 (idle replica skip): non-holding replica returns cleanly without calling release_step_requests.
        idle_replica = object.__new__(DiffusionEngine)
        idle_replica._cv = threading.Condition(threading.RLock())
        idle_replica._fenced_pause_requests = set()
        idle_replica._pending_boundary_fences = set()
        idle_replica._streaming_playback = {}
        idle_replica._out_streams = {}
        idle_replica.scheduler = Mock()
        idle_replica.scheduler.get_request_state.return_value = None
        idle_replica.execution_mode = DiffusionExecutionMode.STEP_BATCH
        idle_replica.executor = Mock()
        idle_replica.executor.collective_rpc = Mock()
        DiffusionEngine._run_unfence_pause(idle_replica, "req-other", complete_publish=True, timeout=0.5)
        idle_replica.executor.collective_rpc.assert_not_called()

        # Astra #3: close_detached(complete_publish=True) checks _verify_request_released when collective_rpc exists,
        # raising and preserving _pending if worker still reports released=False.
        self.backend.stage.side_effect = None
        self.backend.stage.return_value = "unpublished"
        self.backend.publish.side_effect = None
        self.backend.discard.side_effect = None
        r9_client = _StubReleaseClient(
            request_states={"int-r9-v": ClientRequestState("int-r9-v", external_request_id="request")},
            abort=AsyncMock(),
            collective_rpc=AsyncMock(return_value=[{"request_id": "int-r9-v", "released": False}]),
            stage_configs=[_StubStageConfig()],
        )
        r9_client.unfence_pause = AsyncMock(return_value=None)  # type: ignore[attr-defined]
        r9_client.complete_pause_detach = Mock()  # type: ignore[attr-defined]
        r9_pause = _PauseSession(self.backend, "world-r9-v", "request", backend_timeout=0.05)
        r9_pause.detach(Mock(aclose=AsyncMock()), r9_client)
        with self.assertRaisesRegex(RuntimeError, "Worker still holds published pause request int-r9-v"):
            await r9_pause.close_detached(complete_publish=True)
        r9_client.unfence_pause.assert_awaited_once()  # type: ignore[attr-defined]
        r9_client.collective_rpc.assert_awaited()
        r9_client.complete_pause_detach.assert_not_called()  # type: ignore[attr-defined]

        # Also verify end-to-end via _finish_pause: released=False preserves _pending & suppresses paused=True.
        r9_handler = Handler(
            r9_client,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=10.0,
        )
        r9_fin_pause = _PauseSession(self.backend, "world-r9-h", "request", backend_timeout=0.05)
        r9_fin_pause.ticket = "ticket-r9"
        r9_fin_pause.committed = r9_fin_pause.flushed = r9_fin_pause.presented = r9_fin_pause.sent = 1
        r9_fin_pause.digest = "a" * 64
        r9_fin_pause.detach(Mock(aclose=AsyncMock()), r9_client)
        r9_fin_pause.wake.set()
        ws_r9 = Socket("timeout")
        r9_key = (r9_fin_pause.world, r9_fin_pause.token)
        with self.assertRaisesRegex(RuntimeError, "Worker still holds published pause request"):
            await r9_handler._finish_pause(ws_r9, r9_fin_pause, asyncio.Lock(), asyncio.Event())
        self.assertIn(r9_key, r9_handler._pending)
        self.assertFalse(any(m.get("type") == "session.done" and m.get("paused") is True for m in ws_r9.messages))
        await r9_handler.close()

        # Astra #5: cancelling _finish_pause while recv_task is awaiting in finally still sets attached=False and schedules reap.
        b3_cancel_handler = Handler(
            self.engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=10.0,
        )
        b3_pause = _PauseSession(self.backend, "world-b3-cancel", "req-b3-cancel")
        b3_pause.ticket = "ticket-b3-cancel"
        b3_pause.committed = b3_pause.flushed = 1
        b3_pause.attached = True
        b3_key = (b3_pause.world, b3_pause.token)
        ws_wait = Socket("timeout")
        # Clear inbox so receive_text blocks indefinitely.
        while not ws_wait.inbox.empty():
            ws_wait.inbox.get_nowait()
        fin_task = asyncio.create_task(
            b3_cancel_handler._finish_pause(
                ws_wait,
                b3_pause,
                asyncio.Lock(),
                asyncio.Event(),
                replay=True,
                reconnected=True,
            )
        )
        await asyncio.sleep(0.03)
        fin_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await fin_task
        self.assertFalse(b3_pause.attached)
        self.assertIsNotNone(b3_pause.detached_at)
        self.assertIn(b3_key, b3_cancel_handler._reap_tasks)
        await b3_cancel_handler.close()

        # Astra #6: 2-replica AsyncOmni.fence_pause succeeds when replica 0 holds and replica 1 returns request_not_found,
        # and DiffusionEngine._run_fence_pause returns request_not_found when scheduler has no state.
        r6_sched = _StubScheduler(_running=set())
        r6_engine = _StubPreLoopEngine(
            scheduler=r6_sched,
            _cv=threading.Condition(threading.RLock()),
            _process_aborts_queue=Mock(),
            _fenced_pause_requests=set(),
            executor=_StubExecutor(),
        )
        r6_engine._pending_boundary_fences = set()  # type: ignore[attr-defined]
        self.assertEqual(
            DiffusionEngine._run_fence_pause(r6_engine, "req-missing", commit_epoch=2, timeout=1.0),  # type: ignore[arg-type]
            {"fenced": False, "request_not_found": True},
        )

        mr_omni = object.__new__(AsyncOmni)
        mr_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        mr_omni.request_states = {"int-mr": ClientRequestState("int-mr", external_request_id="ext-mr")}
        mr_omni._engine_core_rpc = AsyncMock(
            return_value=[[{"fenced": True, "commit_epoch": 2}, {"fenced": False, "request_not_found": True}]]
        )
        mr_res = await AsyncOmni.fence_pause(mr_omni, "ext-mr", commit_epoch=2)
        self.assertEqual(mr_res, {"fenced": True, "commit_epoch": 2})

        mr_omni._engine_core_rpc = AsyncMock(
            return_value=[[{"fenced": False, "request_not_found": True}, {"fenced": False, "request_not_found": True}]]
        )
        mr_missing = await AsyncOmni.fence_pause(mr_omni, "ext-mr", commit_epoch=2)
        self.assertEqual(mr_missing, {"fenced": False, "commit_epoch": 2, "reason": "request_not_found"})

    async def test_round10_orchestrator_bound_routing_pre_abort_release_and_idle_sleep(self):
        # Astra #6: Orchestrator._handle_collective_rpc routes request-scoped diffusion pause/release RPCs
        # ONLY to pool.get_bound_replica_id(request_id) without touching busy non-owning replicas.
        routed_replicas: list[tuple[int, str]] = []

        class _TwoReplicaPool:
            stage_id = 0
            stage_type = "diffusion"

            def live_replica_ids(self) -> list[int]:
                return [0, 1]

            def get_bound_replica_id(self, req_id: str) -> int | None:
                return 0 if req_id == "req-bound-0" else None

            async def collective_rpc(
                self,
                *,
                replica_id: int,
                method: str,
                timeout: float | None = None,
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                if replica_id == 1:
                    raise AssertionError(f"Busy non-owning replica 1 should not receive {method}")
                routed_replicas.append((replica_id, method))
                if method == "check_request_released":
                    return {"request_id": args[0], "released": True}
                return {"fenced": method == "fence_pause", "commit_epoch": 2}

        orch = object.__new__(Orchestrator)
        orch.weight_sharing = None
        orch.stage_pools = [_TwoReplicaPool()]  # type: ignore[list-item]
        orch.num_stages = 1
        orch._stage_input_processors = {}
        orch.rpc_async_queue = asyncio.Queue()

        for rpc_id, method, rpc_args in (
            ("rpc-1", "fence_pause", ("req-bound-0", 2)),
            ("rpc-2", "unfence_pause", ("req-bound-0",)),
            ("rpc-3", "check_request_released", ("req-bound-0",)),
        ):
            await Orchestrator._handle_collective_rpc(
                orch,
                CollectiveRPCRequestMessage(
                    rpc_id=rpc_id,
                    method=method,
                    timeout=1.0,
                    args=rpc_args,
                    kwargs={},
                    stage_ids=[0],
                ),
            )
            msg = orch.rpc_async_queue.get_nowait()
            self.assertEqual(msg.stage_ids, [0])
            self.assertEqual(len(msg.results), 1)
        self.assertEqual(
            routed_replicas,
            [(0, "fence_pause"), (0, "unfence_pause"), (0, "check_request_released")],
        )

        # Fallback when bound_replica_id is None hits all live replicas safely.
        with self.assertRaisesRegex(AssertionError, "Busy non-owning replica 1"):
            await Orchestrator._handle_collective_rpc(
                orch,
                CollectiveRPCRequestMessage(
                    rpc_id="rpc-4",
                    method="fence_pause",
                    timeout=1.0,
                    args=("req-unbound", 2),
                    kwargs={},
                    stage_ids=[0],
                ),
            )

        # AsyncOmni.unfence_pause verifies check_request_released BEFORE _abort and returns released=True,
        # skipping redundant post-abort verification in _PauseSession.unfence.
        call_seq: list[str] = []

        @dataclass
        class _R10Metrics:
            e2e_done: set[str] = field(default_factory=set)

        r10_state = ClientRequestState("int-r10", external_request_id="ext-r10")
        r10_state.pause_detached = True
        r10_state.metrics = _R10Metrics()  # type: ignore[assignment]
        r10_omni = object.__new__(AsyncOmni)
        r10_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        r10_omni.request_states = {"int-r10": r10_state}

        async def _fake_core_rpc(method, **kwargs):
            call_seq.append(f"core:{method}")
            return [None]

        async def _fake_collective_rpc(method, **kwargs):
            call_seq.append(f"rpc:{method}")
            return [{"request_id": "int-r10", "released": True}]

        async def _fake_abort(req_ids, *, timeout=None):
            call_seq.append("abort")

        r10_omni._engine_core_rpc = AsyncMock(side_effect=_fake_core_rpc)
        r10_omni.collective_rpc = AsyncMock(side_effect=_fake_collective_rpc)
        r10_omni._abort = AsyncMock(side_effect=_fake_abort)
        r10_omni.complete_pause_detach = Mock(side_effect=lambda rid: r10_omni.request_states.clear())

        async def _bound_unfence(req_id, *, complete_publish=False, timeout=None):
            return await AsyncOmni.unfence_pause(r10_omni, req_id, complete_publish=complete_publish, timeout=timeout)

        r10_omni.unfence_pause = _bound_unfence  # type: ignore[method-assign]
        r10_pause = _PauseSession(self.backend, "world-r10", "ext-r10", backend_timeout=0.05)
        r10_pause.detach(Mock(aclose=AsyncMock()), r10_omni)
        await r10_pause.close_detached(complete_publish=True)
        self.assertEqual(call_seq, ["core:unfence_pause", "rpc:check_request_released", "abort"])
        self.assertEqual(r10_omni.collective_rpc.await_count, 1)
        r10_omni.complete_pause_detach.assert_called_once_with("ext-r10")

        # AsyncOmni.unfence_pause raises WITHOUT calling _abort when check_request_released returns False.
        r10_omni.request_states = {"int-r10": ClientRequestState("int-r10", external_request_id="ext-r10")}
        r10_omni._abort.reset_mock()
        r10_omni.collective_rpc = AsyncMock(return_value=[{"request_id": "int-r10", "released": False}])
        with self.assertRaisesRegex(RuntimeError, "Worker still holds published pause request int-r10"):
            await AsyncOmni.unfence_pause(r10_omni, "ext-r10", complete_publish=True, timeout=0.05)
        r10_omni._abort.assert_not_awaited()

        # Astra W14: complete_pause_detach triggers _arm_idle_sleep only when request_states becomes empty.
        w14_state_1 = ClientRequestState("int-w14-1", external_request_id="ext-w14-1")
        w14_state_1.pause_detached = True
        w14_state_2 = ClientRequestState("int-w14-2", external_request_id="ext-w14-2")
        w14_state_2.pause_detached = True
        w14_omni = object.__new__(AsyncOmni)
        w14_omni.request_states = {"int-w14-1": w14_state_1, "int-w14-2": w14_state_2}
        w14_omni._arm_idle_sleep = Mock()
        w14_omni._log_summary_and_cleanup = Mock(side_effect=lambda rid, **kw: w14_omni.request_states.pop(rid, None))
        AsyncOmniBase.complete_pause_detach(w14_omni, "ext-w14-1")
        w14_omni._arm_idle_sleep.assert_not_called()
        AsyncOmniBase.complete_pause_detach(w14_omni, "ext-w14-2")
        w14_omni._arm_idle_sleep.assert_called_once()

    async def test_round11_post_abort_replica_hint_and_abort_idle_sleep(self):
        # Astra BLOCKING #6: Orchestrator retains bound replica hints across _abort_request_ids / _release_request_bindings
        # so check_request_released after session.stop / TTL abort still targets ONLY replica 0, never busy replica 1.
        routed_calls: list[tuple[int, str, str]] = []

        class _ReleasableTwoReplicaPool:
            stage_id = 0
            stage_type = "diffusion"
            final_output = False

            def __init__(self) -> None:
                self._bindings: dict[str, int] = {"req-abort-0": 0}

            def live_replica_ids(self) -> list[int]:
                return [0, 1]

            def get_bound_replica_id(self, req_id: str) -> int | None:
                return self._bindings.get(req_id)

            async def abort_requests(self, request_ids: list[str]) -> list[Any]:
                return []

            def release_bindings(self, request_ids: list[str]) -> None:
                for rid in request_ids:
                    self._bindings.pop(rid, None)

            async def collective_rpc(
                self,
                *,
                replica_id: int,
                method: str,
                timeout: float | None = None,
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                req_id = args[0] if args else (kwargs or {}).get("request_id", "")
                if replica_id == 1 and req_id == "req-abort-0":
                    raise AssertionError("Busy non-owning replica 1 must not receive post-abort RPC")
                routed_calls.append((replica_id, method, str(req_id)))
                return {"request_id": req_id, "released": True}

        pool = _ReleasableTwoReplicaPool()
        orch = object.__new__(Orchestrator)
        orch.weight_sharing = None
        orch.stage_pools = [pool]  # type: ignore[list-item]
        orch.num_stages = 1
        orch._stage_input_processors = {}
        orch.request_states = {}
        orch.rpc_async_queue = asyncio.Queue()
        orch._released_replica_hints = OrderedDict()

        await Orchestrator._abort_request_ids(orch, ["req-abort-0"])
        self.assertIsNone(pool.get_bound_replica_id("req-abort-0"))
        self.assertEqual(orch._released_replica_hints[(0, "req-abort-0")], (0, None))
        self.assertEqual(orch._pending_release_replicas, {})

        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-post-abort",
                method="check_request_released",
                timeout=1.0,
                args=("req-abort-0",),
                kwargs={},
                stage_ids=[0],
            ),
        )
        msg = orch.rpc_async_queue.get_nowait()
        self.assertEqual(msg.results, [{"request_id": "req-abort-0", "released": True}])
        self.assertEqual(routed_calls, [(0, "check_request_released", "req-abort-0")])

        # Also test _release_request_bindings remembers hint, and never-bound request still broadcasts.
        pool._bindings["req-rel-0"] = 0
        Orchestrator._release_request_bindings(orch, ["req-rel-0"])
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-post-rel",
                method="check_request_released",
                timeout=1.0,
                args=("req-rel-0",),
                kwargs={},
                stage_ids=[0],
            ),
        )
        orch.rpc_async_queue.get_nowait()
        self.assertEqual(
            routed_calls,
            [(0, "check_request_released", "req-abort-0"), (0, "check_request_released", "req-rel-0")],
        )

        routed_calls.clear()
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-never-bound",
                method="check_request_released",
                timeout=1.0,
                args=("req-never-bound",),
                kwargs={},
                stage_ids=[0],
            ),
        )
        orch.rpc_async_queue.get_nowait()
        self.assertEqual(
            routed_calls,
            [(0, "check_request_released", "req-never-bound"), (1, "check_request_released", "req-never-bound")],
        )

        # Gemini W14-abort-path: AsyncOmni.abort() triggers _arm_idle_sleep only when pause_detached
        # cleanup leaves request_states empty.
        st_1 = ClientRequestState("int-a1", external_request_id="ext-a1")
        st_1.pause_detached = True
        st_2 = ClientRequestState("int-a2", external_request_id="ext-a2")
        st_2.pause_detached = True
        abort_omni = object.__new__(AsyncOmni)
        abort_omni.request_states = {"int-a1": st_1, "int-a2": st_2}
        abort_omni._settle_pending_submits = AsyncMock()
        abort_omni._abort = AsyncMock()
        abort_omni._verify_detached_request_released = AsyncMock(return_value=True)
        abort_omni._arm_idle_sleep = Mock()
        abort_omni._log_summary_and_cleanup = Mock(
            side_effect=lambda rid, **kw: abort_omni.request_states.pop(rid, None)
        )
        await AsyncOmni.abort(abort_omni, "ext-a1", timeout=0.5)
        abort_omni._arm_idle_sleep.assert_not_called()
        await AsyncOmni.abort(abort_omni, "ext-a2", timeout=0.5)
        abort_omni._arm_idle_sleep.assert_called_once()

    async def test_round12_pending_release_lru_isolation_and_offline_bound_replica(self):
        # Astra BLOCKING #6 (Part 1): 4100+ normal _release_request_bindings completions rotate
        # _released_replica_hints (4096 LRU) WITHOUT evicting an unconfirmed aborted/paused request
        # in _pending_release_replicas, and post-abort check_request_released promotion cleans up pending.
        routed_calls: list[tuple[int, str, str]] = []

        class _TwoReplicaPinPool:
            stage_id = 0
            stage_type = "diffusion"
            final_output = False

            def __init__(self) -> None:
                self._bindings: dict[str, int] = {"req-pinned": 0}
                self._live: list[int] = [0, 1]

            def live_replica_ids(self) -> list[int]:
                return list(self._live)

            def get_bound_replica_id(self, req_id: str) -> int | None:
                return self._bindings.get(req_id)

            async def abort_requests(self, request_ids: list[str]) -> list[Any]:
                return []

            def release_bindings(self, request_ids: list[str]) -> None:
                for rid in request_ids:
                    self._bindings.pop(rid, None)

            async def collective_rpc(
                self,
                *,
                replica_id: int,
                method: str,
                timeout: float | None = None,
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                req_id = str(args[0] if args else (kwargs or {}).get("request_id", ""))
                if replica_id == 1:
                    raise AssertionError(f"Busy non-owning replica 1 must not receive {method}({req_id})")
                routed_calls.append((replica_id, method, req_id))
                if method == "check_request_released":
                    return {"request_id": req_id, "released": True}
                return {"fenced": True, "commit_epoch": 1}

        pool = _TwoReplicaPinPool()
        orch = object.__new__(Orchestrator)
        orch.weight_sharing = None
        orch.stage_pools = [pool]  # type: ignore[list-item]
        orch.num_stages = 1
        orch._stage_input_processors = {}
        orch.request_states = {}
        orch.rpc_async_queue = asyncio.Queue()

        # Pin req-pinned via fence_pause before _abort_request_ids so it enters _pending_release_replicas.
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-pin-fence",
                method="fence_pause",
                timeout=1.0,
                args=("req-pinned", 1),
                kwargs={},
                stage_ids=[0],
            ),
        )
        orch.rpc_async_queue.get_nowait()
        routed_calls.clear()
        await Orchestrator._abort_request_ids(orch, ["req-pinned"])
        self.assertEqual(orch._pending_release_replicas[(0, "req-pinned")], (0, None))

        # Rotate _released_replica_hints past 4096 via normal completions AND ordinary aborts.
        for idx in range(4105):
            normal_rid = f"req-normal-{idx}"
            pool._bindings[normal_rid] = idx % 2
            if idx % 2 == 0:
                Orchestrator._release_request_bindings(orch, [normal_rid])
            else:
                await Orchestrator._abort_request_ids(orch, [normal_rid])
        self.assertEqual(len(orch._released_replica_hints), 4096)
        self.assertNotIn((0, "req-normal-0"), orch._released_replica_hints)
        self.assertEqual(list(orch._pending_release_replicas.keys()), [(0, "req-pinned")])

        # Unconfirmed pinned request still routes ONLY to replica 0 and never touches replica 1;
        # once confirmed released, it moves to _released_replica_hints and leaves _pending_release_replicas.
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-pinned-release",
                method="check_request_released",
                timeout=1.0,
                args=("req-pinned",),
                kwargs={},
                stage_ids=[0],
            ),
        )
        pinned_msg = orch.rpc_async_queue.get_nowait()
        self.assertEqual(pinned_msg.results, [{"request_id": "req-pinned", "released": True}])
        self.assertEqual(routed_calls, [(0, "check_request_released", "req-pinned")])
        self.assertNotIn((0, "req-pinned"), orch._pending_release_replicas)
        self.assertEqual(orch._released_replica_hints[(0, "req-pinned")], (0, None))

        # Astra BLOCKING #6 (Part 2): when known owning replica 0 goes offline (live=[1]),
        # check_request_released / fence_pause / unfence_pause NEVER call replica 1 and fail explicitly.
        pool._bindings["req-offline"] = 0
        await Orchestrator._abort_request_ids(orch, ["req-offline"])
        pool._live = [1]
        routed_calls.clear()

        for rpc_id, method, expected in (
            (
                "rpc-off-check",
                "check_request_released",
                {"request_id": "req-offline", "released": False, "error": "Bound replica 0 is unavailable"},
            ),
            (
                "rpc-off-fence",
                "fence_pause",
                {"fenced": False, "unfenced": False, "error": "Bound replica 0 is unavailable"},
            ),
            (
                "rpc-off-unfence",
                "unfence_pause",
                {"fenced": False, "unfenced": False, "error": "Bound replica 0 is unavailable"},
            ),
        ):
            await Orchestrator._handle_collective_rpc(
                orch,
                CollectiveRPCRequestMessage(
                    rpc_id=rpc_id,
                    method=method,
                    timeout=1.0,
                    args=("req-offline",),
                    kwargs={},
                    stage_ids=[0],
                ),
            )
            off_msg = orch.rpc_async_queue.get_nowait()
            self.assertEqual(off_msg.stage_ids, [0])
            self.assertEqual(off_msg.results, [expected])
        self.assertEqual(routed_calls, [])

        # AsyncOmni._verify_detached_request_released treats that offline bound replica error as False.
        off_omni = object.__new__(AsyncOmni)
        off_omni.engine = Mock(stage_configs=[_StubStageConfig()])
        off_omni.collective_rpc = AsyncMock(
            return_value=[{"request_id": "req-offline", "released": False, "error": "Bound replica 0 is unavailable"}]
        )
        self.assertFalse(await AsyncOmni._verify_detached_request_released(off_omni, "req-offline", timeout=0.05))

    async def test_round13_distributed_unregister_hint_pause_only_pending_and_reap_guard(self):
        # (a) & (b): ordinary _abort_request_ids never touches _pending_release_replicas;
        # pause-pinned requests stay bounded at 4096 in _pending_release_replicas OrderedDict.
        orch_bound = object.__new__(Orchestrator)

        class _BoundPool:
            stage_id = 0
            stage_type = "diffusion"
            final_output = False

            def __init__(self) -> None:
                self._bindings: dict[str, int] = {}

            def live_replica_ids(self) -> list[int]:
                return [0, 1]

            def get_bound_replica_id(self, req_id: str) -> int | None:
                return self._bindings.get(req_id)

            async def abort_requests(self, request_ids: list[str]) -> list[Any]:
                return []

            def release_bindings(self, request_ids: list[str]) -> None:
                for rid in request_ids:
                    self._bindings.pop(rid, None)

            async def collective_rpc(self, *, replica_id: int, method: str, **kwargs: Any) -> Any:
                req_id = (kwargs.get("args") or ("",))[0]
                if method == "check_request_released":
                    return {"request_id": req_id, "released": True}
                return {"fenced": True, "commit_epoch": 1}

        bpool = _BoundPool()
        orch_bound.weight_sharing = None
        orch_bound.stage_pools = [bpool]  # type: ignore[list-item]
        orch_bound.num_stages = 1
        orch_bound._stage_input_processors = {}
        orch_bound.request_states = {}
        orch_bound.rpc_async_queue = asyncio.Queue()

        for i in range(5):
            bpool._bindings[f"ord-{i}"] = 0
            await Orchestrator._abort_request_ids(orch_bound, [f"ord-{i}"])
        self.assertEqual(len(orch_bound._pending_release_replicas), 0)
        self.assertEqual(len(orch_bound._released_replica_hints), 5)

        for i in range(4102):
            rid = f"paused-{i}"
            bpool._bindings[rid] = i % 2
            await Orchestrator._handle_collective_rpc(
                orch_bound,
                CollectiveRPCRequestMessage(
                    rpc_id=f"f-{i}",
                    method="fence_pause",
                    timeout=1.0,
                    args=(rid, 1),
                    kwargs={},
                    stage_ids=[0],
                ),
            )
            orch_bound.rpc_async_queue.get_nowait()
        self.assertIsInstance(orch_bound._pending_release_replicas, OrderedDict)
        self.assertEqual(len(orch_bound._pending_release_replicas), 4096)
        self.assertNotIn((0, "paused-0"), orch_bound._pending_release_replicas)

        # (c) Real MembershipController.handle_unregister with distributed StagePool._affinity + invalidate_addr
        # preserves replica hint even BEFORE cleanup_callback runs, preventing broadcast to surviving replica 1.
        @dataclass
        class _DistClient:
            stage_type: str
            client_addresses: dict[str, str]
            collective_rpc_async: AsyncMock
            shutdown: Mock = field(default_factory=Mock)

            async def abort_requests_async(self, req_ids: list[str], *, timeout: float | None = None) -> list[Any]:
                return []

            def release_request_resources(self, req_ids: list[str]) -> None:
                return None

        c0 = _DistClient(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://rep-0"},
            collective_rpc_async=AsyncMock(return_value={"request_id": "req-dist-0", "released": True}),
        )
        c1 = _DistClient(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://rep-1"},
            collective_rpc_async=AsyncMock(side_effect=AssertionError("Surviving replica 1 must not be queried")),
        )
        dist_pool = StagePool(0, [c0, c1])  # type: ignore[list-item]
        dist_pool._affinity["req-dist-0"] = "tcp://rep-0"

        dist_orch = object.__new__(Orchestrator)
        dist_orch.weight_sharing = None
        dist_orch.stage_pools = [dist_pool]
        dist_orch.num_stages = 1
        dist_orch._stage_input_processors = {}
        dist_orch.request_states = {}
        dist_orch.rpc_async_queue = asyncio.Queue()

        removed_entered = asyncio.Event()
        removed_release = asyncio.Event()

        async def _slow_removed(stage_id: int, replica_id: int) -> None:
            removed_entered.set()
            await removed_release.wait()

        with patch("vllm_omni.engine.membership_controller.OmniCoordClientForHub", return_value=Mock()):
            mc = MembershipController(
                [dist_pool],
                "tcp://127.0.0.1:0",
                load_balancer_factory=lambda: Mock(),
                remote_replica_factory=Mock(),
            )
        mc._replica_removed_callback = _slow_removed
        unreg_task = asyncio.create_task(
            mc.handle_unregister(
                0,
                "tcp://rep-0",
                cleanup_callback=lambda rids: Orchestrator._abort_request_ids(dist_orch, rids),  # type: ignore[arg-type,return-value]
            )
        )
        try:
            await asyncio.wait_for(removed_entered.wait(), timeout=2.0)
            self.assertEqual(dist_pool.get_unregistered_replica_hint("req-dist-0"), (0, 1))
            await Orchestrator._handle_collective_rpc(
                dist_orch,
                CollectiveRPCRequestMessage(
                    rpc_id="rpc-during-unreg",
                    method="check_request_released",
                    timeout=1.0,
                    args=("req-dist-0",),
                    kwargs={},
                    stage_ids=[0],
                ),
            )
            mid_msg = dist_orch.rpc_async_queue.get_nowait()
            self.assertEqual(
                mid_msg.results,
                [{"request_id": "req-dist-0", "released": False, "error": "Bound replica 0 is unavailable"}],
            )
            c1.collective_rpc_async.assert_not_awaited()
        finally:
            removed_release.set()
            await asyncio.wait_for(unreg_task, timeout=2.0)

        self.assertIsNone(dist_pool.get_unregistered_replica_hint("req-dist-0"))
        self.assertEqual(dist_orch._released_replica_hints[(0, "req-dist-0")], (0, 1))
        await Orchestrator._handle_collective_rpc(
            dist_orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-after-unreg",
                method="check_request_released",
                timeout=1.0,
                args=("req-dist-0",),
                kwargs={},
                stage_ids=[0],
            ),
        )
        after_msg = dist_orch.rpc_async_queue.get_nowait()
        self.assertEqual(
            after_msg.results,
            [{"request_id": "req-dist-0", "released": False, "error": "Bound replica 0 is unavailable"}],
        )
        c1.collective_rpc_async.assert_not_awaited()

        # (d) Concurrent _reap_expired_pauses() calls only execute abort / discard once per expired pause.
        reap_started = asyncio.Event()
        reap_release = asyncio.Event()

        async def _slow_abort(request_id: str, *, timeout: float | None = None) -> None:
            reap_started.set()
            await reap_release.wait()

        reap_engine = _StubEngine(aborted=asyncio.Event(), abort=AsyncMock(side_effect=_slow_abort))
        self.backend.discard.side_effect = None
        self.backend.discard.reset_mock()
        reap_handler = Handler(
            reap_engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=0.01,
        )
        reap_pause = _PauseSession(self.backend, "world-reap-dup", "req-reap-dup")
        reap_pause.ticket = "ticket-reap-dup"
        reap_pause.detach(Mock(aclose=AsyncMock()), reap_engine)
        reap_pause.attached = False
        reap_pause.detached_at = time.monotonic() - 1.0
        reap_key = ("world-reap-dup", reap_pause.token)
        reap_handler._pending[reap_key] = reap_pause

        t1 = asyncio.create_task(reap_handler._reap_expired_pauses())
        try:
            await asyncio.wait_for(reap_started.wait(), timeout=2.0)
            self.assertTrue(reap_pause.reaping)
            t2 = asyncio.create_task(reap_handler._reap_expired_pauses())
            await t2
        finally:
            reap_release.set()
            await asyncio.wait_for(t1, timeout=2.0)
        reap_engine.abort.assert_awaited_once()
        self.backend.discard.assert_awaited_once_with("ticket-reap-dup")
        self.assertEqual(reap_handler._pending, {})

    async def test_round14_replica_instance_reuse_rejected_and_reap_cancel_reconnect_safe(self):
        # (a) Real MembershipController.handle_unregister on slot 0 followed by re-registering a NEW client
        # at reused slot 0 must reject check_request_released / fence_pause / unfence_pause for old request
        # with "...instance changed" without ever contacting the replacement client.
        @dataclass
        class _ReuseClient:
            stage_type: str
            client_addresses: dict[str, str]
            collective_rpc_async: AsyncMock
            shutdown: Mock = field(default_factory=Mock)

            async def abort_requests_async(self, req_ids: list[str], *, timeout: float | None = None) -> list[Any]:
                return []

            def release_request_resources(self, req_ids: list[str]) -> None:
                return None

        old_c0 = _ReuseClient(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://rep-old-0"},
            collective_rpc_async=AsyncMock(return_value={"request_id": "req-reuse-0", "released": True}),
        )
        c1 = _ReuseClient(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://rep-1"},
            collective_rpc_async=AsyncMock(side_effect=AssertionError("Non-owning replica 1 must not be queried")),
        )
        reuse_pool = StagePool(0, [old_c0, c1])  # type: ignore[list-item]
        reuse_pool._affinity["req-reuse-0"] = "tcp://rep-old-0"

        reuse_orch = object.__new__(Orchestrator)
        reuse_orch.weight_sharing = None
        reuse_orch.stage_pools = [reuse_pool]
        reuse_orch.num_stages = 1
        reuse_orch._stage_input_processors = {}
        reuse_orch.request_states = {}
        reuse_orch.rpc_async_queue = asyncio.Queue()

        with patch("vllm_omni.engine.membership_controller.OmniCoordClientForHub", return_value=Mock()):
            mc = MembershipController(
                [reuse_pool],
                "tcp://127.0.0.1:0",
                load_balancer_factory=lambda: Mock(),
                remote_replica_factory=Mock(),
            )
        await mc.handle_unregister(
            0,
            "tcp://rep-old-0",
            cleanup_callback=lambda rids: Orchestrator._abort_request_ids(reuse_orch, rids),  # type: ignore[arg-type,return-value]
        )

        # Re-register a replacement replica reusing slot 0!
        new_c0 = _ReuseClient(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://rep-new-0"},
            collective_rpc_async=AsyncMock(side_effect=AssertionError("Replacement slot-0 client must not be queried")),
        )
        assigned_slot = reuse_pool.add_client("tcp://rep-new-0", new_c0, replica_id=0)
        self.assertEqual(assigned_slot, 0)
        self.assertNotEqual(reuse_pool.get_replica_instance_id(0), 1)

        for rpc_id, method, args, expected in (
            (
                "rpc-reuse-check",
                "check_request_released",
                ("req-reuse-0",),
                {"request_id": "req-reuse-0", "released": False, "error": "Bound replica 0 instance changed"},
            ),
            (
                "rpc-reuse-fence",
                "fence_pause",
                ("req-reuse-0", 2),
                {"fenced": False, "unfenced": False, "error": "Bound replica 0 instance changed"},
            ),
            (
                "rpc-reuse-unfence",
                "unfence_pause",
                ("req-reuse-0",),
                {"fenced": False, "unfenced": False, "error": "Bound replica 0 instance changed"},
            ),
        ):
            await Orchestrator._handle_collective_rpc(
                reuse_orch,
                CollectiveRPCRequestMessage(
                    rpc_id=rpc_id,
                    method=method,
                    timeout=1.0,
                    args=args,
                    kwargs={},
                    stage_ids=[0],
                ),
            )
            msg = reuse_orch.rpc_async_queue.get_nowait()
            self.assertEqual(msg.results, [expected])
        new_c0.collective_rpc_async.assert_not_awaited()
        c1.collective_rpc_async.assert_not_awaited()

        # (b) CancelledError during abort_video_request or backend.discard resets pause.reaping=False in finally
        # so a subsequent _reap_expired_pauses() call completes cleanup; and while reaping/stopped, reconnect
        # is rejected without cancelling the reap task.
        cancel_started = asyncio.Event()
        abort_calls = 0

        async def _abort_cancel_once(request_id: str, *, timeout: float | None = None) -> None:
            nonlocal abort_calls
            abort_calls += 1
            if abort_calls == 1:
                cancel_started.set()
                await asyncio.Future()

        self.backend.discard.side_effect = None
        self.backend.discard.reset_mock()
        r14_engine = _StubEngine(aborted=asyncio.Event(), abort=AsyncMock(side_effect=_abort_cancel_once))
        r14_handler = Handler(
            r14_engine,
            proxy_spec=ProxyStreamSpec(2, 2, 24, 1, 1, 1, 1, "proxy", "boot"),
            pause_backend=self.backend,
            pause_ttl_s=0.01,
        )
        r14_pause = _PauseSession(self.backend, "world-r14-c", "req-r14-c")
        r14_pause.ticket = "ticket-r14-c"
        r14_pause.detach(Mock(aclose=AsyncMock()), r14_engine)
        r14_pause.attached = False
        r14_pause.detached_at = time.monotonic() - 1.0
        r14_key = ("world-r14-c", r14_pause.token)
        r14_handler._pending[r14_key] = r14_pause

        reap_task = asyncio.create_task(r14_handler._reap_expired_pauses())
        await asyncio.wait_for(cancel_started.wait(), timeout=2.0)
        self.assertTrue(r14_pause.reaping)

        # While reaping=True, session.reconnect is rejected cleanly and does not cancel reap_task.
        bg_reap_marker = asyncio.create_task(asyncio.sleep(10.0))
        r14_handler._reap_tasks[r14_key] = bg_reap_marker
        ws_reject = Socket(reconnect=dict(world_id="world-r14-c", session_token=r14_pause.token))
        await asyncio.wait_for(r14_handler.handle_session(ws_reject), timeout=2.0)
        self.assertEqual(ws_reject.messages[-1]["type"], "error")
        self.assertFalse(bg_reap_marker.done())
        bg_reap_marker.cancel()
        await asyncio.gather(bg_reap_marker, return_exceptions=True)

        # Cancel reap_task mid-abort: finally restores reaping=False so retry completes cleanup.
        reap_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await reap_task
        self.assertFalse(r14_pause.reaping)
        self.assertIn(r14_key, r14_handler._pending)

        # Also test CancelledError during backend.discard resets reaping=False so retry finishes cleanup.
        discard_started = asyncio.Event()
        discard_calls = 0

        async def _discard_cancel_once(ticket: Any) -> None:
            nonlocal discard_calls
            discard_calls += 1
            if discard_calls == 1:
                discard_started.set()
                await asyncio.Future()

        self.backend.discard.side_effect = _discard_cancel_once
        r14_pause.detached_at = time.monotonic() - 1.0
        reap_task2 = asyncio.create_task(r14_handler._reap_expired_pauses())
        await asyncio.wait_for(discard_started.wait(), timeout=2.0)
        reap_task2.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await reap_task2
        self.assertFalse(r14_pause.reaping)
        self.assertEqual(r14_pause.ticket, "ticket-r14-c")

        # Stopped pause also rejects session.reconnect cleanly.
        self.assertTrue(r14_pause.stopped)
        ws_stopped = Socket(reconnect=dict(world_id="world-r14-c", session_token=r14_pause.token))
        await asyncio.wait_for(r14_handler.handle_session(ws_stopped), timeout=2.0)
        self.assertEqual(ws_stopped.messages[-1]["type"], "error")

        # Final reap completes discard and pops _pending.
        r14_pause.detached_at = time.monotonic() - 1.0
        await r14_handler._reap_expired_pauses()
        self.assertEqual(r14_handler._pending, {})
        self.assertEqual(discard_calls, 2)

    async def test_round15_dual_diffusion_stage_one_stage_all_replicas_offline_fails_release(self):
        @dataclass
        class _StageClientStub:
            stage_type: str
            client_addresses: dict[str, str]
            collective_rpc_async: AsyncMock
            shutdown: Mock = field(default_factory=Mock)

            async def abort_requests_async(self, req_ids: list[str], *, timeout: float | None = None) -> list[Any]:
                return []

            def release_request_resources(self, req_ids: list[str]) -> None:
                return None

        c_s0 = _StageClientStub(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://stage0-rep0"},
            collective_rpc_async=AsyncMock(return_value={"request_id": "req-s0-bound", "released": True}),
        )
        c_s1 = _StageClientStub(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://stage1-rep0"},
            collective_rpc_async=AsyncMock(
                side_effect=lambda **kw: {"request_id": kw["args"][0], "released": True},
            ),
        )
        stage0_pool = StagePool(0, [c_s0])  # type: ignore[list-item]
        stage1_pool = StagePool(1, [c_s1])  # type: ignore[list-item]
        stage0_pool._affinity["req-s0-bound"] = "tcp://stage0-rep0"
        stage1_pool._affinity["req-s0-bound"] = "tcp://stage1-rep0"

        orch = object.__new__(Orchestrator)
        orch.weight_sharing = None
        orch.stage_pools = [stage0_pool, stage1_pool]
        orch.num_stages = 2
        orch._stage_input_processors = {}
        orch.request_states = {}
        orch.rpc_async_queue = asyncio.Queue()

        with patch("vllm_omni.engine.membership_controller.OmniCoordClientForHub", return_value=Mock()):
            mc = MembershipController(
                [stage0_pool, stage1_pool],
                "tcp://127.0.0.1:0",
                load_balancer_factory=lambda: Mock(),
                remote_replica_factory=Mock(),
            )
        await mc.handle_unregister(
            0,
            "tcp://stage0-rep0",
            cleanup_callback=lambda rids: Orchestrator._abort_request_ids(orch, rids),  # type: ignore[arg-type,return-value]
        )

        # Stage 0 now has 0 live replicas -> stage_type is None, while last_stage_type remains "diffusion".
        self.assertIsNone(stage0_pool.stage_type)
        self.assertEqual(stage0_pool.last_stage_type, "diffusion")
        self.assertEqual(stage0_pool.live_replica_ids(), [])

        # (a) Request bound to Stage 0 before Stage 0 went completely offline fails cleanly without dropping stage 0.
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-s0-bound",
                method="check_request_released",
                timeout=1.0,
                args=("req-s0-bound",),
                kwargs={},
                stage_ids=[0, 1],
            ),
        )
        bound_msg = orch.rpc_async_queue.get_nowait()
        self.assertEqual(bound_msg.stage_ids, [0, 1])
        self.assertEqual(
            bound_msg.results,
            [
                {"request_id": "req-s0-bound", "released": False, "error": "Bound replica 0 is unavailable"},
                {"request_id": "req-s0-bound", "released": True},
            ],
        )

        # (b) Unbound/new request when Stage 0 has 0 live replicas fails Stage 0 explicitly instead of skipping it.
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-s0-unbound",
                method="check_request_released",
                timeout=1.0,
                args=("req-unbound-s0",),
                kwargs={},
                stage_ids=[0, 1],
            ),
        )
        unbound_msg = orch.rpc_async_queue.get_nowait()
        self.assertEqual(unbound_msg.stage_ids, [0, 1])
        self.assertEqual(
            unbound_msg.results,
            [
                {"request_id": "req-unbound-s0", "released": False, "error": "Stage 0 has no live replicas"},
                {"request_id": "req-unbound-s0", "released": True},
            ],
        )

        # Verify AsyncOmni._verify_detached_request_released returns False on both offline-stage and missing-reply results.
        dual_omni = object.__new__(AsyncOmni)
        dual_omni.engine = Mock(stage_configs=[_StubStageConfig(), _StubStageConfig()])
        dual_omni.request_states = {"req-s0-bound": ClientRequestState("req-s0-bound", external_request_id="ext-s0")}
        dual_omni.collective_rpc = AsyncMock(return_value=bound_msg.results)
        self.assertFalse(await AsyncOmni._verify_detached_request_released(dual_omni, "req-s0-bound", timeout=0.05))

        dual_omni.collective_rpc = AsyncMock(return_value=unbound_msg.results)
        self.assertFalse(await AsyncOmni._verify_detached_request_released(dual_omni, "req-unbound-s0", timeout=0.05))

        # Missing stage reply (stage 0 returns [] while stage 1 returns released/fenced) also fails closed.
        dual_omni.collective_rpc = AsyncMock(
            side_effect=lambda *a, stage_ids=None, **kw: (
                [] if stage_ids == [0] else [{"request_id": "req-unbound-s0", "released": True}]
            )
        )
        self.assertFalse(await AsyncOmni._verify_detached_request_released(dual_omni, "req-unbound-s0", timeout=0.05))

        dual_omni._engine_core_rpc = AsyncMock(
            side_effect=lambda *a, stage_ids=None, **kw: []
            if stage_ids == [0]
            else [{"fenced": True, "commit_epoch": 2}]
        )
        self.assertEqual(
            await AsyncOmni.fence_pause(dual_omni, "ext-s0", commit_epoch=2),
            {"fenced": False, "commit_epoch": 2},
        )

    async def test_round16_initial_empty_stage_pool_and_per_stage_release_verification(self):
        @dataclass
        class _R16ClientStub:
            stage_type: str
            client_addresses: dict[str, str]
            collective_rpc_async: AsyncMock
            shutdown: Mock = field(default_factory=Mock)

        c1_0 = _R16ClientStub(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://stage1-rep0"},
            collective_rpc_async=AsyncMock(return_value={"request_id": "req-empty-s0", "released": True}),
        )
        c1_1 = _R16ClientStub(
            stage_type="diffusion",
            client_addresses={"input_address": "tcp://stage1-rep1"},
            collective_rpc_async=AsyncMock(return_value={"request_id": "req-empty-s0", "released": True}),
        )
        stage0_pool = StagePool(0, [])
        stage1_pool = StagePool(1, [c1_0, c1_1])  # type: ignore[list-item]
        self.assertIsNone(stage0_pool.stage_type)
        self.assertIsNone(stage0_pool._last_stage_type)
        self.assertEqual(stage0_pool.live_replica_ids(), [])

        orch = object.__new__(Orchestrator)
        orch.weight_sharing = None
        orch.stage_pools = [stage0_pool, stage1_pool]
        orch.num_stages = 2
        orch._stage_input_processors = {}
        orch.request_states = {}
        orch.rpc_async_queue = asyncio.Queue()

        # 1) Orchestrator._handle_collective_rpc with stage_ids=[0] emits explicit Stage 0 error.
        await Orchestrator._handle_collective_rpc(
            orch,
            CollectiveRPCRequestMessage(
                rpc_id="rpc-empty-s0",
                method="check_request_released",
                timeout=1.0,
                args=("req-empty-s0",),
                kwargs={},
                stage_ids=[0],
            ),
        )
        msg_s0 = orch.rpc_async_queue.get_nowait()
        self.assertEqual(msg_s0.stage_ids, [0])
        self.assertEqual(
            msg_s0.results,
            [{"request_id": "req-empty-s0", "released": False, "error": "Stage 0 has no live replicas"}],
        )

        # 2) AsyncOmni._verify_detached_request_released and serving_video._verify_request_released query
        # individually when len(diffusion_stage_ids) == 2 and fail closed even if one stage returns
        # 2 released=True entries while the empty stage returns 0 entries ([]) or an explicit error.
        queried_omni_stages: list[Any] = []

        async def _broken_or_empty_stage_collective_rpc(method, *, timeout=None, args=(), stage_ids=None, **kwargs):
            queried_omni_stages.append(stage_ids)
            if stage_ids == [1]:
                return []
            return [
                {"request_id": "req-empty-s0", "released": True},
                {"request_id": "req-empty-s0", "released": True},
            ]

        omni = object.__new__(AsyncOmni)
        omni.engine = Mock(stage_configs=[_StubStageConfig(), _StubStageConfig()])
        omni.request_states = {"req-empty-s0": ClientRequestState("req-empty-s0", external_request_id="ext-empty-s0")}
        omni.collective_rpc = AsyncMock(side_effect=_broken_or_empty_stage_collective_rpc)
        self.assertFalse(await AsyncOmni._verify_detached_request_released(omni, "req-empty-s0", timeout=0.05))
        self.assertEqual(queried_omni_stages[:2], [[0], [1]])

        queried_video_stages: list[Any] = []

        async def _broken_or_empty_stage_video_rpc(method, *, timeout=None, args=(), stage_ids=None, **kwargs):
            queried_video_stages.append(stage_ids)
            if stage_ids == [1]:
                return []
            return [
                {"request_id": "req-empty-s0", "released": True},
                {"request_id": "req-empty-s0", "released": True},
            ]

        video_client = _StubReleaseClient(
            request_states={},
            abort=AsyncMock(),
            collective_rpc=AsyncMock(side_effect=_broken_or_empty_stage_video_rpc),
            stage_configs=[_StubStageConfig(), _StubStageConfig()],
        )
        self.assertFalse(await _verify_request_released(video_client, "req-empty-s0", timeout=0.05))
        self.assertEqual(queried_video_stages[:2], [[0], [1]])

        # Also check through real Orchestrator._handle_collective_rpc (Stage 0 empty, Stage 1 has 2 live replicas).
        async def _orch_rpc(method, *, timeout=None, args=(), stage_ids=None, kwargs=None):
            await Orchestrator._handle_collective_rpc(
                orch,
                CollectiveRPCRequestMessage(
                    rpc_id=f"rpc-{method}-{stage_ids}",
                    method=method,
                    timeout=timeout or 1.0,
                    args=args,
                    kwargs=kwargs or {},
                    stage_ids=stage_ids,
                ),
            )
            return orch.rpc_async_queue.get_nowait().results

        omni.collective_rpc = AsyncMock(side_effect=_orch_rpc)
        self.assertFalse(await AsyncOmni._verify_detached_request_released(omni, "req-empty-s0", timeout=0.05))
        video_client.collective_rpc = AsyncMock(side_effect=_orch_rpc)
        self.assertFalse(await _verify_request_released(video_client, "req-empty-s0", timeout=0.05))

        # 3) AsyncOmni.fence_pause also returns fenced=False when Stage 0 is an initial empty pool
        # (and queries [0] and [1] individually when Stage 0 has 2 fenced replicas and Stage 1 is empty).
        omni._engine_core_rpc = AsyncMock(side_effect=_orch_rpc)
        c1_0.collective_rpc_async = AsyncMock(return_value={"fenced": True, "commit_epoch": 2})
        c1_1.collective_rpc_async = AsyncMock(return_value={"fenced": True, "commit_epoch": 2})
        fence_res = await AsyncOmni.fence_pause(omni, "ext-empty-s0", commit_epoch=2)
        self.assertEqual(fence_res.get("fenced"), False)
        self.assertEqual(omni._engine_core_rpc.await_args_list[0].kwargs.get("stage_ids"), [0])

        omni._engine_core_rpc = AsyncMock(
            side_effect=lambda *a, stage_ids=None, **kw: (
                [] if stage_ids == [1] else [{"fenced": True, "commit_epoch": 2}, {"fenced": True, "commit_epoch": 2}]
            )
        )
        fence_res2 = await AsyncOmni.fence_pause(omni, "ext-empty-s0", commit_epoch=2)
        self.assertEqual(fence_res2.get("fenced"), False)
        self.assertEqual([c.kwargs.get("stage_ids") for c in omni._engine_core_rpc.await_args_list], [[0], [1]])
