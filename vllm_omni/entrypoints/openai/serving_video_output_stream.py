# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""WebSocket handler for streaming generated video chunks.

Protocol:
    Client -> Server:
        {"type": "session.start", "model": "...", "prompt": "...", "format": "m4s", ...}
        {
            "type": "session.interaction",
            "interaction": {
                "event_id": "...",
                "event": {"prompt": "..."},
                "transition_chunks": (optional, integer),
            },
        }
        {"type": "session.playback", "position_seconds": 1.25}  # opt-in playback feedback
        {"type": "session.stop"}
        {"type": "session.pause", "drain": true, "ack_timeout_s": 30}
        {"type": "client.present_ack", "last_frame_index": 114, "rgba_sha256": "..."}
        {"type": "session.reconnect", "world_id": "...", "session_token": "..."}
        {"type": "session.ping"}  # optional; refreshes stall clock

    Server -> Client:
        {"type": "video.start", "request_id": "...", "config": {...}, "format": "m4s"}
        {"type": "video.chunk_metadata", ...}
        <binary frame: fragmented MP4 bytes>
        {"type": "session.interaction.queued", "request_id": "...", "event_id": "..."}
        {"type": "session.done", ...}
        {"type": "session.pong"}  # reply to session.ping
        {"type": "error", "message": "..."}
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import math
import secrets
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import aclosing, suppress
from http import HTTPStatus
from itertools import accumulate
from pathlib import Path
from typing import Any, Protocol, cast

import anyio
import numpy as np
import regex as re
import torch
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from PIL import Image
from starlette.websockets import WebSocketState
from vllm.logger import init_logger

from vllm_omni.diffusion.interaction.proxy import ProxyPacket, ProxyStreamSpec
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.async_omni_base import ABORT_TIMEOUT_S
from vllm_omni.entrypoints.openai.errors import InvalidInputReferenceError
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest, VideoParams
from vllm_omni.entrypoints.openai.serving_video import _verify_request_released, abort_video_request
from vllm_omni.entrypoints.openai.stage_params import (
    build_stage_sampling_params_list,
    get_default_sampling_params_list,
    resolve_diffusion_sampling_params,
)
from vllm_omni.entrypoints.openai.utils import is_video_generation_pipeline, parse_lora_requests
from vllm_omni.entrypoints.openai.video.proxy_ingress import ProxyIngress
from vllm_omni.entrypoints.openai.video_api_utils import (
    FragmentedMP4VideoEncoder,
    StreamingVideoFormat,
    _resolve_audio_sample_rate,
    create_streaming_video_encoder,
    decode_input_reference,
)
from vllm_omni.entrypoints.websocket import WebSocketTransport, receive_text_with_timeout
from vllm_omni.inputs.data import (
    OmniDiffusionSamplingParams,
    OmniInteractionEvent,
    OmniInteractionPrompt,
    OmniTextPrompt,
)
from vllm_omni.model_executor.models.minimax_h3.continuation_request import CONTINUE_FROM, CONTINUE_INTO
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.output_metadata import DiffusionPayloadValue

logger = init_logger(__name__)

_DEFAULT_STALL_TIMEOUT = 60.0
_DEFAULT_START_TIMEOUT = 10.0
_CONTROL_POLL_INTERVAL = 1.0
_MAX_START_MESSAGE_SIZE = 4 * 1024 * 1024
_MAX_CONTROL_MESSAGE_SIZE = 128 * 1024
_MAX_INTERACTION_QUEUE_SIZE = 64
_MAX_INTERACTION_HISTORY_SIZE = 4096
_MAX_CONTROL_RESPONSE_QUEUE_SIZE = 64
_DEFAULT_PAUSE_TTL = 300.0
_MAX_PENDING_PAUSES = 128


class PauseBackend(Protocol):
    """Application-owned staging and publication, separate from transport teardown."""

    def restore_boundary(self, world_id: str) -> dict[str, int]: ...

    async def start_controls(self, world: str) -> None: ...

    async def validate_controls(self, world: str, cursor: int, *, frame_start: int, frame_sha256: str) -> None: ...

    async def commit_controls(self, world: str, cursor: int, *, frame_start: int, frame_sha256: str) -> None: ...

    async def stage(self, world_id: str, request_id: str, boundary: dict[str, Any]) -> Any: ...

    async def publish(self, ticket: Any, receipt: dict[str, Any]) -> None: ...

    async def discard(self, ticket: Any) -> None: ...


def _extract_fmp4_init_segment(data: bytes) -> bytes | None:
    pos = 0
    saw_moov = False
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        box_type = data[pos + 4 : pos + 8]
        if size == 1:
            if pos + 16 > len(data):
                return None
            size = int.from_bytes(data[pos + 8 : pos + 16], "big")
        if size < 8 or pos + size > len(data):
            return None
        if box_type == b"moov":
            saw_moov = True
            pos += size
            continue
        if box_type in (b"ftyp", b"free", b"skip"):
            pos += size
            continue
        return data[:pos] if saw_moov else None
    return data[:pos] if saw_moov else None


class _IncrementalM4SDecoder:
    """Incrementally decode fMP4 fragments using a cached init segment and CodecContext."""

    def __init__(self) -> None:
        self._init_segment: bytes | None = None
        self._init_buffer = bytearray()
        self._codec_ctx: Any = None

    def decode(self, chunk: bytes, *, flush: bool = False) -> list[str]:
        import av

        if self._init_segment is None:
            self._init_buffer.extend(chunk)
            init_seg = _extract_fmp4_init_segment(bytes(self._init_buffer))
            if init_seg is None:
                return []
            self._init_segment = init_seg
            payload = bytes(self._init_buffer)
            self._init_buffer.clear()
        else:
            payload = self._init_segment + chunk

        digests: list[str] = []
        with av.open(io.BytesIO(payload), format="mp4") as container:
            if not container.streams.video:
                return []
            stream = container.streams.video[0]
            if self._codec_ctx is None:
                ctx = av.CodecContext.create(stream.codec_context.name, "r")
                ctx.extradata = stream.codec_context.extradata
                ctx.open()
                self._codec_ctx = ctx
            for packet in container.demux(stream):
                if packet.dts is None:
                    continue
                for frame in self._codec_ctx.decode(packet):
                    digests.append(hashlib.sha256(frame.to_ndarray(format="rgba").tobytes()).hexdigest())
        if flush and self._codec_ctx is not None:
            for frame in self._codec_ctx.decode(None):
                digests.append(hashlib.sha256(frame.to_ndarray(format="rgba").tobytes()).hexdigest())
        return digests

    def close(self) -> None:
        if self._codec_ctx is not None:
            try:
                self._codec_ctx.close()
            except Exception:
                pass
            self._codec_ctx = None
        self._init_buffer.clear()


def _rgba_digests(
    fragments: list[tuple[dict[str, Any], bytes]],
    skip: int,
    *,
    decoder: _IncrementalM4SDecoder | None = None,
    flush: bool = False,
) -> list[str]:
    if decoder is not None:
        return decoder.decode(fragments[-1][1], flush=flush)
    import av

    data = b"".join(part for _, part in fragments)
    with av.open(io.BytesIO(data), format="mp4") as container:
        return [
            hashlib.sha256(frame.to_ndarray(format="rgba").tobytes()).hexdigest()
            for i, frame in enumerate(container.decode(video=0))
            if i >= skip
        ]


class _PauseSession:
    """All cursors are exclusive. Replays include the initialization segment for a fresh decoder."""

    def __init__(
        self,
        backend: PauseBackend,
        world: str,
        request_id: str,
        *,
        backend_timeout: float = _DEFAULT_STALL_TIMEOUT,
    ):
        self.backend = backend
        self.world = world
        self.request_id = request_id
        self.backend_timeout = backend_timeout
        self.token = secrets.token_urlsafe(32)
        self.requested = asyncio.Event()
        self.wake = asyncio.Event()
        self.disconnected = False
        self.timeout = 30.0
        self.pending = False
        self.attached = True
        self.detached_at: float | None = None
        self.abort_task: asyncio.Task[None] | None = None
        self.ticket: Any = None
        self.fragments: list[tuple[dict[str, Any], bytes]] = []
        self.boundary: dict[str, Any] = {}
        self.offset = self.committed = self.submitted = self.flushed = self.presented = 0
        self.control_offset = 0
        self.digest: str | None = None
        self.sent = 0
        self.rgba: dict[int, str] = {}
        self._detached_outputs: AsyncGenerator[OmniRequestOutput, None] | None = None
        self._engine_client_ref: Any = None
        self._client_states: list[Any] = []
        self._internal_request_ids: list[str] = []
        self.discard_error: str | None = None
        self.stopped: bool = False
        self.reaping: bool = False
        self.publishing: bool = False
        self.published_unfence_pending: bool = False
        self.published_receipt: dict[str, Any] | None = None
        self.flush_before_stage: Callable[[], Awaitable[None]] | None = None
        self._pre_recorded_trailer: dict[str, Any] | None = None
        self._decoder = _IncrementalM4SDecoder()

    def capture_client_states(self, client: Any) -> None:
        if client is not None:
            self._engine_client_ref = client
        request_states = getattr(client, "request_states", None)
        if request_states is not None and hasattr(request_states, "values"):
            for state in list(request_states.values()):
                if (
                    getattr(state, "external_request_id", None) == self.request_id
                    or getattr(state, "request_id", None) == self.request_id
                ):
                    if state not in self._client_states:
                        self._client_states.append(state)
                    internal_id = getattr(state, "request_id", None)
                    if isinstance(internal_id, str) and internal_id not in self._internal_request_ids:
                        self._internal_request_ids.append(internal_id)

    def detach(self, outputs: AsyncGenerator[OmniRequestOutput, None], client: Any) -> None:
        self._detached_outputs = outputs
        self.capture_client_states(client)
        pause_detach = getattr(client, "pause_detach", None)
        if callable(pause_detach):
            pause_detach(self.request_id, True)

    async def unfence(self, *, complete_publish: bool = True) -> None:
        if self._engine_client_ref is None:
            self.published_unfence_pending = False
            return
        unfence = getattr(self._engine_client_ref, "unfence_pause", None)
        unfence_res: Any = None
        if callable(unfence):
            sig = inspect.signature(unfence)
            accepts_complete = "complete_publish" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_complete:
                res = unfence(self.request_id, complete_publish=complete_publish, timeout=ABORT_TIMEOUT_S)
            else:
                res = unfence(self.request_id, timeout=ABORT_TIMEOUT_S)
            if inspect.isawaitable(res):
                unfence_res = await res
            else:
                unfence_res = res
        already_verified = isinstance(unfence_res, Mapping) and unfence_res.get("released") is True
        if (
            complete_publish
            and not already_verified
            and callable(getattr(self._engine_client_ref, "collective_rpc", None))
        ):
            verify_ids = list(dict.fromkeys(self._internal_request_ids)) or [self.request_id]
            for internal_id in verify_ids:
                released = await _verify_request_released(
                    self._engine_client_ref,
                    internal_id,
                    timeout=self.backend_timeout,
                )
                if released is False:
                    raise RuntimeError(f"Worker still holds published pause request {internal_id}")
        complete = getattr(self._engine_client_ref, "complete_pause_detach", None)
        if callable(complete):
            complete(self.request_id)
        self.published_unfence_pending = False

    async def close_detached(self, *, complete_publish: bool = False) -> None:
        outputs = self._detached_outputs
        self._detached_outputs = None
        self._decoder.close()
        if outputs is not None:
            await outputs.aclose()
        if complete_publish:
            await self.unfence(complete_publish=True)

    def needs_proxy_input(self, proxy: ProxyIngress) -> bool:
        packets = proxy.spec.continuation_packet_frames
        if not packets:
            return False
        bootstrap = proxy.spec.bootstrap_packets * proxy.spec.packet_frames
        phase = (self.control_offset + proxy.sequence.accepted - bootstrap) % sum(packets)
        return phase not in accumulate(packets, initial=0)

    async def commit_packet(self, proxy: ProxyIngress, header: dict[str, Any], rgb: bytes) -> None:
        packet = ProxyPacket.parse(header, rgb, spec=proxy.spec)
        if packet.frame_start != proxy.sequence.accepted:
            raise ValueError("Proxy packet is out of sequence")
        proxy.sequence.validate(packet)
        first = self.control_offset + packet.frame_start
        end = first + packet.frame_count
        digest = hashlib.sha256(rgb).hexdigest()
        await self.backend.validate_controls(self.world, end, frame_start=first, frame_sha256=digest)
        try:
            await self.backend.commit_controls(self.world, end, frame_start=first, frame_sha256=digest)
        except (ValueError, OverflowError) as exc:
            raise RuntimeError(f"Control commit failed: {exc}") from exc

    def cursors(self) -> dict[str, Any]:
        return dict(
            model_commit_cursor=self.committed,
            encoder_submitted_cursor=self.submitted,
            encoder_flushed_cursor=self.flushed,
            client_sent_cursor=self.sent,
            client_presented_cursor=self.presented,
            accepted_control_cursor=self.boundary.get("accepted_control_cursor", 0),
        )

    async def record(self, metadata: dict[str, Any], chunk: bytes) -> None:
        if self._pre_recorded_trailer is not None and metadata is self._pre_recorded_trailer:
            self._pre_recorded_trailer = None
            metadata.update(self.cursors())
            return
        if metadata["kind"] == "media":
            start = metadata["source_frame_start"]
            if start != self.submitted or metadata["source_frame_count"] != metadata["num_frames"]:
                raise ValueError("Discontinuous model frame range")
            self.submitted += metadata["num_frames"]
            if metadata.get("model_commit_cursor") != self.submitted:
                raise ValueError("Missing clean commit or mismatched decoder cursor")
            self.committed = self.submitted
            self.boundary = metadata.copy()
        self.fragments.append((metadata, chunk))
        if chunk:
            digests = await asyncio.to_thread(
                _rgba_digests,
                self.fragments,
                self.flushed - self.offset,
                decoder=self._decoder,
                flush=metadata["kind"] == "trailer",
            )
            flushed = self.flushed + len(digests)
            if not self.flushed <= flushed <= self.submitted:
                raise ValueError("Invalid M4S frame count")
            self.rgba.update(enumerate(digests, self.flushed))
            self.flushed = flushed
        metadata.update(self.cursors())

    def acknowledge(self, msg: dict[str, Any]) -> None:
        index, digest = msg.get("last_frame_index"), msg.get("rgba_sha256")
        if (
            type(index) is not int
            or msg.get("world_id", self.world) != self.world
            or msg.get("session_token", self.token) != self.token
            or not self.offset <= index < self.sent
            or self.rgba.get(index) != digest
            or index + 1 < self.presented
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or (index + 1 == self.presented and self.digest != digest)
        ):
            raise ValueError("Invalid presentation receipt")
        self.presented, self.digest = index + 1, digest
        for frame_idx in [frame_idx for frame_idx in self.rgba if frame_idx < self.presented - 1]:
            del self.rgba[frame_idx]
        if self.pending and self.presented == self.committed:
            self.wake.set()

    def disconnect(self) -> None:
        self.disconnected = True
        self.requested.set()
        self.wake.set()

    def request_stop(self, client: AsyncOmni, stop: asyncio.Event) -> asyncio.Task[None]:
        stop.set()
        self.stopped = True
        self.wake.set()
        self.requested.set()
        self.capture_client_states(client)
        if self.abort_task is None or (
            self.abort_task.done() and not self.abort_task.cancelled() and self.abort_task.exception() is not None
        ):
            self.abort_task = asyncio.create_task(
                abort_video_request(
                    client,
                    self.request_id,
                    timeout=ABORT_TIMEOUT_S,
                    client_states=self._client_states,
                    internal_request_ids=self._internal_request_ids,
                )
            )
        return self.abort_task

    async def stage_if_ready(
        self,
        proxy: ProxyIngress | None,
        *,
        stop_event: asyncio.Event | None = None,
    ) -> bool:
        if (
            self.abort_task is not None
            or self.stopped
            or (stop_event is not None and stop_event.is_set())
            or not self.requested.is_set()
            or self.committed == self.offset
        ):
            return False
        if proxy is not None:
            if proxy.sequence.consumed != proxy.sequence.accepted or proxy.sequence.ended:
                return False
            if self.boundary.get("proxy_packet_incomplete"):
                raise ValueError("Cannot pause inside a paired proxy packet")
        if not self.boundary.get("pause_boundary"):
            return False
        if self.flush_before_stage is not None:
            await self.flush_before_stage()
        if (stop_event is not None and stop_event.is_set()) or self.abort_task is not None or self.stopped:
            return False
        boundary = dict(
            self.boundary,
            rgba_by_frame=dict(self.rgba),
            session_sha256=hashlib.sha256(self.token.encode()).hexdigest(),
        )
        ticket = await asyncio.wait_for(
            self.backend.stage(self.world, self.request_id, boundary),
            timeout=self.backend_timeout,
        )
        if ticket is None:
            raise RuntimeError("Checkpoint staging returned no ticket")
        self.ticket = ticket
        if (stop_event is not None and stop_event.is_set()) or self.abort_task is not None or self.stopped:
            try:
                await asyncio.wait_for(self.backend.discard(self.ticket), timeout=self.backend_timeout)
            except Exception as exc:
                self.discard_error = str(exc) or type(exc).__name__
                self.stopped = True
                raise
            self.ticket = None
            return False
        return True

    def validate_drained(self) -> None:
        if self.ticket is None or self.flushed != self.committed or self.flushed == self.offset:
            raise RuntimeError("Incomplete checkpoint or encoder drain")

    def drained(self) -> dict[str, Any]:
        self.validate_drained()
        self.pending = True
        if self.presented == self.committed and self.digest is not None:
            self.wake.set()
        return dict(
            type="pause_drained_pending_ack",
            world_id=self.world,
            request_id=self.request_id,
            worker_resident=True,
            **self.cursors(),
        )


class _SessionProgress:
    """Tracks last server-side progress for stall-timeout enforcement."""

    def __init__(self) -> None:
        self._last_at = time.monotonic()
        self.pause: _PauseSession | None = None
        self.abort_error: Exception | None = None
        self.abort_succeeded: bool = False
        self.abort_task: asyncio.Task[None] | None = None
        self.internal_request_ids: list[str] = []

    def capture_internal_request_ids(self, client: Any, external_request_id: str) -> None:
        request_states = getattr(client, "request_states", None)
        if isinstance(request_states, Mapping):
            for state in list(request_states.values()):
                if (
                    getattr(state, "external_request_id", None) == external_request_id
                    or getattr(state, "request_id", None) == external_request_id
                ):
                    internal_id = getattr(state, "request_id", None)
                    if isinstance(internal_id, str) and internal_id not in self.internal_request_ids:
                        self.internal_request_ids.append(internal_id)
        if self.pause is not None:
            for internal_id in self.pause._internal_request_ids:
                if internal_id not in self.internal_request_ids:
                    self.internal_request_ids.append(internal_id)

    def touch(self) -> None:
        self._last_at = time.monotonic()

    def stalled_for(self, stall_timeout: float) -> bool:
        return time.monotonic() - self._last_at > stall_timeout


class OmniStreamingVideoOutputHandler:
    """Handles `/v1/realtime/video` sessions for generated video output."""

    def __init__(
        self,
        engine_client: AsyncOmni,
        model_name: str | None = None,
        stage_configs: list[Any] | None = None,
        stall_timeout: float = _DEFAULT_STALL_TIMEOUT,
        start_timeout: float = _DEFAULT_START_TIMEOUT,
        *,
        allowed_local_media_path: str = "",
        proxy_spec: ProxyStreamSpec | None = None,
        pause_backend: PauseBackend | None = None,
        pause_ttl_s: float = _DEFAULT_PAUSE_TTL,
    ) -> None:
        if not math.isfinite(pause_ttl_s) or pause_ttl_s <= 0:
            raise ValueError("pause_ttl_s must be finite and positive")
        self._engine_client = engine_client
        self._model_name = model_name
        self._stage_configs = stage_configs
        self._stall_timeout = stall_timeout
        self._start_timeout = start_timeout
        self._proxy_spec = proxy_spec
        self._local_media_root = Path(allowed_local_media_path).resolve() if allowed_local_media_path else None
        self._pause_backend = pause_backend
        self._pause_ttl_s = pause_ttl_s
        self._pending: dict[tuple[str, str], _PauseSession] = {}
        self._active: dict[str, _PauseSession] = {}
        self._reap_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}

    def _cancel_pending_reap(self, key: tuple[str, str]) -> None:
        task = self._reap_tasks.pop(key, None)
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        if task is not None and task is not current and not task.done():
            task.cancel()

    def _schedule_pending_reap(self, key: tuple[str, str], pause: _PauseSession) -> None:
        self._cancel_pending_reap(key)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _reap_after_ttl() -> None:
            try:
                while key in self._pending and self._pending.get(key) is pause:
                    if pause.attached or pause.detached_at is None:
                        return
                    remaining = self._pause_ttl_s - (time.monotonic() - pause.detached_at)
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                    if key not in self._pending or self._pending.get(key) is not pause or pause.attached:
                        return
                    await self._reap_expired_pauses()
                    if key not in self._pending:
                        return
                    await asyncio.sleep(self._pause_ttl_s)
            except asyncio.CancelledError:
                return
            finally:
                if self._reap_tasks.get(key) is asyncio.current_task():
                    self._reap_tasks.pop(key, None)

        self._reap_tasks[key] = loop.create_task(_reap_after_ttl())

    async def close(self) -> None:
        tasks = list(self._reap_tasks.values())
        self._reap_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def is_draining(self, world_id: str) -> bool:
        session = self._active.get(world_id)
        return bool(session and session.requested.is_set()) or any(
            key[0] == world_id and (pause.ticket is not None or pause.published_unfence_pending)
            for key, pause in self._pending.items()
        )

    async def _reap_expired_pauses(self) -> None:
        now = time.monotonic()
        expired = [
            (key, pause)
            for key, pause in list(self._pending.items())
            if (
                not pause.attached
                and not pause.reaping
                and pause.detached_at is not None
                and now - pause.detached_at >= self._pause_ttl_s
            )
        ]
        for key, pause in expired:
            if pause.attached or pause.reaping:
                continue
            pause.reaping = True
            pause.stopped = True
            abort_ok = False
            discard_ok = False
            try:
                try:
                    await abort_video_request(
                        self._engine_client,
                        pause.request_id,
                        timeout=ABORT_TIMEOUT_S,
                        client_states=pause._client_states,
                        internal_request_ids=pause._internal_request_ids,
                    )
                    abort_ok = True
                except Exception:
                    logger.warning("Failed to abort expired paused request %s", pause.request_id, exc_info=True)
                try:
                    await pause.close_detached()
                except Exception:
                    logger.debug("Failed to close detached stream for %s", pause.request_id, exc_info=True)
                if pause.ticket is not None:
                    try:
                        await asyncio.wait_for(pause.backend.discard(pause.ticket), timeout=self._stall_timeout)
                    except Exception:
                        logger.warning("Failed to discard expired pause ticket for %s", pause.world, exc_info=True)
                    else:
                        pause.ticket = None
                        discard_ok = True
                else:
                    discard_ok = True
            finally:
                if abort_ok and discard_ok:
                    self._pending.pop(key, None)
                    self._cancel_pending_reap(key)
                else:
                    pause.reaping = False
                    pause.detached_at = time.monotonic()

    async def warmup(self, request_path: str, *, timeout: float = 180.0) -> None:
        """Drain a configured generation and its encoder before HTTP admission.

        The file uses the session.start schema, with an explicit finite frame
        count and no playback pacing: this internal consumer has no player.
        Model-specific inputs and dimensions belong in the request, not here.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("video output warmup timeout must be finite and positive")
        raw = await asyncio.to_thread(Path(request_path).read_text, encoding="utf-8")
        message = json.loads(raw)
        if not isinstance(message, dict) or message.get("type", "session.start") != "session.start":
            raise ValueError("video output warmup must be a session.start JSON object")
        output_format = self._coerce_output_format(message.get("format", "m4s"))
        request = VideoGenerationRequest(**self._coerce_request_data(message))
        if request.resolve_video_params().num_frames is None:
            raise ValueError("video output warmup requires an explicit num_frames")
        if request.streaming_buffer_seconds is not None:
            raise ValueError("video output warmup does not support playback pacing")
        if request.model is not None and self._model_name is not None and request.model != self._model_name:
            raise ValueError("video output warmup model does not match the served model")

        request_id = f"video_warmup-{uuid.uuid4().hex}"
        started = time.monotonic()
        complete = False

        async def drain() -> None:
            frames = 0
            byte_count = 0
            async with aclosing(
                self._stream_video_bytes(request, request_id, output_format, _SessionProgress())
            ) as stream:
                async for chunk, metadata in stream:
                    frames += metadata["num_frames"]
                    byte_count += len(chunk)
            if frames == 0 or byte_count == 0:
                raise RuntimeError("video output warmup completed without encoded video")

        logger.info("Running streaming video startup warmup from %s", request_path)
        try:
            await asyncio.wait_for(drain(), timeout=timeout)
            complete = True
        finally:
            if not complete:
                with anyio.CancelScope(shield=True):
                    await self._abort_request(request_id)
        logger.info("Streaming video startup warmup completed in %.2f seconds", time.monotonic() - started)

    async def _finish_pause(
        self,
        websocket: WebSocketTransport,
        pause: _PauseSession,
        send_lock: asyncio.Lock,
        stop: asyncio.Event,
        *,
        replay: bool = False,
        first_chunk: int = 0,
        reconnected: bool = False,
    ) -> None:
        key = pause.world, pause.token
        drained: dict[str, Any] | None = None
        recv_task: asyncio.Task[None] | None = None

        async def _receive_replay_commands() -> None:
            while not stop.is_set():
                try:
                    raw = await websocket.receive_text()
                except WebSocketDisconnect:
                    pause.disconnect()
                    return
                if len(raw) > _MAX_CONTROL_MESSAGE_SIZE:
                    raise ValueError("control message too large")
                msg = json.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError("Expected a presentation receipt")
                if msg.get("type") == "session.stop":
                    stop.set()
                    pause.stopped = True
                    pause.wake.set()
                    return
                if msg.get("type") != "client.present_ack":
                    raise ValueError("Expected client.present_ack")
                if pause.published_unfence_pending or pause.wake.is_set():
                    continue
                pause.acknowledge(msg)

        async def _ensure_recv_task() -> None:
            nonlocal recv_task
            if (replay or reconnected) and not stop.is_set() and recv_task is None:
                recv_task = asyncio.create_task(_receive_replay_commands())
                await asyncio.sleep(0)
                if recv_task.done() and not stop.is_set():
                    exc = recv_task.exception()
                    if exc is not None:
                        raise exc

        async def _run_stop() -> None:
            pause.stopped = True
            abort_exc: BaseException | None = None
            discard_exc: BaseException | None = None
            try:
                try:
                    await asyncio.shield(pause.request_stop(self._engine_client, stop))
                except BaseException as exc:
                    abort_exc = exc
            finally:
                try:
                    await pause.close_detached()
                except BaseException as exc:
                    if abort_exc is None:
                        abort_exc = exc
                if pause.ticket is not None:
                    try:
                        await asyncio.wait_for(
                            pause.backend.discard(pause.ticket),
                            timeout=self._stall_timeout,
                        )
                    except BaseException as exc:
                        pause.discard_error = str(exc) or type(exc).__name__
                        discard_exc = exc
                    else:
                        pause.ticket = None
            if abort_exc is not None:
                raise abort_exc
            if discard_exc is not None:
                raise discard_exc
            self._pending.pop(key, None)
            self._cancel_pending_reap(key)
            with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                await asyncio.wait_for(
                    self._send_json(websocket, {"type": "session.done", "stopped": True}, send_lock),
                    timeout=1.0,
                )

        try:
            if pause.stopped:
                stop.set()
            elif pause.published_unfence_pending:
                self._pending[key] = pause
                await _ensure_recv_task()
                pause.publishing = True
                try:
                    await pause.close_detached(complete_publish=True)
                finally:
                    pause.publishing = False
                if stop.is_set() or pause.stopped:
                    stop.set()
                    await _run_stop()
                    return
                self._pending.pop(key, None)
                self._cancel_pending_reap(key)
                receipt = pause.published_receipt or pause.cursors()
                with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                    await asyncio.wait_for(
                        self._send_json(
                            websocket,
                            dict(
                                type="session.done",
                                paused=True,
                                stopped=False,
                                request_id=pause.request_id,
                                **receipt,
                            ),
                            send_lock,
                        ),
                        timeout=1.0,
                    )
                return
            if pause.ticket is None and not stop.is_set():
                self._pending[key] = pause
                try:
                    with anyio.fail_after(pause.timeout):
                        while not stop.is_set():
                            raw = await websocket.receive_text()
                            if len(raw) > _MAX_CONTROL_MESSAGE_SIZE:
                                raise ValueError("control message too large")
                            msg = json.loads(raw)
                            if not isinstance(msg, dict) or msg.get("type") != "session.stop":
                                raise ValueError("Checkpoint was discarded; only session.stop is valid")
                            stop.set()
                except asyncio.TimeoutError:
                    with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                        await asyncio.wait_for(
                            self._send_json(
                                websocket,
                                {"type": "error", "message": "Timed out waiting for session.stop"},
                                send_lock,
                            ),
                            timeout=1.0,
                        )
                    return

            if pause.ticket is not None:
                pause.validate_drained()
            if key not in self._pending:
                await self._reap_expired_pauses()
            self._pending[key] = pause
            if pause.disconnected and not stop.is_set():
                pause.drained()
                return

            if replay and not stop.is_set():
                await _ensure_recv_task()
                deadline = time.monotonic() + pause.timeout

                async def _send_replay_fragment(meta: dict[str, Any], data: bytes, timeout: float) -> None:
                    replay_meta = {**meta, "replay": True}
                    frag_deadline = time.monotonic() + timeout
                    await asyncio.wait_for(websocket.send_json(replay_meta), timeout=timeout)
                    rem = max(0.0, frag_deadline - time.monotonic())
                    if rem <= 0:
                        raise asyncio.TimeoutError()
                    await asyncio.wait_for(websocket.send_bytes(data), timeout=rem)

                async def _send_replay() -> None:
                    nonlocal drained

                    def _remaining() -> float:
                        rem = max(0.0, deadline - time.monotonic())
                        if rem <= 0:
                            raise asyncio.TimeoutError()
                        return rem

                    await asyncio.wait_for(
                        websocket.send_json(
                            dict(
                                type="video.resume",
                                request_id=pause.request_id,
                                world_id=pause.world,
                                worker_resident=True,
                                first_chunk=first_chunk,
                                **pause.cursors(),
                            ),
                        ),
                        timeout=_remaining(),
                    )
                    for metadata, chunk in pause.fragments[first_chunk:]:
                        if stop.is_set():
                            return
                        await _send_replay_fragment(metadata, chunk, _remaining())
                        pause.sent = max(pause.sent, metadata["encoder_flushed_cursor"])
                    if not stop.is_set():
                        drained_payload = pause.drained()
                        drained = drained_payload
                        await asyncio.wait_for(
                            websocket.send_json(drained_payload),
                            timeout=_remaining(),
                        )

                if not stop.is_set():
                    replay_task = asyncio.create_task(_send_replay())
                    stop_waiter = asyncio.create_task(stop.wait())
                    replay_timed_out = False
                    try:
                        while not replay_task.done() and not stop.is_set():
                            assert recv_task is not None
                            done, _ = await asyncio.wait(
                                {replay_task, recv_task, stop_waiter},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if stop.is_set():
                                break
                            if recv_task in done:
                                exc = recv_task.exception()
                                if exc is not None:
                                    raise exc
                                if pause.disconnected:
                                    break
                                await asyncio.wait({replay_task, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)
                                break
                        if replay_task.done() and not stop.is_set():
                            await replay_task
                        await asyncio.sleep(0)
                    except asyncio.TimeoutError:
                        replay_timed_out = True
                    finally:
                        stop_waiter.cancel()
                        if not replay_task.done():
                            replay_task.cancel()
                        await asyncio.gather(stop_waiter, replay_task, return_exceptions=True)
                    if replay_timed_out:
                        timeout_payload = drained if drained is not None else pause.drained()
                        with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                            await asyncio.wait_for(
                                self._send_json(websocket, {**timeout_payload, "ack_timeout": True}, send_lock),
                                timeout=1.0,
                            )
                        return
            elif not replay and not stop.is_set():
                await _ensure_recv_task()
                drained = pause.drained()
                try:
                    await asyncio.wait_for(self._send_json(websocket, drained, send_lock), timeout=pause.timeout)
                except asyncio.TimeoutError:
                    with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                        await asyncio.wait_for(
                            self._send_json(websocket, {**drained, "ack_timeout": True}, send_lock),
                            timeout=1.0,
                        )
                    return

            if not stop.is_set() and not pause.disconnected:
                try:
                    with anyio.fail_after(pause.timeout):
                        if recv_task is not None:
                            if not pause.wake.is_set():
                                wake_waiter = asyncio.create_task(pause.wake.wait())
                                try:
                                    done, _ = await asyncio.wait(
                                        {recv_task, wake_waiter},
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                    if recv_task in done and not stop.is_set():
                                        exc = recv_task.exception()
                                        if exc is not None:
                                            raise exc
                                finally:
                                    wake_waiter.cancel()
                                    await asyncio.gather(wake_waiter, return_exceptions=True)
                        else:
                            await pause.wake.wait()
                except asyncio.TimeoutError:
                    timeout_payload = drained if drained is not None else pause.drained()
                    with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                        await asyncio.wait_for(
                            self._send_json(websocket, {**timeout_payload, "ack_timeout": True}, send_lock),
                            timeout=1.0,
                        )
                    return

            if stop.is_set() or pause.stopped:
                await _run_stop()
            elif not pause.disconnected and pause.presented == pause.committed and pause.digest:
                receipt = dict(
                    **pause.cursors(),
                    rgba_sha256=pause.digest,
                    last_frame_index=pause.presented - 1,
                    world_id=pause.world,
                    session_sha256=hashlib.sha256(pause.token.encode()).hexdigest(),
                    worker_resident=True,
                )
                pause.publishing = True
                try:
                    await asyncio.wait_for(
                        pause.backend.publish(pause.ticket, receipt),
                        timeout=self._stall_timeout,
                    )
                    if stop.is_set() or pause.stopped:
                        stop.set()
                        await _run_stop()
                        return
                    pause.ticket = None
                    pause.published_receipt = receipt
                    pause.published_unfence_pending = True
                    await pause.close_detached(complete_publish=True)
                    if stop.is_set() or pause.stopped:
                        stop.set()
                        await _run_stop()
                        return
                finally:
                    pause.publishing = False
                self._pending.pop(key, None)
                self._cancel_pending_reap(key)
                with suppress(asyncio.TimeoutError, WebSocketDisconnect, OSError):
                    await asyncio.wait_for(
                        self._send_json(
                            websocket,
                            dict(
                                type="session.done",
                                paused=True,
                                stopped=False,
                                request_id=pause.request_id,
                                **receipt,
                            ),
                            send_lock,
                        ),
                        timeout=1.0,
                    )
        except WebSocketDisconnect:
            pause.disconnect()
        finally:
            if recv_task is not None and not recv_task.done():
                recv_task.cancel()
            pause.attached = False
            pause.detached_at = time.monotonic()
            if key in self._pending:
                self._schedule_pending_reap(key, pause)
            if recv_task is not None:
                await asyncio.gather(recv_task, return_exceptions=True)

    async def handle_session(self, websocket: WebSocket) -> None:
        transport = WebSocketTransport(websocket)
        if "vllm.video.timeline.v1" in getattr(websocket, "scope", {}).get("subprotocols", ()):
            await websocket.accept(subprotocol="vllm.video.timeline.v1")
            try:
                start = await self._receive_start(transport)
                if start is not None:
                    await self._handle_timeline(websocket, start[0])
            except WebSocketDisconnect:
                logger.debug("Timeline video client disconnected")
            except Exception as exc:
                logger.warning("Timeline video session ended: %s", exc)
                await self._send_error(transport, str(exc))
            finally:
                if websocket.client_state == websocket.application_state == WebSocketState.CONNECTED:
                    with suppress(asyncio.TimeoutError, WebSocketDisconnect):
                        await asyncio.wait_for(websocket.close(), timeout=self._stall_timeout)
            return
        await websocket.accept()

        request_id: str | None = None
        stop_event = asyncio.Event()
        send_lock = asyncio.Lock()
        control_task: asyncio.Task[None] | None = None
        interaction_delivery_task: asyncio.Task[None] | None = None
        response_task: asyncio.Task[None] | None = None
        response_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_MAX_CONTROL_RESPONSE_QUEUE_SIZE)
        interaction_queue: asyncio.Queue[OmniInteractionPrompt] = asyncio.Queue(maxsize=_MAX_INTERACTION_QUEUE_SIZE)
        stopped = False
        chunks_sent = 0
        generation_done = False
        interaction_event_ids: set[str] = set()
        request: VideoGenerationRequest | None = None
        # Single-slot stamp shared with the control loop: when session.stop was
        # received, so session.done can report the cancellation response latency.
        stop_received_at: list[float] = []
        pause = None
        progress: _SessionProgress | None = None

        try:
            await self._reap_expired_pauses()
            start = await self._receive_start(transport)
            if start is None:
                return
            request, output_format = start
            pacing = request.streaming_pacing
            proxy = None
            if self._proxy_spec is not None:
                try:
                    proxy = ProxyIngress(self._proxy_spec.for_session(request.extra_params))
                except ValueError as exc:
                    await self._send_error(transport, str(exc))
                    return
                video_params = request.resolve_video_params()
                start_error = proxy.validate_start(
                    num_frames=video_params.num_frames,
                    fps=video_params.fps,
                    streaming_buffer_seconds=request.streaming_buffer_seconds,
                )
                if start_error is not None:
                    await self._send_error(transport, start_error)
                    return
            # Unpaced sessions keep the pre-backpressure unbounded sends.
            idle_timeout = pacing.idle_timeout_s if pacing is not None and pacing.enabled else None
            if request.streaming_buffer_seconds is not None:
                validate_pacing = getattr(self._engine_client, "validate_streaming_playback_request", None)
                if callable(validate_pacing):
                    try:
                        validate_pacing()
                    except ValueError as exc:
                        await self._send_error(transport, str(exc))
                        return

            request_id = f"video_stream-{uuid.uuid4().hex}"
            progress = _SessionProgress()
            if self._pause_backend is not None:
                extra = dict(request.extra_params or {})
                world = extra.get("world_id", request_id)
                if not isinstance(world, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", world):
                    raise ValueError("Invalid world_id")
                if self.is_draining(world):
                    raise ValueError("World has a pending drain. Use session.reconnect")
                if world in self._active:
                    raise ValueError("World already has an active session")
                if len(self._pending) >= _MAX_PENDING_PAUSES:
                    raise ValueError("Too many pending paused worlds")
                pause = progress.pause = _PauseSession(
                    self._pause_backend, world, request_id, backend_timeout=self._stall_timeout
                )
                self._active[world] = pause
                if type(extra.get("restore", False)) is not bool:
                    raise ValueError("restore must be boolean")
                if extra.get("restore"):
                    saved = self._pause_backend.restore_boundary(world)
                    for key in ("generation", "commit_epoch"):
                        if extra.setdefault(key, saved[key]) != saved[key]:
                            raise ValueError("Stale restore boundary")
                    pause.offset = pause.presented = saved["client_presented_cursor"]
                    pause.sent = pause.presented
                    pause.control_offset = saved["accepted_control_cursor"]
                    pause.committed = pause.submitted = pause.flushed = pause.offset
                    pause.boundary = saved
                else:
                    await asyncio.wait_for(self._pause_backend.start_controls(world), timeout=self._stall_timeout)
                request.extra_params = dict(extra, world_id=world, stream_request_id=request_id)
            await asyncio.wait_for(
                self._send_json(
                    transport,
                    {
                        "type": "video.start",
                        "request_id": request_id,
                        "format": output_format,
                        "config": self._public_start_config(request),
                        **({"world_id": pause.world, "session_token": pause.token, **pause.cursors()} if pause else {}),
                        **({"proxy": proxy.start_metadata()} if proxy is not None else {}),
                    },
                    send_lock,
                ),
                timeout=idle_timeout,
            )
            progress.touch()

            response_task = asyncio.create_task(
                self._control_response_loop(
                    transport,
                    response_queue,
                    send_lock,
                    stop_event,
                    request_id,
                    idle_timeout,
                    pause=pause,
                    progress=progress,
                )
            )
            interaction_delivery_task = asyncio.create_task(
                self._interaction_delivery_loop(
                    interaction_queue,
                    response_queue=response_queue,
                    stop_event=stop_event,
                    websocket=transport,
                    request_id=request_id,
                    send_lock=send_lock,
                    progress=progress,
                    interaction_event_ids=interaction_event_ids,
                    track_playback=request.streaming_buffer_seconds is not None,
                    proxy=proxy,
                )
            )
            control_task = asyncio.create_task(
                self._control_loop(
                    transport,
                    request_id,
                    stop_event,
                    send_lock,
                    progress,
                    interaction_event_ids,
                    interaction_queue,
                    request.streaming_buffer_seconds is not None,
                    stop_received_at=stop_received_at,
                    response_queue=response_queue,
                    proxy=proxy,
                )
            )
            if proxy is not None:
                await proxy.wait_for_bootstrap(stop_event, self._stall_timeout)
            stream = self._stream_video_bytes(
                request, request_id, output_format, progress, stop_event=stop_event, proxy=proxy
            )
            async with aclosing(stream) as chunks:
                async for chunk, metadata in chunks:
                    if stop_event.is_set():
                        stopped = True
                        break

                    metadata["transport_chunk_index"] = chunks_sent
                    if pause is not None:
                        await pause.record(metadata, chunk)

                    async def send_chunk() -> None:
                        async with send_lock:
                            await transport.send_json(metadata)
                            await transport.send_bytes(chunk)
                            if pause is not None:
                                pause.sent = max(pause.sent, pause.flushed)

                    if pause is None or not pause.disconnected:
                        try:
                            await asyncio.wait_for(
                                send_chunk(), timeout=idle_timeout or (self._stall_timeout if pause else None)
                            )
                        except (WebSocketDisconnect, OSError, asyncio.TimeoutError):
                            if pause is not None and pause.requested.is_set():
                                pause.disconnect()
                            else:
                                stop_event.set()
                                await self._abort_request(
                                    request_id,
                                    progress=progress,
                                    client_states=pause._client_states if pause else (),
                                )
                                raise
                    chunks_sent += 1
                    progress.touch()
                    if proxy is not None and "source_frames_consumed" in metadata:
                        if proxy.sequence.consume(metadata["source_frames_consumed"]) and not (
                            pause and pause.requested.is_set()
                        ):
                            response_queue.put_nowait(proxy.credit_message())

            if pause is not None and pause.abort_task is not None:
                await asyncio.shield(pause.abort_task)
            if pause is not None and pause.ticket is not None:
                if stop_event.is_set():
                    pause.stopped = True
                    try:
                        await pause.close_detached()
                    finally:
                        try:
                            await asyncio.wait_for(pause.backend.discard(pause.ticket), timeout=self._stall_timeout)
                        except Exception as exc:
                            pause.discard_error = str(exc) or type(exc).__name__
                            raise
                        else:
                            pause.ticket = None
                            if progress.abort_error is None and (
                                pause.abort_task is None
                                or (pause.abort_task.done() and pause.abort_task.exception() is None)
                            ):
                                self._pending.pop((pause.world, pause.token), None)
                else:
                    await self._finish_pause(transport, pause, send_lock, stop_event)
                    generation_done = True
                    return
            if not stop_event.is_set():

                async def drain_controls() -> None:
                    await interaction_queue.join()
                    await response_queue.join()

                drain_task = asyncio.create_task(drain_controls())
                stop_task = asyncio.create_task(stop_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        {drain_task, stop_task},
                        timeout=idle_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        raise asyncio.TimeoutError("Timed out draining streaming controls")
                    if drain_task in done:
                        await drain_task
                finally:
                    drain_task.cancel()
                    stop_task.cancel()
                    await asyncio.gather(drain_task, stop_task, return_exceptions=True)
            if pause is not None and pause.discard_error is not None:
                await self._send_error(transport, f"Checkpoint discard failed: {pause.discard_error}")
                return
            if progress.abort_task is not None:
                await asyncio.shield(progress.abort_task)
            if (stopped or stop_event.is_set()) and progress.abort_error is not None:
                await self._send_error(transport, f"Video abort failed: {progress.abort_error}")
                return
            generation_done = True
            await asyncio.wait_for(
                self._send_json(
                    transport,
                    {
                        "type": "session.done",
                        "request_id": request_id,
                        "chunks": chunks_sent,
                        "stopped": stopped or stop_event.is_set(),
                        **(pause.cursors() if pause else {}),
                        **({"stop_latency_s": time.monotonic() - stop_received_at[0]} if stop_received_at else {}),
                    },
                    send_lock,
                ),
                timeout=idle_timeout,
            )
        except WebSocketDisconnect:
            logger.info("Streaming video output: client disconnected")
        except Exception as e:
            if pause is not None and pause.abort_task is not None and pause.abort_task.done():
                if pause.abort_task.exception() is not None:
                    await self._send_error(transport, f"Video abort failed: {pause.abort_task.exception()}")
                    return
            if stop_event.is_set():
                if pause is not None and pause.discard_error is not None:
                    await self._send_error(transport, f"Checkpoint discard failed: {pause.discard_error}")
                    return
                if progress is not None and progress.abort_task is not None:
                    await asyncio.shield(progress.abort_task)
                if request_id is not None and progress is not None and progress.abort_error is not None:
                    await self._send_error(transport, f"Video abort failed: {progress.abort_error}")
                    return
                try:
                    await asyncio.wait_for(
                        self._send_json(
                            transport,
                            {
                                "type": "session.done",
                                "request_id": request_id,
                                "chunks": chunks_sent,
                                "stopped": True,
                                **(
                                    {"stop_latency_s": time.monotonic() - stop_received_at[0]}
                                    if stop_received_at
                                    else {}
                                ),
                            },
                            send_lock,
                        ),
                        timeout=1.0,
                    )
                except Exception:
                    logger.debug("Failed to send stopped session.done", exc_info=True)
                return
            logger.exception("Streaming video output session error: %s", e)
            await self._send_error(transport, str(e))
        finally:
            # ASGI disconnect cancellation can arrive after session.done, while
            # we await a child. Finish reaping every task and aborting unfinished
            # generation before leaving the session's cancellation scope.
            with anyio.CancelScope(shield=True):
                stop_event.set()
                if control_task is not None:
                    control_task.cancel()
                    await asyncio.gather(control_task, return_exceptions=True)
                if interaction_delivery_task is not None and request_id is not None:
                    interaction_delivery_task.cancel()
                    await asyncio.gather(interaction_delivery_task, return_exceptions=True)
                    await self._release_queued_interactions(
                        interaction_queue,
                        request_id=request_id,
                        track_playback=request is not None and request.streaming_buffer_seconds is not None,
                        interaction_event_ids=interaction_event_ids,
                    )
                if response_task is not None:
                    response_task.cancel()
                    await asyncio.gather(response_task, return_exceptions=True)
                if progress is not None and progress.abort_task is not None:
                    await asyncio.gather(progress.abort_task, return_exceptions=True)
                if pause is not None and pause.abort_task is not None:
                    await asyncio.gather(pause.abort_task, return_exceptions=True)
                elif (
                    request_id is not None
                    and not generation_done
                    and progress is not None
                    and not progress.abort_succeeded
                    and progress.abort_error is None
                    and not (pause and pause.pending)
                ):
                    await self._abort_request(
                        request_id,
                        progress=progress,
                        client_states=pause._client_states if pause else (),
                    )
                if pause is not None:
                    self._active.pop(pause.world, None)
                    abort_failed = (progress is not None and progress.abort_error is not None) or (
                        pause.abort_task is not None
                        and pause.abort_task.done()
                        and not pause.abort_task.cancelled()
                        and pause.abort_task.exception() is not None
                    )
                    if not pause.pending and pause.ticket is not None:
                        pause.stopped = True
                        try:
                            await pause.close_detached()
                        finally:
                            try:
                                await asyncio.wait_for(pause.backend.discard(pause.ticket), timeout=self._stall_timeout)
                            except Exception as exc:
                                pause.discard_error = str(exc) or type(exc).__name__
                            else:
                                pause.ticket = None
                                if not abort_failed:
                                    self._pending.pop((pause.world, pause.token), None)
                                    self._cancel_pending_reap((pause.world, pause.token))
                        if (pause.world, pause.token) in self._pending:
                            pause.attached = False
                            pause.detached_at = time.monotonic()
                            self._schedule_pending_reap((pause.world, pause.token), pause)
                    elif not pause.pending:
                        await pause.close_detached()
                        if abort_failed and (pause.world, pause.token) in self._pending:
                            pause.stopped = True
                            pause.attached = False
                            pause.detached_at = time.monotonic()
                            self._schedule_pending_reap((pause.world, pause.token), pause)
                        elif not abort_failed:
                            self._pending.pop((pause.world, pause.token), None)
                            self._cancel_pending_reap((pause.world, pause.token))

    async def _handle_timeline(self, websocket: WebSocket, request: VideoGenerationRequest) -> None:
        from vllm_omni.diffusion.models.hy_nomas.processing_hy_nomas import normalize_request
        from vllm_omni.entrypoints.openai.video.generation.timeline import (
            TimelineSession,
            timeline_stage,
        )
        from vllm_omni.experimental.ar_diffusion.consumer import ARDiffusionOmniTickConsumer
        from vllm_omni.experimental.ar_diffusion.session import ARDiffusionSession, ARDiffusionWorkerLifecycle

        if request.streaming_buffer_seconds is not None:
            raise ValueError("Timeline sessions are paced by session.next and do not accept playback pacing.")
        stages = list(self._stage_configs or self._engine_client.stage_configs)
        stage_id, ar = timeline_stage(stages)
        if "|||" in request.prompt:
            raise ValueError("Each timeline segment accepts one Hy-Nomas prompt.")
        prompt, params, vp = await self._build_prompt_and_sampling_params(request)
        if params.extra_args.keys() & {"session_id", "reset", "close_session", "ar_diffusion_tick"}:
            raise ValueError("Timeline lifecycle fields are owned by the WebSocket session.")
        if "video_codec_options" in params.extra_args:
            raise ValueError("Timeline sessions require the fixed H.264 codec profile.")
        codec_options = {"preset": "ultrafast", "tune": "zerolatency"}
        if vp.num_frames is None and params.num_frames in (None, 1) and "duration" not in params.extra_args:
            params.num_frames = 4 * (ar.chunk_latent_frames - 1) + 1
        normalized = normalize_request(prompt, params)
        params.seed = normalized.seed
        if normalized.width > ar.width or normalized.height > ar.height:
            raise ValueError("Timeline resolution exceeds the deployed ar_width/ar_height.")
        if (normalized.num_frames - 1) // 4 + 1 > ar.max_chunk_latent_frames:
            raise ValueError("Each timeline segment must fit one Hy-Nomas tick.")
        fps = vp.fps or params.resolved_frame_rate or 24
        if fps != 24:
            raise ValueError("Hy-Nomas timeline sessions require 24 fps.")
        consumer = ARDiffusionOmniTickConsumer(
            self._engine_client,
            prompt_provider=lambda tick: prompt,
            sampling_params_list=build_stage_sampling_params_list(
                stages,
                get_default_sampling_params_list(self._engine_client),
                diffusion_params=params,
                replace_diffusion_params=True,
            ),
            diffusion_stage_id=stage_id,
            output_modalities=["video"],
        )
        session = ARDiffusionSession(
            f"video_timeline-{uuid.uuid4().hex}",
            tick_consumer=consumer,
            lifecycle=ARDiffusionWorkerLifecycle(
                self._engine_client, stage_ids=[stage_id], timeout=self._stall_timeout
            ),
            max_pending_events=1,
        )

        def encode_segment(result: OmniRequestOutput) -> tuple[int, int, bytes]:
            videos = self._extract_video_outputs(result)
            if len(videos) != 1:
                raise ValueError("A Hy-Nomas timeline tick must return one video.")
            start = self._extract_stream_metadata(result).get("frame_start")
            if type(start) is not int or start < 0:
                raise ValueError("Missing stable frame_start from the Hy-Nomas worker.")
            frames = self._num_video_frames(videos[0])
            encoder = create_streaming_video_encoder(output_format="m4s", fps=fps, video_codec_options=codec_options)
            try:
                media = encoder.encode(videos[0])
            finally:
                trailer = encoder.close()
            data = media + trailer
            if bool(data) != bool(frames):
                raise ValueError("Timeline encoder produced an incomplete segment.")
            return start, frames, data

        try:
            timeline = TimelineSession(
                websocket,
                session,
                encode_segment,
                max_command_size=_MAX_CONTROL_MESSAGE_SIZE,
                timeout=self._stall_timeout,
            )
            await timeline.run(request.model_dump(exclude_none=True))
        finally:
            with anyio.CancelScope(shield=True):
                await session.close()
        await timeline.send("session.done", chunks=session.chunk_index, num_frames=timeline.frame_end, stopped=True)

    async def _receive_start(
        self, websocket: WebSocketTransport
    ) -> tuple[VideoGenerationRequest, StreamingVideoFormat] | None:
        raw = await receive_text_with_timeout(websocket, self._start_timeout)
        if raw is None:
            await self._send_error(websocket, "Timeout waiting for session.start")
            return None

        if len(raw) > _MAX_START_MESSAGE_SIZE:
            await self._send_error(websocket, "session.start message too large")
            return None

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error(websocket, "Invalid JSON in session.start")
            return None

        if not isinstance(msg, dict):
            await self._send_error(websocket, "session.start must be a JSON object")
            return None

        if msg.get("type") == "session.reconnect":
            world, token = msg.get("world_id"), msg.get("session_token")
            pause = self._pending.get((world, token)) if isinstance(world, str) and isinstance(token, str) else None
            if pause is None or pause.attached or pause.reaping or pause.stopped:
                await self._send_error(websocket, "No detached pending pause for this world and token")
                return None
            first = msg.get("first_chunk", 0)
            if (
                type(first) is not int
                or not 0 <= first <= len(pause.fragments)
                or (first and pause.fragments[first - 1][0]["encoder_flushed_cursor"] > pause.presented)
            ):
                await self._send_error(websocket, "Invalid replay cursor")
                return None
            pause.sent = pause.presented
            pause.attached = True
            pause.disconnected = False
            pause.wake.clear()
            self._cancel_pending_reap((pause.world, pause.token))
            await self._finish_pause(
                websocket,
                pause,
                asyncio.Lock(),
                asyncio.Event(),
                replay=pause.ticket is not None,
                first_chunk=first,
                reconnected=True,
            )
            return None
        if msg.get("type") != "session.start":
            await self._send_error(websocket, f"Expected session.start, got: {msg.get('type')}")
            return None

        try:
            output_format = self._coerce_output_format(msg.pop("format", "m4s"))
        except ValueError as e:
            await self._send_error(websocket, str(e))
            return None

        if self._pause_backend is not None and "world_id" in msg:
            msg["extra_params"] = dict(msg.get("extra_params") or {}, world_id=msg.pop("world_id"))
        request_data = self._coerce_request_data(msg)
        try:
            request = VideoGenerationRequest(**request_data)
            self._validate_local_media(request.extra_params)
        except ValueError as e:
            await self._send_error(websocket, f"Invalid session.start: {e}")
            return None

        configured_model = self._model_name
        if request.model is not None and configured_model is not None and request.model != configured_model:
            await self._send_error(
                websocket,
                f"Model mismatch: request specifies '{request.model}' but server is running '{configured_model}'.",
            )
            return None

        # Reject invalid references before acknowledging the session with video.start.
        try:
            self._validate_reference_limits(request)
        except HTTPException as exc:
            await self._send_error(websocket, exc.detail, code=exc.status_code)
            return None
        return request, output_format

    @staticmethod
    def _public_start_config(request: VideoGenerationRequest) -> dict[str, Any]:
        config = request.model_dump(exclude_none=True)
        extra_params = config.get("extra_params")
        if isinstance(extra_params, dict) and "audio_base64" in extra_params:
            extra_params = {key: value for key, value in extra_params.items() if key != "audio_base64"}
            if extra_params:
                config["extra_params"] = extra_params
            else:
                config.pop("extra_params", None)
        return config

    def _validate_local_media(self, extra_params: dict[str, Any] | None) -> None:
        if not extra_params:
            return
        for field in ("image_path", "audio_path", "video_path"):
            if value := extra_params.get(field):
                extra_params[field] = self._resolve_local_media_path(value)
        if references := extra_params.get("reference_image_paths"):
            if not isinstance(references, list):
                raise ValueError("reference_image_paths must be a list of local media paths.")
            extra_params["reference_image_paths"] = [self._resolve_local_media_path(path) for path in references]

    def _resolve_local_media_path(self, value: object) -> str:
        root = self._local_media_root
        if root is None:
            raise ValueError("Server-local media requires --allowed-local-media-path.")
        if not root.is_dir():
            raise ValueError("--allowed-local-media-path must point to a directory.")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Local media paths must be non-empty strings.")
        try:
            path = Path(value).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("Invalid local media path.") from exc
        if root not in path.parents:
            raise ValueError("Local media path is outside --allowed-local-media-path.")
        return str(path)

    @staticmethod
    def _coerce_request_data(msg: dict[str, Any]) -> dict[str, Any]:
        request_data = {k: v for k, v in msg.items() if k not in {"type", "format", "sampling_params"}}
        sampling_params = msg.get("sampling_params")
        if isinstance(sampling_params, dict):
            extra_params = dict(request_data.get("extra_params") or {})
            for key, value in sampling_params.items():
                if key in VideoGenerationRequest.model_fields and key not in request_data:
                    request_data[key] = value
                else:
                    extra_params[key] = value
            if extra_params:
                request_data["extra_params"] = extra_params
        return request_data

    @staticmethod
    def _coerce_output_format(raw_format: Any) -> StreamingVideoFormat:
        if raw_format == "m4s":
            return cast(StreamingVideoFormat, raw_format)
        raise ValueError("Invalid session.start format: expected 'm4s'.")

    async def _control_response_loop(
        self,
        websocket: WebSocketTransport,
        response_queue: asyncio.Queue[dict[str, Any]],
        send_lock: asyncio.Lock,
        stop_event: asyncio.Event,
        request_id: str,
        timeout: float | None,
        pause: _PauseSession | None = None,
        progress: _SessionProgress | None = None,
    ) -> None:
        try:
            while True:
                payload = await response_queue.get()
                try:
                    await asyncio.wait_for(self._send_json(websocket, payload, send_lock), timeout=timeout)
                finally:
                    response_queue.task_done()
        except (WebSocketDisconnect, OSError, asyncio.TimeoutError):
            if pause is not None and pause.requested.is_set():
                pause.disconnect()
                return
            stop_event.set()
            await self._abort_request(
                request_id,
                progress=progress,
                client_states=pause._client_states if pause else (),
            )
        except Exception:
            stop_event.set()
            await self._abort_request(
                request_id,
                progress=progress,
                client_states=pause._client_states if pause else (),
            )
            raise

    @staticmethod
    async def _send_json(
        websocket: WebSocketTransport, payload: dict[str, Any], send_lock: asyncio.Lock | None
    ) -> None:
        if send_lock is None:
            await websocket.send_json(payload)
        else:
            async with send_lock:
                await websocket.send_json(payload)

    async def _control_loop(
        self,
        websocket: WebSocketTransport,
        request_id: str,
        stop_event: asyncio.Event,
        send_lock: asyncio.Lock,
        progress: _SessionProgress,
        interaction_event_ids: set[str],
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        track_playback: bool = False,
        *,
        stop_received_at: list[float],
        response_queue: asyncio.Queue[dict[str, Any]],
        proxy: ProxyIngress | None = None,
    ) -> None:
        try:
            while not stop_event.is_set():
                pause = progress.pause
                if progress.stalled_for(self._stall_timeout) and not (pause and pause.requested.is_set()):
                    stop_event.set()
                    await self._abort_request(
                        request_id,
                        progress=progress,
                        client_states=pause._client_states if pause else (),
                    )
                    await self._send_error(
                        websocket,
                        "Stall timeout: no generation progress",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    return

                poll_timeout = min(_CONTROL_POLL_INTERVAL, self._stall_timeout)
                try:
                    raw = await receive_text_with_timeout(websocket, poll_timeout)
                except (WebSocketDisconnect, KeyError) as exc:
                    if isinstance(exc, KeyError):
                        await self._send_error(websocket, "Expected a JSON control message", send_lock=send_lock)
                    elif pause is not None and pause.requested.is_set():
                        pause.disconnect()
                        return
                    stop_event.set()
                    await self._abort_request(
                        request_id,
                        progress=progress,
                        client_states=pause._client_states if pause else (),
                    )
                    return

                if raw is None:
                    continue

                if len(raw) > _MAX_CONTROL_MESSAGE_SIZE:
                    await self._send_error(
                        websocket, "control message too large", send_lock=send_lock, response_queue=response_queue
                    )
                    continue

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await self._send_error(
                        websocket, "Invalid JSON message", send_lock=send_lock, response_queue=response_queue
                    )
                    continue

                if not isinstance(msg, dict):
                    await self._send_error(
                        websocket,
                        "WebSocket messages must be JSON objects",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    continue

                msg_type = msg.get("type")
                if msg_type == "session.stop":
                    if not stop_received_at:
                        stop_received_at.append(time.monotonic())
                    if pause is not None:
                        pause.request_stop(self._engine_client, stop_event)
                        return
                    stop_event.set()
                    if progress.abort_task is None:
                        progress.abort_task = asyncio.create_task(self._abort_request(request_id, progress=progress))
                    await asyncio.shield(progress.abort_task)
                    return
                if msg_type == "session.pause":
                    timeout = msg.get("ack_timeout_s", 30)
                    if (
                        pause is None
                        or (proxy is not None and (not proxy.bootstrap_ready.is_set() or proxy.sequence.ended))
                        or msg.get("drain") is not True
                        or type(timeout) not in (int, float)
                        or not 0 < timeout < math.inf
                    ):
                        response_queue.put_nowait({"type": "error", "message": "Invalid or unsupported drain pause"})
                        continue
                    if not pause.requested.is_set():
                        if proxy is not None and pause.needs_proxy_input(proxy):
                            response_queue.put_nowait(
                                {
                                    "type": "error",
                                    "message": "Append more proxy frames before pausing a partial paired packet",
                                }
                            )
                            continue
                        pause.timeout = timeout
                        pause.requested.set()
                        progress.touch()
                    continue
                if msg_type == "client.present_ack" and pause is not None:
                    try:
                        pause.acknowledge(msg)
                    except ValueError as exc:
                        response_queue.put_nowait({"type": "error", "message": str(exc)})
                    continue
                if msg_type == "session.ping":
                    progress.touch()
                    response_queue.put_nowait({"type": "session.pong"})
                    continue
                if pause is not None and pause.requested.is_set():
                    if msg_type == "session.proxy.append":
                        await asyncio.wait_for(websocket.receive_bytes(), timeout=self._start_timeout)
                    response_queue.put_nowait({"type": "error", "message": "Session is draining"})
                    continue
                if msg_type == "session.proxy.append" and proxy is not None:
                    try:
                        rgb = await asyncio.wait_for(websocket.receive_bytes(), timeout=self._start_timeout)
                    except (asyncio.TimeoutError, WebSocketDisconnect, KeyError):
                        stop_event.set()
                        await self._abort_request(
                            request_id,
                            progress=progress,
                            client_states=pause._client_states if pause else (),
                        )
                        return
                    try:
                        if pause is not None:
                            with anyio.fail_after(self._stall_timeout):
                                await pause.commit_packet(proxy, msg, rgb)
                        packet = proxy.receive(msg, rgb)
                    except (ValueError, OverflowError) as exc:
                        await self._send_error(websocket, str(exc), send_lock=send_lock, response_queue=response_queue)
                        continue
                    except Exception as exc:
                        logger.exception("Streaming control transaction failed for %s", request_id)
                        await self._send_error(websocket, f"Control transaction failed: {exc}", send_lock=send_lock)
                        await self._abort_request(
                            request_id,
                            progress=progress,
                            client_states=pause._client_states if pause else (),
                        )
                        stop_event.set()
                        return
                    if packet is not None:
                        interaction_queue.put_nowait(proxy.interaction_prompt(packet))
                    response_queue.put_nowait(proxy.credit_message())
                    progress.touch()
                    continue
                if proxy is not None and msg_type in ("session.interaction", "session.playback"):
                    await self._send_error(
                        websocket,
                        "Proxy sessions accept structural video controls",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    continue
                if msg_type == "session.playback":
                    position = msg.get("position_seconds")
                    try:
                        if (
                            isinstance(position, bool)
                            or not isinstance(position, (int, float))
                            or not math.isfinite(position)
                            or position < 0
                        ):
                            raise ValueError
                    except (ValueError, OverflowError):
                        await self._send_error(
                            websocket,
                            "position_seconds must be finite and non-negative",
                            send_lock=send_lock,
                            response_queue=response_queue,
                        )
                        continue
                    try:
                        await self._engine_client.update_streaming_playback(request_id, position)
                    except Exception:
                        logger.exception("Failed to update streaming playback for %s", request_id)
                        await self._send_error(
                            websocket, "Failed to update playback", send_lock=send_lock, response_queue=response_queue
                        )
                        stop_event.set()
                        await self._abort_request(
                            request_id,
                            progress=progress,
                            client_states=pause._client_states if pause else (),
                        )
                        return
                    progress.touch()
                    continue
                if msg_type == "session.interaction":
                    await self._handle_interaction(
                        websocket,
                        msg,
                        request_id=request_id,
                        send_lock=send_lock,
                        response_queue=response_queue,
                        interaction_event_ids=interaction_event_ids,
                        interaction_queue=interaction_queue,
                        stop_event=stop_event,
                        progress=progress,
                        track_playback=track_playback,
                    )
                    continue
                await self._send_error(
                    websocket, f"Unknown message type: {msg_type}", send_lock=send_lock, response_queue=response_queue
                )

        except (WebSocketDisconnect, OSError, asyncio.TimeoutError):
            if progress.pause is not None and progress.pause.requested.is_set():
                progress.pause.disconnect()
                return
            stop_event.set()
            await self._abort_request(
                request_id,
                progress=progress,
                client_states=progress.pause._client_states if progress.pause else (),
            )
        except asyncio.QueueFull:
            if not stop_event.is_set():
                stop_event.set()
                await self._abort_request(
                    request_id,
                    progress=progress,
                    client_states=progress.pause._client_states if progress.pause else (),
                )
            await self._send_error(
                websocket, "control response queue is full", code="control_queue_full", send_lock=send_lock
            )

    async def _interaction_delivery_loop(
        self,
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        *,
        websocket: WebSocketTransport,
        response_queue: asyncio.Queue[dict[str, Any]],
        stop_event: asyncio.Event,
        request_id: str,
        send_lock: asyncio.Lock,
        progress: _SessionProgress,
        interaction_event_ids: set[str],
        track_playback: bool,
        proxy: ProxyIngress | None = None,
    ) -> None:
        """Deliver accepted interactions in ingress order without blocking the reader."""

        async def on_rejected(event_id: str, reason: str) -> None:
            # A rejection that arrives after the queued ack is reported as a
            # correlated error; the generation keeps streaming.
            logger.info("Interaction %s rejected for request %s: %s", event_id, request_id, reason)
            interaction_event_ids.discard(event_id)
            await self._send_error(
                websocket,
                "Failed to apply interaction",
                code="interaction_failed",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            if proxy is not None:
                stop_event.set()
                await self._abort_request(
                    request_id,
                    progress=progress,
                    client_states=progress.pause._client_states if progress.pause else (),
                )

        try:
            while True:
                interaction = await interaction_queue.get()
                try:
                    try:
                        if proxy is not None:
                            await proxy.engine_ready.wait()
                        if track_playback:
                            await self._engine_client.submit_interaction_async(
                                request_id,
                                interaction=interaction,
                                track_playback=True,
                                on_error=on_rejected,
                            )
                        else:
                            await self._engine_client.submit_interaction_async(
                                request_id,
                                interaction=interaction,
                                on_error=on_rejected,
                            )
                        progress.touch()
                    except asyncio.CancelledError:
                        await self._release_interaction_reservation(request_id, interaction["event_id"], track_playback)
                        raise
                    except Exception:
                        logger.exception("Failed to apply interaction for request %s", request_id, exc_info=True)
                        interaction_event_ids.discard(interaction["event_id"])
                        await self._release_interaction_reservation(request_id, interaction["event_id"], track_playback)
                        await self._send_error(
                            websocket,
                            "Failed to apply interaction",
                            code="interaction_failed",
                            request_id=request_id,
                            event_id=interaction["event_id"],
                            send_lock=send_lock,
                            response_queue=response_queue,
                        )
                        if proxy is not None:
                            stop_event.set()
                            await self._abort_request(
                                request_id,
                                progress=progress,
                                client_states=progress.pause._client_states if progress.pause else (),
                            )
                            return
                finally:
                    interaction_queue.task_done()

        except asyncio.QueueFull:
            stop_event.set()
            await self._abort_request(
                request_id,
                progress=progress,
                client_states=progress.pause._client_states if progress.pause else (),
            )

    async def _release_interaction_reservation(self, request_id: str, event_id: str, track_playback: bool) -> None:
        if not track_playback:
            return
        try:
            await self._engine_client.release_streaming_interaction(request_id, event_id)
        except Exception:
            logger.debug("Failed to release interaction reservation", exc_info=True)

    async def _release_queued_interactions(
        self,
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        *,
        request_id: str,
        track_playback: bool,
        interaction_event_ids: set[str],
    ) -> None:
        while True:
            try:
                interaction = interaction_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            interaction_event_ids.discard(interaction["event_id"])
            await self._release_interaction_reservation(request_id, interaction["event_id"], track_playback)
            interaction_queue.task_done()

    async def _abort_request(
        self,
        request_id: str,
        *,
        progress: _SessionProgress | None = None,
        client_states: Iterable[Any] = (),
    ) -> None:
        if progress is not None:
            progress.capture_internal_request_ids(self._engine_client, request_id)
        try:
            await abort_video_request(
                self._engine_client,
                request_id,
                timeout=ABORT_TIMEOUT_S,
                client_states=client_states,
                internal_request_ids=progress.internal_request_ids if progress is not None else (),
            )
            if progress is not None:
                progress.abort_error = None
                progress.abort_succeeded = True
        except Exception as exc:
            if progress is not None:
                progress.abort_error = exc
                progress.abort_succeeded = False
            logger.debug("Failed to abort streaming video request %s", request_id, exc_info=True)

    async def _handle_interaction(
        self,
        websocket: WebSocketTransport,
        msg: dict[str, Any],
        *,
        request_id: str,
        send_lock: asyncio.Lock,
        interaction_event_ids: set[str],
        interaction_queue: asyncio.Queue[OmniInteractionPrompt],
        stop_event: asyncio.Event,
        progress: _SessionProgress,
        track_playback: bool = False,
        response_queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        interaction = msg.get("interaction")
        if not isinstance(interaction, dict):
            await self._send_error(
                websocket,
                "session.interaction requires an interaction object",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        event_id = interaction.get("event_id")
        if event_id is None:
            event_id = uuid.uuid4().hex
        elif not isinstance(event_id, str) or not event_id or len(event_id) > 128:
            await self._send_error(
                websocket,
                "session.interaction event_id must be a non-empty string of at most 128 characters",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        event = interaction.get("event")
        if not isinstance(event, dict):
            await self._send_error(
                websocket,
                "session.interaction requires event object",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        prompt = event.get("prompt")
        multi_modal_data = event.get("multi_modal_data")
        has_prompt = isinstance(prompt, str) and bool(prompt.strip())
        has_mm = isinstance(multi_modal_data, dict) and bool(multi_modal_data)
        if not has_prompt and not has_mm:
            await self._send_error(
                websocket,
                "session.interaction requires a non-empty event.prompt and/or non-empty event.multi_modal_data",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        if "prompt" in event and prompt is not None and not has_prompt:
            await self._send_error(
                websocket,
                "session.interaction event.prompt must be a non-empty string when provided",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        if "multi_modal_data" in event and multi_modal_data is not None and not has_mm:
            await self._send_error(
                websocket,
                "session.interaction event.multi_modal_data must be a non-empty object when provided",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        if has_mm:
            assert isinstance(multi_modal_data, dict)
            for modality, payload in multi_modal_data.items():
                if not isinstance(payload, dict):
                    await self._send_error(
                        websocket,
                        f"session.interaction multi_modal_data[{modality!r}] must be an object",
                        send_lock=send_lock,
                        response_queue=response_queue,
                    )
                    return

        if "negative_prompt" in event and event["negative_prompt"] is not None:
            await self._send_error(
                websocket,
                "session.interaction negative_prompt is not supported in this release",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        normalized_event: dict[str, Any] = {}
        if has_prompt:
            normalized_event["prompt"] = prompt
        if has_mm:
            normalized_event["multi_modal_data"] = multi_modal_data
        # Preserve other event fields that OmniInteractionEvent may carry.
        for key, value in event.items():
            if key not in normalized_event and key not in ("prompt", "multi_modal_data"):
                normalized_event[key] = value

        normalized: OmniInteractionPrompt = {
            "event_id": event_id,
            "event": cast(OmniInteractionEvent, normalized_event),
        }
        transition_chunks = interaction.get("transition_chunks")
        if transition_chunks is not None:
            try:
                if (
                    isinstance(transition_chunks, bool)
                    or not isinstance(transition_chunks, (int, float))
                    or (isinstance(transition_chunks, float) and not transition_chunks.is_integer())
                ):
                    raise ValueError
                normalized["transition_chunks"] = int(transition_chunks)
            except (TypeError, ValueError):
                await self._send_error(
                    websocket,
                    "session.interaction transition_chunks must be an integer",
                    send_lock=send_lock,
                    response_queue=response_queue,
                )
                return
            if normalized["transition_chunks"] < 0:
                await self._send_error(
                    websocket,
                    "session.interaction transition_chunks must be >= 0",
                    send_lock=send_lock,
                    response_queue=response_queue,
                )
                return

        if event_id in interaction_event_ids:
            await self._send_error(
                websocket,
                "event_id_conflict",
                code="event_id_conflict",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        if len(interaction_event_ids) >= _MAX_INTERACTION_HISTORY_SIZE:
            await self._send_error(
                websocket,
                "interaction history is full; start a new session",
                code="interaction_history_full",
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        interaction_event_ids.add(event_id)

        received_at: float | None = None
        reservation_attempted = False
        try:
            if interaction_queue.full():
                raise asyncio.QueueFull
            if track_playback:
                reservation_attempted = True
                received_at = await self._engine_client.reserve_streaming_interaction(request_id, event_id)
            response_queue.put_nowait(
                {
                    "type": "session.interaction.queued",
                    "request_id": request_id,
                    "event_id": event_id,
                    **({"received_at": received_at} if received_at is not None else {}),
                }
            )
            interaction_queue.put_nowait(normalized)
        except asyncio.QueueFull:
            interaction_event_ids.discard(event_id)
            await self._release_interaction_reservation(request_id, event_id, reservation_attempted)
            stop_event.set()
            await self._abort_request(
                request_id,
                progress=progress,
                client_states=progress.pause._client_states if progress.pause else (),
            )
            await self._send_error(
                websocket,
                "interaction queue is full",
                code="interaction_queue_full",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return
        except asyncio.CancelledError:
            interaction_event_ids.discard(event_id)
            await self._release_interaction_reservation(request_id, event_id, reservation_attempted)
            raise
        except Exception:
            logger.exception("Failed to reserve interaction for request %s", request_id, exc_info=True)
            interaction_event_ids.discard(event_id)
            await self._release_interaction_reservation(request_id, event_id, reservation_attempted)
            await self._send_error(
                websocket,
                "Failed to queue interaction",
                code="interaction_failed",
                request_id=request_id,
                event_id=event_id,
                send_lock=send_lock,
                response_queue=response_queue,
            )
            return

        progress.touch()

    async def _until_stop(
        self, outputs: AsyncGenerator[OmniRequestOutput, None], stop_event: asyncio.Event
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        try:
            while not stop_event.is_set():
                next_output = asyncio.ensure_future(anext(outputs))
                stop_waiter = asyncio.create_task(stop_event.wait())
                try:
                    await asyncio.wait({next_output, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)
                    if stop_event.is_set():
                        return
                    try:
                        yield await next_output
                    except StopAsyncIteration:
                        return
                finally:
                    stop_waiter.cancel()
                    next_output.cancel()
                    await asyncio.gather(stop_waiter, next_output, return_exceptions=True)
        finally:
            await outputs.aclose()

    async def _until_pause(
        self,
        outputs: AsyncGenerator[OmniRequestOutput, None],
        pause: _PauseSession,
        proxy: ProxyIngress | None,
        stop_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        detached = False
        fenced = False

        async def _ensure_fenced() -> bool:
            nonlocal fenced
            if fenced:
                return True
            fence = getattr(self._engine_client, "fence_pause", None)
            if callable(fence):
                commit_epoch = pause.boundary.get("commit_epoch")
                fence_res = fence(
                    pause.request_id,
                    commit_epoch=commit_epoch,
                    timeout=min(self._stall_timeout, pause.timeout),
                )
                if inspect.isawaitable(fence_res):
                    fence_res = await fence_res
                if not isinstance(fence_res, Mapping):
                    raise RuntimeError(f"fence_pause returned invalid response for commit_epoch={commit_epoch}")
                if commit_epoch is not None and fence_res.get("commit_epoch") != commit_epoch:
                    got_epoch = fence_res.get("commit_epoch")
                    raise RuntimeError(f"fence_pause commit_epoch mismatch: expected {commit_epoch}, got {got_epoch}")
                if fence_res.get("fenced") is False and fence_res.get("awaiting_next_boundary") is True:
                    return False
                if fence_res.get("fenced") is not True:
                    raise RuntimeError(f"Worker did not pause cleanly at commit_epoch={commit_epoch}")
            fenced = True
            return True

        async def _abort_staged_pause_if_stopped() -> bool:
            nonlocal fenced
            if not ((stop_event is not None and stop_event.is_set()) or pause.abort_task is not None or pause.stopped):
                return False
            if pause.ticket is not None:
                try:
                    await asyncio.wait_for(pause.backend.discard(pause.ticket), timeout=self._stall_timeout)
                except Exception as exc:
                    pause.discard_error = str(exc) or type(exc).__name__
                    pause.stopped = True
                else:
                    pause.ticket = None
            if fenced:
                fenced = False
                unfence = getattr(self._engine_client, "unfence_pause", None)
                if callable(unfence):
                    try:
                        res = unfence(pause.request_id, timeout=ABORT_TIMEOUT_S)
                        if inspect.isawaitable(res):
                            await res
                    except Exception:
                        logger.debug("Failed to unfence cancelled pause %s", pause.request_id, exc_info=True)
            return True

        try:
            while True:
                if pause.abort_task is not None or pause.stopped or (stop_event is not None and stop_event.is_set()):
                    return
                if pause.requested.is_set() and pause.committed > pause.offset and pause.boundary.get("pause_boundary"):
                    if await _ensure_fenced() and await pause.stage_if_ready(proxy, stop_event=stop_event):
                        if await _abort_staged_pause_if_stopped():
                            return
                        pause.detach(outputs, self._engine_client)
                        key = (pause.world, pause.token)
                        self._pending[key] = pause
                        pause.attached = True
                        detached = True
                        return
                    if await _abort_staged_pause_if_stopped():
                        return
                next_output = asyncio.ensure_future(anext(outputs))
                requested = asyncio.create_task(pause.requested.wait())
                stop_waiter = asyncio.create_task(stop_event.wait()) if stop_event is not None else None
                wait_tasks: set[asyncio.Task[Any]] = {next_output, requested}
                if stop_waiter is not None:
                    wait_tasks.add(stop_waiter)
                try:
                    await asyncio.wait(wait_tasks, return_when=asyncio.FIRST_COMPLETED)
                    if (
                        pause.abort_task is not None
                        or pause.stopped
                        or (stop_event is not None and stop_event.is_set())
                    ):
                        return
                    if (
                        not next_output.done()
                        and pause.requested.is_set()
                        and pause.committed > pause.offset
                        and pause.boundary.get("pause_boundary")
                    ):
                        if await _ensure_fenced():
                            await asyncio.sleep(0)
                            staged_while_waiting = not next_output.done() and await pause.stage_if_ready(
                                proxy,
                                stop_event=stop_event,
                            )
                            if staged_while_waiting:
                                if await _abort_staged_pause_if_stopped():
                                    return
                                pause.detach(outputs, self._engine_client)
                                key = (pause.world, pause.token)
                                self._pending[key] = pause
                                pause.attached = True
                                detached = True
                                return
                            if await _abort_staged_pause_if_stopped():
                                return
                    if not next_output.done():
                        wait_more: set[asyncio.Task[Any]] = {next_output}
                        if stop_waiter is not None:
                            wait_more.add(stop_waiter)
                        await asyncio.wait(
                            wait_more,
                            timeout=self._stall_timeout if pause.requested.is_set() else None,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if pause.abort_task is not None or (stop_event is not None and stop_event.is_set()):
                            return
                        if not next_output.done():
                            raise asyncio.TimeoutError("Timed out waiting for streaming pause boundary")
                    try:
                        result = await next_output
                    except StopAsyncIteration:
                        return
                finally:
                    requested.cancel()
                    if stop_waiter is not None:
                        stop_waiter.cancel()
                    next_output.cancel()
                    to_gather: list[asyncio.Task[Any]] = [requested, next_output]
                    if stop_waiter is not None:
                        to_gather.append(stop_waiter)
                    await asyncio.gather(*to_gather, return_exceptions=True)
                yield result
        finally:
            if not detached:
                if pause.ticket is not None:
                    key = (pause.world, pause.token)
                    self._pending[key] = pause
                    pause.attached = False
                    pause.detached_at = time.monotonic()
                    self._schedule_pending_reap(key, pause)
                if fenced:
                    unfence = getattr(self._engine_client, "unfence_pause", None)
                    if callable(unfence):
                        try:
                            res = unfence(pause.request_id, timeout=ABORT_TIMEOUT_S)
                            if inspect.isawaitable(res):
                                await res
                        except Exception:
                            logger.debug("Failed to unfence cancelled pause %s", pause.request_id, exc_info=True)
                await outputs.aclose()

    async def _stream_video_bytes(
        self,
        request: VideoGenerationRequest,
        request_id: str,
        output_format: StreamingVideoFormat,
        progress: _SessionProgress,
        *,
        proxy: ProxyIngress | None = None,
        stop_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[tuple[bytes, dict[str, Any]], None]:
        """Yield encoded video bytes from diffusion streaming outputs."""
        if stop_event is None:
            prompt, gen_params, vp = await self._build_prompt_and_sampling_params(request)
        else:
            if stop_event.is_set():
                return
            prep_task = asyncio.create_task(self._build_prompt_and_sampling_params(request))
            stop_task = asyncio.create_task(stop_event.wait())
            try:
                done, _ = await asyncio.wait({prep_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
                if stop_event.is_set() or stop_task in done:
                    return
                prompt, gen_params, vp = await prep_task
            finally:
                for task in (prep_task, stop_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(prep_task, stop_task, return_exceptions=True)
        if proxy is not None:
            media = prompt.get("multi_modal_data") or {}
            prompt["multi_modal_data"] = {**media, **proxy.bootstrap_media()}
            gen_params.fps = gen_params.frame_rate = proxy.spec.fps
            vp.fps = proxy.spec.fps
        video_codec_options = {"preset": "ultrafast", "threads": "0", "tune": "zerolatency"}
        if isinstance(request.extra_params, dict) and "video_codec_options" in request.extra_params:
            video_codec_options = request.extra_params["video_codec_options"]

        output_fps = vp.fps or gen_params.resolved_frame_rate or 16
        encoder = create_streaming_video_encoder(
            output_format=output_format,
            fps=output_fps,
            video_codec_options=video_codec_options,
        )
        pacing = request.streaming_pacing
        max_output_bytes = pacing.max_output_bytes if pacing is not None and pacing.enabled else None
        # Encoding must not block playback feedback, interactions, or stop.
        # One worker also serializes close behind an encode that is still
        # running when its asyncio waiter is cancelled.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-stream-encoder")
        loop = asyncio.get_running_loop()
        close_future: Future[bytes] | None = None

        def close_encoder() -> bytes:
            try:
                return encoder.close()
            except Exception:
                logger.exception("Failed to close streaming video encoder for %s", request_id)
                raise

        pause = progress.pause
        pending_trailer: tuple[bytes, dict[str, Any]] | None = None

        async def _emit_close_trailer() -> tuple[bytes, dict[str, Any]] | None:
            nonlocal close_future
            if close_future is None:
                close_future = executor.submit(close_encoder)
            # Shield the queued close: cancelling the session must not cancel
            # the cleanup operation before the encoder thread gets to it.
            close_waiter = asyncio.wrap_future(close_future)
            close_waiter.add_done_callback(lambda future: None if future.cancelled() else future.exception())
            final_chunk = await asyncio.shield(close_waiter)
            if max_output_bytes is not None and len(final_chunk or b"") > max_output_bytes:
                raise ValueError("encoded streaming trailer exceeds streaming_pacing.max_output_bytes")
            if not final_chunk:
                return None
            return (
                final_chunk,
                self._build_chunk_metadata(
                    request_id=request_id,
                    kind="trailer",
                    byte_length=len(final_chunk),
                    num_frames=0,
                    stream_metadata={},
                ),
            )

        if pause is not None:

            async def flush_before_stage() -> None:
                nonlocal pending_trailer
                if close_future is not None:
                    return
                trailer = await _emit_close_trailer()
                if trailer is not None:
                    final_chunk, trailer_metadata = trailer
                    await pause.record(trailer_metadata, final_chunk)
                    pause._pre_recorded_trailer = trailer_metadata
                    pending_trailer = trailer

            pause.flush_before_stage = flush_before_stage

        try:
            outputs = self._iter_generation_outputs(prompt, gen_params, request_id, progress)
            if pause is not None:
                outputs = self._until_pause(outputs, pause, proxy, stop_event=stop_event)
            elif stop_event is not None:
                outputs = self._until_stop(outputs, stop_event)
            async for result in outputs:
                progress.capture_internal_request_ids(self._engine_client, request_id)
                if pause is not None:
                    pause.capture_client_states(self._engine_client)
                if result.error:
                    raise RuntimeError(str(result.error))
                if proxy is not None:
                    proxy.engine_ready.set()
                encoded_chunks = await loop.run_in_executor(
                    executor, lambda: list(self._encode_generation_result(result, request_id, encoder))
                )
                for chunk, metadata in encoded_chunks:
                    if max_output_bytes is not None and len(chunk) > max_output_bytes:
                        raise ValueError("encoded streaming chunk exceeds streaming_pacing.max_output_bytes")
                    yield (chunk, metadata)

            if pending_trailer is not None:
                yield pending_trailer
            elif close_future is None:
                trailer = await _emit_close_trailer()
                if trailer is not None:
                    yield trailer
        finally:
            if pause is not None:
                pause.flush_before_stage = None
            if close_future is None:
                executor.submit(close_encoder)
            # Do not join a running encode on the event-loop thread. The
            # executor drains its queued close and then releases its worker.
            executor.shutdown(wait=False)

    def _encode_generation_result(
        self,
        result: OmniRequestOutput,
        request_id: str,
        encoder: FragmentedMP4VideoEncoder,
    ) -> Iterator[tuple[bytes, dict[str, Any]]]:
        """Encode one result, preserving metadata even when the muxer buffers all bytes."""
        videos = self._extract_video_outputs(result)
        audio, audio_sample_rate = self._extract_audio_output(result)
        if audio is not None and len(videos) != 1:
            raise ValueError("A streaming result with audio must contain exactly one video.")
        stream_metadata = self._extract_stream_metadata(result)
        for index, video in enumerate(videos):
            chunk = encoder.encode(video, audio, audio_sample_rate=audio_sample_rate)
            metadata = self._build_chunk_metadata(
                request_id=request_id,
                kind="media",
                byte_length=len(chunk),
                num_frames=self._num_video_frames(video),
                stream_metadata=stream_metadata if index == 0 else {},
            )
            if audio is not None:
                metadata["num_audio_samples"] = self._num_audio_samples(audio)
                metadata["audio_sample_rate"] = encoder.audio_sample_rate
            yield (chunk, metadata)

    async def _build_prompt_and_sampling_params(
        self,
        request: VideoGenerationRequest,
    ) -> tuple[OmniTextPrompt, OmniDiffusionSamplingParams, VideoParams]:
        """Build text-only diffusion inputs for the streaming endpoint.

        Raises:
            HTTPException: 400 for references this model cannot take or decode, an invalid ``lora``, or when
                ``extra_params`` is not an object or sets ``preencode_mp4``, ``continue_from`` or
                ``continue_into``, none of which streaming sessions support.
        """
        prompt: OmniTextPrompt = OmniTextPrompt(prompt=request.prompt)
        if request.negative_prompt is not None:
            prompt["negative_prompt"] = request.negative_prompt

        gen_params = resolve_diffusion_sampling_params(get_default_sampling_params_list(self._engine_client))
        gen_params.streaming_buffer_seconds = request.streaming_buffer_seconds
        if request.streaming_pacing is not None and request.streaming_pacing.enabled:
            gen_params.streaming_max_output_bytes = request.streaming_pacing.max_output_bytes
            gen_params.streaming_idle_timeout_s = request.streaming_pacing.idle_timeout_s
        vp = request.resolve_video_params()
        input_image = await self._decode_image_reference(request, max_images=self._validate_reference_limits(request))
        if input_image is not None:
            prompt["multi_modal_data"] = {"image": input_image}

        if vp.width is not None and vp.height is not None:
            gen_params.width = vp.width
            gen_params.height = vp.height
        if vp.num_frames is not None:
            gen_params.num_frames = vp.num_frames
        if vp.fps is not None:
            gen_params.fps = vp.fps
            gen_params.frame_rate = float(vp.fps)

        provided_fields = request.model_fields_set
        if "num_inference_steps" in provided_fields and request.num_inference_steps is not None:
            gen_params.num_inference_steps = request.num_inference_steps
        if "quality" in provided_fields:
            gen_params.quality = request.quality
        if "guidance_scale" in provided_fields and request.guidance_scale is not None:
            gen_params.guidance_scale = request.guidance_scale
        if "guidance_scale_2" in provided_fields and request.guidance_scale_2 is not None:
            gen_params.guidance_scale_2 = request.guidance_scale_2
        if "true_cfg_scale" in provided_fields and request.true_cfg_scale is not None:
            gen_params.true_cfg_scale = request.true_cfg_scale
        if "seed" in provided_fields and request.seed is not None:
            gen_params.seed = request.seed
        if "boundary_ratio" in provided_fields and request.boundary_ratio is not None:
            gen_params.boundary_ratio = request.boundary_ratio
        if "flow_shift" in provided_fields and request.flow_shift is not None:
            gen_params.extra_args["flow_shift"] = request.flow_shift

        if request.extra_params is not None:
            if not isinstance(request.extra_params, dict):
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value,
                    detail="extra_params must be a JSON object/dict.",
                )
            # Worker-side pre-encoding produces one progressive MP4, which this
            # path's incremental fMP4 encoder cannot consume; streaming already
            # overlaps encoding through that encoder instead.
            if request.extra_params.get("preencode_mp4"):
                raise HTTPException(
                    status_code=HTTPStatus.BAD_REQUEST.value,
                    detail="preencode_mp4 is not supported for streaming video sessions.",
                )
            for key in (CONTINUE_FROM, CONTINUE_INTO):
                if request.extra_params.get(key) is not None:
                    raise HTTPException(
                        status_code=HTTPStatus.BAD_REQUEST.value,
                        detail=(
                            f"{key} is not supported for streaming video sessions; "
                            "use POST /v1/videos or POST /v1/videos/sync."
                        ),
                    )
            gen_params.extra_args.update(request.extra_params)
            gen_params.extra_args.pop("latent_cache_key", None)

        self._apply_lora(request.lora, gen_params)
        return prompt, gen_params, vp

    def _validate_reference_limits(self, request: VideoGenerationRequest) -> int:
        """Validate reference types and return the maximum ordered image count."""
        from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
        from vllm_omni.entrypoints.openai.serving_video import _stage_diffusion_model_class_name

        engine_client = getattr(self, "_engine_client", None)
        get_od_config = getattr(engine_client, "get_diffusion_od_config", None)
        od_config = get_od_config() if callable(get_od_config) else getattr(engine_client, "od_config", None)
        names = [getattr(od_config, "model_class_name", None)]
        names.extend(_stage_diffusion_model_class_name(stage) for stage in getattr(self, "_stage_configs", None) or ())
        models = [get_diffusion_model_metadata(name) for name in names if name]
        image_only = next((model for model in models if model.image_only_references), None)
        if image_only is not None:
            if request.video_reference is not None or request.audio_reference is not None:
                raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail="This model supports only image references.")
            limit = image_only.max_multimodal_image_inputs or 1
            images = request.image_reference
            if images is None or (isinstance(images, list) and not 1 <= len(images) <= limit):
                raise HTTPException(400, detail=f"This model requires between 1 and {limit} image references.")
            return limit
        limits = [
            metadata.max_multimodal_image_inputs
            for metadata in models
            if metadata.supports_multimodal_inputs and metadata.max_multimodal_image_inputs
        ]
        return max(limits, default=1)

    @staticmethod
    async def _decode_image_reference(
        request: VideoGenerationRequest, *, max_images: int = 1
    ) -> Image.Image | list[Image.Image] | None:
        """Decode the session's image reference, or an ordered list for models that accept several."""
        image_reference = request.image_reference
        if isinstance(image_reference, list):
            if max_images <= 1:
                raise HTTPException(
                    HTTPStatus.BAD_REQUEST.value, detail="image_reference must be a single image reference."
                )
            if not 1 <= len(image_reference) <= max_images:
                raise HTTPException(
                    HTTPStatus.BAD_REQUEST.value,
                    detail=f"image_reference must list between 1 and {max_images} images.",
                )
            images = []
            for index, item in enumerate(image_reference):
                try:
                    media_data = await decode_input_reference(item, None, None)
                except InvalidInputReferenceError as exc:
                    raise HTTPException(
                        HTTPStatus.BAD_REQUEST.value, detail=f"image_reference[{index}]: {exc}"
                    ) from exc
                if not isinstance(media_data, Image.Image):
                    raise HTTPException(
                        HTTPStatus.BAD_REQUEST.value,
                        detail=f"image_reference[{index}] must resolve to an image.",
                    )
                images.append(media_data)
            return images
        try:
            media_data = await decode_input_reference(
                image_reference,
                None,
                None,
            )
        except InvalidInputReferenceError as exc:
            raise HTTPException(HTTPStatus.BAD_REQUEST.value, detail=str(exc)) from exc
        if media_data is not None and not isinstance(media_data, Image.Image):
            raise HTTPException(
                HTTPStatus.BAD_REQUEST.value,
                detail="image_reference must resolve to an image.",
            )
        return media_data

    @staticmethod
    def _apply_lora(lora_body: Any, gen_params: OmniDiffusionSamplingParams) -> None:
        try:
            lora_requests, lora_scales = parse_lora_requests(lora_body)
        except ValueError as e:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST.value,
                detail=str(e),
            ) from e

        if not lora_requests:
            return

        assert lora_scales is not None
        gen_params.lora_request = lora_requests
        gen_params.lora_scale = lora_scales

    async def _iter_generation_outputs(
        self,
        prompt: OmniTextPrompt,
        gen_params: OmniDiffusionSamplingParams,
        request_id: str,
        progress: _SessionProgress,
    ) -> AsyncGenerator[OmniRequestOutput, None]:
        stage_configs = self._stage_configs or self._engine_client.stage_configs
        if not stage_configs:
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="Stage configs not found. Start server with an omni diffusion model.",
            )

        if not is_video_generation_pipeline(stage_configs):
            raise HTTPException(
                status_code=HTTPStatus.SERVICE_UNAVAILABLE.value,
                detail="No final video output stage found in video generation pipeline.",
            )

        sampling_params_list = build_stage_sampling_params_list(
            list(stage_configs),
            get_default_sampling_params_list(self._engine_client),
            diffusion_params=gen_params,
            replace_diffusion_params=True,
        )

        async for output in self._engine_client.generate(
            prompt=prompt,
            request_id=request_id,
            sampling_params_list=sampling_params_list,
        ):
            progress.touch()
            yield output

    @staticmethod
    def _normalize_video_outputs(videos: DiffusionPayloadValue | None) -> list[DiffusionPayloadValue]:
        if videos is None:
            return []
        if isinstance(videos, (torch.Tensor, np.ndarray)) and videos.ndim == 5:
            return [videos[i] for i in range(videos.shape[0])]
        if isinstance(videos, list):
            if not videos:
                return []
            first = videos[0]
            if isinstance(first, (torch.Tensor, np.ndarray)) and first.ndim == 5:
                flattened: list[DiffusionPayloadValue] = []
                for item in videos:
                    if isinstance(item, (torch.Tensor, np.ndarray)) and item.ndim == 5:
                        flattened.extend([item[i] for i in range(item.shape[0])])
                    else:
                        flattened.append(item)
                return flattened
            if isinstance(first, list):
                return videos
            if isinstance(first, (torch.Tensor, np.ndarray)) and first.ndim == 3:
                return [videos]
            if isinstance(first, Image.Image):
                return [videos]
            return videos
        return [videos]

    def _extract_video_outputs(self, result: OmniRequestOutput) -> list[DiffusionPayloadValue]:
        videos: DiffusionPayloadValue | None = None
        if result.images:
            # Video frames may be list[list[Image.Image]] despite images: list[Image.Image].
            videos = result.images  # type: ignore[assignment]
        # OmniRequestOutput IS the RequestOutput now — images and
        # multimodal_output are checked directly on result.
        if videos is None:
            videos = result.multimodal_output.get("video")

        normalized = self._normalize_video_outputs(videos)
        if not normalized:
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail="No video outputs found in generation result.",
            )
        return normalized

    @staticmethod
    def _extract_audio_output(result: OmniRequestOutput) -> tuple[Any | None, int | None]:
        """Return the chunk's audio payload and sample rate, if the model streams audio."""
        multimodal_output = result.multimodal_output
        if not isinstance(multimodal_output, dict):
            return None, None
        audio = multimodal_output.get("audio")
        if audio is None:
            return None, None
        if isinstance(audio, list) and len(audio) == 1 and isinstance(audio[0], (np.ndarray, torch.Tensor)):
            audio = audio[0]
        metadata = multimodal_output.get("metadata")
        sample_rate = None
        if isinstance(metadata, dict):
            audio_metadata = metadata.get("audio")
            if isinstance(audio_metadata, dict):
                sample_rate = audio_metadata.get("sample_rate")
        return audio, _resolve_audio_sample_rate(audio, sample_rate) if sample_rate is not None else None

    @staticmethod
    def _num_audio_samples(audio: Any) -> int:
        if isinstance(audio, (np.ndarray, torch.Tensor)):
            if audio.ndim == 0:
                return 0
            if audio.ndim == 1:
                return int(audio.shape[0])
            return int(max(audio.shape[0], audio.shape[-1]))
        if isinstance(audio, list):
            return len(audio)
        return 0

    @staticmethod
    def _extract_stream_metadata(result: OmniRequestOutput) -> dict[str, Any]:
        multimodal_output = result.multimodal_output
        if not isinstance(multimodal_output, dict):
            return {}
        metadata = multimodal_output.get("metadata")
        if not isinstance(metadata, dict):
            return {}
        stream = metadata.get("stream")
        return dict(stream) if isinstance(stream, dict) else {}

    @staticmethod
    def _num_video_frames(video: DiffusionPayloadValue) -> int:
        if isinstance(video, (torch.Tensor, np.ndarray)) and len(video.shape) > 0:
            return int(video.shape[0])
        if isinstance(video, list):
            return len(video)
        return 0

    @staticmethod
    def _build_chunk_metadata(
        *,
        request_id: str,
        kind: str,
        byte_length: int,
        num_frames: int,
        stream_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Describe submitted media and emitted byte length, not a standalone fragment.

        Frame/sample counts and event IDs refer to the source generation chunk.
        Codec/muxer buffering can move its media into a later binary frame;
        a trailer reports zero submitted frames while flushing buffered media.
        """
        return {
            "type": "video.chunk_metadata",
            "request_id": request_id,
            "kind": kind,
            "num_frames": num_frames,
            "byte_length": byte_length,
            "generation_chunk_index": (stream_metadata.get("generation_chunk_index") if kind == "media" else None),
            "started_event_ids": stream_metadata.get("started_event_ids", []),
            "active_event_ids": stream_metadata.get("active_event_ids", []),
            "completed_event_ids": stream_metadata.get("completed_event_ids", []),
            **{key: stream_metadata[key] for key in ("pacing", "output_chunk_index") if key in stream_metadata},
            **{
                key: stream_metadata[key]
                for key in (
                    "frame_start",
                    "generated_raw_frames",
                    "generated_frames",
                    "withheld_frames",
                    "source_frame_start",
                    "source_frame_count",
                    "source_frames_consumed",
                    "accepted_control_cursor",
                    "model_commit_cursor",
                    "commit_epoch",
                    "proxy_packet_incomplete",
                    "pause_boundary",
                )
                if key in stream_metadata
            },
            **(
                {"coalesced_event_ids": stream_metadata["coalesced_event_ids"]}
                if stream_metadata.get("coalesced_event_ids")
                else {}
            ),
            # Model-specific per-chunk facts (e.g. TaoMate-R1's LoRA bank), forwarded verbatim.
            **(
                {"model": dict(stream_metadata["model"])}
                if kind == "media" and isinstance(stream_metadata.get("model"), dict)
                else {}
            ),
        }

    @staticmethod
    async def _send_error(
        websocket: WebSocketTransport,
        message: str,
        code: int | str | None = None,
        *,
        request_id: str | None = None,
        event_id: str | None = None,
        send_lock: asyncio.Lock | None = None,
        response_queue: asyncio.Queue[dict[str, Any]] | None = None,
    ) -> None:
        try:
            payload: dict[str, Any] = {"type": "error", "message": message}
            if code is not None:
                payload["code"] = code
            if request_id is not None:
                payload["request_id"] = request_id
            if event_id is not None:
                payload["event_id"] = event_id
            if response_queue is not None:
                response_queue.put_nowait(payload)
                return
            await asyncio.wait_for(
                OmniStreamingVideoOutputHandler._send_json(websocket, payload, send_lock), timeout=1.0
            )
        except asyncio.QueueFull:
            raise
        except Exception:
            pass
