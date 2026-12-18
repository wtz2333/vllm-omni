# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import io
import json
import statistics
import time
from bisect import bisect_left
from collections.abc import Callable
from pathlib import Path

import av
import soundfile as sf
from websockets.asyncio.client import connect

from vllm_omni.benchmarks.realtime_video.client import realtime_video_url, resolve_image_reference

from .runner import FPS, Workload


def _prepare_input(job: Workload, mode: str) -> tuple[str, list[bytes]]:
    extra: dict = {"backbone_resolution": str(job.resolution)}
    init: dict = {
        "type": "session.start",
        "model": job.model,
        "prompt": job.prompt,
        "width": job.width,
        "height": job.height,
        "num_frames": job.frames,
        "seed": job.seed,
        "fps": FPS,
        "extra_params": extra,
    }
    packets = []
    if mode == "stream":
        extra.update(job.media)
    else:
        init["image_reference"] = {"image_url": resolve_image_reference(job.media["image_path"])}
        extra["live_pcm"] = True
        with sf.SoundFile(job.media["audio_path"]) as audio:
            for _ in job.frames_per_chunk:
                samples = audio.read(24000, dtype="int16")
                if len(samples) != 24000:
                    raise ValueError("Incomplete half-second audio packet")
                packets.append(samples.astype("<i2", copy=False).tobytes())
    return json.dumps(init), packets


def _playback(data: bytearray, ends: list[int], arrivals: list[float], frames: int) -> dict:
    with av.open(io.BytesIO(data)) as container:
        packets = [p.pos + p.size for p in container.demux(video=0) if p.size]
    if len(packets) != frames:
        raise ValueError("Expected one H.264 packet per frame")
    ready = [arrivals[bisect_left(ends, offset)] for offset in packets]
    with av.open(io.BytesIO(data[: ends[bisect_left(ends, packets[0])]])) as prefix:
        if next(prefix.decode(video=0), None) is None:
            raise ValueError("First video fragment was not decodable")
    earliest = max(t - i / FPS for i, t in enumerate(ready))
    return {"ttfc_ms": 1000 * ready[0], "stall_ms": 1000 * max(0, earliest - ready[0] - 0.5)}


async def _session(url: str, job: Workload, mode: str, header: str, packets: list[bytes]) -> tuple[bytearray, dict]:
    expected = job.frames_per_chunk
    data = bytearray()
    ends: list[int] = []
    arrivals: list[float] = []
    times: list[float] = []
    sent: list[float] = []
    async with connect(url, compression=None, max_size=None) as ws:

        async def send_audio() -> None:
            for i, packet in enumerate(packets):
                if mode == "paced":
                    await asyncio.sleep(max(0, start + 0.5 * (i + 1) - time.perf_counter()))
                await ws.send(packet)
                sent.append(time.perf_counter() - start)

        async def receive() -> None:
            async for message in ws:
                if not isinstance(message, str):
                    raise ValueError("Received binary data without metadata")
                info = json.loads(message)
                if info["type"] == "error":
                    raise RuntimeError(info)
                if info["type"] == "session.done":
                    if info.get("stopped") or len(times) != len(expected):
                        raise ValueError("Incomplete video session")
                    return
                if info["type"] != "video.chunk_metadata":
                    continue
                payload = await ws.recv()
                now = time.perf_counter() - start
                if not isinstance(payload, bytes) or len(payload) != info["byte_length"]:
                    raise ValueError("Invalid video payload")
                data.extend(payload)
                ends.append(len(data))
                arrivals.append(now)
                if info["kind"] == "media":
                    i = len(times)
                    if i >= len(expected) or info["generation_chunk_index"] != i or info["num_frames"] != expected[i]:
                        raise ValueError(f"Unexpected window at index {i}")
                    times.append(now)
            raise RuntimeError("Missing session.done")

        start = time.perf_counter()
        await ws.send(header)
        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(receive())
        try:
            await asyncio.gather(sender, receiver)
            end = time.perf_counter() - start
        finally:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Non-increasing video arrivals")
    metrics: dict = {
        "e2e_s": end,
        "chunk_s": times,
        "frames_per_chunk": expected,
        "audio_sent_s": sent,
        "interval_ms": [1000 * (b - a) for a, b in zip(times, times[1:])],
        "steady_fps": sum(expected[1:]) / (times[-1] - times[0]),
        **_playback(data, ends, arrivals, job.frames),
    }
    if mode == "paced":
        lag = [(t - s) * 1000 for t, s in zip(times, sent, strict=True)]
        metrics.update(lag_ms=lag, tail_lag_ms=lag[-1])
        metrics["send_error_ms"] = max(abs(1000 * t - 500 * (i + 1)) for i, t in enumerate(sent))
        if len(lag) >= 8:
            metrics["lag_growth_ms"] = statistics.median(lag[-3:]) - statistics.median(lag[2:5])
    return data, metrics


def streaming_request(job: Workload, base_url: str, mode: str, timeout: float) -> Callable[[Path], dict]:
    url = realtime_video_url(base_url)
    header, packets = _prepare_input(job, mode)

    async def one() -> tuple[bytearray, dict]:
        return await asyncio.wait_for(_session(url, job, mode, header, packets), timeout)

    def generate(path: Path) -> dict:
        data, metrics = asyncio.run(one())
        path.write_bytes(data)
        return metrics

    return generate
