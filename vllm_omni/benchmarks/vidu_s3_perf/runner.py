# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

import av
import soundfile as sf

from vllm_omni.benchmarks.realtime_video.client import git_revision
from vllm_omni.benchmarks.realtime_video.workload import percentile

FPS = 24


@dataclass(frozen=True)
class Workload:
    model: str
    variant: str
    prompt: str
    media: dict
    resolution: int
    width: int
    height: int
    frames: int
    seed: int
    num_gpus: int

    @property
    def avatar(self) -> bool:
        return self.variant.startswith("avatar-")

    @property
    def frames_per_chunk(self) -> list[int]:
        if self.avatar:
            return [13] + [12] * ((self.frames - 13) // 12)
        return [1] + [min(4, self.frames - i) for i in range(1, self.frames, 4)]


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(part)
    return checksum.hexdigest()


def prepare(args: argparse.Namespace) -> tuple[Workload, list[str]]:
    from vllm_omni.diffusion.models.vidu_s3.conditioning import (
        canvas_size,
        editing_canvas_size,
        image_size,
        probe_editing_source,
    )

    avatar = args.variant.startswith("avatar-")
    pro = args.variant.endswith("-pro")
    gpus = args.num_gpus or (4 if pro else 1)
    if pro and gpus != 4:
        raise ValueError("Vidu S3 Pro requires TP4")
    if not args.prompt.strip() or args.num_requests < 1 or args.num_warmups < 0:
        raise ValueError("Provide a prompt, positive request count and nonnegative warmup count")
    if args.frames < 9 or (args.mode != "offline" and args.frames > 1441):
        raise ValueError("Expected at least 9 frames and at most 1441 for streaming")
    if args.mode == "offline":
        if args.base_url:
            raise ValueError("--base-url applies only to streaming runs")
        if args.profile == "full" and pro:
            raise ValueError("Full FP8 conversion requires a Mini backbone")
    else:
        if not args.base_url:
            raise ValueError("Streaming requires --base-url")
        url = urlsplit(args.base_url)
        if (
            url.scheme not in {"http", "https", "ws", "wss"}
            or not url.hostname
            or url.path.strip("/")
            or url.query
            or url.fragment
            or url.username is not None
        ):
            raise ValueError("Provide a server origin without credentials, path, query or fragment")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Expected a positive finite timeout")
        if args.cache or args.profile:
            raise ValueError("Configure streaming optimizations on the server and record them with --label")
        if args.mode != "stream" and not avatar:
            raise ValueError("Incremental audio requires Avatar")

    if avatar:
        if not args.image or not args.audio or args.video or args.reference:
            raise ValueError("Avatar requires --image and --audio only")
        if not 25 <= args.frames <= 1441 or (args.frames - 1) % 12:
            raise ValueError("Avatar requires 1 + 12*N frames in [25, 1441]")
        w, h = image_size(args.image, "Avatar portrait")
        width, height = canvas_size(args.resolution, w / h)
        audio = sf.info(args.audio)
        if audio.frames * FPS < (args.frames - 1) * audio.samplerate:
            raise ValueError("Audio is shorter than the requested duration")
        if args.mode in ("burst", "paced") and (
            audio.samplerate != 48000 or audio.channels != 1 or audio.subtype != "PCM_16"
        ):
            raise ValueError("Live input requires 48 kHz mono PCM16")
        files = [args.image, args.audio]
        media: dict = {"image_path": str(args.image.resolve()), "audio_path": str(args.audio.resolve())}
    else:
        if args.image or args.audio or not args.video or not 1 <= len(args.reference or []) <= 2:
            raise ValueError("Editing requires --video and one or two --reference images")
        w, h, _ = probe_editing_source(args.video, args.frames)
        width, height = editing_canvas_size(args.resolution, w, h)
        for reference in args.reference:
            image_size(reference, "Editing reference")
        files = [args.video, *args.reference]
        media = {
            "video_path": str(args.video.resolve()),
            "reference_image_paths": [str(f.resolve()) for f in args.reference],
        }

    job = Workload(
        args.model,
        args.variant,
        args.prompt,
        media,
        args.resolution,
        2 * width,
        2 * height,
        args.frames,
        args.seed,
        gpus,
    )
    return job, [digest(f) for f in files]


def offline_options(job: Workload, profile: str, cache: str) -> dict:
    pro = job.variant.endswith("-pro")
    model: dict = {"model_variant": job.variant}
    if cache != "default":
        model["conditioning_cache_size"] = 4 if cache == "on" else 0
    options = dict(
        model=job.model,
        task_type="avatar" if job.avatar else "editing",
        enforce_eager=True,
        dtype="bfloat16",
        model_config=model,
        tensor_parallel_size=job.num_gpus if pro else 1,
        ulysses_degree=1 if pro else job.num_gpus,
    )
    if profile != "default":
        optimized = profile in ("tuned", "refiner", "full")
        options["diffusion_attention_backend"] = "TORCH_SDPA" if profile == "reference" else "FLASH_ATTN"
        model.update(
            keep_models_resident=True,
            stage_residency="resident",
            refiner_cuda_graph=optimized,
            avatar_cuda_graph=optimized and job.variant == "avatar-mini",
            sm90_int8_kernel=optimized and profile != "full",
            fp8_linear={"full": "all", "refiner": "refiner"}.get(profile, "off"),
        )
    return options


def validate_video(path: Path, job: Workload) -> None:
    with av.open(str(path)) as container:
        (video,) = container.streams.video
        if (video.width, video.height, video.average_rate) != (job.width, job.height, FPS):
            raise ValueError(f"Unexpected output canvas or frame rate in {path}")
        audio = container.streams.audio
        if len(audio) != int(job.avatar) or (audio and audio[0].rate != 48000):
            raise ValueError(f"Unexpected audio tracks in {path}")
        pts = [float(frame.pts * frame.time_base) for frame in container.decode(video=0)]
        if len(pts) != job.frames or any(abs(b - a - 1 / FPS) > 0.001 for a, b in zip(pts, pts[1:])):
            raise ValueError(f"Unexpected frame count or timestamps in {path}")
    if job.avatar:
        with av.open(str(path)) as container:
            samples = sum(frame.samples for frame in container.decode(audio=0))
        if abs(samples - job.frames * (48000 // FPS)) > 2048:
            raise ValueError(f"Audio duration does not match the video in {path}")


def summarize(job: Workload, measured: list[dict]) -> dict:
    times = [s["e2e_s"] for s in measured]
    duration = statistics.median(times)
    result = {
        "count": len(times),
        "median_e2e_s": duration,
        "min_e2e_s": min(times),
        "max_e2e_s": max(times),
        "median_rtf": duration * FPS / job.frames,
        "median_gpu_s": duration * job.num_gpus,
    }
    peaks = [s["peak_memory_mb"] for s in measured if s.get("peak_memory_mb", 0) > 0]
    if peaks:
        result["max_reported_peak_memory_mb"] = max(peaks)
    if "chunk_s" in measured[0]:
        for key in ("ttfc_ms", "steady_fps", "tail_lag_ms", "lag_growth_ms", "stall_ms"):
            if key in measured[0]:
                result["median_" + key] = statistics.median(s[key] for s in measured)
        gaps = [gap for s in measured for gap in s["interval_ms"]]
        result["chunk_interval_p95_ms"] = percentile(gaps, 0.95)
    return result


def measure(job: Workload, args: argparse.Namespace, generate: Callable[[Path], dict]) -> dict:
    samples = []
    with (args.output_dir / "samples.jsonl").open("x") as records:
        for index in range(args.num_warmups + args.num_requests):
            path = args.output_dir / f"{index:03}.mp4"
            sample = generate(path)
            if not math.isfinite(sample["e2e_s"]) or sample["e2e_s"] <= 0:
                raise ValueError("Expected a positive finite request duration")
            validate_video(path, job)
            sample.update(warmup=index < args.num_warmups, path=path.name, sha256=digest(path))
            print(json.dumps(sample, allow_nan=False), file=records, flush=True)
            if not sample["warmup"]:
                samples.append(sample)
    return summarize(job, samples)


def run_offline(job: Workload, args: argparse.Namespace, options: dict) -> dict:
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    def generate(path: Path) -> dict:
        params = OmniDiffusionSamplingParams(
            seed=job.seed,
            num_frames=job.frames,
            fps=FPS,
            extra_args={**job.media, "backbone_resolution": str(job.resolution)},
        )
        start = time.perf_counter()
        (result,) = engine.generate(job.prompt, params, use_tqdm=False)
        (video,) = result.images
        path.write_bytes(video)
        return {"e2e_s": time.perf_counter() - start, "peak_memory_mb": result.peak_memory_mb}

    started = time.perf_counter()
    with closing(Omni(**options)) as engine:
        startup = time.perf_counter() - started
        summary = measure(job, args, generate)
    return {"constructor_s": startup, **summary}


def run(args: argparse.Namespace) -> None:
    job, hashes = prepare(args)
    offline = args.mode == "offline"
    profile = args.profile or "default"
    options = offline_options(job, profile, args.cache or "off") if offline else {}
    report: dict = {
        "workload": asdict(job),
        "input_sha256": hashes,
        "mode": args.mode,
        "server": args.base_url,
        "fps": FPS,
        "concurrency": 1,
        "num_warmups": args.num_warmups,
        "num_requests": args.num_requests,
        "profile": profile if offline else None,
        "label": args.label,
        "benchmark_commit": git_revision(),
        "options": options,
        "complete": False,
    }
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = args.output_dir / "results.json"
    manifest.write_text(json.dumps(report, indent=2))
    if offline:
        result = run_offline(job, args, options)
    else:
        from .stream import streaming_request

        result = measure(job, args, streaming_request(job, args.base_url, args.mode, args.timeout))
    report.update(complete=True, summary=result)
    manifest.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
