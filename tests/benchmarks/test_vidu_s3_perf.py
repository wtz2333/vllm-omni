# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image
from websockets.asyncio.server import ServerConnection, serve

from vllm_omni.benchmarks.vidu_s3_perf import runner
from vllm_omni.diffusion.utils.media_utils import FragmentedMP4Muxer
from vllm_omni.entrypoints.cli.benchmark.main import OmniBenchmarkSubcommand
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


@pytest.fixture
def avatar(tmp_path: Path) -> argparse.Namespace:
    image = tmp_path / "portrait.png"
    wave = tmp_path / "speech.wav"
    Image.new("RGB", (90, 160)).save(image)
    sf.write(wave, np.zeros(48000, np.int16), 48000)
    parser = argparse.ArgumentParser()
    OmniBenchmarkSubcommand().subparser_init(parser.add_subparsers())
    return parser.parse_args(
        [
            "bench",
            "vidu-s3-perf",
            "--omni",
            "--variant",
            "avatar-mini",
            "--prompt",
            "Speak",
            "--image",
            str(image),
            "--audio",
            str(wave),
            "--frames",
            "25",
            "--resolution",
            "384",
            "--output-dir",
            str(tmp_path / "out"),
            "--num-requests",
            "1",
            "--num-warmups",
            "0",
        ]
    )


def _chunks(width: int, height: int, counts: list[int], audio: bool) -> list[bytes]:
    mux = FragmentedMP4Muxer(
        width=width,
        height=height,
        fps=24,
        audio_sample_rate=48000 if audio else None,
        audio_channels=1,
        video_codec_options={"tune": "zerolatency"},
    )
    chunks = []
    for count in counts:
        data = mux.mux_video_frames(np.zeros((count, height, width, 3), dtype=np.uint8))
        if audio:
            data += mux.mux_audio_samples(np.zeros(count * 2000, np.float32))
        chunks.append(data)
    chunks.append(mux.close())
    return chunks


def test_avatar_preview(avatar, capsys):
    avatar.profile = "tuned"
    avatar.num_gpus = 2
    avatar.dry_run = True
    avatar.dispatch_function(avatar)
    plan = json.loads(capsys.readouterr().out)
    assert not avatar.output_dir.exists()
    assert plan["workload"]["width"] == 576
    assert plan["workload"]["height"] == 1024
    assert len(plan["input_sha256"]) == 2
    assert plan["options"]["ulysses_degree"] == 2
    config = plan["options"]["model_config"]
    assert config["avatar_cuda_graph"] and config["refiner_cuda_graph"]
    assert config["conditioning_cache_size"] == 0


def test_editing_source_and_tp4(avatar, tmp_path):
    avatar.variant = "editing-pro"
    avatar.video = tmp_path / "source.mp4"
    avatar.video.write_bytes(b"".join(_chunks(64, 96, [12], False)))
    avatar.frames = 12
    avatar.reference = [avatar.image]
    avatar.image = avatar.audio = None
    job, hashes = runner.prepare(avatar)
    assert job.frames_per_chunk == [1, 4, 4, 3]
    assert (job.width, job.height) == (608, 928)
    assert hashes == [runner.digest(avatar.video), runner.digest(avatar.reference[0])]
    options = runner.offline_options(job, "refiner", "on")
    assert options["tensor_parallel_size"] == 4 and options["ulysses_degree"] == 1
    assert options["model_config"]["fp8_linear"] == "refiner"
    assert not options["model_config"]["avatar_cuda_graph"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"frames": 24}, "1 \\+ 12"),
        ({"frames": 37}, "shorter"),
        ({"num_requests": 0}, "positive request count"),
        ({"variant": "avatar-pro", "num_gpus": 2}, "TP4"),
        ({"variant": "avatar-pro", "profile": "full"}, "Mini backbone"),
        ({"variant": "editing-mini", "mode": "paced", "base_url": "ws://localhost"}, "requires Avatar"),
        ({"mode": "stream", "profile": "tuned", "base_url": "ws://localhost"}, "on the server"),
        ({"mode": "stream"}, "requires --base-url"),
    ],
)
def test_invalid_case_fails_before_initialization(avatar, changes, message):
    vars(avatar).update(changes)
    with pytest.raises(ValueError, match=message):
        runner.run(avatar)
    assert not avatar.output_dir.exists()


def test_offline_uses_fresh_params_and_excludes_warmup(avatar, mocker):
    avatar.num_warmups = 1
    job, _ = runner.prepare(avatar)
    mp4 = b"".join(_chunks(job.width, job.height, job.frames_per_chunk, True))
    engine = mocker.patch("vllm_omni.entrypoints.omni.Omni").return_value
    engine.generate.side_effect = [
        [mocker.Mock(spec=OmniRequestOutput, images=[mp4], peak_memory_mb=peak)] for peak in (700, 500)
    ]
    runner.run(avatar)
    manifest = json.loads((avatar.output_dir / "results.json").read_text())
    data = [json.loads(line) for line in (avatar.output_dir / "samples.jsonl").read_text().splitlines()]
    assert manifest["complete"]
    assert [r["warmup"] for r in data] == [True, False]
    summary = manifest["summary"]
    assert summary["count"] == 1
    assert summary["median_e2e_s"] == data[1]["e2e_s"]
    assert summary["median_rtf"] == pytest.approx(data[1]["e2e_s"] * 24 / 25)
    assert summary["max_reported_peak_memory_mb"] == 500
    a, b = engine.generate.call_args_list
    assert a.args[1] is not b.args[1]
    assert b.args[1].extra_args["backbone_resolution"] == "384"
    engine.close.assert_called_once()


def test_short_warmup_invalidates_run(avatar, mocker):
    avatar.num_warmups = 1
    job, _ = runner.prepare(avatar)
    short = b"".join(_chunks(job.width, job.height, [13], True))
    engine = mocker.patch("vllm_omni.entrypoints.omni.Omni").return_value
    engine.generate.return_value = [mocker.Mock(spec=OmniRequestOutput, images=[short], peak_memory_mb=0)]
    with pytest.raises(ValueError, match="frame count"):
        runner.run(avatar)
    manifest = json.loads((avatar.output_dir / "results.json").read_text())
    assert not manifest["complete"] and "summary" not in manifest
    engine.generate.assert_called_once()
    engine.close.assert_called_once()


@pytest.mark.parametrize("mode", ["stream", "burst", "paced"])
@pytest.mark.asyncio
async def test_avatar_transport(avatar, mode):
    chunks = _chunks(576, 1024, [13, 12], True)

    async def peer(ws: ServerConnection):
        extra = json.loads(await ws.recv())["extra_params"]
        if mode == "stream":
            assert extra["audio_path"] == str(avatar.audio)
        else:
            assert extra["live_pcm"] is True and "audio_path" not in extra
        for i, n in enumerate((13, 12)):
            if mode != "stream":
                assert len(await ws.recv()) == 48000
            await ws.send(
                json.dumps(
                    dict(
                        type="video.chunk_metadata",
                        kind="media",
                        byte_length=len(chunks[i]),
                        generation_chunk_index=i,
                        num_frames=n,
                    )
                )
            )
            await ws.send(chunks[i])
        await ws.send(json.dumps(dict(type="video.chunk_metadata", kind="trailer", byte_length=len(chunks[-1]))))
        await ws.send(chunks[-1])
        await ws.send(json.dumps({"type": "session.done"}))

    async with serve(peer, "127.0.0.1", 0, max_size=None) as server:
        avatar.base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        avatar.mode = mode
        avatar.timeout = 20
        await asyncio.to_thread(runner.run, avatar)
    sample = json.loads((avatar.output_dir / "samples.jsonl").read_text())
    assert sample["frames_per_chunk"] == [13, 12]
    assert 0 < sample["ttfc_ms"] <= sample["e2e_s"] * 1000
    assert sample["steady_fps"] == pytest.approx(12000 / sample["interval_ms"][0])
    if mode == "paced":
        assert sample["audio_sent_s"][-1] >= 0.99
        assert sample["tail_lag_ms"] == pytest.approx(1000 * (sample["chunk_s"][-1] - sample["audio_sent_s"][-1]))
    else:
        assert "tail_lag_ms" not in sample
