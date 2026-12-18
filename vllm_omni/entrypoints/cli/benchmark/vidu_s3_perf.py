# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
from pathlib import Path

from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase


class ViduS3PerfSubcommand(OmniBenchmarkSubcommandBase):
    name = "vidu-s3-perf"
    help = "Measure Vidu S3 Avatar and Editing latency, playback and throughput."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--mode", choices=("offline", "stream", "burst", "paced"), default="offline")
        parser.add_argument("--model", default="GensPI/Vidu-S3", help="Checkpoint path or served model name.")
        parser.add_argument(
            "--variant", choices=("avatar-mini", "avatar-pro", "editing-mini", "editing-pro"), required=True
        )
        parser.add_argument("--prompt", required=True)
        parser.add_argument("--image", type=Path, help="Avatar portrait.")
        parser.add_argument("--audio", type=Path, help="Avatar driving audio.")
        parser.add_argument("--video", type=Path, help="Editing source clip.")
        parser.add_argument("--reference", type=Path, action="append", help="Editing reference (repeat for two).")
        parser.add_argument("--resolution", type=int, choices=(384, 512), default=512, help="Backbone area preset.")
        parser.add_argument("--frames", type=int, default=121)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument(
            "--num-gpus", type=int, choices=(1, 2, 4), help="Defaults to one for Mini and four for Pro."
        )
        parser.add_argument("--num-warmups", type=int, default=2)
        parser.add_argument("--num-requests", type=int, default=5)
        parser.add_argument(
            "--output-dir", type=Path, required=True, help="New directory for JSON and generated videos."
        )
        parser.add_argument(
            "--dry-run", action="store_true", help="Validate inputs and print the plan without inference."
        )
        parser.add_argument("--label", help="Record hardware, weight revision and deployment settings.")

        offline = parser.add_argument_group("Offline generation")
        offline.add_argument("--profile", choices=("default", "reference", "fa", "tuned", "refiner", "full"))
        offline.add_argument("--cache", choices=("off", "on", "default"), help="Cross-request conditioning cache.")
        stream = parser.add_argument_group("Streaming client")
        stream.add_argument("--base-url", help="HTTP(S) or WS(S) server origin, including port.")
        stream.add_argument("--timeout", type=float, default=600, help="Per-session deadline in seconds.")

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        from vllm_omni.benchmarks.vidu_s3_perf.runner import run

        run(args)
