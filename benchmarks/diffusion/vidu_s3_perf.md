# Vidu S3 performance benchmark

Run `python benchmarks/diffusion/bench_vidu_s3.py` from the repository root
to measure one configuration at a time.
For a completed edit, start with end-to-end latency. For playback, start
with time to the first decodable fragment and the arrival pattern of the
following windows.

## Offline generation

Set `MODEL` to the checkpoint directory and `ASSETS` to the directory of
[example inputs](../../recipes/GensPI/Vidu-S3-H200.md). Use an environment
with this checkout of vLLM-Omni installed. Add `--dry-run` to check the media, derived canvas
and model options without creating an engine or writing files.

```bash
python benchmarks/diffusion/bench_vidu_s3.py --model "$MODEL" --variant avatar-mini \
  --image "$ASSETS/avatar_example_image.png" --audio "$ASSETS/avatar_example_audio.wav" \
  --prompt "The presenter speaks." --frames 121 --resolution 384 --seed 42 \
  --profile tuned --num-gpus 2 --num-warmups 2 --num-requests 5 \
  --output-dir results/avatar

python benchmarks/diffusion/bench_vidu_s3.py --model "$MODEL" --variant editing-pro \
  --video "$ASSETS/editing_example_source.mp4" --frames 121 --resolution 512 \
  --reference "$ASSETS/editing_example_subject.webp" \
  --reference "$ASSETS/editing_example_background.png" \
  --prompt "$(cat "$ASSETS/editing_example_prompt.txt")" --num-gpus 4 \
  --output-dir results/editing
```

Use one, two or four GPUs for Mini and four for Pro. Select the devices
before launching. Both variants run serially at 24 FPS. Avatar needs
`1 + 12*N` frames for N half-second audio windows, including one portrait.
Editing accepts one or two ordered references and reads the requested
prefix of the source at 24 FPS.

| Offline profile | Settings |
| --- | --- |
| `default` | Use the model's built-in execution defaults. |
| `reference` | Keep the stages resident, select SDPA and leave optional graphs off. |
| `fa` | Use FlashAttention with the reference settings. |
| `tuned` | Add SM90 INT8 where eligible, Refiner graph and Avatar Mini backbone graph. |
| `refiner` | Use FP8 for the Refiner with the tuned settings. |
| `full` | Use FP8 for both Mini stages. |

The optimized profiles target NVIDIA Hopper. Record the actual hardware,
weight revision and runtime settings with `--label`. Check logs for kernel
fallbacks and review the output before using timings. The command does
not assess visual quality. Cross-request conditioning caches default to
off. Use `--cache on` to exercise repeated media or `--cache default` for
the model's cache policy.

## Streaming

Start a server with the desired variant and optimization settings.
For preloaded media, both processes need the same absolute input paths.

```bash
vllm serve "$MODEL" --omni --served-model-name vidu-s3-mini \
  --host 127.0.0.1 --port 8091 --allowed-local-media-path "$ASSETS" \
  --deploy-config vllm_omni/deploy/vidu_s3_mini_realtime.yaml
```

In another terminal, set the same `ASSETS` and run the client.

```bash
python benchmarks/diffusion/bench_vidu_s3.py --mode stream --base-url http://127.0.0.1:8091 \
  --model vidu-s3-mini --variant avatar-mini --resolution 384 --frames 121 \
  --prompt "The presenter speaks." --image "$ASSETS/avatar_example_image.png" \
  --audio "$ASSETS/avatar_example_audio.wav" --output-dir results/stream
```

For Editing, deploy the corresponding variant and pass the offline video
and reference arguments. Streaming uses the existing server's configuration.
Set `--num-gpus` to the server's device count for the GPU-seconds estimate.

### Optional live PCM

Stock Vidu S3 expects preloaded audio. Only use `burst` or `paced` with an
Avatar server that implements the experimental `live_pcm` input extension.
Both send 48 kHz mono PCM16 in 500 ms packets. Burst sends immediately.
Paced sends the first packet after 500 ms and follows the audio clock.

```bash
ffmpeg -n -i "$ASSETS/avatar_example_audio.wav" -ac 1 -ar 48000 -c:a pcm_s16le speech.wav
for mode in burst paced; do
  python benchmarks/diffusion/bench_vidu_s3.py --mode "$mode" --base-url http://127.0.0.1:8091 \
    --model vidu-s3-mini --variant avatar-mini --resolution 384 --frames 121 \
    --prompt "The presenter speaks." --image "$ASSETS/avatar_example_image.png" \
    --audio speech.wav --output-dir "results/$mode"
done
```

## Results

Use a new output directory for each run. The command stores each MP4,
per-request `samples.jsonl` and a `results.json` manifest. Check that
`complete` is true. Warmups are validated and excluded. Decoding and hashing
run outside the measurement. Inspect prompts and paths before sharing.

- Offline E2E spans the API call through writing the returned MP4.
  Constructor time is separate. The maximum reported peak memory is the
  largest positive engine reading among measured requests, when available.
- Streaming E2E spans the initial send on an open socket through session
  completion. TTFC uses arrival of the first decodable video packet.
  Steady FPS excludes the first window's frames and elapsed time. The p95
  pools inter-window gaps. Stall time estimates additional buffering needed
  beyond a 500 ms buffer after TTFC at 24 FPS.
- For paced input, each lag is the corresponding window's arrival time minus
  its audio send time. With at least eight windows, growth compares the last
  three windows' median lag with windows three through five. Use burst FPS
  for headroom and paced lag for sustained playback.
- The summary reports per-request medians. RTF divides E2E by the output
  frame count divided by 24. GPU-seconds multiply E2E by the GPU count.
