# LingBot-World 2.0 1.3B causal-fast validation

These videos are generated outputs for non-commercial evaluation. They use the Robbyant Team's
[LingBot-World 2.0 implementation and example 03](https://github.com/Robbyant/lingbot-world-v2/tree/1895d300d8ac936401689b26389f51cbd36530eb/examples/03).
The generated media in this folder is shared under CC BY-NC-SA 4.0 with attribution to the Robbyant Team.
The official implementation generated the reference clips for the comparison.

## Revisions and input

- vLLM-Omni base `4a2e7c1442a729e1d3212d07c2ecad210f934eeb`, candidate `f5886ff375a4e63c9d54167318b20a711e037ae5`. The measured model, deployment and preparation sources match the candidate. The final commit only clarifies single-block metadata in the recipe.
- Official `Robbyant/lingbot-world-v2` at `1895d300d8ac936401689b26389f51cbd36530eb`.
- DiT `robbyant/lingbot-world-v2-1.3b-causal-fast` at `7e36a5f919f86cb4255cc9bfc30adb44963fbde1`.
- Omni shared components from `robbyant/lingbot-world-v2-14b-causal-fast-diffusers` at `59cccf49f2d2dd27418ae7a04b82b10868d455c2`. Official shared components from `robbyant/lingbot-world-v2-14b-causal-fast` at `5c33dd40b213598c418fd25bff30fdbd23fd38a7`.
- One NVIDIA H200 per run, BF16 DiT, batch 1, TP1, SP1, four DMD steps, flow shift 5, seed 42 and 16 fps. Three latent frames per block, nine sink frames and an 18-frame KV window.
- Prompt: “The camera moves slowly forward through the scene.” The image, poses and intrinsics come from `examples/03`.

## Offline comparison

| Length at 832 × 464 | Official output | Omni output | Whole-clip PSNR | Mean SSIM | Mean LPIPS | Per-frame data |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 9 frames, 0.5625 s | [MP4](reference-9.mp4) | [MP4](omni-9.mp4) | 36.62 dB | 0.9529 | 0.0520 | [CSV](frames-9.csv), [summary](metrics-9.json) |
| 81 frames, 5.0625 s | [1](reference-81-0.mp4), [2](reference-81-1.mp4), [3](reference-81-2.mp4) | [MP4](omni-81.mp4) | 31.67 dB | 0.9207 | 0.0850 | [CSV](frames-81.csv), [summary](metrics-81.json) |

The 81-frame official output is split at keyframes into 35, 24 and 22 frames using FFmpeg stream copy.
The concatenated RGB24 frames and the decoded original share the SHA-256 digest
`010db0a2431a91d1468dfbbc2033a9840976b3738c7481de4f5563d8699c35ca`.
The summary's file hash is for the single original MP4. To reassemble the video without re-encoding, run

```bash
printf "file '%s'\n" reference-81-?.mp4 > parts.txt
ffmpeg -f concat -safe 1 -i parts.txt -c copy reference-81.mp4
```

FFmpeg PSNR and SSIM use all decoded frames. LPIPS uses AlexNet v0.1 on RGB frames in [-1, 1].
Frame numbers start at zero. Both runs meet the whole-clip thresholds of PSNR ≥ 25 dB and SSIM ≥ 0.90.
The largest differences are in later water reflections. Mean SSIM in the last 12 frames was 0.8404,
with a minimum of 0.8131 at frame 74. These results describe one trajectory and seed.

The official run used PyTorch 2.8.0+cu128, FlashAttention 2.8.3.post2, Transformers 4.51.3, Diffusers 0.37.0,
an FP32 VAE and imageio quality 8. Omni used vLLM 0.36.0, PyTorch 2.14.0+cu132, Transformers 5.22.2,
Diffusers 0.42.1, a BF16 VAE and export quality 5. These settings affect numerical comparisons.

## WebSocket and KV lifecycle

The same single-device server handled 11 sessions with the bundled stepwise deployment.
The [session trace](sessions.json) records media counts, per-session terminal events, memory observations and
KV page counts. It omits request IDs, input image data and host details. The runner's create, commit and
release calls were observed with Python 3.12 monitoring callbacks. The callbacks recorded results without
replacing the model or cache implementation.

- Replay A used the offline prompt and example 03 camera trajectory for 81 frames at 832 × 480. The middle
  [9-frame request B](B.mp4) used “The camera looks across a quiet lake.” Repeating A produced the same
  fMP4 bytes. Unpaced B has a single media chunk with transport index 0 and a null generation index.
- The [offline control](offline-control.mp4) and the raw A stream scored 30.29 dB PSNR, 0.9298 SSIM and
  0.0727 LPIPS. See [per-frame metrics](frames-stream.csv) and the [summary](metrics-stream.json).
  The [playback copy](stream-playback.mp4) was finalized by the repository client for viewing.
  To reconstruct the exact scored fMP4 from the seven media payloads and trailer, run
  `cat A1-0?.m4s > received.mp4`. The file hash matches the candidate in the summary.
- A1 and A2 delivered 9 frames followed by six blocks of 12. The median inter-arrival times after the
  first payload were 0.723 s and 0.735 s, with maxima of 0.826 s and 0.828 s at zero-based index 5.
  These measurements include the client, encoding and transport. They describe two requests.
- The initial and recovery streams used the repository's 33-frame WASD case. Compare [initial](initial.mp4),
  [after stop](after-stop.mp4), [after close](after-close.mp4) and [after transport abort](after-abort.mp4).
  The decoded frame hashes match. Stop returned a stopped terminal after one media chunk. The two
  disconnects closed the connection after the first payload, so they have no terminal message.
- All 11 releases restored all 23,421 usable pages and cleared the cross-attention, encoder and decoder state.
  The 81-frame replays used 293, 585, 878, 1,170, 1,463, 1,755 and 1,756 resident pages at the seven commits.
  Each 9-frame region in the sliding window contains 14,040 tokens and spans 878 pages of 16 tokens.

To reproduce the additional replay sequence, configure `VLLM_OMNI_LINGBOT_ACTION_ROOT` to the official
`examples` directory before starting the server. Use `WS /v1/realtime/video` with image 03, width 832,
height 480, seed 42, 16 fps and `extra_params={"action_path":"03","flow_shift":5.0}`. Submit each
request on a fresh connection to that same server. Use the repository's stepwise WebSocket tests for
the pacing and recovery scenarios.
