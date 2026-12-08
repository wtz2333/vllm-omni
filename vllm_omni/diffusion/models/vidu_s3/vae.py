# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from SGLang's runtime/models/vaes/vidu_s3.py.
"""Vidu S3 video codec: Wan2.2 encoder + LightVAE decoder.

Backed by ``OmniAutoencoderKLWan``, vLLM-Omni's distributed Wan VAE.
The encoder uses the teacher Wan2.2 checkpoint; the decoder uses the pruned
LightVAE checkpoint (``decoder_base_dim=64``).  Both are loaded into a single
``OmniAutoencoderKLWan`` instance with ``decoder_base_dim=64``.

Chunked causal decode
---------------------
One Wan decode state carries causal features between refiner windows.
Re-encoding the last frame between windows uses a separate encoder cache.

Weight layout on disk::

    <root>/local/video_vae/Wan2.2_VAE.pth   # Wan2.2 encoder (or <root>/Wan2.2_VAE.pth)
    <root>/lightvae/decoder.safetensors     # LightVAE EMA decoder
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    OmniAutoencoderKLWan,
    WanDecodeState,
)
from vllm_omni.diffusion.distributed.utils import sync_stage_errors

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

# Latent-space statistics from Wan2.2 (used to normalise/denormalise latents).
LATENTS_MEAN: tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.157,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.123,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.052,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
LATENTS_STD: tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.499,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.06,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)

# Shared autoencoder structure (Wan2.2 / Vidu S3 compatible).
VAE_BASE_CONFIG: dict = {
    "_class_name": "AutoencoderKLWan",
    "base_dim": 160,
    "z_dim": 48,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "in_channels": 12,
    "out_channels": 12,
    "patch_size": 2,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 16,
    "is_residual": True,
    "latents_mean": list(LATENTS_MEAN),
    "latents_std": list(LATENTS_STD),
}

# Wan2.2 encoder uses base_dim=256 decoder; LightVAE decoder is pruned to 64.
UNIFIED_CONFIG = {**VAE_BASE_CONFIG, "decoder_base_dim": 64}


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------


class DecodedWindow(NamedTuple):
    frames: torch.Tensor
    last_frame: torch.Tensor | None
    num_frames: int


class ViduS3VideoCodec(nn.Module):
    """Vidu S3 video codec backed by one ``OmniAutoencoderKLWan``.

    The encoder weights come from the Wan2.2 checkpoint; the decoder weights
    come from the pruned LightVAE checkpoint (``decoder_base_dim=64``).

    One codec decodes one video: a new codec starts with empty causal state,
    then ``decode_chunk()`` runs once per refiner window, in order
    (``encode()`` may run in between). With a ``group`` of more than one
    rank, encode and decode are split spatially across its ranks; pass
    ``None`` for single-GPU inference.
    """

    def __init__(
        self,
        teacher: Path,
        student: Path,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | int | None = None,
        *,
        error_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if group is not None and dist.get_world_size(group) > 1 and error_group is None:
            raise ValueError("Vidu S3 parallel VAE requires a CPU error group")
        self.group = group
        self.error_group = error_group
        self._error_status = torch.zeros((), dtype=torch.int32, device="cpu")
        self.vae: OmniAutoencoderKLWan = self.load_vae(teacher, student)
        self.decode_state = WanDecodeState()

        mean = torch.tensor(LATENTS_MEAN, dtype=torch.bfloat16).view(1, 48, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, dtype=torch.bfloat16).view_as(mean)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("inv_std", 1 / std, persistent=False)
        device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device or "cpu")
        self.to(device).eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def load_vae(self, teacher: Path, student: Path) -> OmniAutoencoderKLWan:
        """Build one ``OmniAutoencoderKLWan`` with Wan2.2 encoder + LightVAE decoder."""
        from .weights import load_vidu_s3_vae_weights

        state = load_vidu_s3_vae_weights(teacher, student)

        with torch.device("meta"):
            vae = OmniAutoencoderKLWan.from_config(UNIFIED_CONFIG)

        # We load keys that exist in this unified config's state_dict.
        # The encoder weights come from teacher (decoder_base_dim=256 portion
        # shares keys with our decoder_base_dim=64 build for the encoder side).
        vae_state: dict[str, torch.Tensor] = {}
        for name, target in vae.state_dict().items():
            source = state.get(name)
            if source is None:
                raise ValueError(f"Missing Vidu S3 VAE weight: {name}")
            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(f"{name}: expected {tuple(target.shape)}, got {tuple(source.shape)}")
            vae_state[name] = source.to(torch.bfloat16)

        unused = set(state) - set(vae_state)
        if unused:
            raise ValueError(f"Unused Vidu S3 VAE weights: {sorted(unused)[:5]}…")

        vae.load_state_dict(vae_state, strict=True, assign=True)
        return vae.eval().requires_grad_(False)

    # ── normalisation helpers ────────────────────────────────────────────────

    def to_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z.to(self.mean) - self.mean) * self.inv_std

    def from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z.to(self.mean) / self.inv_std + self.mean

    # ── encode ───────────────────────────────────────────────────────────────

    def encode_tile(self, pixels: torch.Tensor) -> torch.Tensor:
        posterior = self.vae.encode(pixels.contiguous()).latent_dist
        return self.to_latent(posterior.mode())

    def encode_tiles(self, pixels: torch.Tensor) -> torch.Tensor:
        """Tiled encode for large spatial inputs with blended seam."""
        rows = [
            [self.encode_tile(pixels[..., y : y + 256, x : x + 256]) for x in range(0, pixels.size(-1), 192)]
            for y in range(0, pixels.size(-2), 192)
        ]
        for i, row in enumerate(rows):
            for j, tile in enumerate(row):
                for dim, prev in ((-2, rows[i - 1][j] if i else None), (-1, row[j - 1] if j else None)):
                    if prev is None:
                        continue
                    ov = min(4, tile.size(dim), prev.size(dim))
                    shape = [1] * tile.ndim
                    shape[dim] = ov
                    w = torch.linspace(0, 1, ov, device=tile.device, dtype=tile.dtype).view(shape)
                    head = tile.narrow(dim, 0, ov)
                    head.copy_(prev.narrow(dim, prev.size(dim) - ov, ov) * (1 - w) + head * w)
        return torch.cat(
            [torch.cat([t[..., :12, :12] for t in row], dim=-1) for row in rows],
            dim=-2,
        )

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor, *, image: bool = False) -> torch.Tensor:
        """Spatially-sharded encode; returns float32 normalised latents.

        When ``world_size == 1`` the encode runs locally without any
        collective. Otherwise each rank encodes a horizontal/vertical shard
        and the results are all-gathered.
        """
        size = 1 if self.group is None else dist.get_world_size(self.group)
        if size == 1:
            pixels = pixels.to(self.mean)
            use_tiling = not image and pixels.size(-2) * pixels.size(-1) > 1376 * 224
            return (self.encode_tiles(pixels) if use_tiling else self.encode_tile(pixels)).float()

        assert self.error_group is not None
        rank = dist.get_rank(self.group)
        with sync_stage_errors("Vidu S3 VAE encode allocation", self.error_group, self._error_status):
            pixels = pixels.to(self.mean)
            h, w = pixels.shape[-2:]
            pad_h, pad_w = (-h // 16) % size, (-w // 16) % size
            axis = -1 if pad_w <= pad_h else -2
            pad = min(pad_h, pad_w)
            original = pixels.size(axis) // 16
            pixels = F.pad(pixels, (0, 16 * pad, 0, 0) if axis == -1 else (0, 0, 0, 16 * pad))
            width = pixels.size(axis) // (16 * size)
            start = rank * width
            left = min(max(start - 1, 0), max(0, width * size - width - 2))
            end = min(left + width + 2, width * size)
            local = pixels.narrow(axis, left * 16, (end - left) * 16)
            use_tiling = not image and local.size(-2) * local.size(-1) > 1376 * 224
            z = self.encode_tiles(local) if use_tiling else self.encode_tile(local)
            z = z.narrow(axis, start - left, width).contiguous()
            parts = [torch.empty_like(z) for _ in range(size)]
        dist.all_gather(parts, z, group=self.group)
        with sync_stage_errors("Vidu S3 VAE latent assembly", self.error_group, self._error_status):
            latents = torch.cat(parts, dim=axis).narrow(axis, 0, original).float()
        return latents

    # ── decode ───────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def reset_causal_state(self) -> None:
        self.decode_state = WanDecodeState()

    @torch.inference_mode()
    def decode_chunk(self, z: torch.Tensor, *, needs_reference: bool) -> DecodedWindow:
        """Causally decode one latent window.

        The output rank owns the full clip. Other ranks only receive the
        last frame when it will be encoded as the next window's reference.
        """
        size = 1 if self.group is None else dist.get_world_size(self.group)
        z_scaled = self.from_latent(z)

        if size == 1:
            frames = self.decode_local(z_scaled)
            return DecodedWindow(frames, frames[:, :, -1:] if needs_reference else None, frames.size(2))

        rank = dist.get_rank(self.group)
        axis = -2 if z_scaled.size(-2) >= z_scaled.size(-1) else -1
        total = z_scaled.size(axis)
        halo = 4
        if size >= 3 and total - 2 * halo >= size:
            base, rem = divmod(total - 2 * halo, size)
            widths = [base] * size
            widths[0] += halo
            widths[-1] += halo
            for i in range(rem):
                widths[1 + i % (size - 2)] += 1
        else:
            base, rem = divmod(total, size)
            widths = [base + int(i < rem) for i in range(size)]
        start = sum(widths[:rank])
        left = max(0, start - halo)
        end = min(total, start + widths[rank] + halo)
        assert self.error_group is not None
        dst = dist.get_global_rank(self.group, 0)
        with sync_stage_errors("Vidu S3 VAE gather allocation", self.error_group, self._error_status):
            local = z_scaled.narrow(axis, left, end - left)
            pixels = self.decode_local(local)
            pixels = pixels.narrow(axis, (start - left) * 16, widths[rank] * 16).contiguous()
            pad = (max(widths) - widths[rank]) * 16
            padded = F.pad(pixels, (0, pad) if axis == -1 else (0, 0, 0, pad))
            parts = [torch.empty_like(padded) for _ in widths] if rank == 0 else None
        dist.gather(padded, parts, dst=dst, group=self.group)
        frame_shape = (pixels.size(0), pixels.size(1), 1, z_scaled.size(-2) * 16, z_scaled.size(-1) * 16)
        last_frame = None
        with sync_stage_errors("Vidu S3 VAE frame assembly", self.error_group, self._error_status):
            if parts is not None:
                frames = torch.cat(
                    [part.narrow(axis, 0, width * 16) for part, width in zip(parts, widths, strict=True)], dim=axis
                )
            else:
                frames = pixels.new_empty((frame_shape[0], frame_shape[1], 0, *frame_shape[-2:]))
            if needs_reference:
                last_frame = frames[:, :, -1:].contiguous() if rank == 0 else pixels.new_empty(frame_shape)
        if last_frame is not None:
            dist.broadcast(last_frame, src=dst, group=self.group)
        return DecodedWindow(frames, last_frame, pixels.size(2))

    def decode_local(self, z_scaled: torch.Tensor) -> torch.Tensor:
        return self.vae.decode_window(z_scaled, self.decode_state).float()
