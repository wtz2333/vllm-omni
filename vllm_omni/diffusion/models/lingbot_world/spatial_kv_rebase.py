# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import torch

from vllm_omni.experimental.ar_diffusion.spi import BlockKVSnapshot


@torch.no_grad()
def rebase_spatial_kv_snapshot(
    snapshot: BlockKVSnapshot,
    source_indices: torch.Tensor,
    target_rc: torch.Tensor,
    *,
    grid_shape: tuple[int, int] = (30, 52),
    reverse: bool = False,
) -> BlockKVSnapshot:
    """Rephase the spatial axes of retained rows in ascending delivery order.

    source_indices contains unique flattened (frame, row, column) indices in
    original archive order. Each has one corresponding (row, column) target.
    Multiple sources may share a target. A different target per query frame
    requires a separate call and attention pass for each such frame.
    """
    height, width = grid_shape
    plane = height * width
    count = source_indices.numel()
    if (
        type(height) is not int
        or type(width) is not int
        or min(height, width) <= 0
        or plane != snapshot.tokens_per_frame
        or not snapshot.layers
        or type(reverse) is not bool
        or source_indices.shape != (count,)
        or source_indices.dtype not in (torch.int32, torch.int64)
        or target_rc.shape != (count, 2)
        or target_rc.dtype == torch.bool
        or torch.is_complex(target_rc)
    ):
        raise ValueError("Expected valid grid and one spatial target per retained source row")
    device = snapshot.layers[0][0].device
    for key, value in snapshot.layers:
        if (
            key.ndim != 4
            or key.shape[1] != count
            or key.shape[-1] != 128
            or not key.is_floating_point()
            or value.shape != key.shape
            or key.device != device
            or value.device != device
        ):
            raise ValueError("Expected matching LingBot [B, retained_rows, H, 128] K/V")
    indices = source_indices.to(device=device, dtype=torch.long)
    target = target_rc.to(device=device, dtype=torch.float32)
    if (
        indices.unique().numel() != count
        or (indices < 0).any()
        or (indices >= plane * snapshot.num_frames).any()
        or not target.isfinite().all()
        or (target < 0).any()
        or (target.round() >= target.new_tensor(grid_shape)).any()
    ):
        raise ValueError("Duplicate source row or out-of-bounds spatial mapping")

    local = indices % plane
    source = torch.stack((local // width, local % width), dim=-1)
    delivered = (snapshot.num_frames - 1 - indices // plane) * plane + local if reverse else indices
    delta = (target.round() - source).index_select(0, delivered.argsort())
    if not delta.any():
        return snapshot
    frequencies = 10000.0 ** (-torch.arange(21, device=device, dtype=torch.float32) / 21)
    phase = delta[:, None, :, None] * frequencies
    cos, sin = phase.cos(), phase.sin()
    layers = []
    for key, value in snapshot.layers:
        # Time [0:44] and V stay unchanged. Axes use adjacent real/imaginary pairs.
        even, odd = key[..., 44:].float().unflatten(-1, (2, 21, 2)).unbind(-1)
        rotated = torch.stack((cos * even - sin * odd, sin * even + cos * odd), dim=-1)
        result = key.clone()
        result[..., 44:] = rotated.flatten(-3)
        layers.append((result, value))
    return replace(snapshot, layers=tuple(layers))
