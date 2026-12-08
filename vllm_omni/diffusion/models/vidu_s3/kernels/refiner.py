# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit(do_not_specialize=["TOKENS"])
def _affine(
    X,
    SCALE,
    RESIDUAL,
    SELECTOR,
    OUTPUT,
    D: tl.constexpr,
    TOKENS,
    SCALE_ROW: tl.constexpr,
    SCALE_COL: tl.constexpr,
    SELECTOR_STRIDE: tl.constexpr,
    SELECT: tl.constexpr,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offsets = row.to(tl.int64) * D + col
    values = tl.load(X + offsets, col < D, other=0).to(tl.float32)
    mean_square = tl.sum(values * values, axis=0) / D
    if SELECT:
        scale_row = tl.load(SELECTOR + (row % TOKENS) * SELECTOR_STRIDE)
    else:
        scale_row = 0
    scale = tl.load(SCALE + scale_row * SCALE_ROW + col * SCALE_COL, col < D, other=0).to(tl.float32)
    delta = (values * tl.rsqrt(mean_square + 1.0e-6) * scale).to(OUTPUT.dtype.element_ty)
    if ADD:
        residual = tl.load(RESIDUAL + offsets, col < D, other=0)
        delta = residual.to(tl.float32) + delta.to(tl.float32)
    tl.store(OUTPUT + offsets, delta, col < D)


def refiner_affine(
    x: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    selector: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse FP32 RMS normalization, scale and the optional rounded residual update.

    Without a selector, scale is a hidden-width vector. Otherwise each token
    supplies a valid row index into the two-dimensional scale tensor.
    """
    if not x.is_cuda or x.ndim != 3:
        raise ValueError("Fused Vidu S3 refiner affine expects a CUDA [batch, tokens, hidden] tensor")
    tokens, width = x.shape[1:]
    if scale.device != x.device or not scale.is_floating_point():
        raise ValueError("Refiner scale must be floating point and on the input device")
    if selector is None:
        if scale.shape != (width,):
            raise ValueError("Refiner scale must have shape [hidden] without a selector")
    else:
        if (
            selector.device != x.device
            or selector.dtype not in (torch.int32, torch.int64)
            or selector.shape != (tokens,)
        ):
            raise ValueError("Refiner selector must contain one integer index per token on the input device")
        if scale.ndim != 2 or scale.size(0) == 0 or scale.size(1) != width:
            raise ValueError("Refiner scale must have shape [rows, hidden] with a selector")
    x = x.contiguous()
    if residual is not None:
        if residual.shape != x.shape or residual.device != x.device or residual.dtype != x.dtype:
            raise ValueError("Refiner residual must match the input shape, dtype, and device")
        residual = residual.contiguous()
    out = torch.empty_like(x)
    if x.numel():
        block = triton.next_power_of_2(width)
        with current_omni_platform.device(x.device):
            _affine[(x.size(0) * tokens,)](
                x,
                scale,
                x if residual is None else residual,
                x if selector is None else selector,
                out,
                width,
                tokens,
                scale.stride(0) if selector is not None else 0,
                scale.stride(-1),
                selector.stride(0) if selector is not None else 0,
                selector is not None,
                residual is not None,
                block,
                num_warps=8 if block >= 8192 else 4,
                enable_fp_fusion=False,
            )
    return out
