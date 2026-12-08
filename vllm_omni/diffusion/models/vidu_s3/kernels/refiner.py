# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _affine(
    X,
    SCALE,
    RESIDUAL,
    SELECTOR,
    OUTPUT,
    D: tl.constexpr,
    TOKENS: tl.constexpr,
    SCALE_ROW: tl.constexpr,
    SCALE_COL: tl.constexpr,
    SELECT: tl.constexpr,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    offsets = row * D + col
    values = tl.load(X + offsets, col < D, other=0).to(tl.float32)
    mean_square = tl.sum(values * values, axis=0) / D
    if SELECT:
        scale_row = tl.load(SELECTOR + row % TOKENS)
    else:
        scale_row = 0
    scale = tl.load(SCALE + scale_row * SCALE_ROW + col * SCALE_COL, col < D, other=0)
    delta = (values * tl.rsqrt(mean_square + 1.0e-6) * scale).to(OUTPUT.dtype.element_ty)
    if ADD:
        residual = tl.load(RESIDUAL + offsets, col < D, other=0)
        delta = residual.to(tl.float32) + delta.to(tl.float32)
    tl.store(OUTPUT + offsets, delta, col < D)


def refiner_affine(x, scale, residual=None, *, selector=None):
    """Fuse FP32 RMS normalization, scale and the optional rounded residual update."""
    if not x.is_cuda or x.ndim != 3:
        raise ValueError("Fused Vidu S3 refiner affine expects a CUDA [batch, tokens, hidden] tensor")
    x = x.contiguous()
    if residual is not None:
        residual = residual.contiguous()
    width = x.size(-1)
    tokens = x.size(1)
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
                selector is not None,
                residual is not None,
                block,
                num_warps=8 if block >= 8192 else 4,
                enable_fp_fusion=False,
            )
    return out
