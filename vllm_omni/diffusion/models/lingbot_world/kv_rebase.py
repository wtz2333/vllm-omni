# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.layers.rope import RotaryEmbeddingWan

if HAS_TRITON:

    @triton.jit
    def _rebase_key_kernel(
        key, out, cos, sin, count, head_dim: tl.constexpr, temporal_dim: tl.constexpr, block: tl.constexpr
    ):
        # Rotate interleaved pairs and copy spatial channels in the same pass.
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        data = tl.load(key + offsets, offsets < count, other=0)
        even, odd = tl.split(tl.reshape(data.to(tl.float32), (block // 2, 2)))
        pair = (tl.program_id(0) * (block // 2) + tl.arange(0, block // 2)) % (head_dim // 2)
        c = tl.load(cos + pair, pair < temporal_dim // 2, other=1.0)
        s = tl.load(sin + pair, pair < temporal_dim // 2, other=0.0)
        rotated = tl.reshape(tl.join(even * c - odd * s, even * s + odd * c), (block,))
        result = tl.where(offsets % head_dim < temporal_dim, rotated.to(data.dtype), data)
        tl.store(out + offsets, result, offsets < count)


def rebase_key(key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary: RotaryEmbeddingWan) -> torch.Tensor:
    """Apply a single FP32 temporal rotation to all tokens and local heads."""
    temporal_dim = 2 * cos.shape[-1]
    if key.device != cos.device:
        raise ValueError("LingBot donor keys must share a device or specify target_device")
    if HAS_TRITON and key.is_cuda and key.is_contiguous():
        out = torch.empty_like(key)
        block = 1024
        _rebase_key_kernel[(triton.cdiv(key.numel(), block),)](
            key, out, cos, sin, key.numel(), key.shape[-1], temporal_dim, block, enable_fp_fusion=False
        )
        return out
    temporal = rotary.forward_native(key[..., :temporal_dim].float(), cos, sin)
    return torch.cat((temporal.to(key.dtype), key[..., temporal_dim:]), dim=-1)
