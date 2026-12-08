# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.vidu_s3.dense_refiner import refiner_affine as eager_affine
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear, w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.refiner import refiner_affine

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "H100"}),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Vidu S3 Triton kernels require CUDA"),
]


@torch.inference_mode()
def test_w4a8_gather_before_matmul_preserves_rows_and_scales():
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(25, 128, device="cuda", generator=generator, dtype=torch.bfloat16)
    weight = torch.randint(0, 256, (96, 64), device="cuda", generator=generator, dtype=torch.uint8)
    group_scale = torch.randint(1, 8, (96, 8), device="cuda", generator=generator, dtype=torch.uint8)
    channel_scale = torch.rand(96, device="cuda", generator=generator)
    inv_smooth = torch.rand(128, device="cuda", generator=generator)
    expected = w4a8_linear(x.repeat(3, 1), weight, group_scale, channel_scale, inv_smooth)
    actual = w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth, gather_rows=lambda rows: rows.repeat(3, 1))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_vidu_fused_refiner_keeps_bfloat16_rounding_boundaries():
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(1, 25, 384, device="cuda", generator=generator, dtype=torch.bfloat16)
    scale = torch.randn(2, 384, device="cuda", generator=generator)
    selector = torch.arange(x.size(1), device="cuda") % 2
    expected = eager_affine(x, scale, x, selector=selector)
    actual = refiner_affine(x, scale, x, selector=selector)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.001)

    gate = torch.zeros_like(x)
    gate[:, ::2] = 1
    weight = torch.randint(-31, 32, (64, 384), device="cuda", generator=generator, dtype=torch.int8)
    weight_scale = torch.rand(64, 6, device="cuda", generator=generator) / 64
    expected = int8_linear((F.silu(gate.float()) * x.float()).to(x.dtype), weight, weight_scale)
    actual = int8_linear(torch.cat((gate, x), dim=-1), weight, weight_scale, swiglu=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_grouped_w4a8_matches_individual_expert_projections():
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(25, 128, device="cuda", generator=generator, dtype=torch.bfloat16)
    weight = torch.randint(0, 256, (2, 64, 64), device="cuda", generator=generator, dtype=torch.uint8)
    group_scale = torch.randint(1, 8, (2, 64, 8), device="cuda", generator=generator, dtype=torch.uint8)
    channel_scale = torch.rand(2, 64, device="cuda", generator=generator)
    inv_smooth = torch.rand(2, 128, device="cuda", generator=generator)
    indices = torch.arange(2, device="cuda", dtype=torch.int32).expand(x.size(0), -1).contiguous()
    routing = dispatch(indices, num_experts=2)
    actual = grouped_w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth, routing, gather=True)
    expected = torch.empty_like(actual)
    for expert in range(2):
        mask = routing.expert_indices == expert
        expected[mask] = w4a8_linear(
            x[routing.token_indices[mask]],
            weight[expert],
            group_scale[expert],
            channel_scale[expert],
            inv_smooth[expert],
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
