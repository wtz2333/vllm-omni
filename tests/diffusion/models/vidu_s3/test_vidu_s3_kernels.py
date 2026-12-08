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


@pytest.mark.parametrize("local_rows", [0, 25])
@torch.inference_mode()
def test_w4a8_gather_before_matmul_preserves_rows_and_scales(local_rows):
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(75, 128, device="cuda", generator=generator, dtype=torch.bfloat16)
    weight = torch.randint(0, 256, (96, 64), device="cuda", generator=generator, dtype=torch.uint8)
    group_scale = torch.randint(1, 8, (96, 8), device="cuda", generator=generator, dtype=torch.uint8)
    channel_scale = torch.rand(96, device="cuda", generator=generator)
    inv_smooth = torch.rand(128, device="cuda", generator=generator)
    remote_rows = []

    def record_remote(rows):
        remote_rows.append(rows)
        return rows

    w4a8_linear(x[local_rows:], weight, group_scale, channel_scale, inv_smooth, gather_rows=record_remote)
    actual = w4a8_linear(
        x[:local_rows],
        weight,
        group_scale,
        channel_scale,
        inv_smooth,
        gather_rows=lambda rows: torch.cat((rows, remote_rows[0])),
    )
    expected = w4a8_linear(x, weight, group_scale, channel_scale, inv_smooth)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("batch", "use_selector", "use_residual"), [(1, True, True), (2, True, False), (2, False, True)]
)
@torch.inference_mode()
def test_vidu_fused_refiner_keeps_bfloat16_rounding_boundaries(batch, use_selector, use_residual):
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(batch, 25, 384, device="cuda", generator=generator, dtype=torch.bfloat16)
    scale_shape = (2, x.size(-1)) if use_selector else (x.size(-1),)
    scale_dtype = torch.float32 if batch == 1 else torch.bfloat16
    scale = torch.randn(scale_shape, device="cuda", generator=generator, dtype=scale_dtype)
    selector = (torch.arange(x.size(1) * 2, device="cuda") // 2 % 2)[::2] if use_selector else None
    residual = x if use_residual else None
    expected = eager_affine(x, scale, residual, selector=selector)
    actual = refiner_affine(x, scale, residual, selector=selector)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.001)


@torch.inference_mode()
def test_vidu_fused_refiner_rejects_cross_device_selector():
    x = torch.zeros(1, 2, 32, device="cuda", dtype=torch.bfloat16)
    scale = torch.ones(2, 32, device="cuda")
    with pytest.raises(ValueError, match="selector.*input device"):
        refiner_affine(x, scale, selector=torch.zeros(2, dtype=torch.long, device="cpu"))


@torch.inference_mode()
def test_vidu_fused_swiglu_keeps_bfloat16_rounding_boundaries():
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(1, 25, 384, device="cuda", generator=generator, dtype=torch.bfloat16)
    gate = torch.randn(x.shape, device="cuda", generator=generator, dtype=x.dtype)
    gate[..., :4] = torch.tensor([-20, -1, 1, 20], device="cuda", dtype=x.dtype)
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
