# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
import unittest
from dataclasses import replace

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.triton_utils import triton

from tests.diffusion.ar_diffusion import test_ardiffusion_spi as fixture
from vllm_omni.diffusion.models.lingbot_world.spatial_kv_rebase import rebase_spatial_kv_snapshot
from vllm_omni.experimental.ar_diffusion import spi


def _inputs():
    native = torch.randn(1, 4, 2, 5, generator=torch.Generator().manual_seed(44))
    donor = native + 3
    ln = torch.tensor([[[1, 0, -math.inf, -math.inf], [0, 0, 0, 0]]])
    ld = torch.tensor([[[1, -math.inf, -math.inf, 1], [-80, 80, -1, 0.1]]])
    return native, ln, donor, ld


def _expected(n, ln, d, ld, cap, temp, beta):
    delta = ld.double() + math.log(beta) - ln.double()
    if cap is not None:
        bound = math.log(cap / (1 - cap))
        delta = bound - temp * torch.nn.functional.softplus((bound - delta) / temp)
    a = delta.sigmoid().nan_to_num()
    a[ln.isneginf() & ~ld.isneginf()] = 1
    a = a.transpose(1, 2).unsqueeze(-1)
    valid = (~(ln.isneginf() & ld.isneginf())).transpose(1, 2).unsqueeze(-1)
    return ((n * (1 - a) + d * a) * valid).float(), a.squeeze(-1).float()


@pytest.mark.cpu
@pytest.mark.core_model
class TestE2Shares(unittest.TestCase):
    def test_soft_cap(self):
        n, ln, d, ld = _inputs()
        for cap, temp in ((None, 0.5), (0.35, 0.5), (0.5, 0.01), (0.1, 1.5)):
            ref, shares = _expected(n, ln, d, ld, cap, temp, 0.7)
            for batched in (True, False):
                args = (n, ln, d, ld) if batched else (n[0], ln[0].T, d[0], ld[0].T)
                reports = []
                kwargs = dict(max_donor_share=cap, share_cap_temperature=temp)
                out = spi.merge_lse_attention(*args, 0.7, **kwargs, share_callback=reports.append)
                torch.testing.assert_close(out, ref if batched else ref[0], rtol=1e-6, atol=1e-6)
                self.assertTrue(torch.equal(out, spi.merge_lse_attention(*args, 0.7, **kwargs)))
                self.assertIs(spi.merge_lse_attention(*args, 0, **kwargs), args[0])
                self.assertEqual(reports[0]["empty_native_count"], 1)
                self.assertEqual(reports[0]["both_empty_count"], 1)
                self.assertAlmostEqual(reports[0]["share_a_mean"], float(shares.mean()), places=6)
                self.assertAlmostEqual(
                    reports[0]["mean_update_norm_a_diff"], float(shares.mean()) * 3 * math.sqrt(5), places=5
                )

    def test_triton_merge_on_cpu(self):
        # Interpret the production kernel and its nested offset helper on CPU.
        n, ln, d, ld = _inputs()
        with triton.knobs.runtime.scope(), pytest.MonkeyPatch.context() as patch:
            triton.knobs.runtime.interpret = True
            patch.setattr(spi, "_merge_row_offsets", triton.jit(spi._merge_row_offsets.fn))
            kernel = triton.jit(spi._merge_lse_kernel.fn)
            for cap, temp in ((None, 0.5), (0.35, 0.5), (0.5, 0.01), (0.1, 1.5)):
                out, shares = torch.empty_like(n), torch.empty(n.shape[:-1])
                ref, expected = _expected(n, ln, d, ld, cap, temp, 0.7)
                kernel[(8,)](
                    n,
                    ln,
                    d,
                    ld,
                    out,
                    math.log(0.7),
                    shares,
                    cap or 0.0,
                    spi._cap_logit(cap) if cap else 0.0,
                    temp,
                    n.stride(),
                    ln.stride(),
                    d.stride(),
                    ld.stride(),
                    4,
                    2,
                    5,
                    8,
                    cap is not None,
                    True,
                )
                torch.testing.assert_close(shares, expected, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)

    def test_cap_is_shared_across_donors(self):
        n, ln, d, ld = _inputs()
        ref, _ = _expected(n, ln, d, ld, 0.35, 0.5, 0.7)
        out = spi.merge_lse_components([(n, ln, 1), (d, ld, 0.35), (d, ld, 0.35)], max_donor_share=0.35)
        torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)

    def test_invalid_cap(self):
        for cap, temp in ((0, 1), (1, 1), (math.nan, 1), (-1, 1), (0.5, math.inf), (None, 0), (0.5, -1)):
            kwargs = dict(max_donor_share=cap, share_cap_temperature=temp)
            with self.assertRaises(ValueError):
                spi.BlockExecutionDirective(**kwargs)
            with self.assertRaises(ValueError):
                spi.merge_lse_attention(*_inputs(), 0, **kwargs)

    def test_temperature_must_be_positive_and_finite_in_fp32(self):
        lse = torch.zeros(1, 1, 1)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            native = torch.ones(1, 1, 1, 1, dtype=dtype)
            donor = native * 2
            for temperature in (1e-50, 1e50):
                kwargs = dict(max_donor_share=0.5, share_cap_temperature=temperature)
                with self.subTest(dtype=dtype, temperature=temperature):
                    with self.assertRaisesRegex(ValueError, "share_cap_temperature"):
                        spi.merge_lse_attention(native, lse, donor, lse, 1.0, **kwargs)
                    with self.assertRaisesRegex(ValueError, "share_cap_temperature"):
                        spi.merge_lse_components([(native, lse, 1.0), (donor, lse, 1.0)], **kwargs)
                    with self.assertRaisesRegex(ValueError, "share_cap_temperature"):
                        spi.BlockExecutionDirective(**kwargs)


@pytest.mark.cpu
@pytest.mark.core_model
class TestE2Layers(unittest.TestCase):
    def test_donor_validation_includes_inactive_layers(self):
        tensor = torch.ones(1, 3, 1, 4)
        pair = (tensor, tensor)
        donor = spi.BlockKVSnapshot((pair,) * 40, 0, 3, 1, spi.ShardingMetadata(), tensor.dtype)
        active = frozenset({39})
        empty = tensor[:, :0]
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with set_current_vllm_config(config), pytest.MonkeyPatch.context() as patch:
            fixture._set_cpu_parallel(patch)
            patch.setattr(fixture, "LAYERS", 40)
            model = fixture._make_model("lingbot")
            for invalid in (None, (), (None, None), (empty, empty), (tensor, empty), (tensor, tensor[:, :2])):
                malformed = replace(donor, layers=(invalid,) + donor.layers[1:])
                with self.subTest(invalid=invalid):
                    with self.assertRaisesRegex(ValueError, "layer 0"):
                        spi.BlockExecutionDirective(malformed, active_layers=active)
                    with self.assertRaisesRegex(ValueError, "layer 0"):
                        spi.BlockExecutionDirective(malformed)
                    with self.assertRaisesRegex(ValueError, "layer 0"):
                        model._validate_donor_kv(malformed)

    def test_empty_donor_cannot_enter_execution(self):
        empty = spi.BlockKVSnapshot((), 0, 1, 1, spi.ShardingMetadata(), torch.float32)
        event = spi.BlockPlannedEvent("test", 0, 0, 1, torch.ones(1), None, None, 0, None)
        directive = spi.BlockExecutionDirective(empty)
        with self.assertRaisesRegex(ValueError, "layer"):
            spi.BlockHookContext(fixture._Hook(directive), event)
        with self.assertRaisesRegex(ValueError, "layer"):
            spi.BlockExecutionDirective(empty, active_layers=frozenset({0}))

    @torch.no_grad()
    def test_probe_and_short_rebase(self):
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with set_current_vllm_config(config), pytest.MonkeyPatch.context() as patch:
            fixture._set_cpu_parallel(patch)
            patch.setattr(fixture, "LAYERS", 40)
            model = fixture._make_model("lingbot")
            pipe = fixture._make_pipeline("lingbot", model)
            clean, condition, camera, text = fixture._block_inputs(model)
            # Bound the repeated random camera modulation in the 40-layer fixture.
            inputs = dict(condition=condition, camera=camera * 0.001, prompt_embeds=text)
            source = pipe.compile_kv_snapshot(clean, **inputs, target_start_frame=0)
            original = [(k.clone(), v.clone()) for k, v in source.layers]
            keep = torch.tensor([0, 2, 5])

            def prune(snapshot):
                return replace(
                    snapshot,
                    layers=tuple((k.index_select(1, keep), v.index_select(1, keep)) for k, v in snapshot.layers),
                )

            donor = prune(pipe.rebase_kv_snapshot(source, target_start_frame=9))
            short = pipe.rebase_kv_snapshot(prune(source), target_start_frame=9)
            self.assertEqual(len(donor.layers), 40)
            for a, b in zip(donor.layers, short.layers, strict=True):
                self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
            for invalid in (frozenset(), frozenset({True}), frozenset({40}), frozenset({-1})):
                with self.assertRaises(ValueError):
                    spi.BlockExecutionDirective(donor, active_layers=invalid)
            directive = spi.BlockExecutionDirective(
                donor,
                frozenset({0}),
                {0: 1.0},
                active_layers=frozenset({39}),
                max_donor_share=0.05,
                share_cap_temperature=0.7,
            )
            event = spi.BlockPlannedEvent("test", 0, 0, 3, clean, None, None, 0, None)
            context = spi.BlockHookContext(fixture._Hook(directive), event)
            observed = []
            routed = []

            def observe(module, args, kwargs, out):
                observed.append(out)
                routed.append(kwargs["donor_kv"])

            for block in model.blocks:
                block.self_attn.register_forward_hook(observe, with_kwargs=True)

            def probe(hooks):
                return pipe._dmd_blocks.probe_step(
                    current_latents=-clean,
                    **inputs,
                    cache=fixture._allocate_direct(model),
                    ar=None,
                    start_frame=0,
                    timestep_value=1.0,
                    step_index=0,
                    block_hooks=hooks,
                )

            native = probe(None)
            changed = probe(context)
            self.assertTrue(native.isfinite().all() and changed.isfinite().all())
            self.assertTrue(all(x is None for x in routed[:79]))
            self.assertIs(routed[79], donor.layers[39])
            self.assertFalse(torch.equal(observed[39], observed[79]))
            self.assertFalse(torch.equal(changed, native))
            for i in range(39):
                self.assertTrue(torch.equal(observed[i], observed[40 + i]))
            full = replace(directive, max_donor_share=None)
            self.assertFalse(torch.equal(changed, probe(spi.BlockHookContext(fixture._Hook(full), event))))
            self.assertTrue(torch.equal(native, probe(None)))
            for a, b in zip(original, source.layers, strict=True):
                self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


def _direct_rope(raw, coordinates):
    # Independent complex-valued reference, applied once at the final absolute coordinates.
    angles = coordinates.double()[:, :, None] * (1e4 ** (-torch.arange(21).double() / 21))
    pairs = torch.view_as_complex(raw[..., 44:].double().unflatten(-1, (2, 21, 2)))
    result = pairs * torch.polar(torch.ones_like(angles), angles)[:, None]
    return torch.cat((raw[..., :44], torch.view_as_real(result).flatten(-3).float()), -1)


@pytest.mark.cpu
@pytest.mark.core_model
class TestE2Spatial(unittest.TestCase):
    def setUp(self):
        self.raw = torch.randn(1, 4, 4, 128, generator=torch.Generator().manual_seed(21))
        self.indices = torch.tensor([0, 7, 1560 + 107, 4679])
        self.source = torch.tensor([[0, 0], [0, 7], [2, 3], [29, 51]])
        self.target = torch.tensor([[5, 0], [0, 4], [8, 10], [25, 38]])
        self.snapshot = spi.BlockKVSnapshot(
            ((_direct_rope(self.raw, self.source), self.raw),), 0, 3, 1560, spi.ShardingMetadata(), torch.float32
        )

    def test_signed_deltas_and_shards(self):
        self.assertIs(rebase_spatial_kv_snapshot(self.snapshot, self.indices, self.source), self.snapshot)
        shifted = rebase_spatial_kv_snapshot(self.snapshot, self.indices, self.target)
        k, v = shifted.layers[0]
        base = self.snapshot.layers[0][0]
        self.assertIs(v, self.raw)
        self.assertTrue(torch.equal(base[..., :44], k[..., :44]))
        self.assertTrue(torch.equal(base[:, 0, :, 86:], k[:, 0, :, 86:]))
        self.assertTrue(torch.equal(base[:, 1, :, :86], k[:, 1, :, :86]))
        torch.testing.assert_close(k, _direct_rope(self.raw, self.target), rtol=0, atol=6e-6)
        destination = (self.indices // 1560) * 1560 + self.target[:, 0] * 52 + self.target[:, 1]
        # Reverse the mapping in sorted target order.
        order = destination.argsort()
        reordered = replace(shifted, layers=((k[:, order], v[:, order]),))
        restored = rebase_spatial_kv_snapshot(reordered, destination, self.source)
        torch.testing.assert_close(restored.layers[0][0], base[:, order], rtol=0, atol=1e-6)
        for rank in range(2):
            shard = replace(
                self.snapshot,
                sharding=spi.ShardingMetadata(sp_size=2, sp_rank=rank),
                layers=((base.chunk(2, 2)[rank], v.chunk(2, 2)[rank]),),
            )
            local = rebase_spatial_kv_snapshot(shard, self.indices, self.target)
            self.assertTrue(torch.equal(local.layers[0][0], k.chunk(2, 2)[rank]))

    def test_reverse_and_multiple_sources_per_target(self):
        order = torch.tensor([3, 2, 0, 1])
        target = self.target.float()
        target[0] = target[1] + 0.25
        snapshot = replace(self.snapshot, layers=((self.snapshot.layers[0][0][:, order], self.raw[:, order]),))
        actual = rebase_spatial_kv_snapshot(snapshot, self.indices, target, reverse=True)
        torch.testing.assert_close(
            actual.layers[0][0], _direct_rope(self.raw, target.round())[:, order], rtol=0, atol=6e-6
        )

    def test_invalid_mapping(self):
        for coordinate in ((0, -1), (30, 0), (0, 51.9), (math.nan, 0)):
            target = self.target.float()
            target[0] = torch.tensor(coordinate)
            with self.assertRaises(ValueError):
                rebase_spatial_kv_snapshot(self.snapshot, self.indices, target)
        for index in (-1, 4680, 7):
            source = self.indices.clone()
            source[0] = index
            with self.assertRaises(ValueError):
                rebase_spatial_kv_snapshot(self.snapshot, source, self.target)


if __name__ == "__main__":
    unittest.main()
