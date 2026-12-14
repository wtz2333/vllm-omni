# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.ar_diffusion.test_ardiffusion_spi import CPU
from tests.diffusion.ar_diffusion.test_lingbot_kv_rebase_and_gather import _donor
from tests.diffusion.ar_diffusion.test_paged_attention import (
    BLOCK,
    HEAD_DIM,
    N_HEADS,
    POS,
    _commit_video_span,
    make_state,
)
from vllm_omni.diffusion.attention.backends.utils import fa
from vllm_omni.experimental.ar_diffusion import spi
from vllm_omni.experimental.ar_diffusion.kv_cache import paged_attention as paged
from vllm_omni.experimental.ar_diffusion.kv_cache.config import KV_GATHER_ENV

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def flash(monkeypatch, mocker):
    kernel = mocker.Mock()
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", SimpleNamespace(flash_attn_varlen_func=kernel))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(paged, "_resolve_fa_version", mocker.Mock(return_value=3))
    monkeypatch.setattr(fa, "resolve_vllm_flash_attn_version", lambda requested: requested)
    fa._vllm_flash_attn_varlen.cache_clear()
    yield kernel
    fa._vllm_flash_attn_varlen.cache_clear()


@pytest.mark.parametrize("batch", [None, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_flash_lse_preserves_token_major_storage(monkeypatch, flash, batch, dtype):
    b, q, k, h, d = batch or 1, 5, 7, 3, 64
    # Ulysses returns Q as one view of an interleaved QKV buffer.
    query = torch.randn(b, q, 3, h, d, dtype=dtype)[:, :, 0]
    key = torch.randn(b, k, h, d, dtype=dtype)
    value = torch.randn_like(key)
    packed = torch.randn(b * q, h, d, dtype=dtype)
    logs = torch.arange(h * b * q, dtype=torch.float32).reshape(h, b * q)
    flash.return_value = packed, logs
    inputs = (query, key, value) if batch else (query[0], key[0], value[0])
    transpose = torch.Tensor.transpose

    def guard(tensor, first, second):
        assert not (tensor.ndim == 4 and (first, second) == (1, 2))
        return transpose(tensor, first, second)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        patch.setattr(torch.Tensor, "transpose", guard)
        output, lse = spi.sdpa_with_lse(*inputs, softmax_scale=0.125)

    flash.assert_called_once()
    paged._resolve_fa_version.assert_called_once_with(d)
    args, kwargs = flash.call_args
    for actual, original in zip(args[:3], (query, key, value), strict=True):
        assert actual.data_ptr() == original.data_ptr()
        assert actual.stride() == original.flatten(0, 1).stride()
        assert actual.shape == (b * original.shape[1], h, d)
    assert args[3] == q and args[5] == k
    torch.testing.assert_close(args[4], torch.arange(b + 1, dtype=torch.int32) * q)
    torch.testing.assert_close(kwargs["cu_seqlens_k"], torch.arange(b + 1, dtype=torch.int32) * k)
    assert kwargs["fa_version"] == 3 and kwargs["return_softmax_lse"] is True
    assert kwargs["softmax_scale"] == 0.125 and kwargs["causal"] is False
    assert output.data_ptr() == packed.data_ptr()
    torch.testing.assert_close(output, packed.view(b, q, h, d) if batch else packed)
    torch.testing.assert_close(lse, logs.view(h, b, q).transpose(0, 1) if batch else logs.T)


@pytest.mark.parametrize("reason", ["missing", "alignment", "unsupported", "runtime", "oom"])
def test_flash_lse_fallback(monkeypatch, mocker, flash, reason):
    dim = 13 if reason == "alignment" else 64
    query = torch.randn(1, 4, 2, dim, dtype=torch.float16)
    expected = torch.randn_like(query)
    lse = torch.randn(1, 2, 4)
    aten = mocker.patch.object(
        torch.ops.aten, "_scaled_dot_product_flash_attention", return_value=(expected.transpose(1, 2), lse)
    )
    if reason == "missing":
        monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", None)
    elif reason == "unsupported":
        flash.side_effect = NotImplementedError
    elif reason == "runtime":
        flash.side_effect = RuntimeError
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    if reason == "oom":
        flash.side_effect = torch.OutOfMemoryError
        with pytest.raises(torch.OutOfMemoryError):
            spi.sdpa_with_lse(query, query, query)
        aten.assert_not_called()
        return
    actual = spi.sdpa_with_lse(query, query, query)
    assert flash.call_count == int(reason in ("unsupported", "runtime"))
    aten.assert_called_once()
    torch.testing.assert_close(actual, (expected, lse))


@pytest.mark.parametrize("dim,value_dim", [(264, 264), (64, 32)])
def test_unsupported_head_dimensions_use_efficient_attention(monkeypatch, mocker, flash, dim, value_dim):
    query = torch.randn(1, 4, 2, dim, dtype=torch.bfloat16)
    value = torch.randn(1, 4, 2, value_dim, dtype=query.dtype)
    expected, lse = torch.randn_like(value), torch.randn(1, 2, 4)
    efficient = mocker.patch.object(
        torch.ops.aten, "_scaled_dot_product_efficient_attention", return_value=(expected.transpose(1, 2), lse)
    )
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    torch.testing.assert_close(spi.sdpa_with_lse(query, query, value), (expected, lse))
    flash.assert_not_called()
    efficient.assert_called_once()


def _singleton_flash(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    *,
    softmax_scale,
    causal,
    fa_version,
    return_softmax_lse,
    cu_seqlens_k=None,
    seqused_k=None,
    block_table=None,
    out=None,
    **kwargs,
):
    assert fa_version == 3 and not causal
    assert max_seqlen_q == q.shape[0] and cu_seqlens_q.shape == (2,)
    if block_table is not None:
        assert cu_seqlens_k is None
        k, v = (x.index_select(0, block_table[0]).flatten(0, 1) for x in (k, v))
        length = seqused_k
    else:
        assert seqused_k is None
        length = cu_seqlens_k[1:]
    assert max_seqlen_k == k.shape[0]
    valid = torch.arange(k.shape[0]) < length
    k, v = k[valid], v[valid]
    scores = torch.einsum("qhd,khd->hqk", q.double(), k.double()) * softmax_scale
    result = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.double()).to(q)
    if out is not None:
        result = out.copy_(result)
    return (result, scores.logsumexp(-1).float()) if return_softmax_lse else result


@pytest.mark.parametrize("backend", ["cpu", "staged", "blocks"])
@pytest.mark.parametrize("batched", [True, False])
def test_paged_attention_lse(monkeypatch, flash, backend, batched):
    rng = torch.Generator().manual_seed(23)
    q = torch.randn(5, 3, 8, generator=rng)
    key, value = (torch.randn(4, 16, 3, 8, generator=rng) for _ in range(2))
    table = torch.tensor([[2, 0, 3]], dtype=torch.int32)
    lengths = torch.tensor([19], dtype=torch.int32)
    k, v = (x[[2, 0]].flatten(0, 1)[:19] for x in (key, value))
    scores = (q.transpose(0, 1) @ k.permute(1, 2, 0)) * 0.25
    expected = (scores.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1)
    expected_lse = scores.logsumexp(-1)
    stage = {}
    if backend == "staged":
        # Reuse block zero. Only the current block and padding should be staged.
        stage_k, stage_v = (torch.empty(64, 3, 8) for _ in range(2))
        stage_k[:16], stage_v[:16] = key[2], value[2]
        key[2].fill_(100)
        value[2].fill_(100)
        stage = dict(stage_key=stage_k, stage_value=stage_v, reuse_history=True, stage_first_block=1, current_tokens=16)
    monkeypatch.setenv(KV_GATHER_ENV, "1" if backend == "staged" else "0")
    flash.side_effect = _singleton_flash
    with monkeypatch.context() as patch:
        if backend != "cpu":
            patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        out, lse = paged.ar_diffusion_paged_attention(
            q[None] if batched else q,
            key,
            value,
            block_table=table,
            query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
            seq_lens=lengths,
            max_query_len=5,
            max_seq_len=48,
            softmax_scale=0.25,
            return_softmax_lse=True,
            **stage,
        )
    torch.testing.assert_close(out, expected[None] if batched else expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(lse, expected_lse[None] if batched else expected_lse.T, rtol=0, atol=1e-6)
    if backend == "cpu":
        flash.assert_not_called()
    else:
        flash.assert_called_once()
        call = flash.call_args.kwargs
        assert call["return_softmax_lse"] is True
        assert call["out"].data_ptr() == out.data_ptr()
        if backend == "staged":
            assert call["k"].data_ptr() == stage_k.data_ptr() and call["v"].data_ptr() == stage_v.data_ptr()
            torch.testing.assert_close(call["cu_seqlens_k"], torch.tensor([0, 19], dtype=torch.int32))
        else:
            assert call["block_table"] is table and call["seqused_k"] is lengths
            assert call["k"] is key and call["v"] is value


@pytest.mark.parametrize("backend", ["cpu", "staged", "blocks"])
@torch.no_grad()
def test_lingbot_paged_donor_probe(monkeypatch, flash, backend):
    torch.manual_seed(42)
    staged = backend == "staged"
    dtype = torch.float32 if backend == "cpu" else torch.bfloat16
    monkeypatch.setenv(KV_GATHER_ENV, "1" if staged else "0")
    pipeline, _ = _donor(monkeypatch, dtype=dtype, head_dim=HEAD_DIM)
    attention = pipeline.transformer.blocks[0].self_attn
    kv, state = make_state(dtype=dtype, window_chunks=4, reuse_history_staging=staged)
    history = _commit_video_span(kv, state, kv_branch=POS, n_chunks=2, dtype=dtype, device=CPU)
    donor = tuple(torch.randn(1, 7, N_HEADS, HEAD_DIM, dtype=dtype) for _ in range(2))
    beta = 0.375
    flash.side_effect = _singleton_flash

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected host readback or explicit gather on the paged FlashAttention path")

    for step in range(2):
        context = state.get_kv_caches(POS, seq_len=BLOCK, commit_current=False)[0]
        context.forward_ctx.prepare(device=CPU, action_len=0, query_len=BLOCK)
        inputs = context.to_layer_inputs()
        assert inputs.reuse_history == (staged and step == 1)
        x = torch.randn(1, BLOCK, N_HEADS * HEAD_DIM, dtype=dtype)
        q, k, v = attention.qkv(x)[0].chunk(3, dim=-1)
        query, key, value = (t.unflatten(2, (N_HEADS, HEAD_DIM)) for t in (attention.norm_q(q), attention.norm_k(k), v))
        # Use independent pools so the reference cannot populate the probe's slots or staging.
        ref = inputs._replace(
            key_pool=inputs.key_pool.clone(), value_pool=inputs.value_pool.clone(), stage_key=None, stage_value=None
        )
        visible = paged.gather_paged_video_kv(ref, key, value)
        if dtype == torch.float32:
            expected = spi.attention_with_donor(query.double(), visible[0].double(), visible[1].double(), donor, beta)
        else:
            # Round each FA output to the model dtype before combining its FP32 log mass.
            native, ln = spi.sdpa_with_lse(query.double(), visible[0].double(), visible[1].double())
            extra, ld = spi.sdpa_with_lse(query.double(), donor[0].double(), donor[1].double())
            expected = spi.merge_lse_attention(native.to(dtype), ln, extra.to(dtype), ld, beta)
        expected = attention.o(expected.to(dtype).flatten(2))

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "item", forbidden)
            if backend != "cpu":
                patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
                patch.setattr(spi, "HAS_TRITON", False)
                patch.setattr(paged, "gather_paged_video_kv", forbidden)
            actual = attention(
                x,
                cache=inputs,
                current_start=2 * BLOCK,
                sink_tokens=0,
                update_cache=False,
                donor_kv=donor,
                donor_weight=beta,
            )
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=1e-5)
        for pool, past, new in zip((inputs.key_pool, inputs.value_pool), history, (key, value), strict=True):
            assert torch.equal(pool[inputs.video_slots], new[0])
            pages = pool.unflatten(0, (-1, BLOCK))
            assert torch.equal(pages[inputs.block_table[0, :2]].flatten(0, 1), past[0])
        if backend != "cpu":
            assert flash.call_count == 2
            native_call, donor_call = flash.call_args_list
            assert native_call.kwargs["return_softmax_lse"] and donor_call.kwargs["return_softmax_lse"]
            if staged:
                assert native_call.kwargs["k"].data_ptr() == inputs.stage_key.data_ptr()
            else:
                assert native_call.kwargs["block_table"] is inputs.block_table
                assert native_call.kwargs["seqused_k"] is inputs.seq_lens
            assert all(t.data_ptr() == src.data_ptr() for t, src in zip(donor_call.args[1:3], donor, strict=True))

            # Exercise the original registered op and compare its kernel inputs with the probe.
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
                baseline = attention(x, cache=inputs, current_start=2 * BLOCK, sink_tokens=0, update_cache=False)
            assert flash.call_count == 3
            plain = flash.call_args.kwargs
            assert plain["return_softmax_lse"] is False
            for name in ("k", "v", "cu_seqlens_q"):
                assert plain[name].data_ptr() == native_call.kwargs[name].data_ptr()
            for name in ("q", "out", "max_seqlen_q", "max_seqlen_k", "softmax_scale", "fa_version"):
                torch.testing.assert_close(plain[name], native_call.kwargs[name], rtol=0, atol=0)
            torch.testing.assert_close(baseline, attention.o(native.to(dtype).flatten(2)), rtol=0, atol=0)
            flash.reset_mock()
    state.close()


def _strided_components(batch, dtype):
    b = batch or 1
    rng = torch.Generator().manual_seed(13)
    native = torch.randn(b, 6, 3, 26, generator=rng, dtype=dtype)[..., ::2]
    donor = torch.randn(b, 3, 6, 13, generator=rng, dtype=dtype).transpose(1, 2)
    ln = torch.tensor([-torch.inf, -torch.inf, 0, 1000, -1000, 0]).expand(b, 3, 6)
    ld = torch.tensor([-torch.inf, 0, -torch.inf, 0, 0, 0]).repeat(b, 3, 1)
    if batch is None:
        return native[0], ln[0].T, donor[0], ld[0].T
    return native, ln, donor, ld


@pytest.mark.parametrize("batch", [None, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_merge_zero_and_extreme_masses(batch, dtype):
    native, ln, donor, ld = _strided_components(batch, dtype)
    assert spi.merge_lse_attention(native, ln, donor, ld, 0) is native
    actual = spi.merge_lse_attention(native, ln, donor, ld, 0.25)
    expected = native.clone()
    expected[..., 0, :, :] = 0
    expected[..., [1, 4], :, :] = donor[..., [1, 4], :, :]
    expected[..., 5, :, :] = 0.8 * native[..., 5, :, :] + 0.2 * donor[..., 5, :, :]
    torch.testing.assert_close(actual, expected, rtol=0, atol=5e-7)


@pytest.mark.parametrize("hip,dtype", [("6.4", torch.float32), (None, torch.float64)])
def test_merge_falls_back_for_rocm_and_double(monkeypatch, mocker, hip, dtype):
    native, ln, donor, ld = _strided_components(2, dtype)
    expected = spi.merge_lse_components(((native, ln, 1.0), (donor, ld, 0.25)))
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    fallback = mocker.spy(spi, "merge_lse_components")
    actual = spi.merge_lse_attention(native, ln, donor, ld, 0.25)
    fallback.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not spi.HAS_TRITON, reason="requires Triton")
@pytest.mark.parametrize("batch,dtype", [(None, torch.float16), (1, torch.bfloat16), (2, torch.float32)])
def test_merge_launch_strides(monkeypatch, mocker, batch, dtype):
    tensors = _strided_components(batch, dtype)
    kernel = mocker.MagicMock()
    monkeypatch.setattr(spi, "_merge_lse_kernel", kernel)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    output = spi.merge_lse_attention(*tensors, beta=0.25)
    kernel.__getitem__.assert_called_once_with(((batch or 1) * 6 * 3,))
    launch = kernel.__getitem__.return_value
    launch.assert_called_once()
    args = launch.call_args.args
    assert output.is_contiguous() and output.shape == tensors[0].shape and output.dtype == dtype
    assert args[4].data_ptr() == output.data_ptr() and args[5] == math.log(0.25)
    assert args[10:] == (6, 3, 13, 16)
    for i, original in enumerate(tensors):
        expected = original
        if batch is None:
            expected = (original.T if i % 2 else original).unsqueeze(0)
        assert args[i].data_ptr() == original.data_ptr()
        assert args[6 + i] == expected.stride()
    # Exercise just the integer address calculation, without launching the kernel.
    for i in (0, 2):
        values, logs = args[i : i + 2]
        for row in range((batch or 1) * 6 * 3):
            token, h = divmod(row, 3)
            b, s = divmod(token, 6)
            offset, log_offset = spi._merge_row_offsets.fn(row, 6, 3, args[6 + i], args[7 + i])
            assert offset == values[b, s, h].storage_offset() - values.storage_offset()
            assert log_offset == logs[b, h, s].storage_offset() - logs.storage_offset()


@pytest.mark.skipif(not spi.HAS_TRITON, reason="requires Triton")
@pytest.mark.parametrize("dtype,heads,dim", [("bf16", 20, 128), ("fp16", 3, 13), ("fp32", 2, 80)])
def test_merge_kernel_compiles_offline(dtype, heads, dim):
    # Supplying an explicit compiler target builds the kernel without a device or a launch.
    triton = spi.triton
    if "nvidia" not in triton.backends.backends:
        pytest.skip("Triton was built without an NVIDIA compiler")
    kernel = spi._merge_lse_kernel
    strides = ("i32",) * 4
    ptr = "*" + dtype
    types = (ptr, "*fp32", ptr, "*fp32", ptr, "fp32") + (strides, strides[:3]) * 2 + ("i32",) + ("constexpr",) * 3
    source = triton.compiler.ASTSource(
        fn=kernel,
        signature=dict(zip(kernel.arg_names, types, strict=True)),
        constexprs={"heads": heads, "dim": dim, "block_d": triton.next_power_of_2(dim)},
    )
    target = triton.backends.compiler.GPUTarget("cuda", 90, 32)
    compiled = triton.compile(source, target=target, options={"num_warps": 1})
    assert compiled.asm["ttir"].count("tt.store") == 1
