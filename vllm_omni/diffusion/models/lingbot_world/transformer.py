# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint-compatible causal DiT for the LingBot World v2 model package."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing_extensions import Self
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.conv import Conv3dLayer
from vllm.model_executor.layers.linear import ColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs

from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.distributed.comm import SeqAllToAll4D, all_to_all_4D, all_to_all_5D
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput, SequenceParallelOutput
from vllm_omni.diffusion.layers.norm import LayerNorm, RMSNorm
from vllm_omni.diffusion.layers.rope import RotaryEmbeddingWan
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedLayerContext,
    ARDiffusionPagedLayerInputs,
    ar_diffusion_paged_attention,
    paged_write_attn,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.models.lingbot_world.leased_post_attention import Lease
    from vllm_omni.experimental.ar_diffusion.spi import BlockKVSnapshot, ShardingMetadata
    from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV


class _LingBotSyncedFailureError(RuntimeError):
    _lingbot_synced = True


def _raise_lingbot_synced_failure(local_exc: BaseException | None, fallback_message: str) -> NoReturn:
    if local_exc is not None:
        try:
            setattr(local_exc, "_lingbot_synced", True)
        except (AttributeError, TypeError):
            raise _LingBotSyncedFailureError(str(local_exc) or fallback_message) from local_exc
        raise local_exc
    raise _LingBotSyncedFailureError(fallback_message)


def _is_lingbot_synced_failure(exc: BaseException | None) -> bool:
    return isinstance(exc, _LingBotSyncedFailureError) or bool(getattr(exc, "_lingbot_synced", False))


def _lingbot_tp_world_size() -> int:
    from vllm.distributed import get_tp_group

    try:
        return int(getattr(get_tp_group(), "world_size", 1))
    except AssertionError:
        return 1


def _lingbot_any_rank_failed(local_failed: bool, *, device: torch.device | None = None) -> bool:
    """All-reduce a local failure flag across SP and TP groups before collectives."""
    if not torch.distributed.is_initialized():
        return local_failed
    from vllm.distributed import get_tp_group

    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.diffusion.distributed.utils import get_local_device

    try:
        sp_group = get_sp_group()
    except AssertionError:
        sp_group = None
    try:
        tp_group = get_tp_group()
    except AssertionError:
        tp_group = None

    failed = local_failed
    for coordinator in (sp_group, tp_group):
        if coordinator is None or getattr(coordinator, "world_size", 1) <= 1:
            continue
        group = getattr(coordinator, "device_group", None)
        if group is None:
            continue
        tensor_device = (
            torch.device("cpu")
            if isinstance(group, torch.distributed.ProcessGroup) and torch.distributed.get_backend(group) == "gloo"
            else (device if device is not None else get_local_device())
        )
        signal = torch.tensor(1 if failed else 0, dtype=torch.int32, device=tensor_device)
        torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MAX, group=group)
        failed = bool(signal.item())
    return failed


@dataclass
class LingBotAttentionCache:
    """K/V storage plus its logical cursor metadata.

    ``end`` is occupied storage, ``absolute_end`` is the next global token
    position, and ``sink_end`` separates permanently retained prefix tokens
    from the sliding local window. ``last_start`` rejects overlapping or
    out-of-order causal chunks.
    """

    key: torch.Tensor
    value: torch.Tensor
    end: int = 0
    absolute_end: int = 0
    last_start: int | None = None
    sink_end: int = 0


@dataclass
class LingBotTransformerCache:
    """One request's per-layer video K/V and reusable text K/V."""

    self_attention: Sequence[LingBotAttentionCache | ARDiffusionPagedLayerContext | ARDiffusionPagedLayerInputs | None]
    cross_attention: list[LingBotAttentionCache | None]
    worldkv: WorldKV | None = None


def allocate_lingbot_cache(
    *,
    batch_size: int,
    num_layers: int,
    max_tokens: int,
    num_local_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> LingBotTransformerCache:
    # Cross-attention starts empty because its token count is known after text encoding.
    shape = (batch_size, max_tokens, num_local_heads, head_dim)
    self_attention = [
        LingBotAttentionCache(
            key=torch.zeros(shape, device=device, dtype=dtype),
            value=torch.zeros(shape, device=device, dtype=dtype),
        )
        for _ in range(num_layers)
    ]
    return LingBotTransformerCache(
        self_attention=self_attention,
        cross_attention=[None for _ in range(num_layers)],
    )


def _load_projection_norm_weight(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if param.shape == loaded_weight.shape:
        param.data.copy_(loaded_weight)
        return

    tp_size = get_tensor_model_parallel_world_size()
    if loaded_weight.shape[0] % tp_size != 0:
        raise ValueError(f"Cannot shard RMSNorm weight of shape {tuple(loaded_weight.shape)} across tp_size={tp_size}.")
    shard_size = loaded_weight.shape[0] // tp_size
    shard_start = get_tensor_model_parallel_rank() * shard_size
    shard = loaded_weight.narrow(0, shard_start, shard_size)
    if param.shape != shard.shape:
        raise ValueError(f"RMSNorm shard shape mismatch: param={tuple(param.shape)}, shard={tuple(shard.shape)}.")
    param.data.copy_(shard)


def _projection_rmsnorm(hidden_size: int, eps: float, *, tp_size: int, use_fused_kernel: bool) -> RMSNorm:
    norm = RMSNorm(
        hidden_size,
        eps=eps,
        use_fused_kernel=use_fused_kernel,
        native_mode="projection",
        tp_group=get_tp_group() if tp_size > 1 else None,
    )
    set_weight_attrs(norm.weight, {"weight_loader": _load_projection_norm_weight})
    return norm


def _projection_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _ulysses_state() -> tuple[int, int, torch.distributed.ProcessGroup | None]:
    coordinator = get_sp_group()
    return (
        int(coordinator.ulysses_world_size),
        int(coordinator.ulysses_rank),
        coordinator.ulysses_group,
    )


def _reverse_sp2(output: torch.Tensor, group: torch.distributed.ProcessGroup, sp_size: int = 2) -> torch.Tensor:
    """Exchange token shards and concatenate heads in source-rank order."""
    _, tokens, heads, width = output.shape
    local_tokens = tokens // sp_size
    send = output.reshape(sp_size, local_tokens, heads, width).contiguous()
    received = torch.empty_like(send)
    torch.distributed.all_to_all_single(received, send, group=group)
    return received.transpose(0, 1).contiguous().view(1, local_tokens, sp_size * heads, width)


class _LingBotSPPrepare(nn.Module):
    """Expand frame conditioning only when Ulysses shards the token sequence."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        camera_hidden_states: torch.Tensor,
        timestep_projection: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        gather_sp2: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        num_frames = timestep_projection.shape[1]
        if hidden_states.shape[1] % num_frames:
            raise ValueError("LingBot token count must be divisible by the latent frame count.")
        tokens_per_frame = hidden_states.shape[1] // num_frames
        sp_size = get_sp_group().ulysses_world_size
        if sp_size > 1:
            if (
                gather_sp2
                and sp_size in (2, 4)
                and num_frames == 3
                and tokens_per_frame == 1560
                and hidden_states.is_cuda
            ):
                tokens_per_frame = sp_size
            timestep_projection = (
                timestep_projection.unsqueeze(2).expand(-1, -1, tokens_per_frame, -1, -1).flatten(1, 2)
            )
        cosine, sine = rotary_emb
        return hidden_states, camera_hidden_states, timestep_projection, cosine, sine


def _linear_fp32(layer: nn.Linear, value: torch.Tensor) -> torch.Tensor:
    """Official FP32 subgraph, preserving the loaded checkpoint parameter values."""
    with torch.autocast(value.device.type, enabled=False):
        return F.linear(value.float(), layer.weight.float(), None if layer.bias is None else layer.bias.float())


class _LingBotRotaryEmbedding(nn.Module):
    """Official complex128 rotation on CUDA/CPU, with the existing rotary implementation on other devices."""

    def __init__(self) -> None:
        super().__init__()
        self.wan_rotary = RotaryEmbeddingWan(is_neox_style=False, half_head_dim=True)

    def forward(self, value: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
        if value.device.type not in ("cpu", "cuda"):
            return self.wan_rotary(value, cosine, sine)
        with torch.autocast(value.device.type, enabled=False):
            pairs = value.double().unflatten(-1, (-1, 2)).contiguous()
            frequencies = torch.complex(cosine.double(), sine.double())[None, :, None, :]
            rotated = torch.view_as_real(torch.view_as_complex(pairs) * frequencies).flatten(-2)
        return rotated.to(dtype=value.dtype)


def _rotate_sp2(value: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """Real FP64 form of the complex128 rotation for the SP2 gathered path."""
    with torch.autocast(value.device.type, enabled=False):
        even, odd = value.unflatten(-1, (-1, 2)).unbind(-1)
        even, odd = even.double(), odd.double()
        cos, sin = cosine.double()[None, :, None, :], sine.double()[None, :, None, :]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return rotated.to(dtype=value.dtype)


def _qkv_rank_rows(rows: torch.Tensor, rank: int, sp_size: int = 2) -> torch.Tensor:
    """Select the rank's rows from each Q, K and V projection."""
    return rows.unflatten(0, (3, sp_size, -1))[:, rank].contiguous().flatten(0, 1)


def _gather_sp2(value: torch.Tensor, group: torch.distributed.ProcessGroup, sp_size: int = 2) -> torch.Tensor:
    out = value.new_empty((sp_size * value.shape[0], *value.shape[1:]))
    torch.distributed.all_gather_into_tensor(out, value, group=group)
    return out


def _repeated_sp2_camera(camera: torch.Tensor, attention: LingBotSelfAttention) -> bool:
    """Verify the camera groups to be deduplicated on every rank."""
    groups = camera.unflatten(1, (3, -1)).view(torch.int16)
    group, rank, sp_size = attention.ulysses_group, attention.ulysses_rank, attention.ulysses_world_size
    reference = _gather_sp2(groups[:, 0].view(camera.dtype).contiguous(), group, sp_size).view(torch.int16)
    match = (groups[:, 1] == reference[(rank - 1) % sp_size]).all() & (
        groups[:, 2] == reference[(rank - 2) % sp_size]
    ).all()
    consensus = match.to(torch.int32)
    torch.distributed.all_reduce(consensus, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(consensus.item())


def _compact_sp2_camera(block: LingBotAttentionBlock, camera: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project each rank's distinct camera group and restore local token order."""
    width = camera.shape[1] // 3
    attention = block.self_attn
    rank, sp_size = attention.ulysses_rank, attention.ulysses_world_size
    local = torch.stack(block.camera_modulation(camera[:, :width]))
    projected = _gather_sp2(local, attention.ulysses_group, sp_size).unflatten(0, (sp_size, 2))
    scale, shift = torch.cat([projected[(rank - slot) % sp_size] for slot in range(3)], dim=2).unbind(0)
    return scale, shift


class LingBotSelfAttention(nn.Module):
    """Block-causal self-attention over retained history and one full chunk."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        npu_fused_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")

        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0:
            raise ValueError(f"num_heads={num_heads} must be divisible by tp_size={tp_size}.")

        self._tp_size = tp_size
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = QKVParallelLinear(
            hidden_size=dim,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "qkv"),
        )
        self.num_local_heads = self.qkv.num_heads
        self.ulysses_world_size, self.ulysses_rank, self.ulysses_group = _ulysses_state()
        if self.num_local_heads % self.ulysses_world_size:
            raise ValueError(
                "LingBot local attention heads must be divisible by the Ulysses degree: "
                f"heads={self.num_local_heads}, ulysses={self.ulysses_world_size}."
            )
        self.num_sp_heads = self.num_local_heads // self.ulysses_world_size
        self.tp_inner_dim = self.num_local_heads * self.head_dim
        self.o = RowParallelLinear(
            dim,
            dim,
            bias=True,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "o"),
        )
        self.norm_q = _projection_rmsnorm(self.tp_inner_dim, eps, tp_size=tp_size, use_fused_kernel=npu_fused_rmsnorm)
        self.norm_k = _projection_rmsnorm(self.tp_inner_dim, eps, tp_size=tp_size, use_fused_kernel=npu_fused_rmsnorm)
        self.rotary_embedding = _LingBotRotaryEmbedding()
        self.attn = Attention(
            num_heads=self.num_sp_heads,
            head_size=self.head_dim,
            num_kv_heads=self.num_sp_heads,
            softmax_scale=self.head_dim**-0.5,
            causal=False,
            role="self",
            qkv_layout="BSND",
            prefix=prefix,
            skip_sequence_parallel=True,
        )

    def _update_cache(
        self,
        cache: LingBotAttentionCache,
        key: torch.Tensor,
        value: torch.Tensor,
        current_start: int,
        *,
        sink_tokens: int,
        update_cache: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_tokens = key.shape[1]
        capacity = cache.key.shape[1]
        next_sink_end = cache.sink_end

        if cache.last_start is None:
            if chunk_tokens > capacity:
                raise ValueError(
                    f"Current chunk has {chunk_tokens} tokens but the cache can hold only {capacity}; "
                    "the full current chunk must remain visible."
                )
            next_key = key
            next_value = value
            next_sink_end = max(0, min(chunk_tokens, sink_tokens - current_start))
        elif current_start == cache.last_start:
            if current_start + chunk_tokens != cache.absolute_end:
                raise ValueError("A repeated current_start must overwrite the same-size current chunk.")
            if chunk_tokens > cache.end:
                raise ValueError("The current chunk is no longer fully retained in the cache.")
            prefix_end = cache.end - chunk_tokens
            next_key = torch.cat((cache.key[:, :prefix_end], key), dim=1)
            next_value = torch.cat((cache.value[:, :prefix_end], value), dim=1)
        else:
            if current_start < cache.last_start:
                raise ValueError(f"current_start={current_start} precedes the latest chunk start {cache.last_start}.")
            if current_start < cache.absolute_end:
                raise ValueError(
                    f"current_start={current_start} overlaps cached tokens ending at {cache.absolute_end}."
                )
            if current_start > cache.absolute_end:
                raise ValueError(
                    f"New chunks must be contiguous: current_start={current_start}, expected {cache.absolute_end}."
                )

            incoming_sink_tokens = max(0, min(chunk_tokens, sink_tokens - current_start))
            old_sink_key = cache.key[:, : cache.sink_end]
            old_sink_value = cache.value[:, : cache.sink_end]
            new_sink_key = key[:, :incoming_sink_tokens]
            new_sink_value = value[:, :incoming_sink_tokens]
            next_sink_end = cache.sink_end + incoming_sink_tokens

            old_local_key = cache.key[:, cache.sink_end : cache.end]
            old_local_value = cache.value[:, cache.sink_end : cache.end]
            new_local_key = key[:, incoming_sink_tokens:]
            new_local_value = value[:, incoming_sink_tokens:]
            local_capacity = capacity - next_sink_end
            if new_local_key.shape[1] > local_capacity:
                raise ValueError("The configured cache cannot retain all sink tokens and the full current chunk.")
            retained_local_tokens = min(
                old_local_key.shape[1],
                local_capacity - new_local_key.shape[1],
            )
            if retained_local_tokens:
                old_local_key = old_local_key[:, -retained_local_tokens:]
                old_local_value = old_local_value[:, -retained_local_tokens:]
            else:
                old_local_key = old_local_key[:, :0]
                old_local_value = old_local_value[:, :0]

            next_key = torch.cat((old_sink_key, new_sink_key, old_local_key, new_local_key), dim=1)
            next_value = torch.cat((old_sink_value, new_sink_value, old_local_value, new_local_value), dim=1)

        next_end = next_key.shape[1]
        if update_cache:
            cache.key[:, :next_end].copy_(next_key)
            cache.value[:, :next_end].copy_(next_value)
            cache.end = next_end
            cache.absolute_end = current_start + chunk_tokens
            cache.last_start = current_start
            cache.sink_end = next_sink_end
        return next_key, next_value

    @torch.no_grad()
    def install_sp2_qkv(self) -> None:
        """Prepare immutable, head-local slabs after online weight processing."""
        from vllm import envs

        qkv = self.qkv
        method = qkv.quant_method
        kernel = getattr(method, "fp8_linear", None)
        sp_size = self.ulysses_world_size
        if (
            sp_size not in (2, 4)
            or self.ulysses_group is None
            or not 0 <= self.ulysses_rank < sp_size
            or self.num_local_heads != 40
            or self.head_dim != 128
            or qkv.tp_size != 1
            or not qkv.weight.is_cuda
            or qkv.weight.dtype != torch.float8_e4m3fn
            or qkv.weight.shape != (5120, 15360)
            or qkv.weight.stride(0) != 1
            or qkv.bias is None
            or qkv.bias.dtype != torch.bfloat16
            or qkv.bias.shape != (15360,)
            or qkv.weight_scale.numel() != 1
            or qkv.weight_scale.dtype != torch.float32
            or getattr(qkv, "input_scale", None) is not None
            or type(method).__name__ != "Fp8PerTensorOnlineLinearMethod"
            or type(kernel).__name__ != "CutlassFp8LinearKernel"
            or getattr(qkv, "requires_unquantized_input", False)
            or envs.VLLM_BATCH_INVARIANT
        ):
            raise ValueError(
                f"SP{sp_size} gather needs native dynamic online FP8 CUTLASS weights, got "
                f"{type(method).__name__}/{type(kernel).__name__}, {qkv.weight.dtype} {tuple(qkv.weight.shape)}."
            )
        from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym

        if kernel.config.activation_quant_key != kFp8DynamicTokenSym:
            raise ValueError(f"SP{sp_size} gather requires per-token FP8 activation scaling.")
        rows = _qkv_rank_rows(qkv.weight.t().view(torch.uint8), self.ulysses_rank, sp_size)
        self.register_buffer("_sp2_weight", rows.view(qkv.weight.dtype).t(), persistent=False)
        self.register_buffer("_sp2_bias", _qkv_rank_rows(qkv.bias, self.ulysses_rank, sp_size), persistent=False)
        column_scale = qkv.weight_scale.reshape(1, 1).expand(1, rows.shape[0]).contiguous()
        self.register_buffer("_sp2_scale", column_scale, persistent=False)

    def _gathered_qkv(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm import _custom_ops as ops

        group = self.ulysses_group
        sp_size = self.ulysses_world_size
        is_cuda_capturing = bool(
            hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        sync_gather = (
            sp_size > 1
            and torch.distributed.is_initialized()
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
        )
        if sync_gather:
            gather_prep_exc: BaseException | None = None
            x_dtype: torch.dtype | None = None
            x_u8: torch.Tensor | None = None
            scale: torch.Tensor | None = None
            x_out: torch.Tensor | None = None
            scale_out: torch.Tensor | None = None
            try:
                x, scale = ops.scaled_fp8_quant(hidden_states[0], use_per_token_if_dynamic=True)
                x_dtype = x.dtype
                x_u8 = x.view(torch.uint8)
                x_out = x_u8.new_empty((sp_size * x_u8.shape[0], *x_u8.shape[1:]))
                scale_out = scale.new_empty((sp_size * scale.shape[0], *scale.shape[1:]))
            except BaseException as exc:
                gather_prep_exc = exc
            if _lingbot_any_rank_failed(gather_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(
                    gather_prep_exc, "LingBot SP gathered QKV preparation failed on another rank."
                )
            assert x_dtype is not None and x_u8 is not None and scale is not None
            assert x_out is not None and scale_out is not None
            torch.distributed.all_gather_into_tensor(x_out, x_u8, group=group)
            torch.distributed.all_gather_into_tensor(scale_out, scale, group=group)
            x = x_out.view(x_dtype)
            scale = scale_out

            sum_prep_exc: BaseException | None = None
            query: torch.Tensor | None = None
            key: torch.Tensor | None = None
            value: torch.Tensor | None = None
            sums: torch.Tensor | None = None
            try:
                qkv = torch._scaled_mm(
                    x,
                    self._sp2_weight,
                    scale,
                    self._sp2_scale,
                    bias=self._sp2_bias,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=True,
                )
                query, key, value = qkv.chunk(3, dim=-1)
                sums = torch.stack((query.float().square().sum(-1), key.float().square().sum(-1)))
            except BaseException as exc:
                sum_prep_exc = exc
            if _lingbot_any_rank_failed(sum_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(
                    sum_prep_exc, "LingBot SP gathered QKV RMS preparation failed on another rank."
                )
            assert query is not None and key is not None and value is not None and sums is not None
            torch.distributed.all_reduce(sums, group=group)
        else:
            x, scale = ops.scaled_fp8_quant(hidden_states[0], use_per_token_if_dynamic=True)
            x = _gather_sp2(x.view(torch.uint8), group, sp_size).view(x.dtype)
            scale = _gather_sp2(scale, group, sp_size)
            qkv = torch._scaled_mm(
                x,
                self._sp2_weight,
                scale,
                self._sp2_scale,
                bias=self._sp2_bias,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            query, key, value = qkv.chunk(3, dim=-1)
            sums = torch.stack((query.float().square().sum(-1), key.float().square().sum(-1)))
            torch.distributed.all_reduce(sums, group=group)
        cosine, sine = rotary_emb

        def normalize_rotate(x: torch.Tensor, total: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
            weight = norm.weight.chunk(sp_size)[self.ulysses_rank]
            rms = torch.sqrt(total[:, None] / self.tp_inner_dim + norm.eps)
            y = (x.float() / rms * weight.float()).to(x.dtype).view(1, -1, self.num_sp_heads, self.head_dim)
            return _rotate_sp2(y, cosine, sine) if sp_size == 2 else self.rotary_embedding(y, cosine, sine)

        return (
            normalize_rotate(query, sums[0], self.norm_q),
            normalize_rotate(key, sums[1], self.norm_k),
            value.view(1, -1, self.num_sp_heads, self.head_dim),
        )

    def _stock_qkv(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Project logical [B, S, D] tokens into TP-local
        # [B, S, num_local_heads, head_dim]. When TP > 1, synchronize QKV
        # projection before norm_q/norm_k TP all-reduces; when TP == 1, keep
        # projection and norms inside the single pre-exchange try-block so SP2
        # does not add an extra barrier.
        is_cuda_capturing = (
            (self._tp_size > 1 or self.ulysses_world_size > 1)
            and hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        sync_pre_exchange = (
            self.ulysses_world_size > 1
            and torch.distributed.is_initialized()
            and self.num_local_heads % self.ulysses_world_size == 0
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
        )
        query: torch.Tensor | None = None
        key: torch.Tensor | None = None
        value: torch.Tensor | None = None
        if self._tp_size > 1:
            qkv_proj_exc: BaseException | None = None
            try:
                qkv, _ = self.qkv(hidden_states.to(dtype=self.norm_q.weight.dtype))
                query, key, value = qkv.split((self.tp_inner_dim, self.tp_inner_dim, self.tp_inner_dim), dim=-1)
            except BaseException as exc:
                qkv_proj_exc = exc
            if not torch.compiler.is_compiling() and not is_cuda_capturing:
                if _lingbot_any_rank_failed(qkv_proj_exc is not None, device=hidden_states.device):
                    _raise_lingbot_synced_failure(qkv_proj_exc, "LingBot QKV projection failed on another rank.")
            elif qkv_proj_exc is not None:
                raise qkv_proj_exc
            assert query is not None and key is not None and value is not None
            query = self.norm_q(query)
            key = self.norm_k(key)

        qkv_prep_exc: BaseException | None = None
        stacked_qkv: torch.Tensor | None = None
        input_t: torch.Tensor | None = None
        output_buf: torch.Tensor | None = None
        sp_meta: tuple[int, int, int, int] | None = None
        try:
            if self._tp_size == 1:
                qkv, _ = self.qkv(hidden_states.to(dtype=self.norm_q.weight.dtype))
                query, key, value = qkv.split((self.tp_inner_dim, self.tp_inner_dim, self.tp_inner_dim), dim=-1)
                query = self.norm_q(query)
                key = self.norm_k(key)
            assert query is not None and key is not None and value is not None
            query = query.unflatten(2, (self.num_local_heads, self.head_dim))
            key = key.unflatten(2, (self.num_local_heads, self.head_dim))
            value = value.unflatten(2, (self.num_local_heads, self.head_dim))
            if rotary_emb is not None:
                cos, sin = rotary_emb
                query = self.rotary_embedding(query, cos, sin)
                key = self.rotary_embedding(key, cos, sin)

            if self.ulysses_world_size > 1:
                stacked_qkv = torch.stack((query, key, value), dim=2)
                if sync_pre_exchange:
                    bs, shard_seqlen, t_cnt, hc, hs = stacked_qkv.shape
                    if t_cnt != 3:
                        raise RuntimeError(f"Expected 3 QKV tensors, got {t_cnt}.")
                    sp_size = self.ulysses_world_size
                    seqlen = shard_seqlen * sp_size
                    shard_hc = hc // sp_size
                    input_t = (
                        stacked_qkv.reshape(bs, shard_seqlen, 3, sp_size, shard_hc, hs).transpose(0, 3).contiguous()
                    )
                    output_buf = torch.empty_like(input_t)
                    sp_meta = (bs, seqlen, shard_hc, hs)
        except BaseException as exc:
            qkv_prep_exc = exc

        if self.ulysses_world_size > 1:
            if sync_pre_exchange:
                if _lingbot_any_rank_failed(qkv_prep_exc is not None, device=hidden_states.device):
                    _raise_lingbot_synced_failure(qkv_prep_exc, "LingBot SP QKV preparation failed on another rank.")
                assert input_t is not None and output_buf is not None and sp_meta is not None
                bs, seqlen, shard_hc, hs = sp_meta
                torch.distributed.all_to_all_single(output_buf, input_t, group=self.ulysses_group)
                qkv = (
                    output_buf.reshape(seqlen, 3, bs, shard_hc, hs)
                    .transpose(0, 2)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(bs, seqlen, 3, shard_hc, hs)
                    .contiguous()
                )
            else:
                if qkv_prep_exc is not None:
                    raise qkv_prep_exc
                assert stacked_qkv is not None
                # One fused sequence->head all-to-all for q/k/v instead of three:
                # (B, S/N, 3, H, D) -> (B, S, 3, H/N, D).
                qkv = all_to_all_5D(
                    stacked_qkv,
                    scatter_idx=3,
                    gather_idx=1,
                    group=self.ulysses_group,
                )
            query, key, value = qkv.unbind(2)
        elif qkv_prep_exc is not None:
            raise qkv_prep_exc
        assert query is not None and key is not None and value is not None
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cache: LingBotAttentionCache | ARDiffusionPagedLayerInputs | None,
        current_start: int,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        sink_tokens: int,
        update_cache: bool = True,
        _projection_lease: Lease | None = None,
        worldkv_layer: tuple[WorldKV, int] | None = None,
        donor_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        donor_weight: float | None = None,
        max_donor_share: float | None = None,
        share_cap_temperature: float = 0.5,
        kv_capture: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        gather_sp2 = hasattr(self, "_sp2_weight") and isinstance(cache, ARDiffusionPagedLayerInputs)
        sp_size = self.ulysses_world_size
        if isinstance(cache, ARDiffusionPagedLayerInputs) and hidden_states.shape[0] != 1:
            raise RuntimeError("LingBot AR-Diffusion paged attention requires batch_size=1.")
        donor_active = kv_capture is None and donor_kv is not None and donor_weight is not None and donor_weight != 0.0
        if donor_active:
            from vllm_omni.experimental.ar_diffusion.spi import validate_attention_weight

            validate_attention_weight(donor_weight)
            if update_cache:
                raise ValueError("LingBot donor attention is available on denoise probes only")
            if worldkv_layer is None and cache is None:
                raise ValueError("LingBot donor attention requires native KV")
            if (
                not isinstance(donor_kv, tuple)
                or len(donor_kv) != 2
                or not all(isinstance(tensor, torch.Tensor) for tensor in donor_kv)
            ):
                raise ValueError("LingBot donor_kv must be a (key, value) tensor pair")
            donor_key, donor_value = donor_kv
            if (
                donor_key.ndim != 4
                or donor_value.ndim != 4
                or not donor_key.numel()
                or donor_key.shape[:-1] != donor_value.shape[:-1]
                or donor_key.shape[0] != hidden_states.shape[0]
                or donor_key.shape[2] != self.num_sp_heads
                or donor_key.shape[3] != self.head_dim
                or donor_value.shape[3] != self.head_dim
                or donor_key.device != donor_value.device
                or donor_key.dtype != donor_value.dtype
                or not donor_key.is_floating_point()
            ):
                raise ValueError(
                    "LingBot donor K/V tensors must match [batch, tokens, num_sp_heads, head_dim] "
                    f"with num_sp_heads={self.num_sp_heads}, head_dim={self.head_dim}"
                )
        elif kv_capture is None and worldkv_layer is None:
            if cache is None and not isinstance(cache, ARDiffusionPagedLayerInputs):
                raise ValueError("LingBot self-attention requires a cache unless WorldKV owns the history.")
        is_cuda_capturing = (
            (sp_size > 1 or self._tp_size > 1)
            and hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        sync_reverse_exchange = (
            sp_size > 1
            and torch.distributed.is_initialized()
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
        )
        sync_tp_out = (
            self._tp_size > 1
            and torch.distributed.is_initialized()
            and _projection_lease is None
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
        )
        sync_pre_out = sync_reverse_exchange or sync_tp_out
        rev_prep_exc: BaseException | None = None
        output: torch.Tensor | None = None
        flattened: torch.Tensor | None = None
        rev_use_sp2 = False
        rev_input_t: torch.Tensor | None = None
        rev_output_buf: torch.Tensor | None = None
        rev_meta: tuple[int, int, int, int] | None = None
        lease_destination: torch.Tensor | None = None
        try:
            if gather_sp2:
                local_tokens = 4680 // sp_size
                if hidden_states.shape != (1, local_tokens, 5120) or hidden_states.dtype != torch.bfloat16:
                    raise ValueError(f"SP{sp_size} gather requires {local_tokens} local BF16 tokens of width 5120.")
                if rotary_emb is None or any(table.shape != (4680, 64) for table in rotary_emb):
                    raise ValueError(f"SP{sp_size} gather requires the global rotary tables.")
                query, key, value = self._gathered_qkv(hidden_states, rotary_emb)
            else:
                query, key, value = self._stock_qkv(hidden_states, rotary_emb)

            if kv_capture is not None:
                kv_capture.append((key.detach(), value.detach()))
                output = self.attn(query, key, value)
            elif donor_active:
                assert donor_kv is not None and donor_weight is not None
                from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
                    gather_paged_video_kv,
                    paged_write_attn_with_lse,
                )
                from vllm_omni.experimental.ar_diffusion.spi import (
                    attention_with_donor,
                    merge_donor_attention,
                    supports_flash_lse,
                )

                if (
                    worldkv_layer is None
                    and isinstance(cache, ARDiffusionPagedLayerInputs)
                    and supports_flash_lse(query, cache.key_pool, cache.value_pool)
                ):
                    native = paged_write_attn_with_lse(cache, query, key, value, self.head_dim**-0.5)
                    output = merge_donor_attention(
                        query,
                        native,
                        donor_kv,
                        donor_weight,
                        max_donor_share=max_donor_share,
                        share_cap_temperature=share_cap_temperature,
                    )
                else:
                    if worldkv_layer is not None:
                        memory, layer = worldkv_layer
                        visible_key, visible_value = memory.assemble(layer, query, key, value)
                    elif isinstance(cache, ARDiffusionPagedLayerInputs):
                        visible_key, visible_value = gather_paged_video_kv(cache, key, value)
                    elif cache is not None:
                        visible_key, visible_value = self._update_cache(
                            cache, key, value, current_start, sink_tokens=sink_tokens, update_cache=False
                        )
                    else:
                        raise ValueError("LingBot donor attention requires native KV")
                    output = attention_with_donor(
                        query,
                        visible_key,
                        visible_value,
                        donor_kv,
                        donor_weight,
                        max_donor_share=max_donor_share,
                        share_cap_temperature=share_cap_temperature,
                    )
            elif worldkv_layer is not None:
                memory, layer = worldkv_layer
                visible_key, visible_value = memory.assemble(layer, query, key, value)
                output = self.attn(query, visible_key, visible_value)
            elif isinstance(cache, ARDiffusionPagedLayerInputs):
                if query.shape[0] != 1:
                    raise RuntimeError("LingBot AR-Diffusion paged attention requires batch_size=1.")
                output = paged_write_attn(
                    cache,
                    query[0],
                    key[0],
                    value[0],
                    None,
                    None,
                    self.head_dim**-0.5,
                ).unsqueeze(0)
            else:
                if cache is None:
                    raise ValueError("LingBot self-attention requires a cache unless WorldKV owns the history.")
                # The direct path sees history + current K/V even when the caller
                # asks not to mutate persistent cache state.
                visible_key, visible_value = self._update_cache(
                    cache,
                    key,
                    value,
                    current_start,
                    sink_tokens=sink_tokens,
                    update_cache=update_cache,
                )
                if (query.is_cuda or query.device.type == "npu") and query.shape[0] == 1:
                    # Package the visible window as a block table and call the
                    # same block-table entry point as the realtime path
                    # (FlashAttention on CUDA, the fused kernel on NPU) so direct
                    # replay is a numerical oracle for paged execution, rather
                    # than a comparison between two different attention kernels.
                    block_size = key.shape[1]
                    key_cache = visible_key[0].unflatten(0, (-1, block_size))
                    value_cache = visible_value[0].unflatten(0, (-1, block_size))
                    block_count = key_cache.shape[0]
                    block_table = torch.arange(
                        block_count,
                        dtype=torch.int32,
                        device=query.device,
                    ).unsqueeze(0)
                    query_start_loc = torch.tensor(
                        [0, query.shape[1]],
                        dtype=torch.int32,
                        device=query.device,
                    )
                    seq_lens = torch.tensor(
                        [visible_key.shape[1]],
                        dtype=torch.int32,
                        device=query.device,
                    )
                    output = ar_diffusion_paged_attention(
                        query,
                        key_cache,
                        value_cache,
                        block_table=block_table,
                        query_start_loc=query_start_loc,
                        seq_lens=seq_lens,
                        max_query_len=query.shape[1],
                        max_seq_len=visible_key.shape[1],
                        softmax_scale=self.head_dim**-0.5,
                        npu_lengths=(query.shape[1], visible_key.shape[1]) if query.device.type == "npu" else None,
                    )
                else:
                    output = self.attn(query, visible_key, visible_value)

            rev_use_sp2 = bool(
                gather_sp2 and output.is_cuda and output.shape == (1, 4680, self.num_sp_heads, self.head_dim)
            )
            if sync_reverse_exchange and _projection_lease is not None:
                lease_destination = _projection_lease.projection_input.unflatten(2, (40, 128))
            elif sync_reverse_exchange:
                if rev_use_sp2:
                    local_tokens = output.shape[1] // sp_size
                    rev_input_t = output.reshape(sp_size, local_tokens, output.shape[2], output.shape[3]).contiguous()
                    rev_output_buf = torch.empty_like(rev_input_t)
                    rev_meta = (1, local_tokens, output.shape[2], output.shape[3])
                elif not gather_sp2 and output.ndim == 4 and output.shape[1] % sp_size == 0:
                    bs, seqlen, shard_hc, hs = output.shape
                    hc = shard_hc * sp_size
                    shard_seqlen = seqlen // sp_size
                    rev_input_t = (
                        output.reshape(bs, sp_size, shard_seqlen, shard_hc, hs)
                        .transpose(0, 3)
                        .transpose(0, 1)
                        .contiguous()
                        .reshape(sp_size, shard_hc, shard_seqlen, bs, hs)
                    )
                    rev_output_buf = torch.empty_like(rev_input_t)
                    rev_meta = (bs, shard_seqlen, hc, hs)
            elif sync_tp_out:
                flattened = output.flatten(2, 3)
        except BaseException as exc:
            rev_prep_exc = exc

        if rev_prep_exc is not None and _is_lingbot_synced_failure(rev_prep_exc):
            raise rev_prep_exc

        if sync_pre_out:
            if _lingbot_any_rank_failed(rev_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(
                    rev_prep_exc,
                    "LingBot SP attention reverse exchange failed on another rank."
                    if sync_reverse_exchange
                    else "LingBot TP attention output preparation failed on another rank.",
                )
            assert output is not None
            if sync_reverse_exchange:
                if _projection_lease is not None:
                    assert lease_destination is not None
                    all_to_all_4D(output, 1, 2, self.ulysses_group, _output_destination=lease_destination)
                    _projection_lease.mark_projection_written()
                    return _projection_lease.finish()[0]
                if rev_input_t is not None and rev_output_buf is not None and rev_meta is not None:
                    torch.distributed.all_to_all_single(rev_output_buf, rev_input_t, group=self.ulysses_group)
                    tp_out_prep_exc: BaseException | None = None
                    try:
                        if rev_use_sp2:
                            _, local_tokens, heads, width = rev_meta
                            output = (
                                rev_output_buf.transpose(0, 1)
                                .contiguous()
                                .view(1, local_tokens, sp_size * heads, width)
                            )
                        else:
                            bs, shard_seqlen, hc, hs = rev_meta
                            output = (
                                rev_output_buf.reshape(hc, shard_seqlen, bs, hs)
                                .transpose(0, 2)
                                .contiguous()
                                .reshape(bs, shard_seqlen, hc, hs)
                            )
                        flattened = output.flatten(2, 3)
                    except BaseException as exc:
                        tp_out_prep_exc = exc
                    if sync_tp_out:
                        if _lingbot_any_rank_failed(tp_out_prep_exc is not None, device=hidden_states.device):
                            _raise_lingbot_synced_failure(
                                tp_out_prep_exc, "LingBot TP attention output preparation failed on another rank."
                            )
                    elif tp_out_prep_exc is not None:
                        raise tp_out_prep_exc
                else:
                    output = SeqAllToAll4D.apply(self.ulysses_group, output, 1, 2, False)
                    if sync_tp_out:
                        tp_out_prep_exc = None
                        try:
                            flattened = output.flatten(2, 3)
                        except BaseException as exc:
                            tp_out_prep_exc = exc
                        if _lingbot_any_rank_failed(tp_out_prep_exc is not None, device=hidden_states.device):
                            _raise_lingbot_synced_failure(
                                tp_out_prep_exc, "LingBot TP attention output preparation failed on another rank."
                            )
                    else:
                        flattened = output.flatten(2, 3)
            assert flattened is not None
            return self.o(flattened)
        elif rev_prep_exc is not None:
            raise rev_prep_exc
        else:
            assert output is not None
            if self.ulysses_world_size > 1:
                if _projection_lease is not None:
                    destination = _projection_lease.projection_input.unflatten(2, (40, 128))
                    all_to_all_4D(output, 1, 2, self.ulysses_group, _output_destination=destination)
                    _projection_lease.mark_projection_written()
                    return _projection_lease.finish()[0]
                if gather_sp2 and output.is_cuda and output.shape == (1, 4680, self.num_sp_heads, self.head_dim):
                    output = _reverse_sp2(output, self.ulysses_group, sp_size)
                else:
                    output = SeqAllToAll4D.apply(self.ulysses_group, output, 1, 2, False)
        return self.o(output.flatten(2, 3))


class LingBotCrossAttention(nn.Module):
    """Cross-attention with caller-owned request-local encoder K/V reuse."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        npu_fused_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")

        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0:
            raise ValueError(f"num_heads={num_heads} must be divisible by tp_size={tp_size}.")

        self._tp_size = tp_size
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_local_heads = num_heads // tp_size
        # Cross-attention keeps every local head on every Ulysses rank and attends the rank's own sequence
        # shard. Each query token attends the whole text sequence independently of the others, so there is
        # nothing to exchange: the sequence split Ulysses already gives us is the only split needed, and both
        # all-to-all collectives -- one for the query, one for the output -- disappear. The cost is that the text K/V is
        # replicated per rank instead of head-sharded; ar_diffusion_kv_cache_spec sizes the pool for it.
        self.tp_inner_dim = self.num_local_heads * self.head_dim

        self.q = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "q"),
        )
        self.k = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "k"),
        )
        self.v = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "v"),
        )
        self.o = RowParallelLinear(
            dim,
            dim,
            bias=True,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "o"),
        )
        self.norm_q = _projection_rmsnorm(self.tp_inner_dim, eps, tp_size=tp_size, use_fused_kernel=npu_fused_rmsnorm)
        self.norm_k = _projection_rmsnorm(self.tp_inner_dim, eps, tp_size=tp_size, use_fused_kernel=npu_fused_rmsnorm)
        self.attn = Attention(
            num_heads=self.num_local_heads,
            head_size=self.head_dim,
            num_kv_heads=self.num_local_heads,
            softmax_scale=self.head_dim**-0.5,
            causal=False,
            role="cross",
            computation="cross",
            cross_parallel_layout="local_q_replicated_kv",
            qkv_layout="BSND",
            prefix=prefix,
            skip_sequence_parallel=True,
            disable_kv_quant=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        *,
        cache: LingBotAttentionCache | None,
    ) -> tuple[torch.Tensor, LingBotAttentionCache]:
        is_cuda_capturing = bool(
            self._tp_size > 1
            and hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        sync_tp = (
            self._tp_size > 1
            and torch.distributed.is_initialized()
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
        )
        if sync_tp:
            q_prep_exc: BaseException | None = None
            q_proj: torch.Tensor | None = None
            try:
                q_proj = self.q(hidden_states.to(dtype=self.norm_q.weight.dtype))
            except BaseException as exc:
                q_prep_exc = exc
            if _lingbot_any_rank_failed(q_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(
                    q_prep_exc, "LingBot cross-attention query projection failed on another rank."
                )
            assert q_proj is not None
            query = self.norm_q(q_proj).unflatten(2, (self.num_local_heads, self.head_dim))

            if cache is None:
                k_prep_exc: BaseException | None = None
                k_proj: torch.Tensor | None = None
                v_proj: torch.Tensor | None = None
                try:
                    if encoder_hidden_states is None:
                        raise ValueError("encoder_hidden_states are required when the cross-attention cache is empty.")
                    k_proj = self.k(encoder_hidden_states)
                    v_proj = self.v(encoder_hidden_states)
                except BaseException as exc:
                    k_prep_exc = exc
                if _lingbot_any_rank_failed(k_prep_exc is not None, device=hidden_states.device):
                    _raise_lingbot_synced_failure(
                        k_prep_exc, "LingBot cross-attention key projection failed on another rank."
                    )
                assert k_proj is not None and v_proj is not None
                key = self.norm_k(k_proj).unflatten(2, (self.num_local_heads, self.head_dim))
                value = v_proj.unflatten(2, (self.num_local_heads, self.head_dim))
                cache = LingBotAttentionCache(
                    key=key,
                    value=value,
                    end=key.shape[1],
                    absolute_end=key.shape[1],
                    last_start=0,
                )
            else:
                key = cache.key[:, : cache.end]
                value = cache.value[:, : cache.end]

            out_prep_exc: BaseException | None = None
            flattened: torch.Tensor | None = None
            try:
                output = self.attn(query, key, value)
                flattened = output.flatten(2, 3)
            except BaseException as exc:
                out_prep_exc = exc
            if _lingbot_any_rank_failed(out_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(
                    out_prep_exc, "LingBot cross-attention output preparation failed on another rank."
                )
            assert flattened is not None
            return self.o(flattened), cache

        query = self.norm_q(self.q(hidden_states.to(dtype=self.norm_q.weight.dtype)))
        query = query.unflatten(2, (self.num_local_heads, self.head_dim))

        # Text K/V is constant within a request and is projected once per layer.
        if cache is None:
            if encoder_hidden_states is None:
                raise ValueError("encoder_hidden_states are required when the cross-attention cache is empty.")
            key = self.norm_k(self.k(encoder_hidden_states))
            value = self.v(encoder_hidden_states)
            key = key.unflatten(2, (self.num_local_heads, self.head_dim))
            value = value.unflatten(2, (self.num_local_heads, self.head_dim))
            cache = LingBotAttentionCache(
                key=key,
                value=value,
                end=key.shape[1],
                absolute_end=key.shape[1],
                last_start=0,
            )
        else:
            key = cache.key[:, : cache.end]
            value = cache.value[:, : cache.end]

        output = self.attn(query, key, value)
        return self.o(output.flatten(2, 3)), cache


class LingBotAttentionBlock(nn.Module):
    """Checkpoint-compatible LingBot block with causal video attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        ffn_dim: int | None = None,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        npu_fused_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        ffn_dim = ffn_dim or dim * 4
        self.dim = dim
        self.norm1 = LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.self_attn = LingBotSelfAttention(
            dim,
            num_heads,
            eps=eps,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "self_attn"),
            npu_fused_rmsnorm=npu_fused_rmsnorm,
        )
        self.cross_attn = LingBotCrossAttention(
            dim,
            num_heads,
            eps=eps,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "cross_attn"),
            npu_fused_rmsnorm=npu_fused_rmsnorm,
        )
        self.norm2 = LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = LayerNorm(dim, eps=eps) if cross_attn_norm else nn.Identity()
        self.ffn = nn.Sequential(
            ColumnParallelLinear(
                dim,
                ffn_dim,
                bias=True,
                gather_output=False,
                return_bias=False,
                quant_config=quant_config,
                prefix=_projection_prefix(prefix, "ffn.0"),
            ),
            nn.GELU(approximate="tanh"),
            RowParallelLinear(
                ffn_dim,
                dim,
                bias=True,
                input_is_parallel=True,
                return_bias=False,
                quant_config=quant_config,
                prefix=_projection_prefix(prefix, "ffn.2"),
            ),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))
        self.cam_injector_layer1 = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "cam_injector_layer1"),
        )
        self.cam_injector_layer2 = RowParallelLinear(
            dim,
            dim,
            bias=True,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "cam_injector_layer2"),
        )
        self.cam_scale_layer = nn.Linear(dim, dim)
        self.cam_shift_layer = nn.Linear(dim, dim)

    def camera_modulation(self, camera_hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build this block's camera scale and shift from the patchified camera tokens.

        Depends only on ``camera_hidden_states``, so a caller holding the camera trajectory fixed -- every
        denoise forward of one AR chunk does -- can build this once and pass it back through ``forward``.
        """
        tp_size_attr = getattr(self.self_attn, "_tp_size", 1)
        is_cuda_capturing = (
            tp_size_attr > 1
            and camera_hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        if tp_size_attr > 1 and not torch.compiler.is_compiling() and not is_cuda_capturing:
            cam_prep_exc: BaseException | None = None
            cam_1: torch.Tensor | None = None
            try:
                cam_1 = F.silu(self.cam_injector_layer1(camera_hidden_states))
            except BaseException as exc:
                cam_prep_exc = exc
            if _lingbot_any_rank_failed(cam_prep_exc is not None, device=camera_hidden_states.device):
                _raise_lingbot_synced_failure(
                    cam_prep_exc, "LingBot camera modulation preparation failed on another rank."
                )
            assert cam_1 is not None
            camera_features = self.cam_injector_layer2(cam_1)
        else:
            camera_features = self.cam_injector_layer2(F.silu(self.cam_injector_layer1(camera_hidden_states)))
        camera_features = camera_features + camera_hidden_states
        return self.cam_scale_layer(camera_features), self.cam_shift_layer(camera_features)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        timestep_projection: torch.Tensor,
        camera_hidden_states: torch.Tensor,
        *,
        self_cache: LingBotAttentionCache | ARDiffusionPagedLayerInputs | None,
        cross_cache: LingBotAttentionCache | None,
        current_start: int,
        sink_tokens: int,
        update_cache: bool,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        camera_modulation: tuple[torch.Tensor, torch.Tensor] | None = None,
        worldkv_layer: tuple[WorldKV, int] | None = None,
        donor_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        donor_weight: float | None = None,
        max_donor_share: float | None = None,
        share_cap_temperature: float = 0.5,
        kv_capture: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, LingBotAttentionCache]:
        sp_size_attr = self.self_attn.ulysses_world_size
        tp_size_attr = getattr(self.self_attn, "_tp_size", 1)
        is_cuda_capturing = (
            (sp_size_attr > 1 or tp_size_attr > 1)
            and hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        num_frames = 0
        tokens_per_frame = 0
        use_leased_attention = False
        preserve_residual_dtype = False
        residual_dtype = hidden_states.dtype
        hidden_grid: torch.Tensor | None = None
        normalized: torch.Tensor | None = None
        gate_msa: torch.Tensor | None = None
        shift_ffn: torch.Tensor | None = None
        scale_ffn: torch.Tensor | None = None
        gate_ffn: torch.Tensor | None = None
        camera_scale: torch.Tensor | None = None
        camera_shift: torch.Tensor | None = None
        block_prep_exc: BaseException | None = None
        try:
            batch_size, token_count, dim = hidden_states.shape
            if (
                timestep_projection.ndim != 4
                or timestep_projection.shape[0] != batch_size
                or timestep_projection.shape[2:] != (6, dim)
            ):
                raise ValueError("LingBot timestep projection must have shape (batch, frames or tokens, 6, dim).")
            num_frames = timestep_projection.shape[1]
            if num_frames == 0 or token_count % num_frames:
                raise ValueError("LingBot timestep projection must align with hidden tokens.")
            sp_size = self.self_attn.ulysses_world_size
            grouped_timestep = (
                hasattr(self.self_attn, "_sp2_weight")
                and isinstance(self_cache, ARDiffusionPagedLayerInputs)
                and sp_size in (2, 4)
                and token_count == 4680 // sp_size
                and num_frames == 3
                and hidden_states.is_cuda
            )
            if sp_size > 1 and num_frames != token_count and not grouped_timestep:
                raise ValueError("LingBot Ulysses requires one timestep projection per local token or frame group.")
            tokens_per_frame = token_count // num_frames
            # Timestep, camera, and text remain separate conditioning paths.
            modulation = self.modulation.unsqueeze(1) + timestep_projection.float()
            shift_msa, scale_msa, gate_msa, shift_ffn, scale_ffn, gate_ffn = modulation.chunk(6, dim=2)

            # Ascend norm3 requires the residual to match its BF16 affine parameters,
            # including in eager mode when no post-attention graph is installed.
            use_leased_attention = hasattr(self, "_lingbot_leased_post_attention")
            preserve_residual_dtype = hidden_states.device.type == "npu" or use_leased_attention
            hidden_grid = hidden_states.unflatten(1, (num_frames, tokens_per_frame))
            norm_input = hidden_states.float() if preserve_residual_dtype else hidden_states
            normalized = self.norm1(norm_input).float().unflatten(1, (num_frames, tokens_per_frame))
            normalized = (normalized * (1 + scale_msa) + shift_msa).flatten(1, 2).to(self.self_attn.norm_q.weight.dtype)
            if use_leased_attention:
                camera_scale, camera_shift = (
                    self.camera_modulation(camera_hidden_states) if camera_modulation is None else camera_modulation
                )
        except BaseException as exc:
            block_prep_exc = exc
        if (sp_size_attr > 1 or tp_size_attr > 1) and not torch.compiler.is_compiling() and not is_cuda_capturing:
            if _lingbot_any_rank_failed(block_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(block_prep_exc, "LingBot block preparation failed on another rank.")
        elif block_prep_exc is not None:
            raise block_prep_exc
        assert (
            hidden_grid is not None
            and normalized is not None
            and gate_msa is not None
            and shift_ffn is not None
            and scale_ffn is not None
            and gate_ffn is not None
        )
        post_context: AbstractContextManager[Lease | None]
        if use_leased_attention:
            from vllm_omni.diffusion.models.lingbot_world.leased_post_attention import acquire

            assert camera_scale is not None and camera_shift is not None
            post_context = acquire(self, hidden_states, gate_msa, camera_scale, camera_shift)
        else:
            post_context = nullcontext(None)
        with post_context as lease:
            projection_kwargs: dict[str, Lease | tuple[WorldKV, int]] = (
                {"_projection_lease": lease} if lease is not None else {}
            )
            if worldkv_layer is not None:
                projection_kwargs["worldkv_layer"] = worldkv_layer
            attention_output = self.self_attn(
                normalized,
                cache=self_cache,
                current_start=current_start,
                rotary_emb=rotary_emb,
                sink_tokens=sink_tokens,
                update_cache=update_cache,
                donor_kv=donor_kv,
                donor_weight=donor_weight,
                max_donor_share=max_donor_share,
                share_cap_temperature=share_cap_temperature,
                kv_capture=kv_capture,
                **projection_kwargs,
            )
            if lease is None:
                hidden_grid = hidden_grid + attention_output.unflatten(1, (num_frames, tokens_per_frame)) * gate_msa
                hidden_states = hidden_grid.flatten(1, 2)
                if preserve_residual_dtype:
                    hidden_states = hidden_states.to(residual_dtype)
                if camera_scale is None:
                    camera_scale, camera_shift = (
                        self.camera_modulation(camera_hidden_states) if camera_modulation is None else camera_modulation
                    )
                hidden_states = (1 + camera_scale) * hidden_states + camera_shift
                if preserve_residual_dtype:
                    hidden_states = hidden_states.to(residual_dtype)
                cross_normalized = self.norm3(hidden_states)
            else:
                _, hidden_states, cross_normalized = lease.consume()
            attention_output, cross_cache = self.cross_attn(cross_normalized, encoder_hidden_states, cache=cross_cache)
            # This independent tensor is the final consumer; graph views never enter long-lived state.
            hidden_states = hidden_states + attention_output

        if (
            tp_size_attr > 1
            and torch.distributed.is_initialized()
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
            and isinstance(self.ffn, nn.Sequential)
            and len(self.ffn) == 3
        ):
            ffn_prep_exc: BaseException | None = None
            ffn_hidden: torch.Tensor | None = None
            try:
                hidden_grid = hidden_states.unflatten(1, (num_frames, tokens_per_frame))
                norm_input = hidden_states.float() if preserve_residual_dtype else hidden_states
                normalized = self.norm2(norm_input).float().unflatten(1, (num_frames, tokens_per_frame))
                normalized = (
                    (normalized * (1 + scale_ffn) + shift_ffn).flatten(1, 2).to(self.self_attn.norm_q.weight.dtype)
                )
                ffn_hidden = self.ffn[1](self.ffn[0](normalized))
            except BaseException as exc:
                ffn_prep_exc = exc
            if _lingbot_any_rank_failed(ffn_prep_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(ffn_prep_exc, "LingBot block FFN preparation failed on another rank.")
            assert ffn_hidden is not None
            ffn_output = self.ffn[2](ffn_hidden).unflatten(1, (num_frames, tokens_per_frame))
        else:
            hidden_grid = hidden_states.unflatten(1, (num_frames, tokens_per_frame))
            norm_input = hidden_states.float() if preserve_residual_dtype else hidden_states
            normalized = self.norm2(norm_input).float().unflatten(1, (num_frames, tokens_per_frame))
            normalized = (normalized * (1 + scale_ffn) + shift_ffn).flatten(1, 2).to(self.self_attn.norm_q.weight.dtype)
            ffn_output = self.ffn(normalized).unflatten(1, (num_frames, tokens_per_frame))
        hidden_states = (hidden_grid + ffn_output * gate_ffn).flatten(1, 2)
        if preserve_residual_dtype:
            hidden_states = hidden_states.to(residual_dtype)
        return hidden_states, cast(LingBotAttentionCache, cross_cache)


class _LingBotCameraPatchEmbedding(nn.Module):
    """Linear camera patchifier matching the checkpoint's direct parameter names."""

    def __init__(
        self,
        in_channels: int,
        dim: int,
        patch_size: tuple[int, int, int],
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_features = in_channels * math.prod(patch_size)
        self.weight = nn.Parameter(torch.empty(dim, self.in_features))
        self.bias = nn.Parameter(torch.empty(dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, channels, frames, height, width = hidden_states.shape
        patch_frames, patch_height, patch_width = self.patch_size
        # Preserve Conv3d patch order while retaining checkpoint weight/bias names.
        hidden_states = hidden_states.reshape(
            batch_size,
            channels,
            frames // patch_frames,
            patch_frames,
            height // patch_height,
            patch_height,
            width // patch_width,
            patch_width,
        )
        hidden_states = hidden_states.permute(0, 2, 4, 6, 1, 3, 5, 7)
        hidden_states = hidden_states.reshape(batch_size, -1, self.in_features)
        return F.linear(hidden_states, self.weight, self.bias)


class _LingBotHead(nn.Module):
    def __init__(
        self,
        dim: int,
        out_channels: int,
        patch_size: tuple[int, int, int],
        eps: float,
    ) -> None:
        super().__init__()
        self.norm = LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_channels * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        *,
        tokens_per_frame: int | None = None,
        token_offset: int = 0,
    ) -> torch.Tensor:
        num_frames = timestep_embedding.shape[1]
        modulation = self.modulation.unsqueeze(1) + timestep_embedding.unsqueeze(2).float()
        shift, scale = modulation.chunk(2, dim=2)
        normalized = self.norm(hidden_states).float()
        if tokens_per_frame is None:
            normalized = normalized.unflatten(1, (num_frames, -1))
            normalized = (normalized * (1 + scale) + shift).flatten(1, 2)
        else:
            # A sequence shard can begin/end inside a frame.
            frames = (
                torch.arange(hidden_states.shape[1], device=hidden_states.device) + token_offset
            ) // tokens_per_frame
            scale = scale.squeeze(2).index_select(1, frames)
            shift = shift.squeeze(2).index_select(1, frames)
            normalized = normalized * (1 + scale) + shift
        return _linear_fp32(self.head, normalized)


def _sinusoidal_embedding(dim: int, timestep: torch.Tensor) -> torch.Tensor:
    if dim % 2:
        raise ValueError(f"freq_dim must be even, got {dim}.")
    half_dim = dim // 2
    timestep = timestep.to(torch.float64)
    frequencies = torch.pow(
        10000,
        -torch.arange(half_dim, device=timestep.device, dtype=torch.float64) / half_dim,
    )
    phase = torch.outer(timestep, frequencies)
    return torch.cat((phase.cos(), phase.sin()), dim=1)


def _rope_axis(
    max_seq_len: int, dim: int, *, start: int = 0, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if dim == 0:
        empty = torch.empty(max_seq_len, 0, device="cpu" if device is None else device, dtype=torch.float64)
        return empty, empty.clone()
    if dim % 2:
        raise ValueError(f"RoPE axis dimension must be even, got {dim}.")
    frequencies = 1.0 / torch.pow(
        10000,
        torch.arange(0, dim, 2, device="cpu" if device is None else device, dtype=torch.float64) / dim,
    )
    positions = torch.arange(start, start + max_seq_len, device=frequencies.device, dtype=torch.float64)
    phase = torch.outer(positions, frequencies)
    frequencies = torch.polar(torch.ones_like(phase), phase)
    return frequencies.real, frequencies.imag


class CameraProjectionHistory:
    """A bounded history of camera-only projections for one immutable session."""

    capacity = 4

    def __init__(self) -> None:
        self._slots: list[tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = []

    def clear(self) -> None:
        self._slots.clear()

    def populate(
        self,
        cache: CameraModulationCache,
        camera: torch.Tensor,
        group: torch.distributed.ProcessGroup,
        layers: int,
    ) -> bool:
        if self._slots:
            bits = camera.view(torch.int16)
            matches = torch.stack(
                [
                    (bits == snapshot).all() if len(entries) == layers else bits.new_zeros((), dtype=torch.bool)
                    for snapshot, entries in self._slots
                ]
            ).to(torch.int32)
            torch.distributed.all_reduce(matches, op=torch.distributed.ReduceOp.MIN, group=group)
            for index, match in enumerate(matches.tolist()):
                if match:
                    cache.entries.update(self._slots[index][1])
                    return True
        if len(self._slots) == self.capacity:
            self._slots.pop(0)
        self._slots.append((camera.view(torch.int16).clone(), cache.entries))
        return False


class CameraModulationCache:
    """Per-block camera scale and shift, held by the caller across the forwards of one AR block.

    The camera injector is four projections and a SiLU per block and reads only the camera tokens, which do
    not change between the denoise steps and the clean commit of one block. The caller that owns that
    invariant creates one of these per block and passes it to every forward of the block; ``forward`` fills a
    block's entry on first use and reads it after. Its lifetime is the caller's: the AR runner keeps one per
    block, ``generate_block`` one per loop, and nothing here checks the camera tensor for change.
    """

    __slots__ = ("entries", "history", "prepared")

    def __init__(self, history: CameraProjectionHistory | None = None) -> None:
        self.history = history
        self.entries: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.prepared: tuple[tuple, tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None = None


class CausalLingBotWorldTransformer3DModel(nn.Module):
    """Checkpoint-compatible causal LingBot World video transformer."""

    _repeated_blocks = ["LingBotAttentionBlock"]
    packed_modules_mapping = {"qkv": ["q", "k", "v"]}
    _layerwise_offload_blocks_attrs = ["blocks"]
    _sp_plan = {
        "sp_prepare": {
            0: SequenceParallelInput(split_dim=1, expected_dims=3, split_output=True),
            1: SequenceParallelInput(split_dim=1, expected_dims=3, split_output=True),
            2: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
            3: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True),
            4: SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True),
        },
        "sp_output_gather": SequenceParallelOutput(gather_dim=1, expected_dims=3),
    }

    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 36,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        eps: float = 1e-6,
        image_dim: int | None = None,
        added_kv_proj_dim: int | None = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: int | None = None,
        qk_norm: str = "rms_norm_across_heads",
        sink_size: int = 9,
        num_frames_per_block: int = 3,
        sliding_window_num_frames: int = 18,
        local_attn_size: int = -1,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        npu_fused_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        if len(patch_size) != 3 or any(size <= 0 for size in patch_size):
            raise ValueError("patch_size must contain three positive integers.")
        if num_attention_heads <= 0 or attention_head_dim <= 0:
            raise ValueError("Attention head counts and dimensions must be positive.")
        if attention_head_dim % 2:
            raise ValueError("attention_head_dim must be even for RoPE.")
        if num_layers <= 0 or ffn_dim <= 0 or freq_dim <= 0:
            raise ValueError("num_layers, ffn_dim, and freq_dim must be positive.")
        if sink_size < 0 or num_frames_per_block <= 0 or sliding_window_num_frames <= 0:
            raise ValueError("Causal frame-window sizes must be positive, except sink_size which may be zero.")
        if local_attn_size != -1 and local_attn_size <= 0:
            raise ValueError("local_attn_size must be -1 or a positive frame count.")
        cache_window_frames = local_attn_size if local_attn_size != -1 else sliding_window_num_frames
        if cache_window_frames < sink_size + num_frames_per_block:
            raise ValueError("The causal cache window must fit all sink frames and one complete current block.")
        if qk_norm != "rms_norm_across_heads":
            raise ValueError(
                f"qk_norm must be 'rms_norm_across_heads' for the LingBot World v2 checkpoint, got {qk_norm!r}."
            )
        for field_name, field_value in (
            ("image_dim", image_dim),
            ("added_kv_proj_dim", added_kv_proj_dim),
            ("pos_embed_seq_len", pos_embed_seq_len),
        ):
            if field_value is not None:
                raise ValueError(f"{field_name} must be None because LingBot World v2 has no image embedding path.")
        dim = num_attention_heads * attention_head_dim
        self.dim = dim
        self.config = SimpleNamespace(
            patch_size=patch_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            in_channels=in_channels,
            out_channels=out_channels,
            text_dim=text_dim,
            freq_dim=freq_dim,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            image_dim=image_dim,
            added_kv_proj_dim=added_kv_proj_dim,
            rope_max_seq_len=rope_max_seq_len,
            pos_embed_seq_len=pos_embed_seq_len,
            qk_norm=qk_norm,
            sink_size=sink_size,
            num_frames_per_block=num_frames_per_block,
            sliding_window_num_frames=sliding_window_num_frames,
            local_attn_size=local_attn_size,
        )

        self.patch_embedding = Conv3dLayer(
            in_channels=in_channels,
            out_channels=dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.patch_embedding_wancamctrl = _LingBotCameraPatchEmbedding(6 * 8 * 8, dim, patch_size)
        self.sp_prepare = _LingBotSPPrepare()
        self.sp_output_gather = nn.Identity()
        self.c2ws_hidden_states_layer1 = ColumnParallelLinear(
            dim,
            dim,
            bias=True,
            gather_output=False,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "c2ws_hidden_states_layer1"),
        )
        self.c2ws_hidden_states_layer2 = RowParallelLinear(
            dim,
            dim,
            bias=True,
            input_is_parallel=True,
            return_bias=False,
            quant_config=quant_config,
            prefix=_projection_prefix(prefix, "c2ws_hidden_states_layer2"),
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )
        self.blocks = nn.ModuleList(
            [
                LingBotAttentionBlock(
                    dim,
                    num_attention_heads,
                    ffn_dim=ffn_dim,
                    cross_attn_norm=cross_attn_norm,
                    eps=eps,
                    quant_config=quant_config,
                    prefix=_projection_prefix(prefix, f"blocks.{index}"),
                    npu_fused_rmsnorm=npu_fused_rmsnorm,
                )
                for index in range(num_layers)
            ]
        )
        self.head = _LingBotHead(dim, out_channels, patch_size, eps)

        temporal_dim = attention_head_dim - 4 * (attention_head_dim // 6)
        height_dim = width_dim = 2 * (attention_head_dim // 6)
        for axis, axis_dim in (("temporal", temporal_dim), ("height", height_dim), ("width", width_dim)):
            cosine, sine = _rope_axis(rope_max_seq_len, axis_dim)
            # Keep canonical CPU tables outside model dtype casts and the
            # device allocator used for model weights.
            setattr(self, f"_rope_{axis}_cosine", cosine)
            setattr(self, f"_rope_{axis}_sine", sine)
        self._rope_device_tables: tuple[torch.device, torch.dtype, tuple[torch.Tensor, ...]] | None = None
        # One static-address buffer per shape for the per-token timestep
        # projection; see _stage_timestep_projection.
        self._timestep_projection_buffers: dict[tuple[tuple[int, ...], torch.dtype, torch.device], torch.Tensor] = {}

    def _stage_timestep_projection(self, projection: torch.Tensor) -> torch.Tensor:
        """Hand the blocks the timestep projection from a buffer whose address never changes.

        Every regional block graph takes the projection as an input. Under CUDA-graph replay an input that
        arrives in a fresh tensor each forward is copied into the graph's placeholder on every replay: at
        480x832 with four Ulysses ranks that is a 72 MB copy per block, forty times per forward, two hundred
        times per AR chunk. Copying the projection once per forward into a buffer marked static lets every
        replay read it in place. The values the blocks see are the same; only where they live changes.
        """
        key = (tuple(projection.shape), projection.dtype, projection.device)
        buffer = self._timestep_projection_buffers.get(key)
        if buffer is None:
            buffer = torch.empty(projection.shape, dtype=projection.dtype, device=projection.device)
            torch._dynamo.mark_static_address(buffer)
            self._timestep_projection_buffers[key] = buffer
        buffer.copy_(projection)
        return buffer

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype used by the transformer parameters."""

        return next(self.parameters()).dtype

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        npu_fused_rmsnorm: bool = False,
    ) -> Self:
        checkpoint_contract = {
            "patch_size": (1, 2, 2),
            "num_attention_heads": 40,
            "attention_head_dim": 128,
            "in_channels": 36,
            "out_channels": 16,
            "text_dim": 4096,
            "freq_dim": 256,
            "ffn_dim": 13824,
            "num_layers": 40,
            "cross_attn_norm": True,
            "eps": 1e-6,
            "image_dim": None,
            "added_kv_proj_dim": None,
            "rope_max_seq_len": 1024,
            "pos_embed_seq_len": None,
            "qk_norm": "rms_norm_across_heads",
            "sink_size": 9,
            "num_frames_per_block": 3,
            "sliding_window_num_frames": 18,
            "local_attn_size": -1,
        }
        class_name = config.get("_class_name")
        if class_name is not None and class_name != "CausalLingBotWorldTransformer3DModel":
            raise ValueError(
                "_class_name must be 'CausalLingBotWorldTransformer3DModel' for the LingBot World v2 checkpoint."
            )
        kwargs = {name: value for name, value in config.items() if name in checkpoint_contract}
        if "patch_size" in kwargs:
            kwargs["patch_size"] = tuple(kwargs["patch_size"])
        for name, expected in checkpoint_contract.items():
            actual = kwargs.get(name, expected)
            if actual != expected:
                raise ValueError(f"LingBot checkpoint config {name} must be {expected!r}, got {actual!r}.")
        return cls(**kwargs, quant_config=quant_config, prefix=prefix, npu_fused_rmsnorm=npu_fused_rmsnorm)

    def allocate_cache(
        self,
        *,
        batch_size: int,
        latent_height: int,
        latent_width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> LingBotTransformerCache:
        """Allocate one caller-owned cache using this transformer's geometry."""

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer for LingBot cache allocation.")
        if (
            isinstance(latent_height, bool)
            or not isinstance(latent_height, int)
            or latent_height <= 0
            or isinstance(latent_width, bool)
            or not isinstance(latent_width, int)
            or latent_width <= 0
        ):
            raise ValueError("latent_height and latent_width must be positive integers.")

        # Cache capacity is measured in post-patch tokens, not raw/latent
        # pixels: window_frames * (latent_height/patch_h) * (latent_width/patch_w).
        patch_frames, patch_height, patch_width = self.config.patch_size
        if patch_frames != 1 or latent_height % patch_height or latent_width % patch_width:
            raise ValueError("latent height/width must align with the configured LingBot patch size.")
        post_patch_height = latent_height // patch_height
        post_patch_width = latent_width // patch_width
        window_frames = (
            self.config.local_attn_size if self.config.local_attn_size != -1 else self.config.sliding_window_num_frames
        )
        max_tokens = int(window_frames * post_patch_height * post_patch_width)
        num_local_heads = self.blocks[0].self_attn.num_sp_heads
        memory_config = getattr(self, "worldkv_config", None)
        if memory_config is not None:
            from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV

            if batch_size != 1:
                raise ValueError("worldkv requires batch_size=1")
            memory = WorldKV(
                memory_config,
                num_layers=self.config.num_layers,
                tokens_per_frame=post_patch_height * post_patch_width,
            )
            return LingBotTransformerCache([], [None] * self.config.num_layers, worldkv=memory)
        return allocate_lingbot_cache(
            batch_size=batch_size,
            num_layers=self.config.num_layers,
            max_tokens=max_tokens,
            num_local_heads=num_local_heads,
            head_dim=self.config.attention_head_dim,
            device=device,
            dtype=dtype,
        )

    def _rotary_embedding(
        self,
        *,
        frames: int,
        height: int,
        width: int,
        start_frame: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if height > self.config.rope_max_seq_len or width > self.config.rope_max_seq_len:
            raise ValueError("Spatial RoPE positions exceed rope_max_seq_len.")
        table_dtype = torch.float64 if device.type in ("cpu", "cuda") else dtype
        cached_tables = self._rope_device_tables
        if cached_tables is None or cached_tables[:2] != (device, table_dtype):
            tables = (
                self._rope_temporal_cosine,
                self._rope_temporal_sine,
                self._rope_height_cosine,
                self._rope_height_sine,
                self._rope_width_cosine,
                self._rope_width_sine,
            )
            if table_dtype != torch.float64:
                tables = tuple(table.float() for table in tables)
            cached_tables = device, table_dtype, tuple(table.to(device=device, dtype=table_dtype) for table in tables)
            self._rope_device_tables = cached_tables
        temporal_cosine, temporal_sine, height_cosine, height_sine, width_cosine, width_sine = cached_tables[2]
        if start_frame + frames <= temporal_cosine.shape[0]:
            temporal_cosine = temporal_cosine[start_frame : start_frame + frames]
            temporal_sine = temporal_sine[start_frame : start_frame + frames]
        else:
            # Keep absolute positions and checkpoint frequencies, computing only
            # this block instead of growing a table for the whole session.
            temporal_dim = temporal_cosine.shape[1] * 2
            temporal_cosine, temporal_sine = _rope_axis(frames, temporal_dim, start=start_frame)
            if table_dtype != torch.float64:
                temporal_cosine, temporal_sine = temporal_cosine.float(), temporal_sine.float()
            temporal_cosine = temporal_cosine.to(device=device, dtype=table_dtype)
            temporal_sine = temporal_sine.to(device=device, dtype=table_dtype)

        def expand_axis(table: torch.Tensor, axis: str) -> torch.Tensor:
            if axis == "temporal":
                return table.view(frames, 1, 1, -1).expand(frames, height, width, -1)
            if axis == "height":
                return table[:height].view(1, height, 1, -1).expand(frames, height, width, -1)
            return table[:width].view(1, 1, width, -1).expand(frames, height, width, -1)

        cosine = torch.cat(
            (
                expand_axis(temporal_cosine, "temporal"),
                expand_axis(height_cosine, "height"),
                expand_axis(width_cosine, "width"),
            ),
            dim=-1,
        )
        sine = torch.cat(
            (
                expand_axis(temporal_sine, "temporal"),
                expand_axis(height_sine, "height"),
                expand_axis(width_sine, "width"),
            ),
            dim=-1,
        )
        return (
            cosine.reshape(frames * height * width, -1).to(device=device, dtype=table_dtype),
            sine.reshape(frames * height * width, -1).to(device=device, dtype=table_dtype),
        )

    def _validate_start_frame(self, start_frame: int) -> None:
        if not isinstance(start_frame, int) or isinstance(start_frame, bool) or start_frame < 0:
            raise ValueError("start_frame must be a non-negative integer latent-frame offset.")
        if start_frame % self.config.patch_size[0]:
            raise ValueError("start_frame must align to the temporal patch size.")

    def _validate_inputs(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        camera_hidden_states: torch.Tensor,
        cache: LingBotTransformerCache,
        start_frame: int,
    ) -> tuple[int, int, int, int, int]:
        if hidden_states.ndim != 5:
            raise ValueError("hidden_states must be rank 5 [batch, channels, frames, height, width].")
        if hidden_states.shape[1] != self.config.in_channels:
            raise ValueError(f"hidden_states must have {self.config.in_channels} channels.")
        self._validate_start_frame(start_frame)
        patch_frames, patch_height, patch_width = self.config.patch_size
        batch_size, _, frames, height, width = hidden_states.shape
        if frames % patch_frames or height % patch_height or width % patch_width:
            raise ValueError("hidden_states dimensions must be divisible by patch_size.")
        post_patch_frames = frames // patch_frames
        if post_patch_frames != self.config.num_frames_per_block:
            raise ValueError(
                f"Each LingBot forward must contain exactly {self.config.num_frames_per_block} post-patch frames, "
                f"got {post_patch_frames}."
            )
        if encoder_hidden_states.ndim != 3:
            raise ValueError("encoder_hidden_states must be rank 3 [batch, tokens, text_dim].")
        if encoder_hidden_states.shape[0] != batch_size or encoder_hidden_states.shape[2] != self.config.text_dim:
            raise ValueError("encoder_hidden_states batch/width do not match the LingBot config.")
        if encoder_hidden_states.shape[1] == 0:
            raise ValueError("encoder_hidden_states must contain at least one token.")
        expected_camera_shape = (batch_size, 6 * 8 * 8, frames, height, width)
        if camera_hidden_states.shape != expected_camera_shape:
            raise ValueError(
                "camera_hidden_states must use folded [batch, 6*8*8, frames, height, width] layout "
                f"matching the video; expected {expected_camera_shape}, got {tuple(camera_hidden_states.shape)}."
            )
        if hidden_states.device != encoder_hidden_states.device or hidden_states.device != camera_hidden_states.device:
            raise ValueError("Video, text, and camera tensors must be on the same device.")
        if hidden_states.dtype != encoder_hidden_states.dtype or hidden_states.dtype != camera_hidden_states.dtype:
            raise ValueError("Video, text, and camera tensors must use the same dtype.")
        if timestep.device != hidden_states.device:
            raise ValueError("timestep must be on the same device as hidden_states.")
        if (cache.worldkv is None and len(cache.self_attention) != self.config.num_layers) or len(
            cache.cross_attention
        ) != self.config.num_layers:
            raise ValueError("LingBotTransformerCache layer counts must match num_layers.")
        if (
            cache.self_attention
            and isinstance(cache.self_attention[0], (ARDiffusionPagedLayerContext, ARDiffusionPagedLayerInputs))
            and batch_size != 1
        ):
            raise RuntimeError("LingBot AR-Diffusion paged attention requires batch_size=1.")
        return batch_size, frames, height, width, patch_frames

    def _timestep_embeddings(
        self,
        timestep: torch.Tensor,
        *,
        batch_size: int,
        frames: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if timestep.ndim == 0:
            if batch_size != 1:
                raise ValueError("A scalar timestep is only valid for batch_size=1.")
            timestep = timestep.reshape(1)
        if timestep.ndim == 1:
            if timestep.shape[0] != batch_size:
                raise ValueError("A rank-1 timestep must contain one value per batch item.")
            timestep = timestep.unsqueeze(1).expand(batch_size, frames)
        elif timestep.ndim == 2:
            if timestep.shape != (batch_size, frames):
                raise ValueError(f"A rank-2 timestep must have shape {(batch_size, frames)}.")
        else:
            raise ValueError("timestep must be scalar, rank 1 [batch], or rank 2 [batch, frames].")

        # The native checkpoint keeps sinusoid generation in FP64 and both
        # time MLPs in FP32, even when the attention projections use BF16.
        frequency_embedding = _sinusoidal_embedding(self.config.freq_dim, timestep.reshape(-1)).float()
        with torch.autocast(timestep.device.type, enabled=False):
            timestep_embedding = _linear_fp32(self.time_embedding[0], frequency_embedding)
            timestep_embedding = self.time_embedding[1](timestep_embedding)
            timestep_embedding = _linear_fp32(self.time_embedding[2], timestep_embedding)
            timestep_embedding = timestep_embedding.unflatten(0, (batch_size, frames))
            timestep_projection = _linear_fp32(self.time_projection[1], self.time_projection[0](timestep_embedding))
            timestep_projection = timestep_projection.unflatten(2, (6, self.dim))
        return timestep_embedding, timestep_projection

    def _project_head(
        self,
        hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        *,
        sp_size: int,
        tokens_per_frame: int,
        global_tokens: int,
    ) -> torch.Tensor:
        """Use the full SP1 projection on Ascend, where projecting shorter shards can change FP32 results."""
        batch_size = hidden_states.shape[0]
        if sp_size > 1 and hidden_states.device.type == "npu":
            hidden_states = self.sp_output_gather(hidden_states)
            if hidden_states.shape != (batch_size, global_tokens, self.dim):
                raise RuntimeError(
                    "LingBot SP output hook did not gather the full token sequence before the head; "
                    f"expected {global_tokens} tokens of width {self.dim}, got {tuple(hidden_states.shape)}."
                )
            return self.head(hidden_states, timestep_embedding, tokens_per_frame=None, token_offset=0)
        head_exc: BaseException | None = None
        head_out: torch.Tensor | None = None
        try:
            head_out = self.head(
                hidden_states,
                timestep_embedding,
                tokens_per_frame=tokens_per_frame if sp_size > 1 else None,
                token_offset=get_sp_group().ulysses_rank * (global_tokens // sp_size) if sp_size > 1 else 0,
            )
        except BaseException as exc:
            head_exc = exc
        is_cuda_capturing = (
            hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        if (
            sp_size > 1
            and torch.distributed.is_initialized()
            and not torch.compiler.is_compiling()
            and not is_cuda_capturing
        ):
            if _lingbot_any_rank_failed(head_exc is not None, device=hidden_states.device):
                _raise_lingbot_synced_failure(head_exc, "LingBot output head projection failed on another rank.")
        elif head_exc is not None:
            raise head_exc
        assert head_out is not None
        return self.sp_output_gather(head_out)

    def _unpatchify(
        self,
        hidden_states: torch.Tensor,
        *,
        batch_size: int,
        frames: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        patch_frames, patch_height, patch_width = self.config.patch_size
        hidden_states = hidden_states.reshape(
            batch_size,
            frames,
            height,
            width,
            patch_frames,
            patch_height,
            patch_width,
            self.config.out_channels,
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    def ar_diffusion_sharding(self) -> ShardingMetadata:
        from vllm_omni.experimental.ar_diffusion.spi import ShardingMetadata

        attention = self.blocks[0].self_attn
        return ShardingMetadata(
            sp_size=attention.ulysses_world_size,
            sp_rank=attention.ulysses_rank,
            tp_size=get_tensor_model_parallel_world_size(),
            tp_rank=get_tensor_model_parallel_rank(),
        )

    def _validate_donor_kv(
        self,
        snapshot: BlockKVSnapshot,
        *,
        batch_size: int | None = None,
        active_layers: frozenset[int] | None = None,
        enforce_local_sp_heads: bool = True,
    ) -> None:
        sharding = self.ar_diffusion_sharding()
        sharding.validate_compatible(snapshot.sharding)
        snapshot.validate_layers()
        if len(snapshot.layers) != len(self.blocks):
            raise ValueError("LingBot donor K/V snapshot layer count does not match the transformer")
        if active_layers is not None and (
            not isinstance(active_layers, frozenset)
            or not active_layers
            or any(type(idx) is not int or not 0 <= idx < len(self.blocks) for idx in active_layers)
        ):
            raise ValueError("Invalid active donor layer selection")
        target_layers = active_layers if active_layers is not None else range(len(self.blocks))
        for layer_idx in target_layers:
            donor_key, donor_value = snapshot.layers[layer_idx]
            if donor_key.ndim != 4 or donor_value.ndim != 4 or donor_key.shape != donor_value.shape:
                raise ValueError(f"Invalid donor K/V tensor geometry at layer {layer_idx}")
            if batch_size is not None and donor_key.shape[0] != batch_size:
                raise ValueError(
                    f"Donor K/V batch size at layer {layer_idx} ({donor_key.shape[0]}) "
                    f"does not match batch_size={batch_size}"
                )
            attn = getattr(self.blocks[layer_idx], "self_attn", None)
            num_sp_heads = getattr(attn, "num_sp_heads", None)
            if isinstance(num_sp_heads, int):
                expected_heads = num_sp_heads
                attn_sp_size = getattr(attn, "ulysses_world_size", None)
                if (
                    not enforce_local_sp_heads
                    and isinstance(attn_sp_size, int)
                    and sharding.sp_size > 0
                    and (num_sp_heads * attn_sp_size) % sharding.sp_size == 0
                ):
                    expected_heads = (num_sp_heads * attn_sp_size) // sharding.sp_size
                if donor_key.shape[2] != expected_heads:
                    raise ValueError(
                        f"Donor K/V head count at layer {layer_idx} ({donor_key.shape[2]}) "
                        f"does not match num_sp_heads={expected_heads}"
                    )
            head_dim = getattr(attn, "head_dim", None)
            if isinstance(head_dim, int) and donor_key.shape[3] != head_dim:
                raise ValueError(
                    f"Donor K/V head dimension at layer {layer_idx} ({donor_key.shape[3]}) "
                    f"does not match head_dim={head_dim}"
                )

    @torch.no_grad()
    def rebase_kv_snapshot(
        self,
        snapshot: BlockKVSnapshot,
        *,
        target_start_frame: int,
        target_device: torch.device | str | None = None,
    ) -> BlockKVSnapshot:
        """Shift an isolated donor block. Same-device values are shared and must stay read-only."""
        self._validate_start_frame(target_start_frame)
        self._validate_start_frame(snapshot.start_frame)
        self._validate_donor_kv(snapshot, enforce_local_sp_heads=False)
        delta = (target_start_frame - snapshot.start_frame) // self.config.patch_size[0]
        pairs: Iterable[tuple[torch.Tensor, torch.Tensor]] = snapshot.layers
        if target_device is not None:
            pairs = ((k.to(target_device), v.to(target_device)) for k, v in snapshot.layers)
        if delta == 0:
            return snapshot if target_device is None else replace(snapshot, layers=tuple(pairs))

        from vllm_omni.diffusion.models.lingbot_world.kv_rebase import rebase_key

        temporal_dim = self._rope_temporal_cosine.shape[1] * 2
        device = target_device if target_device is not None else snapshot.layers[0][0].device
        cos, sin = _rope_axis(1, temporal_dim, start=delta, device=device)
        cos, sin = cos.contiguous(), sin.contiguous()
        rotary = self.blocks[0].self_attn.rotary_embedding
        with torch.accelerator.device_index(cos.device.index):
            layers = tuple((rebase_key(key, cos, sin, rotary), value) for key, value in pairs)
        return replace(snapshot, layers=layers, start_frame=target_start_frame)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        camera_hidden_states: torch.Tensor,
        *,
        cache: LingBotTransformerCache | None,
        start_frame: int,
        update_cache: bool,
        camera_modulation_cache: CameraModulationCache | None = None,
        donor_kv: BlockKVSnapshot | None = None,
        donor_weight: float | None = None,
        max_donor_share: float | None = None,
        share_cap_temperature: float = 0.5,
        active_layers: frozenset[int] | None = None,
        kv_capture: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        prep_exc: BaseException | None = None
        try:
            if kv_capture is not None:
                if update_cache:
                    raise ValueError("LingBot K/V capture requires update_cache=False")
                cache = LingBotTransformerCache([None] * len(self.blocks), [None] * len(self.blocks))
                donor_kv = None
                camera_modulation_cache = None
            elif donor_kv is not None and donor_weight is not None and donor_weight != 0.0:
                from vllm_omni.experimental.ar_diffusion.spi import validate_attention_weight

                validate_attention_weight(donor_weight)
                batch_size = (
                    hidden_states.shape[0]
                    if isinstance(hidden_states, torch.Tensor) and hidden_states.ndim >= 1
                    else None
                )
                self._validate_donor_kv(donor_kv, batch_size=batch_size, active_layers=active_layers)
            else:
                donor_kv = None
            if cache is None:
                raise ValueError("LingBot transformer requires a cache outside K/V capture")
            if not isinstance(update_cache, bool):
                raise ValueError("update_cache must be a boolean.")
            self._validate_inputs(
                hidden_states,
                timestep,
                encoder_hidden_states,
                camera_hidden_states,
                cache,
                start_frame,
            )
        except BaseException as exc:
            prep_exc = exc
        is_cuda_capturing = (
            isinstance(hidden_states, torch.Tensor)
            and hidden_states.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        if not torch.compiler.is_compiling() and not is_cuda_capturing:
            if _lingbot_any_rank_failed(prep_exc is not None, device=getattr(hidden_states, "device", None)):
                _raise_lingbot_synced_failure(
                    prep_exc, "LingBot transformer pre-collective validation failed on another rank."
                )
        elif prep_exc is not None:
            raise prep_exc
        assert cache is not None
        transaction = (
            cache.worldkv.forward(start_frame, hidden_states.shape[2], commit=update_cache)
            if cache.worldkv is not None
            else nullcontext()
        )
        with transaction:
            return self._forward(
                hidden_states,
                timestep,
                encoder_hidden_states,
                camera_hidden_states,
                cache=cache,
                start_frame=start_frame,
                update_cache=update_cache,
                camera_modulation_cache=camera_modulation_cache,
                donor_kv=donor_kv,
                donor_weight=donor_weight,
                max_donor_share=max_donor_share,
                share_cap_temperature=share_cap_temperature,
                active_layers=active_layers,
                kv_capture=kv_capture,
            )

    def _forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        camera_hidden_states: torch.Tensor,
        *,
        cache: LingBotTransformerCache,
        start_frame: int,
        update_cache: bool,
        camera_modulation_cache: CameraModulationCache | None = None,
        donor_kv: BlockKVSnapshot | None = None,
        donor_weight: float | None = None,
        max_donor_share: float | None = None,
        share_cap_temperature: float = 0.5,
        active_layers: frozenset[int] | None = None,
        kv_capture: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        if (
            torch.compiler.is_compiling()
            and camera_modulation_cache is not None
            and camera_modulation_cache.history is not None
        ):
            raise RuntimeError("Camera history requires eager execution or regional block compilation.")
        if not isinstance(update_cache, bool):
            raise ValueError("update_cache must be a boolean.")
        batch_size, frames, height, width, patch_frames = self._validate_inputs(
            hidden_states,
            timestep,
            encoder_hidden_states,
            camera_hidden_states,
            cache,
            start_frame,
        )
        patch_height, patch_width = self.config.patch_size[1:]
        patched_frames = frames // patch_frames
        patched_height = height // patch_height
        patched_width = width // patch_width
        tokens_per_frame = patched_height * patched_width
        patched_start_frame = start_frame // patch_frames
        current_start = patched_start_frame * tokens_per_frame
        sink_tokens = self.config.sink_size * tokens_per_frame
        # The caller owns an immutable camera condition for the lifetime of
        # CameraModulationCache (one AR block). Cache before SP sharding, so
        # every forward still passes through the same SP hooks and layouts.
        input_device = hidden_states.device
        is_cuda_capturing = (
            input_device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        prepared = None
        if camera_modulation_cache is not None and not torch.is_grad_enabled():
            prepared = camera_modulation_cache.prepared
        signature = (
            id(self),
            patched_frames,
            patched_height,
            patched_width,
            patched_start_frame,
            hidden_states.dtype,
            hidden_states.device,
        )
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
        cosine: torch.Tensor | None = None
        sine: torch.Tensor | None = None
        timestep_embedding: torch.Tensor | None = None
        timestep_projection: torch.Tensor | None = None
        projected_text: torch.Tensor | None = None
        sp_size = 1
        global_tokens = 0
        hidden_dim = 0
        rope_dim = 0
        gather_sp2 = False
        tp_world_size = _lingbot_tp_world_size()
        sync_tp_prep = tp_world_size > 1 and not torch.compiler.is_compiling() and not is_cuda_capturing
        forward_prep_exc: BaseException | None = None
        cam_hidden_1: torch.Tensor | None = None
        cam_proj_input: torch.Tensor | None = None
        pre_c2ws_exc: BaseException | None = None
        if prepared is None:
            try:
                rotary_emb = self._rotary_embedding(
                    frames=patched_frames,
                    height=patched_height,
                    width=patched_width,
                    start_frame=patched_start_frame,
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                cam_hidden_1 = self.patch_embedding_wancamctrl(camera_hidden_states)
                cam_proj_input = F.silu(self.c2ws_hidden_states_layer1(cam_hidden_1))
            except BaseException as exc:
                pre_c2ws_exc = exc
        else:
            try:
                if prepared[0] != signature:
                    raise ValueError("CameraModulationCache must be recreated for each AR block and model")
                _, rotary_emb, camera_hidden_states = prepared
            except BaseException as exc:
                pre_c2ws_exc = exc
        if sync_tp_prep:
            if _lingbot_any_rank_failed(pre_c2ws_exc is not None, device=input_device):
                _raise_lingbot_synced_failure(
                    pre_c2ws_exc, "LingBot transformer pre-TP preparation failed on another rank."
                )
        elif pre_c2ws_exc is not None:
            forward_prep_exc = pre_c2ws_exc
        if forward_prep_exc is None:
            try:
                if prepared is None:
                    assert cam_hidden_1 is not None and cam_proj_input is not None
                    camera_hidden_states = cam_hidden_1 + self.c2ws_hidden_states_layer2(cam_proj_input)
                    if camera_modulation_cache is not None and not torch.is_grad_enabled():
                        camera_modulation_cache.prepared = (signature, rotary_emb, camera_hidden_states)
                hidden_states = self.patch_embedding(hidden_states).flatten(2).transpose(1, 2)
                if hidden_states.shape != camera_hidden_states.shape:
                    raise ValueError("Patched video and camera token shapes must match.")

                timestep_embedding, timestep_projection = self._timestep_embeddings(
                    timestep,
                    batch_size=batch_size,
                    frames=patched_frames,
                    dtype=hidden_states.dtype,
                )
                projected_text = (
                    self.text_embedding(encoder_hidden_states)
                    if any(value is None for value in cache.cross_attention)
                    else None
                )
                if cache.self_attention and isinstance(cache.self_attention[0], ARDiffusionPagedLayerContext):
                    if batch_size != 1:
                        raise RuntimeError("LingBot AR-Diffusion paged attention requires batch_size=1.")
                    forward_context = cache.self_attention[0].forward_ctx
                    expected_seq_len = patched_frames * tokens_per_frame
                    if forward_context.seq_len != expected_seq_len:
                        raise RuntimeError(
                            "LingBot AR-Diffusion paged context token count does not "
                            f"match this block: {forward_context.seq_len} != "
                            f"{expected_seq_len}."
                        )
                    forward_context.prepare(
                        device=hidden_states.device,
                        action_len=0,
                        query_len=hidden_states.shape[1],
                    )
                    contexts = cast(Sequence[ARDiffusionPagedLayerContext], cache.self_attention)
                    fast_path = hasattr(self.blocks[0].self_attn, "_sp2_weight")
                    paged_inputs = [
                        ctx.to_layer_inputs(sp2_fast_path=True) if fast_path else ctx.to_layer_inputs()
                        for ctx in contexts
                    ]
                    if hidden_states.device.type == "npu":
                        # prepare() already owns these exact valid lengths on the CPU.
                        # Keep them forward-local: max_seq_len includes padded capacity.
                        lengths = (int(forward_context.query_len), int(forward_context.kv_len))
                        paged_inputs = [entry._replace(npu_lengths=lengths) for entry in paged_inputs]
                    cache.self_attention = paged_inputs
                sp_size = self.blocks[0].self_attn.ulysses_world_size
                global_tokens = patched_frames * tokens_per_frame
                hidden_dim = hidden_states.shape[-1]
                assert rotary_emb is not None
                rope_dim = rotary_emb[0].shape[-1]
                if global_tokens % sp_size:
                    raise ValueError("LingBot Ulysses requires the token count to be divisible by its degree.")
                gather_sp2 = (
                    hasattr(self.blocks[0].self_attn, "_sp2_weight")
                    and bool(cache.self_attention)
                    and isinstance(cache.self_attention[0], ARDiffusionPagedLayerInputs)
                )
                hidden_states, camera_hidden_states, timestep_projection, cosine, sine = self.sp_prepare(
                    hidden_states,
                    camera_hidden_states,
                    timestep_projection,
                    rotary_emb,
                    gather_sp2,
                )
                if sp_size > 1:
                    local_tokens = global_tokens // sp_size
                    expected_hidden = (batch_size, local_tokens, hidden_dim)
                    local_groups = local_tokens
                    if (
                        gather_sp2
                        and sp_size in (2, 4)
                        and patched_frames == 3
                        and tokens_per_frame == 1560
                        and hidden_states.is_cuda
                    ):
                        local_groups = 3
                    if (
                        hidden_states.shape != expected_hidden
                        or camera_hidden_states.shape != expected_hidden
                        or timestep_projection.shape != (batch_size, local_groups, 6, hidden_dim)
                        or cosine.shape != (local_tokens, rope_dim)
                        or sine.shape != (local_tokens, rope_dim)
                    ):
                        raise RuntimeError(
                            "LingBot SP input hooks did not shard all conditioning tensors consistently; "
                            f"expected {local_tokens} tokens per rank. Check SP hook registration and input dimensions."
                        )
                timestep_projection = self._stage_timestep_projection(timestep_projection)
                if not gather_sp2:
                    rotary_emb = (cosine, sine)
            except BaseException as exc:
                forward_prep_exc = exc
        if not torch.compiler.is_compiling() and not is_cuda_capturing:
            if _lingbot_any_rank_failed(forward_prep_exc is not None, device=input_device):
                _raise_lingbot_synced_failure(
                    forward_prep_exc, "LingBot transformer local preparation failed on another rank."
                )
        elif forward_prep_exc is not None:
            raise forward_prep_exc
        assert (
            rotary_emb is not None
            and cosine is not None
            and sine is not None
            and timestep_embedding is not None
            and timestep_projection is not None
        )
        compact_camera = False
        if (
            gather_sp2
            and prepared is None
            and camera_modulation_cache is not None
            and not camera_modulation_cache.entries
            and not torch.is_grad_enabled()
            and sp_size in (2, 4)
            and patched_frames == 3
            and tokens_per_frame == 1560
            and camera_hidden_states.shape == (1, 4680 // sp_size, 5120)
            and camera_hidden_states.dtype == torch.bfloat16
            and camera_hidden_states.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            history = camera_modulation_cache.history
            hit = history is not None and history.populate(
                camera_modulation_cache, camera_hidden_states, self.blocks[0].self_attn.ulysses_group, len(self.blocks)
            )
            if not hit:
                compact_camera = _repeated_sp2_camera(camera_hidden_states, self.blocks[0].self_attn)
        # Phase 3: each layer receives its own cache entry. Text K/V is passed
        # only when absent; the returned cache is stored for subsequent DMD
        # steps and causal blocks in this request. A caller-held camera cache
        # gives every block its modulation once per AR block.
        for index, block in enumerate(self.blocks):
            camera_modulation = None
            if camera_modulation_cache is not None:
                camera_modulation = camera_modulation_cache.entries.get(index)
                if camera_modulation is None:
                    camera_modulation = (
                        _compact_sp2_camera(block, camera_hidden_states)
                        if compact_camera
                        else block.camera_modulation(camera_hidden_states)
                    )
                    camera_modulation_cache.entries[index] = camera_modulation
            hidden_states, cross_cache = block(
                hidden_states,
                projected_text if cache.cross_attention[index] is None else None,
                timestep_projection,
                camera_hidden_states,
                camera_modulation=camera_modulation,
                **({"worldkv_layer": (cache.worldkv, index)} if cache.worldkv is not None else {}),
                self_cache=cache.self_attention[index] if cache.worldkv is None else None,
                cross_cache=cache.cross_attention[index],
                current_start=current_start,
                sink_tokens=sink_tokens,
                update_cache=update_cache,
                rotary_emb=rotary_emb,
                donor_kv=(
                    donor_kv.layers[index]
                    if donor_kv is not None and (active_layers is None or index in active_layers)
                    else None
                ),
                donor_weight=donor_weight,
                max_donor_share=max_donor_share,
                share_cap_temperature=share_cap_temperature,
                kv_capture=kv_capture,
            )
            cache.cross_attention[index] = cross_cache

        hidden_states = self._project_head(
            hidden_states,
            timestep_embedding,
            sp_size=sp_size,
            tokens_per_frame=tokens_per_frame,
            global_tokens=global_tokens,
        )
        projected_dim = self.config.out_channels * math.prod(self.config.patch_size)
        if sp_size > 1 and hidden_states.shape != (batch_size, global_tokens, projected_dim):
            raise RuntimeError("LingBot SP output hook did not gather the full projected token sequence.")
        return self._unpatchify(
            hidden_states,
            batch_size=batch_size,
            frames=patched_frames,
            height=patched_height,
            width=patched_width,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load exact checkpoint names, delegating TP sharding to parameters."""

        params = dict(self.named_parameters())
        loaded: set[str] = set()
        projections = self.packed_modules_mapping["qkv"]
        loaded_shards: dict[str, set[str]] = {}
        for checkpoint_name, loaded_weight in weights:
            name = checkpoint_name
            shard_id = None
            for projection in projections:
                marker = f".self_attn.{projection}."
                if marker in name:
                    name = name.replace(marker, ".self_attn.qkv.")
                    shard_id = projection
                    break
            if name not in params:
                raise KeyError(f"Unexpected LingBot model weight name: {checkpoint_name}")
            param = params[name]
            if name.startswith(("time_embedding.", "time_projection.", "head.head.")):
                # A later partial reload must still pass through native stage
                # precision after the first load promoted these parameters.
                loaded_weight = loaded_weight.to(dtype=self.patch_embedding.weight.dtype)
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            if shard_id is None:
                weight_loader(param, loaded_weight)
            else:
                if weight_loader is default_weight_loader:
                    raise RuntimeError(f"Fused LingBot QKV parameter {name} has no stacked weight loader.")
                weight_loader(param, loaded_weight, shard_id)
                shards = loaded_shards.setdefault(name, set())
                shards.add(shard_id)
                if len(shards) == len(projections):
                    loaded.add(name)
            loaded.add(checkpoint_name)
        # Match the native FP32 autocast islands without repeatedly materializing
        # the large time-projection weight on every probe. Loading first retains
        # exactly the checkpoint values selected by the stage's BF16 contract.
        self.time_embedding.float()
        self.time_projection.float()
        self.head.head.float()
        return loaded
