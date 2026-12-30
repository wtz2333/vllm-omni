# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from ctypes import c_float
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, runtime_checkable

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.experimental.ar_diffusion.streaming_decode import StreamingDecodeState

ARDIFFUSION_SESSION_STATE_FORMAT_VERSION = 1
SessionCheckpointMode = Literal["warm", "hybrid", "cold"]


def constant_window_replay_indices(
    total_chunks: int,
    *,
    block_frames: int,
    sink_frames: int,
    window_frames: int,
    tokens_per_frame: int,
    block_size: int,
) -> tuple[int, ...]:
    """Keep the sink and recent tail, rounding the skipped interval down to whole KV pages."""
    if min(total_chunks, block_frames, tokens_per_frame, block_size) <= 0 or not 0 <= sink_frames < window_frames:
        raise ValueError("Invalid constant-window replay geometry")
    sink = -(-sink_frames // block_frames)
    recent = -(-(window_frames - sink_frames) // block_frames)
    alignment = block_size // math.gcd(block_size, block_frames * tokens_per_frame)
    skipped = max(0, total_chunks - sink - recent) // alignment * alignment
    return tuple(range(min(total_chunks, sink))) + tuple(range(sink + skipped, total_chunks))


@dataclass(frozen=True)
class ShardingMetadata:
    sp_size: int = 1
    sp_rank: int = 0
    tp_size: int = 1
    tp_rank: int = 0
    vae_spatial_sharding: bool = False
    vae_shard_axis: str | None = None

    def validate_compatible(self, other: ShardingMetadata) -> None:
        if self != other:
            raise ValueError(f"AR-Diffusion sharding mismatch: expected {self}, got {other}")


def _aten_sdpa_with_lse(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (query, key, value))
    if q.shape[-1] <= 256 and q.shape[-1] == v.shape[-1]:
        try:
            return torch.ops.aten._scaled_dot_product_flash_attention(
                q, k, v, dropout_p=0.0, is_causal=False, return_debug_mask=False, scale=scale
            )[:2]
        except torch.OutOfMemoryError:
            raise
        except (NotImplementedError, RuntimeError):
            pass
    return torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=False, scale=scale
    )[:2]


def supports_flash_lse(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Check the shared FlashAttention requirements for dense KV and paged pools."""
    head_size = query.shape[-1]
    if not (
        query.is_cuda
        and torch.version.hip is None
        and query.dtype in (torch.float16, torch.bfloat16)
        and query.dtype == key.dtype == value.dtype
        and head_size == key.shape[-1] == value.shape[-1]
        and head_size <= 256
        and head_size % 8 == 0
    ):
        return False
    from vllm_omni.diffusion.attention.backends.utils.fa import _vllm_flash_attn_varlen

    return _vllm_flash_attn_varlen() is not None


def _fused_sdpa_with_lse(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if supports_flash_lse(query, key, value):
        from vllm_omni.diffusion.attention.backends.utils import fa
        from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import _resolve_fa_version

        version = _resolve_fa_version(query.shape[-1])
        try:
            output, lse = fa.vllm_flash_attn_dense_with_lse(query, key, value, softmax_scale=scale, fa_version=version)
        except torch.OutOfMemoryError:
            raise
        except (NotImplementedError, RuntimeError):
            pass
        else:
            return output, lse.float()

    output, lse = _aten_sdpa_with_lse(query, key, value, scale)
    return output.transpose(1, 2), lse[:, :, : query.shape[1]].float()


def sdpa_with_lse(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unmasked SDPA in [B, S, H, D] or [S, H, D] layout.

    Output uses the query layout and dtype. The float32 logsumexp is [B, H, Q]
    for batched inputs and [Q, H] for unbatched inputs.
    """
    if (
        query.ndim not in (3, 4)
        or query.ndim != key.ndim
        or key.ndim != value.ndim
        or query.shape[:-3] != key.shape[:-3]
        or query.shape[-2:] != key.shape[-2:]
        or key.shape[:-1] != value.shape[:-1]
    ):
        raise ValueError("SDPA requires matching batch and head dimensions and equal key/value sequence lengths")
    unbatched = query.ndim == 3
    if unbatched:
        query, key, value = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
    batch, query_len, heads, head_size = query.shape
    scale = head_size**-0.5 if softmax_scale is None else softmax_scale
    if (
        query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and query.numel()
        and key.numel()
        and value.numel()
    ):
        output, lse = _fused_sdpa_with_lse(query, key.to(query.dtype), value.to(query.dtype), scale)
    else:
        output = query.new_empty((batch, query_len, heads, value.shape[-1]))
        lse = query.new_empty((batch, heads, query_len), dtype=torch.float32)
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        q = query.transpose(1, 2).to(dtype)
        k = key.permute(0, 2, 3, 1).to(dtype)
        v = value.transpose(1, 2).to(dtype)
        key_len = key.shape[1]
        query_block = max(1, (1 << 23) // max(1, batch * heads * key_len))
        for start in range(0, query_len, query_block):
            stop = start + query_block
            scores = (q[:, :, start:stop] @ k) * scale
            lse[:, :, start:stop] = scores.logsumexp(dim=-1)
            output[:, start:stop] = (scores.softmax(dim=-1) @ v).transpose(1, 2)
    if unbatched:
        return output[0], lse[0].transpose(0, 1)
    return output, lse


def validate_attention_weight(beta: float) -> float:
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"Attention weight beta must be finite and non-negative, got {beta!r}")
    return float(beta)


ShareCallback = Callable[[dict[str, Any]], None]


def _validate_share_cap(cap: float | None, temperature: float) -> None:
    if cap is not None and (isinstance(cap, bool) or not 0.0 < cap < 1.0):
        raise ValueError("max_donor_share must lie strictly between zero and one")
    temperature_fp32 = c_float(temperature).value
    if isinstance(temperature, bool) or not math.isfinite(temperature_fp32) or temperature_fp32 <= 0.0:
        raise ValueError("share_cap_temperature must be finite and positive in float32")


def _cap_logit(cap: float) -> float:
    return math.log(cap) - math.log1p(-cap)


@torch.no_grad()
def _report_shares(
    callback: ShareCallback,
    share: torch.Tensor,
    native: torch.Tensor,
    donor: torch.Tensor,
    ln: torch.Tensor,
    ld: torch.Tensor,
    cap: float | None,
) -> None:
    if not share.numel():
        return
    bare = torch.sigmoid(ld.masked_fill(ln.isneginf(), 0) - ln.masked_fill(ln.isneginf(), 0))
    bare = torch.where(ln.isneginf(), (~ld.isneginf()).float(), bare)
    quantiles = share.quantile(share.new_tensor([0.5, 0.9, 0.99, 1.0])).tolist()
    change = torch.linalg.vector_norm(donor.float() - native.float(), dim=-1)
    callback(
        dict(
            query_head_count=share.numel(),
            empty_native_count=int((ln.isneginf() & ~ld.isneginf()).sum()),
            both_empty_count=int((ln.isneginf() & ld.isneginf()).sum()),
            share_a_quantiles=dict(zip(("p50", "p90", "p99", "max"), quantiles, strict=True)),
            share_a_mean=float(share.mean()),
            share_a_above_cap_rate=None if cap is None else float((share > cap).float().mean()),
            share_a_above_050_rate=float((share > 0.5).float().mean()),
            uncapped_share_a_above_cap_rate=None if cap is None else float((bare > cap).float().mean()),
            uncapped_share_a_above_050_rate=float((bare > 0.5).float().mean()),
            mean_update_norm_a_diff=float(torch.where(share == 0, 0.0, share * change).mean()),
        )
    )


def merge_lse_components(
    components: Sequence[tuple[torch.Tensor, torch.Tensor, float]],
    *,
    max_donor_share: float | None = None,
    share_cap_temperature: float = 0.5,
    share_callback: ShareCallback | None = None,
) -> torch.Tensor:
    """Merge partial SDPA outputs using their logsumexp and softmax mass multipliers."""
    if not components:
        raise ValueError("At least one attention component is required")
    _validate_share_cap(max_donor_share, share_cap_temperature)
    reference = components[0][0]
    if len(components) >= 2 and (max_donor_share is not None or share_callback is not None):
        donors = [(o, lse, validate_attention_weight(w)) for o, lse, w in components[1:] if w != 0]
        weight = validate_attention_weight(components[0][2])
        if not donors:
            return reference if weight > 0 else torch.zeros_like(reference)
        ln = components[0][1].float() + (math.log(weight) if weight else -math.inf)
        if len(donors) == 1:
            donor, donor_lse, beta = donors[0]
            ld = donor_lse.float() + math.log(beta)
        else:
            donor = merge_lse_components([(o.float(), lse, w) for o, lse, w in donors])
            ld = torch.logsumexp(torch.stack([lse.float() + math.log(w) for _, lse, w in donors]), 0)
        if max_donor_share is None:
            result = merge_lse_components(components)
            maximum = torch.maximum(ln, ld)
            maximum = maximum.masked_fill(maximum.isneginf(), 0.0)
            en, ed = (ln - maximum).exp(), (ld - maximum).exp()
            total = en + ed
            share = ed / total.masked_fill(total == 0, 1)
        else:
            cap = _cap_logit(max_donor_share)
            delta = ld - ln.masked_fill(ln.isneginf(), 0.0)
            tail = torch.log1p(torch.exp(-torch.abs(cap - delta) / share_cap_temperature))
            share = torch.sigmoid(delta.clamp_max(cap) - share_cap_temperature * tail).clamp_max(max_donor_share)
            share = torch.where(ln.isneginf(), (~ld.isneginf()).float(), share)
        if reference.ndim == 4:
            share = share.transpose(-1, -2)
        if share_callback is not None:
            _report_shares(share_callback, share, reference, donor, ln, ld, max_donor_share)
        if max_donor_share is None:
            return result
        a = share.unsqueeze(-1)
        empty_native = ln.isneginf()
        if reference.ndim == 4:
            empty_native = empty_native.transpose(-1, -2)
        left = torch.where(empty_native.unsqueeze(-1), 0.0, reference.float())
        right = torch.where(a == 0, 0.0, donor.float())
        return ((1.0 - a) * left + a * right).to(reference.dtype)

    outputs: list[torch.Tensor] = []
    log_masses: list[torch.Tensor] = []
    for output, lse, weight in components:
        weight = validate_attention_weight(weight)
        if weight > 0.0:
            outputs.append(output)
            log_masses.append(lse.float() + math.log(weight))
    if not log_masses:
        return torch.zeros_like(reference)

    log_mass = torch.stack(log_masses)
    maximum = log_mass.amax(dim=0)
    maximum = maximum.masked_fill(maximum == -torch.inf, 0.0)
    weights = (log_mass - maximum).exp()
    total = weights.sum(dim=0)
    weights = weights / total.masked_fill(total == 0, 1)
    if reference.ndim == 4:
        weights = weights.transpose(-1, -2)
    merged = torch.zeros_like(reference, dtype=torch.float32)
    for weight_rows, output in zip(weights.unbind(), outputs, strict=True):
        merged.addcmul_(weight_rows.unsqueeze(-1), output.float())
    return merged.to(reference.dtype)


if HAS_TRITON:

    @triton.jit
    def _merge_row_offsets(row, seq_len, heads, output_stride, lse_stride):
        b = row // (seq_len * heads)
        s = (row // heads) % seq_len
        h = row % heads
        output_offset = b * output_stride[0] + s * output_stride[1] + h * output_stride[2]
        lse_offset = b * lse_stride[0] + h * lse_stride[1] + s * lse_stride[2]
        return output_offset, lse_offset

    @triton.jit
    def _merge_lse_kernel(
        native,
        native_lse,
        donor,
        donor_lse,
        out,
        log_beta,
        share_out,
        cap,
        cap_logit,
        temperature,
        native_stride,
        native_lse_stride,
        donor_stride,
        donor_lse_stride,
        seq_len,
        heads: tl.constexpr,
        dim: tl.constexpr,
        block_d: tl.constexpr,
        capped: tl.constexpr,
        report: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        n_offset, ln_offset = _merge_row_offsets(row, seq_len, heads, native_stride, native_lse_stride)
        d_offset, ld_offset = _merge_row_offsets(row, seq_len, heads, donor_stride, donor_lse_stride)
        ln_n = tl.load(native_lse + ln_offset).to(tl.float32)
        ln_d = tl.load(donor_lse + ld_offset).to(tl.float32) + log_beta
        if capped:
            delta = ln_d - tl.where(ln_n == -float("inf"), 0.0, ln_n)
            x = tl.exp(-tl.abs(cap_logit - delta) / temperature)
            tail = tl.where(x < 1e-4, x, tl.log(1.0 + x))
            logit = tl.minimum(delta, cap_logit) - temperature * tail
            exp_abs = tl.exp(-tl.abs(logit))
            share = tl.minimum(tl.where(logit < 0.0, exp_abs, 1.0) / (1.0 + exp_abs), cap)
            share = tl.where(ln_n == -float("inf"), 1.0, share)
            share = tl.where(ln_d == -float("inf"), 0.0, share)
            native_share = tl.where(ln_n == -float("inf"), 0.0, 1.0 - share)
        else:
            maximum = tl.maximum(ln_n, ln_d)
            maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
            en = tl.exp(ln_n - maximum)
            ed = tl.exp(ln_d - maximum)
            total = en + ed
            inv = 1.0 / tl.where(total == 0.0, 1.0, total)
            share = ed * inv
            native_share = en * inv
        if report:
            tl.store(share_out + row, share)

        d = tl.arange(0, block_d)
        n = tl.load(native + n_offset + d * native_stride[3], d < dim, other=0)
        v = tl.load(donor + d_offset + d * donor_stride[3], d < dim, other=0)
        if capped:
            n = tl.where(ln_n == -float("inf"), 0.0, n.to(tl.float32))
            v = tl.where(ln_d == -float("inf"), 0.0, v.to(tl.float32))
        merged = native_share * n.to(tl.float32) + share * v.to(tl.float32)
        tl.store(out + row * dim + d, merged, d < dim)


def merge_lse_attention(
    o_native: torch.Tensor,
    lse_native: torch.Tensor,
    o_donor: torch.Tensor,
    lse_donor: torch.Tensor,
    beta: float,
    *,
    max_donor_share: float | None = None,
    share_cap_temperature: float = 0.5,
    share_callback: ShareCallback | None = None,
) -> torch.Tensor:
    """Merge disjoint attention contexts with a positive multiplier on donor softmax mass."""
    _validate_share_cap(max_donor_share, share_cap_temperature)
    if beta == 0.0:
        return o_native
    if (
        HAS_TRITON
        and o_native.is_cuda
        and torch.version.hip is None
        and o_native.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and o_native.dtype == o_donor.dtype
        and o_native.device == o_donor.device == lse_native.device == lse_donor.device
        and o_native.ndim in (3, 4)
        and o_native.numel()
        and o_native.shape == o_donor.shape
        and lse_native.dtype == lse_donor.dtype == torch.float32
        and lse_native.shape == lse_donor.shape
    ):
        seq_len, heads, dim = o_native.shape[-3:]
        unbatched = o_native.ndim == 3
        lse_shape = (seq_len, heads) if unbatched else (o_native.shape[0], heads, seq_len)
        if lse_native.shape == lse_shape:
            log_beta = math.log(validate_attention_weight(beta))
            if unbatched:
                o_native, o_donor = o_native.unsqueeze(0), o_donor.unsqueeze(0)
                lse_native, lse_donor = lse_native.T.unsqueeze(0), lse_donor.T.unsqueeze(0)
            out = torch.empty_like(o_native, memory_format=torch.contiguous_format)
            shares = out.new_empty(out.shape[:-1], dtype=torch.float32) if share_callback is not None else None
            _merge_lse_kernel[(out.numel() // dim,)](
                o_native,
                lse_native,
                o_donor,
                lse_donor,
                out,
                log_beta,
                shares,
                max_donor_share or 0.0,
                _cap_logit(max_donor_share) if max_donor_share is not None else 0.0,
                float(share_cap_temperature),
                o_native.stride(),
                lse_native.stride(),
                o_donor.stride(),
                lse_donor.stride(),
                seq_len,
                heads,
                dim,
                triton.next_power_of_2(dim),
                max_donor_share is not None,
                share_callback is not None,
                num_warps=1,
            )
            if share_callback is not None and shares is not None:
                _report_shares(
                    share_callback, shares, o_native, o_donor, lse_native, lse_donor + log_beta, max_donor_share
                )
            return out[0] if unbatched else out
    return merge_lse_components(
        ((o_native, lse_native, 1.0), (o_donor, lse_donor, beta)),
        max_donor_share=max_donor_share,
        share_cap_temperature=share_cap_temperature,
        share_callback=share_callback,
    )


def attention_with_donor(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    donor: tuple[torch.Tensor, torch.Tensor],
    beta: float,
    softmax_scale: float | None = None,
    *,
    max_donor_share: float | None = None,
    share_cap_temperature: float = 0.5,
) -> torch.Tensor:
    native = sdpa_with_lse(query, key.to(query.dtype), value.to(query.dtype), softmax_scale)
    return merge_donor_attention(
        query,
        native,
        donor,
        beta,
        softmax_scale,
        max_donor_share=max_donor_share,
        share_cap_temperature=share_cap_temperature,
    )


_DONOR_MERGE_HANDLER: ContextVar[Callable[..., torch.Tensor] | None] = ContextVar(
    "ar_diffusion_donor_merge_handler", default=None
)


@contextmanager
def donor_merge_context(handler: Callable[..., torch.Tensor] | None) -> Iterator[None]:
    """Bind a task- and thread-local donor attention merge handler."""
    token = _DONOR_MERGE_HANDLER.set(handler)
    try:
        yield
    finally:
        _DONOR_MERGE_HANDLER.reset(token)


def _raw_merge_donor_attention(
    query: torch.Tensor,
    native: tuple[torch.Tensor, torch.Tensor],
    donor: tuple[torch.Tensor, torch.Tensor],
    beta: float,
    softmax_scale: float | None = None,
    *,
    max_donor_share: float | None = None,
    share_cap_temperature: float = 0.5,
    share_callback: ShareCallback | None = None,
) -> torch.Tensor:
    donor_key, donor_value = (tensor.to(query) for tensor in donor)
    donor_output, donor_lse = sdpa_with_lse(query, donor_key, donor_value, softmax_scale)
    return merge_lse_attention(
        *native,
        donor_output,
        donor_lse,
        beta,
        max_donor_share=max_donor_share,
        share_cap_temperature=share_cap_temperature,
        share_callback=share_callback,
    )


def merge_donor_attention(
    query: torch.Tensor,
    native: tuple[torch.Tensor, torch.Tensor],
    donor: tuple[torch.Tensor, torch.Tensor],
    beta: float,
    softmax_scale: float | None = None,
    *,
    max_donor_share: float | None = None,
    share_cap_temperature: float = 0.5,
    share_callback: ShareCallback | None = None,
    merge_handler: Callable[..., torch.Tensor] | None = None,
) -> torch.Tensor:
    """Combine the native (output, LSE) pair with attention over the donor snapshot."""
    handler = merge_handler if merge_handler is not None else _DONOR_MERGE_HANDLER.get()
    if handler is not None:
        return handler(
            _raw_merge_donor_attention,
            query,
            native,
            donor,
            beta,
            softmax_scale,
            max_donor_share=max_donor_share,
            share_cap_temperature=share_cap_temperature,
            share_callback=share_callback,
        )
    return _raw_merge_donor_attention(
        query,
        native,
        donor,
        beta,
        softmax_scale,
        max_donor_share=max_donor_share,
        share_cap_temperature=share_cap_temperature,
        share_callback=share_callback,
    )


@dataclass(frozen=True)
class BlockKVSnapshot:
    """Post-RoPE rank-local K/V in [B, S, H, D] layout, one pair per layer."""

    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    start_frame: int
    num_frames: int
    tokens_per_frame: int
    sharding: ShardingMetadata
    dtype: torch.dtype
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate_layers(self) -> None:
        if not isinstance(self.layers, tuple) or not self.layers:
            raise ValueError("A donor K/V snapshot requires nonempty layers")
        for index, pair in enumerate(self.layers):
            if not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(t, torch.Tensor) for t in pair):
                raise ValueError(f"Invalid donor K/V pair at layer {index}")
            key, value = pair
            if (
                key.ndim != 4
                or not key.numel()
                or key.shape != value.shape
                or key.shape != self.layers[0][0].shape
                or key.device != value.device
                or key.dtype != value.dtype
                or key.dtype != self.dtype
                or not key.is_floating_point()
            ):
                raise ValueError(f"Invalid donor K/V tensors at layer {index}")


@dataclass(frozen=True)
class WindowKVSnapshot:
    """Resident [tokens, local_heads, head_size] rows, in logical page order."""

    branch: str
    num_layers: int
    local_heads: int
    head_size: int
    dtype: torch.dtype
    chunk_size: int
    num_computed_tokens: int
    completed_chunks: int
    compacted_tokens: int
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    sharding: ShardingMetadata
    committed_tokens: int | None = None
    block_size: int | None = None
    resident_block_indices: tuple[int, ...] | None = None
    window_policy: tuple[int, int, bool] | None = None


@dataclass(frozen=True)
class BlockPlannedEvent:
    session_id: str
    chunk_index: int
    start_frame: int
    num_frames: int
    latents: torch.Tensor
    pose: Any
    camera_actions: Any
    commit_epoch: int
    kv_state: Any


@dataclass(frozen=True)
class BlockExecutionDirective:
    donor_kv: BlockKVSnapshot | None = None
    overlay_steps: frozenset[int] | None = None
    step_attention_weights: Mapping[int, float] | None = None
    latents_override: torch.Tensor | None = None
    max_donor_share: float | None = None
    share_cap_temperature: float = 0.5
    active_layers: frozenset[int] | None = None

    def __post_init__(self) -> None:
        _validate_share_cap(self.max_donor_share, self.share_cap_temperature)
        if self.active_layers is not None and not isinstance(self.donor_kv, BlockKVSnapshot):
            raise ValueError("active_layers requires a donor K/V snapshot")
        if isinstance(self.donor_kv, BlockKVSnapshot) and (self.active_layers is not None or self.donor_kv.layers):
            self.donor_kv.validate_layers()
        if self.active_layers is not None and (
            not isinstance(self.active_layers, frozenset)
            or not self.active_layers
            or any(type(i) is not int or i < 0 for i in self.active_layers)
            or (self.donor_kv is not None and max(self.active_layers) >= len(self.donor_kv.layers))
        ):
            raise ValueError("active_layers must be a nonempty frozenset of donor layer indices")

    def weight_for_step(self, step: int) -> float | None:
        if self.donor_kv is None or (self.overlay_steps is not None and step not in self.overlay_steps):
            return None
        if self.step_attention_weights is not None:
            if step in self.step_attention_weights:
                return validate_attention_weight(self.step_attention_weights[step]) or None
            if self.overlay_steps is None:
                return None
        return 1.0


@dataclass(frozen=True)
class BlockDenoiseStepEvent:
    session_id: str
    chunk_index: int
    start_frame: int
    step: int
    total_steps: int
    sigma: float
    latents: torch.Tensor
    donor_active: bool
    donor_weight: float | None
    pred: torch.Tensor | None = None


@dataclass(frozen=True)
class BlockCleanCommitEvent:
    session_id: str
    chunk_index: int
    start_frame: int
    num_frames: int
    clean_latents: torch.Tensor
    pose: Any
    camera_actions: Any
    commit_epoch: int
    kv_state: Any


@runtime_checkable
class ARDiffusionSessionHook(Protocol):
    """Callbacks borrow tensors for the duration of the call. Return a directive to alter a block."""

    def on_block_planned(self, event: BlockPlannedEvent) -> BlockExecutionDirective | None:
        return None

    def on_denoise_step_begin(self, event: BlockDenoiseStepEvent) -> None:
        return None

    def on_denoise_step_end(self, event: BlockDenoiseStepEvent) -> None:
        return None

    def on_clean_commit(self, event: BlockCleanCommitEvent) -> None:
        return None


class BlockHookContext:
    """Carry the plan and its directive across the probes of one hooked block."""

    def __init__(self, hook: ARDiffusionSessionHook, event: BlockPlannedEvent) -> None:
        self.hook = hook
        directive = hook.on_block_planned(event)
        if directive is not None and not isinstance(directive, BlockExecutionDirective):
            raise TypeError("on_block_planned must return BlockExecutionDirective or None")
        if directive is not None and directive.donor_kv is not None:
            if not isinstance(directive.donor_kv, BlockKVSnapshot) or not directive.donor_kv.layers:
                raise ValueError("Donor execution requires a K/V snapshot with nonempty layers")
        self.directive = directive
        override = None if directive is None else directive.latents_override
        if override is not None and (
            not isinstance(override, torch.Tensor)
            or (override.shape, override.dtype, override.device)
            != (event.latents.shape, event.latents.dtype, event.latents.device)
        ):
            raise ValueError("Latents override must match the planned latents in shape, dtype and device")
        self.plan = replace(event, latents=event.latents if override is None else override, kv_state=None)

    def begin_step(
        self, step: int, total_steps: int, sigma: float, latents: torch.Tensor, *, enforce_eager: bool
    ) -> BlockDenoiseStepEvent:
        weight = None if self.directive is None else self.directive.weight_for_step(step)
        if weight is not None and not enforce_eager:
            raise ValueError("AR-Diffusion donor attention requires eager execution")
        event = BlockDenoiseStepEvent(
            self.plan.session_id,
            self.plan.chunk_index,
            self.plan.start_frame,
            step,
            total_steps,
            sigma,
            latents,
            weight is not None,
            weight,
        )
        self.hook.on_denoise_step_begin(event)
        return event

    def end_step(self, event: BlockDenoiseStepEvent, pred: torch.Tensor) -> None:
        self.hook.on_denoise_step_end(replace(event, pred=pred))

    def clean_commit(self, clean_latents: torch.Tensor, *, kv_state: Any) -> None:
        plan = self.plan
        self.hook.on_clean_commit(
            BlockCleanCommitEvent(
                plan.session_id,
                plan.chunk_index,
                plan.start_frame,
                plan.num_frames,
                clean_latents,
                plan.pose,
                plan.camera_actions,
                plan.commit_epoch + 1,
                kv_state,
            )
        )


@dataclass(frozen=True)
class StreamingDecodeStateSnapshot:
    frames_decoded: int
    chunks_decoded: int
    feat_map: tuple[torch.Tensor | str | None, ...]
    sharding: ShardingMetadata

    @classmethod
    def capture(
        cls, state: StreamingDecodeState, sharding: ShardingMetadata, device: torch.device | str | None
    ) -> StreamingDecodeStateSnapshot:
        return cls(
            state.frames_decoded,
            state.chunks_decoded,
            tuple(copy_tensor(entry, device) if isinstance(entry, torch.Tensor) else entry for entry in state.feat_map),
            sharding,
        )

    def restore(self, session_id: str, device: torch.device | str) -> StreamingDecodeState:
        return StreamingDecodeState(
            session_id=session_id,
            feat_map=[
                copy_tensor(entry, device) if isinstance(entry, torch.Tensor) else entry for entry in self.feat_map
            ],
            frames_decoded=self.frames_decoded,
            chunks_decoded=self.chunks_decoded,
        )


@dataclass(frozen=True)
class CanonicalBlockInputs:
    """Original clean-forward conditioning for replaying one cold block."""

    prompt_embeds: torch.Tensor
    condition: torch.Tensor | None = None
    camera: torch.Tensor | None = None
    action_condition: torch.Tensor | None = None

    def to(self, device: torch.device | str | None) -> CanonicalBlockInputs:
        return CanonicalBlockInputs(
            copy_tensor(self.prompt_embeds, device),
            copy_optional_tensor(self.condition, device),
            copy_optional_tensor(self.camera, device),
            copy_optional_tensor(self.action_condition, device),
        )


@dataclass(frozen=True)
class ARDiffusionSessionStateBlob:
    """A checkpoint at a completed, non-EOS block boundary.

    Warm and hybrid retain exact rank-local K/V. Cold replays canonical
    latents (concatenated along the frame axis) with the original conditioning
    in block order. The provider supplies this history when exporting.
    """

    model: str
    session_id: str
    chunk_index: int
    commit_epoch: int
    rng_state: torch.Tensor
    sharding: ShardingMetadata
    format_version: int = ARDIFFUSION_SESSION_STATE_FORMAT_VERSION
    mode: SessionCheckpointMode = "warm"
    window_kv: WindowKVSnapshot | None = None
    canonical_latents: torch.Tensor | None = None
    canonical_inputs: tuple[CanonicalBlockInputs, ...] = ()
    text_key: tuple[str, int, str] | None = None
    camera_tail: Any = None
    camera_pitch: float = 0.0
    encoder_cache: tuple[torch.Tensor | None, ...] | None = None
    condition_fixed_point: torch.Tensor | None = None
    decoder_state: StreamingDecodeStateSnapshot | None = None
    decoder_backend: str | None = None
    replay_chunk_indices: tuple[int, ...] | None = None
    canonical_latents_by_chunk: Mapping[int, torch.Tensor] | None = None
    canonical_inputs_by_chunk: Mapping[int, CanonicalBlockInputs] | None = None
    manifest_block_count: int | None = None
    initial_noise_rng_state: torch.Tensor | None = None
    initial_noise_shape: tuple[int, ...] | None = None
    committed_frames: int = 0

    def validate(self, model: str, sharding: ShardingMetadata, block_frames: int) -> None:
        if self.format_version != ARDIFFUSION_SESSION_STATE_FORMAT_VERSION or self.model != model:
            raise ValueError("Incompatible AR-Diffusion session checkpoint version or model")
        sharding.validate_compatible(self.sharding)
        if self.decoder_state is not None:
            sharding.validate_compatible(self.decoder_state.sharding)
        if self.chunk_index <= 0 or self.commit_epoch != self.chunk_index:
            raise ValueError("AR-Diffusion session checkpoint requires a completed block and matching commit epoch")
        if self.mode == "cold":
            if self.window_kv is not None:
                raise ValueError("Cold restore cannot include a resident KV window")
            latents = self.canonical_latents
            bounded = self.canonical_latents_by_chunk is not None or self.canonical_inputs_by_chunk is not None
            if self.replay_chunk_indices is not None:
                indices = self.replay_chunk_indices
                if (
                    not isinstance(indices, tuple)
                    or not indices
                    or any(type(i) is not int or not 0 <= i < self.chunk_index for i in indices)
                    or tuple(sorted(set(indices))) != indices
                    or indices[-1] != self.chunk_index - 1
                ):
                    raise ValueError("Invalid replay_chunk_indices for constant-window local restore")
            if bounded:
                if (
                    self.replay_chunk_indices is None
                    or self.canonical_latents_by_chunk is None
                    or self.canonical_inputs_by_chunk is None
                ):
                    raise ValueError(
                        "Bounded cold restore requires replay_chunk_indices, "
                        "canonical_latents_by_chunk, and canonical_inputs_by_chunk"
                    )
                if self.manifest_block_count is not None and self.manifest_block_count != self.chunk_index:
                    raise ValueError("Bounded cold restore manifest_block_count must match chunk_index")
                for idx in self.replay_chunk_indices:
                    if idx not in self.canonical_latents_by_chunk or idx not in self.canonical_inputs_by_chunk:
                        raise ValueError(f"Bounded cold restore missing working-set chunk {idx}")
                    block_latent = self.canonical_latents_by_chunk[idx]
                    if block_latent.ndim != 5 or block_latent.shape[2] != block_frames:
                        raise ValueError("Invalid bounded canonical latent block")
            elif (
                latents is None
                or latents.ndim != 5
                or latents.shape[2] != self.chunk_index * block_frames
                or len(self.canonical_inputs) != self.chunk_index
            ):
                raise ValueError("Cold restore requires canonical latents and conditioning for every committed block")
        elif self.mode not in ("warm", "hybrid") or self.window_kv is None:
            raise ValueError("Warm and hybrid restore require a resident KV window")
        if self.window_kv is not None:
            sharding.validate_compatible(self.window_kv.sharding)
            if self.window_kv.completed_chunks != self.chunk_index * block_frames:
                raise ValueError("Resident KV window does not match the checkpoint block position")


@dataclass(frozen=True)
class FoV21DumpSnapshot:
    """Complete rank-local dump for WorldKV/FoV21/Recent21 baseline restore.

    Strictly distinct from WindowKVSnapshot (paged constant-window cache).
    """

    baseline_name: str
    chunk_index: int
    commit_epoch: int
    next_frame: int
    evicted_chunks: int
    num_layers: int
    tokens_per_frame: int
    config: Mapping[str, Any]
    pose: torch.Tensor | None
    active_history: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    bank_chunks: tuple[dict[str, Any], ...]
    selector_state: Mapping[str, Any]
    rng_state: torch.Tensor
    sharding: ShardingMetadata
    decoder_state: StreamingDecodeStateSnapshot | None = None

    def validate(self, chunk_index: int, block_frames: int, sharding: ShardingMetadata) -> None:
        sharding.validate_compatible(self.sharding)
        if self.decoder_state is not None:
            sharding.validate_compatible(self.decoder_state.sharding)
        if self.chunk_index <= 0 or self.commit_epoch != self.chunk_index or self.chunk_index != chunk_index:
            raise ValueError("FoV21-Dump cursor mismatch")
        if self.next_frame != self.chunk_index * block_frames:
            raise ValueError("FoV21-Dump next_frame does not match chunk cursor")
        if self.num_layers <= 0 or self.tokens_per_frame <= 0:
            raise ValueError("Invalid FoV21-Dump geometry")
        if len(self.active_history) != self.num_layers:
            raise ValueError("FoV21-Dump active_history layer count mismatch")
        for layer_idx, (key, value) in enumerate(self.active_history):
            if key.shape != value.shape or key.ndim != 4:
                raise ValueError(f"Invalid FoV21-Dump active KV shape at layer {layer_idx}")
        if self.pose is not None and self.pose.shape != (4, 4):
            raise ValueError("FoV21-Dump pose must be a 4x4 matrix")
        for chunk in self.bank_chunks:
            if len(chunk.get("layers", ())) != self.num_layers:
                raise ValueError("FoV21-Dump bank chunk layer count mismatch")
            if chunk.get("pose") is None or chunk["pose"].shape != (4, 4):
                raise ValueError("FoV21-Dump bank chunk requires a 4x4 pose")


def copy_tensor(tensor: torch.Tensor, device: torch.device | str | None) -> torch.Tensor:
    return tensor.detach().to(device=device, copy=True, memory_format=torch.contiguous_format)


def copy_optional_tensor(tensor: torch.Tensor | None, device: torch.device | str | None) -> torch.Tensor | None:
    return None if tensor is None else copy_tensor(tensor, device)
