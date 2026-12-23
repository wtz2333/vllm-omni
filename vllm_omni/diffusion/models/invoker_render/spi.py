# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import (
    ARDiffusionSegmentedKVState,
    ReadOverlaySpec,
    ScopedReadOverlay,
    SegmentHandle,
    SegmentSnapshot,
)
from vllm_omni.experimental.ar_diffusion.spi import validate_attention_weight

from .codec import DecodeState
from .schedule import Window
from .tae import TAEStreamState

SESSION_STATE_FORMAT_VERSION = 1


def latent_to_frame_index(latent_index: int) -> int:
    if latent_index < 0:
        raise ValueError(f"Latent index must be non-negative, got {latent_index}")
    clip, offset = divmod(latent_index, 5)
    return clip * 17 + (0 if offset == 0 else 1 + 4 * (offset - 1))


def validate_decode_cursor(decoder: DecodeState | DecodeStateSnapshot, delivered: int, committed_stop: int) -> None:
    """A pending unpaired latent belongs to the checkpoint, not to the displayed frame range."""
    if decoder.finished or decoder.position + int(decoder.pending is not None) != committed_stop:
        raise ValueError("Invoker decoder is not at the non-terminal commit boundary")
    if latent_to_frame_index(decoder.position) != delivered:
        raise ValueError("Invoker delivered frames disagree with the decoder cursor")


def _clone_tensor(tensor: torch.Tensor, device: torch.device | str | None) -> torch.Tensor:
    dst = tensor.device if device is None else torch.device(device)
    return tensor.detach().to(device=dst).clone().contiguous()


def _clone_optional_tensor(tensor: torch.Tensor | None, device: torch.device | str | None) -> torch.Tensor | None:
    return None if tensor is None else _clone_tensor(tensor, device)


@dataclass(frozen=True)
class ProxyPacketEncodedEvent:
    latent_start: int
    latent_stop: int
    proxy_latents: torch.Tensor
    eos: bool
    paired_packet: bool
    planned_windows: tuple[Window, ...]
    input_seq: int | None = None
    frame_start: int | None = None
    frame_count: int | None = None
    source_packet: object | None = None


@dataclass(frozen=True)
class SessionStartEvent:
    request_id: str | None
    external_req_id: str | None
    seed: int
    extra_args: Mapping[str, Any]
    image: Any
    pipeline: Any
    causal: Any
    cache: ARDiffusionSegmentedKVState | None
    pipeline_session: Any = None


@dataclass(frozen=True)
class ChunkDecodedEvent:
    window: Window
    delivered_frames: int
    chunk_frames: int
    eos: bool
    commit_epoch: int
    pipeline: Any
    pipeline_session: Any
    causal: Any
    cache: ARDiffusionSegmentedKVState | None
    pixel_output: bool = True


@dataclass(frozen=True)
class SessionEndEvent:
    request_id: str | None
    external_req_id: str | None
    delivered_frames: int
    finished: bool
    causal: Any
    cache: ARDiffusionSegmentedKVState | None


@dataclass(frozen=True)
class WindowPlannedEvent:
    window: Window
    latent_range: tuple[int, int]
    frame_range: tuple[int, int]
    cache: ARDiffusionSegmentedKVState
    handles: tuple[tuple[int | None, SegmentHandle], ...]
    tokens_per_frame: int
    rope_shift: float
    text_rows: int
    latents: torch.Tensor
    fused_proxy_prefill: bool
    session: Any = None


@dataclass(frozen=True)
class WindowExecutionDirective:
    read_overlay: ReadOverlaySpec | None = None
    overlay_steps: frozenset[int] | None = None
    latents_override: torch.Tensor | None = None
    overlay_step_weights: Mapping[int, float] | None = None

    def weight_for_step(self, step: int) -> float | None:
        if self.read_overlay is None or (self.overlay_steps is not None and step not in self.overlay_steps):
            return None
        if self.overlay_step_weights is not None:
            if step in self.overlay_step_weights:
                return validate_attention_weight(self.overlay_step_weights[step]) or None
            if self.overlay_steps is None:
                return None
        return 1.0


@dataclass(frozen=True)
class DenoiseStepEvent:
    window: Window
    step: int
    total_steps: int
    sigma: float
    cache: ARDiffusionSegmentedKVState
    latents: torch.Tensor
    overlay: ScopedReadOverlay | None = None
    velocity: torch.Tensor | None = None
    overlay_weight: float | None = None


@dataclass(frozen=True)
class CleanCommitEvent:
    window: Window
    latent_range: tuple[int, int]
    frame_range: tuple[int, int]
    committed_handles: tuple[tuple[int, SegmentHandle], ...]
    retained_handles: tuple[tuple[int | None, SegmentHandle], ...]
    clean_latents: torch.Tensor
    cache: ARDiffusionSegmentedKVState
    rope_shift: float
    planner_available: int
    planner_position: int
    commit_epoch: int
    kv_committed: bool


@dataclass(frozen=True)
class FrameStateSnapshot:
    proxy: torch.Tensor
    proxy_noise: torch.Tensor
    noise: torch.Tensor
    clean_noise: torch.Tensor
    clean: torch.Tensor | None = None


@dataclass(frozen=True)
class DecodeStateSnapshot:
    keys: tuple[torch.Tensor | None, ...]
    values: tuple[torch.Tensor | None, ...]
    position: int
    pending: torch.Tensor | None = None
    finished: bool = False


@dataclass(frozen=True)
class TAEStreamStateSnapshot:
    block_frames: int
    memory: tuple[torch.Tensor | None, ...]


@dataclass(frozen=True)
class SessionStateBlob:
    format_version: int
    seed: int
    ulysses: int
    fuse_proxy_prefill: bool
    recent_latents: int
    paired_windows: bool
    text_rows: int
    image_shape: tuple[int, ...]
    image_noise: torch.Tensor
    planner_available: int
    planner_position: int
    planner_next_stop: int
    planner_ended: bool
    rope_shift: float
    source_clip: int
    proxy_prefill_start: int | None
    commit_epoch: int
    last_window: Window
    handle_positions: tuple[int | None, ...]
    kv_segments: tuple[SegmentSnapshot, ...]
    frames: Mapping[int, FrameStateSnapshot]
    cpu_rng_state: torch.Tensor
    decoder_state: DecodeStateSnapshot | None = None
    tae_state: TAEStreamStateSnapshot | None = None
    delivered_frames: int | None = None
    queued_windows: tuple[Window, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    tp_world_size: int = 1
    tp_rank: int = 0
    decoder_tp: bool = False
    proxy_prefix: np.ndarray | None = None


def snapshot_decode_state(
    state: DecodeState,
    *,
    target_device: torch.device | str | None = "cpu",
) -> DecodeStateSnapshot:
    return DecodeStateSnapshot(
        keys=tuple(_clone_optional_tensor(tensor, target_device) for tensor in state.keys),
        values=tuple(_clone_optional_tensor(tensor, target_device) for tensor in state.values),
        position=int(state.position),
        pending=_clone_optional_tensor(state.pending, target_device),
        finished=bool(state.finished),
    )


def restore_decode_state(
    snapshot: DecodeStateSnapshot,
    *,
    target_device: torch.device | str | None = None,
) -> DecodeState:
    return DecodeState(
        keys=[_clone_optional_tensor(tensor, target_device) for tensor in snapshot.keys],
        values=[_clone_optional_tensor(tensor, target_device) for tensor in snapshot.values],
        position=int(snapshot.position),
        pending=_clone_optional_tensor(snapshot.pending, target_device),
        finished=bool(snapshot.finished),
    )


def snapshot_tae_state(
    state: TAEStreamState,
    *,
    target_device: torch.device | str | None = "cpu",
) -> TAEStreamStateSnapshot:
    return TAEStreamStateSnapshot(
        block_frames=int(state.block_frames),
        memory=tuple(_clone_optional_tensor(tensor, target_device) for tensor in state.memory),
    )


def restore_tae_state(
    snapshot: TAEStreamStateSnapshot,
    *,
    target_device: torch.device | str | None = None,
) -> TAEStreamState:
    return TAEStreamState(
        block_frames=int(snapshot.block_frames),
        memory=[_clone_optional_tensor(tensor, target_device) for tensor in snapshot.memory],
    )


@runtime_checkable
class SessionLifecycleHook(Protocol):
    def on_proxy_packet_encoded(self, event: ProxyPacketEncodedEvent) -> torch.Tensor | None:
        return None

    def on_window_planned(self, event: WindowPlannedEvent) -> WindowExecutionDirective | None:
        return None

    def on_denoise_step_begin(self, event: DenoiseStepEvent) -> None:
        return None

    def on_denoise_step_end(self, event: DenoiseStepEvent) -> torch.Tensor | None:
        return None

    def on_clean_commit(self, event: CleanCommitEvent) -> None:
        return None

    def on_chunk_decoded(self, event: ChunkDecodedEvent) -> None:
        return None

    def on_session_end(self, event: SessionEndEvent) -> None:
        return None


SessionLifecycleHookFactory = Callable[[SessionStartEvent], SessionLifecycleHook | None]
_LIFECYCLE_HOOK_FACTORY: SessionLifecycleHookFactory | None = None


def register_lifecycle_hook_factory(factory: SessionLifecycleHookFactory | None) -> None:
    global _LIFECYCLE_HOOK_FACTORY
    if factory is not None and not callable(factory):
        raise TypeError(f"Lifecycle hook factory must be callable or None, got {type(factory).__name__}")
    _LIFECYCLE_HOOK_FACTORY = factory


def get_lifecycle_hook_factory() -> SessionLifecycleHookFactory | None:
    return _LIFECYCLE_HOOK_FACTORY
