# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.diffusion.distributed.comm import all_to_all_5D
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import _axis_from_sqrt_area, _video_t_grid, _video_t_span
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_patchify_video_latent,
    minimax_h3_unpatchify_video_tokens,
)
from vllm_omni.diffusion.models.taomate_h3.attention import (
    _STREAM_CONTEXT,
    StreamContext,
    StreamMode,
    TaoMateH3StreamingAttention,
    stream_context,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import (
    ARDiffusionSegmentedKVState,
    ReadOverlaySpec,
    ScopedReadOverlay,
    SegmentHandle,
    SegmentSnapshot,
)
from vllm_omni.experimental.ar_diffusion.spi import merge_lse_components, sdpa_with_lse, validate_attention_weight

from .schedule import DEFAULT_RECENT_LATENTS, Window, WindowPlanner
from .spi import (
    SESSION_STATE_FORMAT_VERSION,
    CleanCommitEvent,
    DecodeStateSnapshot,
    DenoiseStepEvent,
    FrameStateSnapshot,
    ProxyPacketEncodedEvent,
    SessionLifecycleHook,
    SessionStateBlob,
    TAEStreamStateSnapshot,
    WindowExecutionDirective,
    WindowPlannedEvent,
    latent_to_frame_index,
)


@dataclass
class _CausalContext(StreamContext):
    read_history: bool = True
    proxy_tokens: int = 0
    overlay_weight: float | None = None


class InvokerRenderAttention(TaoMateH3StreamingAttention):
    def can_stage_kv_only(self) -> bool:
        context = _STREAM_CONTEXT.get()
        return (
            isinstance(context, _CausalContext)
            and context.mode is StreamMode.CLEAN_COMMIT
            and context.proxy_tokens == 0
            and context.media_span is not None
            and self.layer_name is not None
            and self.layer_index is not None
            and self.vdn is None
            and self.to_gate_compress is None
        )

    @torch.compiler.disable
    def stage_kv_only(self, x: torch.Tensor, *, rope_table: torch.Tensor | None) -> None:
        context = _STREAM_CONTEXT.get()
        if not isinstance(context, _CausalContext) or context.media_span is None or self.layer_index is None:
            raise RuntimeError("Invalid Invoker-Render KV staging context")
        if rope_table is None:
            raise ValueError("Invoker-Render streaming attention requires the phase RoPE table")
        _, k, v, _, _ = self._project_qkv(x, rope_table)
        if self.ulysses_world_size > 1:
            stacked = all_to_all_5D(
                torch.stack((k, v), dim=1).unsqueeze(0),
                scatter_idx=3,
                gather_idx=1,
                group=self.ulysses_group,
            )
            k, v = stacked[0].unbind(1)
        if k.shape[0] != context.seq_len:
            raise RuntimeError("Invalid Invoker-Render packed attention context")
        _, used = context.media_span
        context.cache.assemble(self.layer_index, k[used:used], v[used:used], k[:used], v[:used])
        context.cache.stage(self.layer_index)

    @torch.compiler.disable
    def _streaming_attention(self, q, k, v, context: _CausalContext):
        if q.shape[0] != context.seq_len or context.media_span is None or self.layer_index is None:
            raise RuntimeError("Invalid Invoker-Render packed attention context")
        _, used = context.media_span
        proxy_tokens = context.proxy_tokens
        staged_tokens = proxy_tokens or used
        keys, values = context.cache.assemble(
            self.layer_index, k[staged_tokens:used], v[staged_tokens:used], k[:staged_tokens], v[:staged_tokens]
        )
        if not context.read_history:
            keys, values = keys[-used:], values[-used:]
        elif context.overlay_weight is not None and context.overlay_weight > 0.0:
            beta = context.overlay_weight
            overlay = context.cache.active_read_overlay
            spans = () if overlay is None else overlay.replaced_row_spans + overlay.appended_row_spans
            # Unit weights use the unweighted overlay attention call.
            if spans and beta != 1.0:
                if proxy_tokens or context.mode is StreamMode.CLEAN_COMMIT:
                    raise RuntimeError("Weighted overlays require a denoise probe without a fused proxy commit")
                assert overlay is not None
                donor_rows = [slice(start, stop) for start, stop in spans]
                native_rows = [slice(0, spans[0][0])]
                native_rows.extend(slice(left[1], right[0]) for left, right in zip(spans, spans[1:]))
                native_rows.append(slice(spans[-1][1], None))
                components = [
                    (torch.cat([keys[span] for span in rows]), torch.cat([values[span] for span in rows]), weight)
                    for rows, weight in ((native_rows, 1.0), (donor_rows, beta))
                ]
                if beta < 1.0:
                    original = overlay.replaced_native_kv(self.layer_index)
                    if original is not None:
                        components.append((*original, 1.0 - beta))
                scale = self.attention.softmax_scale
                merged = merge_lse_components(
                    [(*sdpa_with_lse(q[:used], key, value, scale), weight) for key, value, weight in components]
                )
                return merged if used == q.shape[0] else torch.cat((merged, torch.zeros_like(q[used:])))
        metadata = self.attention._with_kv_cache_dtype(None)
        if proxy_tokens == 0 and used == q.shape[0]:
            output = self.attention._run_local_attention(q[None], keys[None], values[None], metadata)[0]
        else:
            output = torch.zeros_like(q)
            if proxy_tokens:
                proxy_key_end = keys.shape[0] - (used - proxy_tokens)
                output[:proxy_tokens] = self.attention._run_local_attention(
                    q[None, :proxy_tokens], keys[None, :proxy_key_end], values[None, :proxy_key_end], metadata
                )[0]
            output[proxy_tokens:used] = self.attention._run_local_attention(
                q[None, proxy_tokens:used], keys[None], values[None], metadata
            )[0]
        if context.mode is StreamMode.CLEAN_COMMIT:
            context.cache.stage(self.layer_index)
        return output


def generator(device: torch.device | str, *parts: int | str) -> torch.Generator:
    digest = hashlib.sha256("_".join(str(part) for part in parts).encode()).hexdigest()
    return torch.Generator(device=device).manual_seed(int(digest, 16) % (2**63))


def euler_step(
    state: torch.Tensor, velocity: torch.Tensor, sigma: torch.Tensor, next_sigma: torch.Tensor
) -> torch.Tensor:
    time = 1.0 - sigma.float()
    x0 = state.to(torch.bfloat16).float() + (1.0 - time) * velocity
    current = sigma.reshape((1,) * state.ndim)
    following = next_sigma.reshape((1,) * state.ndim)
    epsilon = (state - (1.0 - current) * x0) / current
    return ((1.0 - following) * x0 + following * epsilon).to(state.dtype)


@dataclass
class _Frame:
    proxy: torch.Tensor
    proxy_noise: torch.Tensor
    noise: torch.Tensor
    clean_noise: torch.Tensor
    clean: torch.Tensor | None = None


class CausalSession:
    def __init__(
        self,
        model: MiniMaxH3DiTModel,
        *,
        features: torch.Tensor,
        tags: torch.Tensor,
        image: torch.Tensor,
        seed: int,
        ulysses: int,
        fuse_proxy_prefill: bool = False,
        recent_latents: int = DEFAULT_RECENT_LATENTS,
        paired_windows: bool = False,
        lifecycle_hook: SessionLifecycleHook | None = None,
    ) -> None:
        self.model = model
        self.device = image.device
        self.features = features.to(self.device)
        self.tags = tags.to(self.device)
        self.image = image
        self.seed = seed
        self.ulysses = ulysses
        self.fuse_proxy_prefill = fuse_proxy_prefill
        self._proxy_prefill_start: int | None = None
        self.image_noise = torch.randn(image.shape, generator=generator("cpu", seed, "first_frame", "static")).to(
            self.device
        )
        sigmas = torch.arange(1, 0, -0.25, dtype=torch.float64, device=self.device)
        self.sigmas = torch.cat((12 * sigmas / (1 + 11 * sigmas), sigmas.new_zeros(1)))
        self._context_time = torch.tensor(0.999, dtype=torch.float32, device=self.device)
        height, width = image.shape[-2:]
        area = (height * width) ** 0.5
        self.spatial = torch.stack(
            torch.meshgrid(_axis_from_sqrt_area(height, 2, area), _axis_from_sqrt_area(width, 2, area), indexing="ij"),
            dim=-1,
        ).reshape(-1, 2)
        self.planner = WindowPlanner(recent_latents=recent_latents, paired_windows=paired_windows)
        self.frames: dict[int, _Frame] = {}
        self.handles: list[tuple[int | None, SegmentHandle]] = []
        self.shift = 0.0
        self.source_clip = 0
        self._rope_cache: tuple[tuple[object, ...], torch.Tensor, torch.Tensor] | None = None
        self._lifecycle_hook: SessionLifecycleHook | None = lifecycle_hook
        self._active_window: Window | None = None
        self._active_directive: WindowExecutionDirective | None = None
        self._active_overlay_steps: frozenset[int] = frozenset()
        self._active_overlay_ctx: ScopedReadOverlay | None = None
        self._committed_epoch = 0
        self._last_committed_window: Window | None = None
        self._last_committed_segments: tuple[tuple[int | None, SegmentHandle], ...] = ()

    @property
    def lifecycle_hook(self) -> SessionLifecycleHook | None:
        return self._lifecycle_hook

    def set_lifecycle_hook(self, hook: SessionLifecycleHook | None) -> None:
        if hook is None:
            self._release_window_overlay()
            self._active_directive = None
            self._active_overlay_steps = frozenset()
        self._lifecycle_hook = hook

    @property
    def committed_epoch(self) -> int:
        return self._committed_epoch

    @property
    def last_committed_window(self) -> Window | None:
        return self._last_committed_window

    def _release_window_overlay(self) -> None:
        ctx = self._active_overlay_ctx
        if ctx is not None:
            self._active_overlay_ctx = None
            ctx.__exit__(None, None, None)

    @property
    def sigmas(self) -> torch.Tensor:
        return self._sigmas

    @sigmas.setter
    def sigmas(self, value: torch.Tensor) -> None:
        self._sigmas = value
        self._sigmas_cpu = tuple(float(item) for item in value.tolist())

    def append(
        self,
        proxy: torch.Tensor,
        *,
        eos: bool,
        paired_packet: bool = False,
        input_seq: int | None = None,
        frame_start: int | None = None,
        frame_count: int | None = None,
        source_packet: object | None = None,
    ) -> tuple[Window, ...]:
        expected = 2 if eos or paired_packet else 5
        if proxy.shape != (self.image.shape[0], expected, *self.image.shape[-2:]):
            raise ValueError(f"Unexpected encoded proxy shape: {tuple(proxy.shape)}")
        start = self.planner.available
        hook = self._lifecycle_hook
        callback = None if hook is None else getattr(hook, "on_proxy_packet_encoded", None)
        if callback is not None:
            prev_planner = (start, self.planner.position, self.planner.next_stop, self.planner.ended)
        plans = self.planner.append(eos=eos, paired_packet=paired_packet)
        if callback is not None:
            try:
                override = callback(
                    ProxyPacketEncodedEvent(
                        latent_start=start,
                        latent_stop=self.planner.available,
                        proxy_latents=proxy,
                        eos=eos,
                        paired_packet=paired_packet,
                        planned_windows=plans,
                        input_seq=input_seq,
                        frame_start=frame_start,
                        frame_count=frame_count,
                        source_packet=source_packet,
                    )
                )
                if override is not None:
                    if not isinstance(override, torch.Tensor):
                        raise TypeError(
                            f"on_proxy_packet_encoded override must be torch.Tensor, got {type(override).__name__}"
                        )
                    if (override.shape, override.dtype, override.device) != (proxy.shape, proxy.dtype, proxy.device):
                        raise ValueError("on_proxy_packet_encoded override must match proxy shape, dtype, and device")
                    proxy = override
            except BaseException:
                (
                    self.planner.available,
                    self.planner.position,
                    self.planner.next_stop,
                    self.planner.ended,
                ) = prev_planner
                raise
        if paired_packet:
            while proxy.shape[1]:
                clip, offset = divmod(start, 5)
                count = min(proxy.shape[1], 5 - offset)
                self._store_proxy(proxy[:, :count], start, clip=clip, offset=offset, noise_frames=5)
                proxy = proxy[:, count:]
                start += count
        else:
            self._store_proxy(proxy, start, clip=self.source_clip, offset=0, noise_frames=expected)
            self.source_clip += 1
        return plans

    def _store_proxy(self, proxy: torch.Tensor, start: int, *, clip: int, offset: int, noise_frames: int) -> None:
        shape = (proxy.shape[0], noise_frames, *proxy.shape[2:])
        proxy_noise = torch.randn(shape, generator=generator("cpu", self.seed, "proxy", clip)).to(self.device)
        rng = generator(self.device, self.seed, "cwm_rgb", 0, clip)
        noise = torch.randn(shape, device=self.device, generator=rng)
        clean_noise = torch.randn(shape, device=self.device, generator=rng)
        for index in range(proxy.shape[1]):
            row = slice(offset + index, offset + index + 1)
            self.frames[start + index] = _Frame(
                proxy[:, index : index + 1], proxy_noise[:, row], noise[:, row], clean_noise[:, row]
            )

    def prepare(self, cache: ARDiffusionSegmentedKVState, window: Window) -> torch.Tensor:
        if self._active_overlay_ctx is not None:
            self._release_window_overlay()
        self._active_directive = None
        self._active_overlay_steps = frozenset()
        if window.start:
            shift = window.rope_shift_blocks * _video_t_span(5)
            if not self.handles or shift != self.shift:
                self.shift = shift
                self._forward(cache, (0,), static=True, commit=True, prefix=True)
            if window.start == 9:
                self._forward(cache, tuple(range(window.recent_start, window.start)), commit=True)
            recent = [
                (index, handle) for index, handle in self.handles if index is None or index >= window.recent_start
            ]
            cache.retain([handle for _, handle in recent])
            self.handles = recent
            if not self.fuse_proxy_prefill:
                self._forward(cache, tuple(range(window.start, window.stop)), video=False, commit=True)
        latents = torch.cat([self.frames[index].noise for index in range(window.start, window.stop)], dim=1)
        self._active_window = window
        hook = self._lifecycle_hook
        if hook is None:
            return latents
        callback = getattr(hook, "on_window_planned", None)
        if callback is None:
            return latents
        directive = callback(
            WindowPlannedEvent(
                window=window,
                latent_range=(window.start, window.stop),
                frame_range=(latent_to_frame_index(window.start), latent_to_frame_index(window.stop)),
                cache=cache,
                handles=tuple(self.handles),
                tokens_per_frame=int(self.spatial.shape[0]),
                rope_shift=self.shift,
                text_rows=len(self.features),
                latents=latents,
                fused_proxy_prefill=self.fuse_proxy_prefill and window.start > 0,
                session=self,
            )
        )
        if directive is not None:
            if not isinstance(directive, WindowExecutionDirective):
                raise TypeError(
                    f"on_window_planned must return WindowExecutionDirective or None, got {type(directive).__name__}"
                )
            if directive.latents_override is not None:
                override = directive.latents_override
                if not isinstance(override, torch.Tensor):
                    raise TypeError("WindowExecutionDirective.latents_override must be a torch.Tensor")
                if (
                    tuple(override.shape) != tuple(latents.shape)
                    or override.dtype != latents.dtype
                    or override.device != latents.device
                ):
                    raise ValueError(
                        "WindowExecutionDirective.latents_override must match window latents shape, dtype, and device"
                    )
                latents = override
            if directive.read_overlay is not None:
                if not isinstance(directive.read_overlay, ReadOverlaySpec):
                    raise TypeError("WindowExecutionDirective.read_overlay must be a ReadOverlaySpec")
                num_steps = len(self._sigmas_cpu) - 1
                if directive.overlay_steps is None:
                    overlay_steps = frozenset(range(num_steps))
                else:
                    overlay_steps = frozenset(directive.overlay_steps)
                    if any(type(step) is not int or not 0 <= step < num_steps for step in overlay_steps):
                        raise ValueError(f"WindowExecutionDirective.overlay_steps must be integers in [0, {num_steps})")
                if directive.overlay_step_weights is not None:
                    for step, weight in directive.overlay_step_weights.items():
                        if type(step) is not int or not 0 <= step < num_steps:
                            raise ValueError(f"Overlay weight steps must be integers in [0, {num_steps})")
                        validate_attention_weight(weight)
                    overlay_steps = frozenset(
                        step for step in overlay_steps if directive.weight_for_step(step) is not None
                    )
                self._active_directive = directive
                self._active_overlay_steps = overlay_steps
        return latents

    def predict(
        self, cache: ARDiffusionSegmentedKVState, window: Window, latents: torch.Tensor, step: int
    ) -> torch.Tensor:
        fuse_proxy = self.fuse_proxy_prefill and window.start > 0 and self._proxy_prefill_start != window.start
        if fuse_proxy and step != 0:
            raise RuntimeError("Invoker-Render proxy prefill requires the first denoise step")
        hook = self._lifecycle_hook
        directive = self._active_directive
        if hook is None and directive is None:
            logits = self._forward(
                cache,
                tuple(range(window.start, window.stop)),
                static=window.start == 0,
                proxies=window.start == 0 or fuse_proxy,
                latents=latents,
                sigma=self.sigmas[step],
                sigma_float=self._sigmas_cpu[step],
                commit=fuse_proxy,
                fuse_proxy=fuse_proxy,
            )
            if fuse_proxy:
                self._proxy_prefill_start = window.start
            channels, frames, height, width = latents.shape
            return minimax_h3_unpatchify_video_tokens(
                logits, latent_shape=(frames, height // 2, width // 2, channels), patch_size=(1, 2, 2)
            )[0]

        want_overlay = (
            directive is not None and directive.read_overlay is not None and step in self._active_overlay_steps
        )
        if want_overlay and fuse_proxy:
            raise RuntimeError("Read overlay cannot be applied during a fused proxy commit step")
        num_steps = len(self._sigmas_cpu) - 1
        try:
            if not want_overlay:
                self._release_window_overlay()
            if want_overlay and self._active_overlay_ctx is None:
                assert directive is not None and directive.read_overlay is not None
                overlay_ctx = cache.read_overlay(directive.read_overlay)
                overlay_ctx.__enter__()
                self._active_overlay_ctx = overlay_ctx
            step_overlay = self._active_overlay_ctx
            overlay_weight = None
            if want_overlay and directive is not None and directive.overlay_step_weights is not None:
                overlay_weight = directive.weight_for_step(step)
            # Unweighted replacement consumes the donor at full strength.
            effective_weight = 1.0 if want_overlay and overlay_weight is None else overlay_weight
            if hook is not None:
                begin_cb = getattr(hook, "on_denoise_step_begin", None)
                if begin_cb is not None:
                    begin_cb(
                        DenoiseStepEvent(
                            window=window,
                            step=step,
                            total_steps=num_steps,
                            sigma=self._sigmas_cpu[step],
                            cache=cache,
                            latents=latents,
                            overlay=step_overlay,
                            overlay_weight=effective_weight,
                        )
                    )
            logits = self._forward(
                cache,
                tuple(range(window.start, window.stop)),
                static=window.start == 0,
                proxies=window.start == 0 or fuse_proxy,
                latents=latents,
                sigma=self.sigmas[step],
                sigma_float=self._sigmas_cpu[step],
                commit=fuse_proxy,
                fuse_proxy=fuse_proxy,
                overlay_weight=overlay_weight,
            )
            if fuse_proxy:
                self._proxy_prefill_start = window.start
            channels, frames, height, width = latents.shape
            velocity = minimax_h3_unpatchify_video_tokens(
                logits, latent_shape=(frames, height // 2, width // 2, channels), patch_size=(1, 2, 2)
            )[0]
            if self._active_overlay_ctx is not None and (step + 1) not in self._active_overlay_steps:
                self._release_window_overlay()
            if hook is not None:
                end_cb = getattr(hook, "on_denoise_step_end", None)
                if end_cb is not None:
                    vel_override = end_cb(
                        DenoiseStepEvent(
                            window=window,
                            step=step,
                            total_steps=num_steps,
                            sigma=self._sigmas_cpu[step],
                            cache=cache,
                            latents=latents,
                            overlay=step_overlay,
                            velocity=velocity,
                            overlay_weight=effective_weight,
                        )
                    )
                    if vel_override is not None:
                        if not isinstance(vel_override, torch.Tensor):
                            raise TypeError(
                                f"on_denoise_step_end override must be torch.Tensor, got {type(vel_override).__name__}"
                            )
                        if (
                            tuple(vel_override.shape) != tuple(velocity.shape)
                            or vel_override.dtype != velocity.dtype
                            or vel_override.device != velocity.device
                        ):
                            raise ValueError(
                                "on_denoise_step_end override must match velocity shape, dtype, and device"
                            )
                        velocity = vel_override
            return velocity
        except BaseException:
            self._release_window_overlay()
            raise

    def commit(self, cache: ARDiffusionSegmentedKVState, window: Window, latents: torch.Tensor) -> None:
        if getattr(cache, "overlay_active", False) is True:
            raise RuntimeError("Cannot perform clean commit while a segmented KV read overlay is active")
        self._active_directive = None
        self._active_overlay_steps = frozenset()
        if not bool(torch.isfinite(latents).all()):
            raise RuntimeError("Invoker-Render generated nonfinite latents")
        positions = tuple(range(window.start, window.stop))
        for i, index in enumerate(positions):
            self.frames[index].clean = latents[:, i : i + 1].detach().clone()
        kv_committed = window.start > 0 and not window.eos
        if kv_committed:
            start = max(1, window.stop - 12)
            self._forward(cache, positions, proxies=False, commit=True, retain_start=start)
        start = max(1, window.stop - 12)
        self.frames = {index: frame for index, frame in self.frames.items() if index == 0 or index >= start}
        self._active_window = None
        self._last_committed_window = window
        if not window.eos:
            self._committed_epoch += 1
            hook = self._lifecycle_hook
            if hook is not None:
                callback = getattr(hook, "on_clean_commit", None)
                if callback is not None:
                    committed_handles = (
                        tuple((pos, handle) for pos, handle in self._last_committed_segments if pos is not None)
                        if kv_committed
                        else ()
                    )
                    callback(
                        CleanCommitEvent(
                            window=window,
                            latent_range=(window.start, window.stop),
                            frame_range=(latent_to_frame_index(window.start), latent_to_frame_index(window.stop)),
                            committed_handles=committed_handles,
                            retained_handles=tuple(self.handles),
                            clean_latents=latents,
                            cache=cache,
                            rope_shift=self.shift,
                            planner_available=self.planner.available,
                            planner_position=self.planner.position,
                            commit_epoch=self._committed_epoch,
                            kv_committed=kv_committed,
                        )
                    )

    def export_session_state(
        self,
        cache: ARDiffusionSegmentedKVState,
        *,
        target_device: torch.device | str | None = "cpu",
        decoder_state: DecodeStateSnapshot | None = None,
        tae_state: TAEStreamStateSnapshot | None = None,
        delivered_frames: int | None = None,
        queued_windows: Sequence[Window] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> SessionStateBlob:
        if self.planner.ended or (self._last_committed_window is not None and self._last_committed_window.eos):
            raise RuntimeError("Cannot export session state at an EOS boundary")
        if decoder_state is not None and decoder_state.finished:
            raise RuntimeError("Cannot export session state for a finished EOS decoder")
        if any(window.eos for window in queued_windows):
            raise RuntimeError("Cannot export session state when an EOS window is queued")
        if self._active_window is not None:
            raise RuntimeError("Cannot export session state before the active window completes clean commit")
        if self._committed_epoch == 0 or self._last_committed_window is None:
            raise RuntimeError("Cannot export session state before the first clean commit")
        if cache.commit_active:
            raise RuntimeError("Cannot export session state while a segmented KV commit is active")
        if cache.overlay_active:
            raise RuntimeError("Cannot export session state while a segmented KV read overlay is active")
        if tuple(handle for _, handle in self.handles) != cache.handles:
            raise RuntimeError("Session handle list does not match committed segmented KV cache")

        dst = self.device if target_device is None else torch.device(target_device)
        kv_segments = cache.snapshot_segments([handle for _, handle in self.handles], target_device=dst)
        frames = {
            index: FrameStateSnapshot(
                proxy=frame.proxy.detach().to(device=dst).clone().contiguous(),
                proxy_noise=frame.proxy_noise.detach().to(device=dst).clone().contiguous(),
                noise=frame.noise.detach().to(device=dst).clone().contiguous(),
                clean_noise=frame.clean_noise.detach().to(device=dst).clone().contiguous(),
                clean=None if frame.clean is None else frame.clean.detach().to(device=dst).clone().contiguous(),
            )
            for index, frame in self.frames.items()
        }
        return SessionStateBlob(
            format_version=SESSION_STATE_FORMAT_VERSION,
            seed=int(self.seed),
            ulysses=int(self.ulysses),
            fuse_proxy_prefill=bool(self.fuse_proxy_prefill),
            recent_latents=int(self.planner.recent_latents),
            paired_windows=bool(self.planner.paired_windows),
            text_rows=len(self.features),
            image_shape=tuple(self.image.shape),
            image_noise=self.image_noise.detach().to(device=dst).clone().contiguous(),
            planner_available=int(self.planner.available),
            planner_position=int(self.planner.position),
            planner_next_stop=int(self.planner.next_stop),
            planner_ended=False,
            rope_shift=float(self.shift),
            source_clip=int(self.source_clip),
            proxy_prefill_start=self._proxy_prefill_start,
            commit_epoch=int(self._committed_epoch),
            last_window=self._last_committed_window,
            handle_positions=tuple(pos for pos, _ in self.handles),
            kv_segments=kv_segments,
            frames=frames,
            cpu_rng_state=torch.random.get_rng_state().clone(),
            decoder_state=decoder_state,
            tae_state=tae_state,
            delivered_frames=delivered_frames,
            queued_windows=tuple(queued_windows),
            metadata=dict(metadata) if metadata is not None else {},
        )

    def restore_session_state(
        self,
        cache: ARDiffusionSegmentedKVState,
        state_blob: SessionStateBlob,
        *,
        restore_rng: bool = True,
    ) -> SessionStateBlob:
        if not isinstance(state_blob, SessionStateBlob):
            raise TypeError(f"Expected SessionStateBlob, got {type(state_blob).__name__}")
        if state_blob.format_version != SESSION_STATE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported SessionStateBlob format_version {state_blob.format_version}, "
                f"expected {SESSION_STATE_FORMAT_VERSION}"
            )
        if state_blob.planner_ended or state_blob.last_window.eos:
            raise RuntimeError("Cannot restore session state from an EOS boundary")
        if state_blob.decoder_state is not None and state_blob.decoder_state.finished:
            raise RuntimeError("Cannot restore session state for a finished EOS decoder")
        if any(window.eos for window in state_blob.queued_windows):
            raise RuntimeError("Cannot restore session state with a queued EOS window")
        if state_blob.commit_epoch <= 0:
            raise ValueError("SessionStateBlob commit_epoch must be positive")
        if cache.commit_active:
            raise RuntimeError("Cannot restore session state while a segmented KV commit is active")
        if cache.overlay_active:
            raise RuntimeError("Cannot restore session state while a segmented KV read overlay is active")
        if state_blob.ulysses != self.ulysses:
            raise ValueError(f"SessionStateBlob ulysses {state_blob.ulysses} does not match session {self.ulysses}")
        if state_blob.fuse_proxy_prefill != self.fuse_proxy_prefill:
            raise ValueError("SessionStateBlob fuse_proxy_prefill does not match session configuration")
        if state_blob.recent_latents != self.planner.recent_latents:
            raise ValueError("SessionStateBlob recent_latents does not match session planner")
        if state_blob.paired_windows != self.planner.paired_windows:
            raise ValueError("SessionStateBlob paired_windows does not match session planner")
        if state_blob.text_rows != len(self.features):
            raise ValueError("SessionStateBlob text_rows does not match session prompt geometry")
        if state_blob.image_shape != tuple(self.image.shape):
            raise ValueError("SessionStateBlob image_shape does not match session reference image")
        if len(state_blob.handle_positions) != len(state_blob.kv_segments):
            raise ValueError("SessionStateBlob handle_positions length does not match kv_segments length")

        new_handles = cache.import_segments(state_blob.kv_segments, replace_retained=True)
        self.seed = int(state_blob.seed)
        self.image_noise = state_blob.image_noise.detach().to(device=self.device).clone().contiguous()
        self.planner.available = int(state_blob.planner_available)
        self.planner.position = int(state_blob.planner_position)
        self.planner.next_stop = int(state_blob.planner_next_stop)
        self.planner.ended = False
        self.shift = float(state_blob.rope_shift)
        self.source_clip = int(state_blob.source_clip)
        self._proxy_prefill_start = state_blob.proxy_prefill_start
        self._committed_epoch = int(state_blob.commit_epoch)
        self._last_committed_window = state_blob.last_window
        self._active_window = None
        self._active_directive = None
        self._active_overlay_steps = frozenset()
        self._active_overlay_ctx = None
        self._last_committed_segments = ()
        self._rope_cache = None
        self.handles = list(zip(state_blob.handle_positions, new_handles, strict=True))
        self.frames = {
            int(index): _Frame(
                proxy=frame.proxy.detach().to(device=self.device).clone().contiguous(),
                proxy_noise=frame.proxy_noise.detach().to(device=self.device).clone().contiguous(),
                noise=frame.noise.detach().to(device=self.device).clone().contiguous(),
                clean_noise=frame.clean_noise.detach().to(device=self.device).clone().contiguous(),
                clean=None if frame.clean is None else frame.clean.detach().to(device=self.device).clone().contiguous(),
            )
            for index, frame in state_blob.frames.items()
        }
        if restore_rng:
            torch.random.set_rng_state(state_blob.cpu_rng_state.to(device="cpu", dtype=torch.uint8).clone())
        return state_blob

    def rebuild_from_compact_state(
        self,
        cache: ARDiffusionSegmentedKVState,
        *,
        seed: int,
        planner_available: int,
        planner_position: int,
        planner_next_stop: int,
        rope_shift: float,
        source_clip: int,
        commit_epoch: int,
        last_window: Window,
        proxy_latents: Mapping[int, torch.Tensor],
        clean_latents: Mapping[int, torch.Tensor],
        proxy_prefill_start: int | None = None,
        max_batch_positions: int = 6,
    ) -> int:
        if last_window.eos:
            raise RuntimeError("Cannot rebuild session state from an EOS boundary")
        if commit_epoch <= 0:
            raise ValueError("Compact rebuild commit_epoch must be positive")
        if max_batch_positions <= 0:
            raise ValueError("max_batch_positions must be positive")
        if cache.commit_active:
            raise RuntimeError("Cannot rebuild session state while a segmented KV commit is active")
        if cache.overlay_active:
            raise RuntimeError("Cannot rebuild session state while a segmented KV read overlay is active")
        if 0 not in proxy_latents or 0 not in clean_latents:
            raise ValueError("Compact rebuild requires proxy and clean latents for position 0")

        expected_shape = (self.image.shape[0], 1, *self.image.shape[-2:])
        cache.retain([])
        self.handles = []
        self.seed = int(seed)
        self.image_noise = torch.randn(
            self.image.shape, generator=generator("cpu", self.seed, "first_frame", "static")
        ).to(self.device)
        self.shift = float(rope_shift)
        self.source_clip = int(source_clip)
        self._proxy_prefill_start = proxy_prefill_start
        self._committed_epoch = int(commit_epoch)
        self._last_committed_window = last_window
        self._active_window = None
        self._active_directive = None
        self._active_overlay_steps = frozenset()
        self._active_overlay_ctx = None
        self._last_committed_segments = ()
        self._rope_cache = None

        self.planner.available = int(planner_available)
        self.planner.position = int(planner_position)
        self.planner.next_stop = int(planner_next_stop)
        self.planner.ended = False

        all_positions = sorted(set(int(p) for p in proxy_latents) | set(int(p) for p in clean_latents))
        clip_noises: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        noise_shape = (self.image.shape[0], 5, *self.image.shape[-2:])
        self.frames = {}
        for pos in all_positions:
            if pos not in proxy_latents:
                raise ValueError(f"Compact rebuild missing proxy latent for position {pos}")
            proxy_t = proxy_latents[pos].detach().to(device=self.device, dtype=self.image.dtype).clone().contiguous()
            if tuple(proxy_t.shape) != expected_shape:
                raise ValueError(
                    f"Compact rebuild proxy_latents[{pos}] shape {tuple(proxy_t.shape)} != {expected_shape}"
                )
            clean_src = clean_latents.get(pos)
            clean_t: torch.Tensor | None = None
            if clean_src is not None:
                clean_t = clean_src.detach().to(device=self.device, dtype=self.image.dtype).clone().contiguous()
                if tuple(clean_t.shape) != expected_shape:
                    raise ValueError(
                        f"Compact rebuild clean_latents[{pos}] shape {tuple(clean_t.shape)} != {expected_shape}"
                    )
            clip, offset = divmod(pos, 5)
            if clip not in clip_noises:
                p_noise = torch.randn(noise_shape, generator=generator("cpu", self.seed, "proxy", clip)).to(self.device)
                rng = generator(self.device, self.seed, "cwm_rgb", 0, clip)
                n_noise = torch.randn(noise_shape, device=self.device, generator=rng)
                c_noise = torch.randn(noise_shape, device=self.device, generator=rng)
                clip_noises[clip] = (p_noise, n_noise, c_noise)
            p_noise, n_noise, c_noise = clip_noises[clip]
            row = slice(offset, offset + 1)
            self.frames[pos] = _Frame(
                proxy=proxy_t,
                proxy_noise=p_noise[:, row],
                noise=n_noise[:, row],
                clean_noise=c_noise[:, row],
                clean=clean_t,
            )

        self._forward(cache, (0,), static=True, commit=True, prefix=True)
        rebuilt_positions = [pos for pos in all_positions if pos > 0 and self.frames[pos].clean is not None]
        for start_idx in range(0, len(rebuilt_positions), max_batch_positions):
            batch = tuple(rebuilt_positions[start_idx : start_idx + max_batch_positions])
            self._forward(cache, batch, proxies=True, video=True, commit=True)
        return len(self.handles)

    def compile_kv_snapshot(
        self,
        cache: ARDiffusionSegmentedKVState,
        positions: Sequence[int] = (),
        *,
        static: bool = False,
        proxies: bool = True,
        video: bool = True,
        read_history: bool = False,
        rope_shift: float | None = None,
        image_override: torch.Tensor | None = None,
        features_override: torch.Tensor | None = None,
        proxy_overrides: Mapping[int, torch.Tensor] | None = None,
        clean_overrides: Mapping[int, torch.Tensor] | None = None,
        target_device: torch.device | str | None = None,
    ) -> SegmentSnapshot:
        """Run a read-only forward projection and snapshot the assembled K/V rows.

        Does not allocate physical KV pages, mutate committed history, or modify
        session state or RoPE caches.
        """
        if cache.commit_active:
            raise RuntimeError("Cannot compile KV snapshot while a segmented KV commit is active")
        if cache.overlay_active:
            raise RuntimeError("Cannot compile KV snapshot while a segmented KV read overlay is active")
        pos_tuple = tuple(int(p) for p in positions)
        if not static and not pos_tuple:
            raise ValueError("compile_kv_snapshot requires static=True or at least one position")
        if image_override is not None:
            if not isinstance(image_override, torch.Tensor):
                raise TypeError("image_override must be a torch.Tensor")
            if tuple(image_override.shape) != tuple(self.image.shape):
                raise ValueError(
                    f"image_override shape {tuple(image_override.shape)} does not match image {tuple(self.image.shape)}"
                )
            image_override = image_override.detach().to(device=self.device, dtype=self.image.dtype)
        if features_override is not None:
            if not isinstance(features_override, torch.Tensor):
                raise TypeError("features_override must be a torch.Tensor")
            if tuple(features_override.shape) != tuple(self.features.shape):
                raise ValueError(
                    f"features_override shape {tuple(features_override.shape)} does not match features "
                    f"{tuple(self.features.shape)}"
                )
            features_override = features_override.detach().to(device=self.device, dtype=self.features.dtype)
        expected_frame_shape = (self.image.shape[0], 1, *self.image.shape[-2:])
        checked_proxy: dict[int, torch.Tensor] | None = None
        if proxy_overrides is not None:
            checked_proxy = {}
            for pos, tensor in proxy_overrides.items():
                if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_frame_shape:
                    raise ValueError(f"proxy_overrides[{pos}] must match frame latent shape {expected_frame_shape}")
                checked_proxy[int(pos)] = tensor.detach().to(device=self.device, dtype=self.image.dtype)
        checked_clean: dict[int, torch.Tensor] | None = None
        if clean_overrides is not None:
            checked_clean = {}
            for pos, tensor in clean_overrides.items():
                if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected_frame_shape:
                    raise ValueError(f"clean_overrides[{pos}] must match frame latent shape {expected_frame_shape}")
                checked_clean[int(pos)] = tensor.detach().to(device=self.device, dtype=self.image.dtype)

        self._forward(
            cache,
            pos_tuple,
            static=static,
            proxies=proxies,
            video=video,
            commit=False,
            prefix=static,
            read_history_override=read_history,
            rope_shift_override=rope_shift,
            image_override=image_override,
            features_override=features_override,
            proxy_overrides=checked_proxy,
            clean_overrides=checked_clean,
            update_rope_cache=False,
        )
        return cache.snapshot_assembled_media(target_device=target_device)

    def _forward(
        self,
        cache: ARDiffusionSegmentedKVState,
        positions: tuple[int, ...],
        *,
        static: bool = False,
        proxies: bool = True,
        video: bool = True,
        commit: bool = False,
        prefix: bool = False,
        retain_start: int | None = None,
        latents: torch.Tensor | None = None,
        sigma: torch.Tensor | None = None,
        sigma_float: float | None = None,
        fuse_proxy: bool = False,
        read_history_override: bool | None = None,
        rope_shift_override: float | None = None,
        image_override: torch.Tensor | None = None,
        features_override: torch.Tensor | None = None,
        proxy_overrides: Mapping[int, torch.Tensor] | None = None,
        clean_overrides: Mapping[int, torch.Tensor] | None = None,
        update_rope_cache: bool = True,
        overlay_weight: float | None = None,
    ) -> torch.Tensor:
        rows, tags, rope = [], [], []
        image_rows, text_rows, output_rows = [], [], []
        target_spans: list[tuple[int, int]] = []
        has_context_time = False
        segments: list[tuple[int | None, int]] = []
        active_features = self.features if features_override is None else features_override
        active_image = self.image if image_override is None else image_override
        effective_shift = self.shift if rope_shift_override is None else float(rope_shift_override)
        text_len = len(active_features)
        cursor = 0
        target_time = None if sigma is None else (1.0 - sigma.float())
        context_time = self._context_time

        def indices(count: int) -> torch.Tensor:
            return torch.arange(cursor, cursor + count, device=self.device)

        def add(value: torch.Tensor, noise: torch.Tensor, position: int, origin: float, *, target: bool = False):
            nonlocal cursor, has_context_time
            value = minimax_h3_patchify_video_latent(value[None], patch_size=(1, 2, 2)).to(torch.bfloat16)
            count = value.shape[0]
            if target:
                assert target_time is not None
                rows.append(value.float())
                output_rows.append(indices(count))
                target_spans.append((cursor, cursor + count))
            else:
                has_context_time = True
                epsilon = minimax_h3_patchify_video_latent(noise[None], patch_size=(1, 2, 2)).to(torch.bfloat16)
                rows.append(context_time.expand(count, 1) * value + (1 - context_time.expand(count, 1)) * epsilon)
            tags.append(torch.zeros(count, dtype=torch.long, device=self.device))
            time_pos = origin + position // 5 * _video_t_span(5) + _video_t_grid(5, 0.0)[position % 5]
            rope.append(torch.cat((self.spatial.new_full((count, 1), time_pos), self.spatial), dim=1))
            image_rows.append(indices(count))
            cursor += count

        if static:
            has_context_time = True
            rows.append(torch.zeros(text_len, active_image.shape[0] * 4, device=self.device))
            tags.append(self.tags)
            text_rows.append(indices(text_len))
            pos = torch.zeros(text_len, 3, dtype=torch.float64)
            pos[:, 0] = torch.arange(text_len, dtype=torch.float64) + effective_shift
            rope.append(pos)
            cursor += text_len
            add(active_image, self.image_noise, 0, text_len + effective_shift)
        for offset, index in enumerate(positions):
            previous = cursor
            frame = self.frames.get(index)
            if proxies:
                proxy_val = proxy_overrides.get(index) if proxy_overrides is not None else None
                if proxy_val is None:
                    if frame is None:
                        raise RuntimeError(f"Missing Invoker-Render proxy history for position {index}")
                    proxy_val = frame.proxy
                proxy_noise = frame.proxy_noise if frame is not None else torch.zeros_like(proxy_val)
                add(proxy_val, proxy_noise, index, text_len)
            if video and not fuse_proxy:
                clean_override = clean_overrides.get(index) if clean_overrides is not None else None
                if latents is not None:
                    value = latents[:, offset : offset + 1]
                elif clean_override is not None:
                    value = clean_override
                else:
                    if frame is None or frame.clean is None:
                        raise RuntimeError("Missing Invoker-Render clean video history")
                    value = frame.clean
                clean_noise = frame.clean_noise if frame is not None else torch.zeros_like(value)
                add(value, clean_noise, index, text_len, target=latents is not None)
            if not prefix:
                segments.append((index, cursor - previous))
        if prefix:
            segments.append((None, cursor))
        proxy_tokens = cursor if fuse_proxy else 0
        if fuse_proxy:
            assert latents is not None
            for offset, index in enumerate(positions):
                add(latents[:, offset : offset + 1], self.frames[index].clean_noise, index, text_len, target=True)
        used = cursor
        padding = (-used) % self.ulysses if self.ulysses > 1 else 0
        if padding:
            has_context_time = True
            rows.append(rows[0].new_zeros(padding, rows[0].shape[-1]))
            tags.append(torch.full((padding,), -1, device=self.device, dtype=torch.long))
            rope.append(torch.zeros(padding, 3, dtype=torch.float64))
        total_len = used + padding
        empty = torch.empty(0, device=self.device, dtype=torch.long)
        image_ids = torch.cat(image_rows) if image_rows else empty
        outputs = torch.cat(output_rows) if output_rows else empty
        if not target_spans:
            unique = context_time.reshape(1)
            inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
        elif not has_context_time:
            assert target_time is not None
            unique = target_time.reshape(1)
            inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
        else:
            assert target_time is not None
            t_val = (1.0 - sigma_float) if sigma_float is not None else float(target_time.item())
            if abs(t_val - 0.999) < 1e-7:
                unique = context_time.reshape(1)
                inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
            elif t_val < 0.999:
                unique = torch.stack((target_time, context_time))
                inverse = torch.ones(total_len, dtype=torch.long, device=self.device)
                for start_row, stop_row in target_spans:
                    inverse[start_row:stop_row] = 0
            else:
                unique = torch.stack((context_time, target_time))
                inverse = torch.zeros(total_len, dtype=torch.long, device=self.device)
                for start_row, stop_row in target_spans:
                    inverse[start_row:stop_row] = 1
        offsets = (0, used, used + padding) if padding else (0, used)
        staged_tokens = proxy_tokens or used
        cache.prepare_layer_views(staged_tokens, used - staged_tokens)
        pending = cache.begin_commit([count for _, count in segments]) if commit else ()
        context = _CausalContext(
            cache,
            StreamMode.CLEAN_COMMIT if commit else StreamMode.NOISY,
            empty,
            image_ids,
            used + padding,
            media_span=(0, used),
            read_history=(not prefix) if read_history_override is None else bool(read_history_override),
            proxy_tokens=proxy_tokens,
            overlay_weight=overlay_weight,
        )
        rope_key = (
            positions,
            static,
            effective_shift if static else 0.0,
            bool(proxies and video and not fuse_proxy),
            fuse_proxy,
            padding,
        )
        rope_table: torch.Tensor | None = None
        if update_rope_cache and self._rope_cache is not None and self._rope_cache[0] == rope_key:
            img_position_ids, rope_table = self._rope_cache[1], self._rope_cache[2]
        else:
            img_position_ids = torch.cat(rope)[None].to(self.device)
            if isinstance(self.model, MiniMaxH3DiTModel):
                rope_table = self.model.prepare_rope_table(img_position_ids, seq_len=total_len)
                if update_rope_cache:
                    self._rope_cache = (rope_key, img_position_ids, rope_table)
        model_kwargs = {
            "x": torch.cat(rows)[None],
            "audio_x": rows[0].new_zeros(1, used + padding, self.model.arch.audio_latents_dim),
            "img_position_ids": img_position_ids,
            "unique_timesteps": unique,
            "inverse_indices": inverse,
            "token_tags": torch.cat(tags),
            "prompt_embeds": active_features if static else active_features[:0],
            "img_pos_info": {"position_ids": image_ids},
            "text_pos_info": {"position_ids": text_rows[0] if text_rows else empty},
            "audio_pos_info": {"position_ids": empty},
            "img_pos_for_infer_output_info": {"position_ids": outputs},
            "update_mask": torch.ones(outputs.numel(), dtype=torch.bool, device=self.device),
            "packed_seq_params": {
                "cu_seqlens_q": torch.tensor(offsets, dtype=torch.int32, device=self.device),
                "cu_seqlens_q_host": offsets,
                "max_seqlen_q": used,
            },
            "refiner_packed_seq_params": {
                "cu_seqlens_q": torch.tensor((0, text_len if static else 0), dtype=torch.int32, device=self.device),
                "max_seqlen_q": text_len if static else 0,
            },
        }
        if rope_table is not None:
            model_kwargs["rope_table"] = rope_table
        try:
            with stream_context(context):
                logits, _ = self.model(**model_kwargs)
            if commit:
                new = [(index, handle) for (index, _), handle in zip(segments, pending, strict=True)]
                if prefix:
                    retained = new + [(index, handle) for index, handle in self.handles if index is not None]
                else:
                    retained = self.handles + new
                if retain_start is not None:
                    retained = [(index, handle) for index, handle in retained if index is None or index >= retain_start]
                cache.commit(retain=[handle for _, handle in retained])
                self.handles = retained
                if self._lifecycle_hook is not None:
                    self._last_committed_segments = tuple(new)
        except BaseException:
            if commit:
                cache.rollback()
            raise
        return logits
