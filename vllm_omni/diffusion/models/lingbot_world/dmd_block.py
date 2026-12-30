# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One AR block of LingBot World's causal DMD sampler.

The pipeline drives this in two ways -- request mode loops ``generate_block``
over every block, stepwise execution calls ``probe_step`` / ``apply_transition``
one denoise step at a time and ``commit_block_kv`` from ``post_decode`` -- so the
math lives here once and cannot drift between the two modes.

By default a block is four probes followed by one clean-x0 KV commit.
The experimental last-step reuse mode instead commits the fourth noisy probe.
Whether a call sees paged (session-bound) or request-local KV is decided by
the ``ar`` argument, so this class never reaches back into the pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
from diffusers.utils.torch_utils import randn_tensor
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.forward_context import set_forward_context_denoise_step_idx
from vllm_omni.diffusion.models.lingbot_world.transformer import (
    CameraModulationCache,
    LingBotAttentionCache,
    LingBotTransformerCache,
    _is_lingbot_synced_failure,
    _lingbot_any_rank_failed,
    _raise_lingbot_synced_failure,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.first_block import (
    FirstBlockKVKey,
    FirstBlockKVStore,
    fingerprint_first_block_inputs,
)
from vllm_omni.experimental.ar_diffusion.spi import (
    ARDiffusionSessionHook,
    BlockHookContext,
    BlockKVSnapshot,
    BlockPlannedEvent,
    copy_tensor,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.lingbot_world.actions import LingBotCameraActionFrames
    from vllm_omni.diffusion.models.lingbot_world.camera import CameraTrajectory
    from vllm_omni.diffusion.models.lingbot_world.transformer import CausalLingBotWorldTransformer3DModel
    from vllm_omni.diffusion.models.progress_bar import TqdmProgressBar
    from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState


logger = init_logger(__name__)


def _lingbot_first_block_consensus(
    local_failed: bool,
    local_hit: bool,
    *,
    device: torch.device,
) -> tuple[bool, bool]:
    """Agree across SP and TP ranks on whether first-block lookup failed or hit on all ranks."""
    if not torch.distributed.is_initialized():
        return local_failed, local_hit and not local_failed
    from vllm.distributed import get_tp_group

    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    try:
        sp_group = get_sp_group()
    except AssertionError:
        sp_group = None
    try:
        tp_group = get_tp_group()
    except AssertionError:
        tp_group = None

    # Encode 0 = failed, 1 = miss, 2 = hit so ReduceOp.MIN propagates any failure or miss.
    state_code = 0 if local_failed else (2 if local_hit else 1)
    for coordinator in (sp_group, tp_group):
        if coordinator is None or getattr(coordinator, "world_size", 1) <= 1:
            continue
        group = getattr(coordinator, "device_group", None)
        if group is None:
            continue
        tensor_device = (
            torch.device("cpu")
            if isinstance(group, torch.distributed.ProcessGroup) and torch.distributed.get_backend(group) == "gloo"
            else device
        )
        signal = torch.tensor(state_code, dtype=torch.int32, device=tensor_device)
        torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MIN, group=group)
        state_code = int(signal.item())
    return state_code == 0, state_code == 2


@dataclass(frozen=True)
class ARBlockContext:
    """The bound AR-Diffusion session one block runs against.

    Built by the pipeline from the state the runner bound for this invocation;
    ``None`` in place of a context means request-local contiguous KV.
    """

    state: ARDiffusionKVState
    cross_attention: list[LingBotAttentionCache]
    branch: str


class LingBotDMDStep(NamedTuple):
    """Native integer timestep and its two scheduler sigma lookup rules."""

    timestep: int
    sigma: float
    noise_sigma: float


class LingBotDMDBlockRunner:
    """Runs the DMD probes and the KV commit for one latent-frame block."""

    def __init__(
        self,
        transformer: CausalLingBotWorldTransformer3DModel,
        *,
        device: torch.device,
        enforce_eager: bool,
        reuse_last_step_kv: bool = False,
        first_block_kv_cpu_limit_bytes: int = 0,
    ) -> None:
        self.transformer = transformer
        self.device = device
        self.enforce_eager = enforce_eager
        self.ar_diffusion_hook: ARDiffusionSessionHook | None = None
        # Experimental approximation: cache x_t/t_last features instead of x0/t=0.
        self.reuse_last_step_kv = reuse_last_step_kv
        self.first_block_kv = (
            FirstBlockKVStore(max_bytes=first_block_kv_cpu_limit_bytes) if first_block_kv_cpu_limit_bytes else None
        )
        self.first_block_projection_revision = 0
        logger.info("LingBot experimental last-step KV reuse: %s", self.reuse_last_step_kv)

    def invalidate_first_block_kv(self) -> None:
        self.first_block_projection_revision += 1
        if self.first_block_kv is not None:
            self.first_block_kv.invalidate()

    # ── cache selection ──────────────────────────────────────────────────

    def _paged_cache(
        self,
        *,
        condition: torch.Tensor,
        ar: ARBlockContext,
        commit_current: bool,
        camera_pose: torch.Tensor | None = None,
    ) -> LingBotTransformerCache:
        patch_frames, patch_height, patch_width = self.transformer.config.patch_size
        frames = condition.shape[2] // patch_frames
        height = condition.shape[3] // patch_height
        width = condition.shape[4] // patch_width
        memory_config = getattr(self.transformer, "worldkv_config", None)
        cross_attention = cast(list[LingBotAttentionCache | None], ar.cross_attention)
        if memory_config is not None:
            memory = ar.state.worldkv(
                ar.branch,
                memory_config,
                tokens_per_frame=height * width,
            )
            if camera_pose is not None:
                memory.set_pose(camera_pose)
            return LingBotTransformerCache([], cross_attention, worldkv=memory)
        return LingBotTransformerCache(
            self_attention=ar.state.get_kv_caches(
                ar.branch,
                seq_len=frames * height * width,
                commit_current=commit_current,
            ),
            cross_attention=cross_attention,
        )

    def _block_cache(
        self,
        *,
        condition: torch.Tensor,
        cache: LingBotTransformerCache | None,
        ar: ARBlockContext | None,
        commit_current: bool,
        camera_pose: torch.Tensor | None = None,
    ) -> LingBotTransformerCache:
        """Pick the cache one transformer call sees: paged when a session is
        bound, else the caller's request-local cache."""
        if ar is not None:
            return self._paged_cache(condition=condition, ar=ar, commit_current=commit_current, camera_pose=camera_pose)
        if cache is not None and cache.worldkv is not None and camera_pose is not None:
            cache.worldkv.set_pose(camera_pose)
        return cast(LingBotTransformerCache, cache)

    # ── one block ────────────────────────────────────────────────────────

    @torch.no_grad()
    def compile_kv_snapshot(
        self,
        latents: torch.Tensor,
        *,
        condition: torch.Tensor,
        camera: torch.Tensor,
        prompt_embeds: torch.Tensor,
        target_start_frame: int,
        target_device: torch.device | str | None = None,
    ) -> BlockKVSnapshot:
        prep_exc: BaseException | None = None
        hidden_states: torch.Tensor | None = None
        timestep: torch.Tensor | None = None
        try:
            hidden_states = torch.cat((latents.to(dtype=condition.dtype), condition), dim=1)
            timestep = torch.zeros(1, device=latents.device, dtype=torch.float32)
        except BaseException as exc:
            prep_exc = exc
        if _lingbot_any_rank_failed(prep_exc is not None, device=latents.device):
            _raise_lingbot_synced_failure(prep_exc, "LingBot compile_kv_snapshot preparation failed on another rank.")
        assert hidden_states is not None and timestep is not None

        def snapshot_tensor(tensor: torch.Tensor) -> torch.Tensor:
            if self.enforce_eager and tensor.is_contiguous() and tensor.untyped_storage().nbytes() == tensor.nbytes:
                return tensor.to(device=target_device)
            return copy_tensor(tensor, target_device)

        end_exc: BaseException | None = None
        snapshot: BlockKVSnapshot | None = None
        try:
            captured: list[tuple[torch.Tensor, torch.Tensor]] = []
            self.transformer(
                hidden_states=hidden_states,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                camera_hidden_states=camera,
                cache=None,
                start_frame=target_start_frame,
                update_cache=False,
                kv_capture=captured,
            )
            for index, (key, value) in enumerate(captured):
                captured[index] = (snapshot_tensor(key), snapshot_tensor(value))
            _, patch_height, patch_width = self.transformer.config.patch_size
            snapshot = BlockKVSnapshot(
                layers=tuple(captured),
                start_frame=target_start_frame,
                num_frames=latents.shape[2],
                tokens_per_frame=(latents.shape[3] // patch_height) * (latents.shape[4] // patch_width),
                sharding=self.transformer.ar_diffusion_sharding(),
                dtype=captured[0][0].dtype,
            )
        except BaseException as exc:
            end_exc = exc
        if _is_lingbot_synced_failure(end_exc) or _lingbot_any_rank_failed(end_exc is not None, device=latents.device):
            _raise_lingbot_synced_failure(end_exc, "LingBot compile_kv_snapshot failed on another rank.")
        assert snapshot is not None
        return snapshot

    def rebase_kv_snapshot(
        self,
        snapshot: BlockKVSnapshot,
        *,
        target_start_frame: int,
        target_device: torch.device | str | None = None,
    ) -> BlockKVSnapshot:
        return self.transformer.rebase_kv_snapshot(
            snapshot, target_start_frame=target_start_frame, target_device=target_device
        )

    def probe_step(
        self,
        *,
        current_latents: torch.Tensor,
        condition: torch.Tensor,
        camera: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cache: LingBotTransformerCache | None,
        ar: ARBlockContext | None,
        start_frame: int,
        timestep_value: int,
        step_index: int,
        camera_cache: CameraModulationCache | None = None,
        camera_pose: torch.Tensor | None = None,
        block_hooks: BlockHookContext | None = None,
        sigma: float = 0.0,
        total_steps: int = 0,
        force_clean: bool = False,
    ) -> torch.Tensor:
        """Predict flow for one denoise step.

        Normally only clean x0 enters KV. The experimental reuse mode commits
        the final noisy probe instead; the fixed DMD schedule has four probes.

        ``camera_cache`` is the block's camera-modulation cache when the caller
        holds it across separate calls (the stepwise path); ``generate_block``
        opens the window itself instead.
        """
        prep_exc: BaseException | None = None
        event = None
        directive = None
        model_input: torch.Tensor | None = None
        timestep: torch.Tensor | None = None
        commit_probe = False
        block_cache = None
        try:
            if block_hooks is not None:
                event = block_hooks.begin_step(
                    step_index, total_steps, sigma, current_latents, enforce_eager=self.enforce_eager
                )
                if event.donor_active:
                    assert block_hooks.directive is not None
                    directive = block_hooks.directive
            if directive is not None and directive.donor_kv is not None:
                if event is not None and event.donor_weight is not None:
                    from vllm_omni.experimental.ar_diffusion.spi import validate_attention_weight

                    validate_attention_weight(event.donor_weight)
                validate_donor_kv = getattr(self.transformer, "_validate_donor_kv", None)
                if callable(validate_donor_kv):
                    validate_donor_kv(directive.donor_kv)
                active_layers = directive.active_layers
                blocks = getattr(self.transformer, "blocks", None)
                if active_layers is not None and isinstance(blocks, (Sequence, nn.ModuleList)):
                    num_layers = len(blocks)
                    if not active_layers or any(
                        type(idx) is not int or not 0 <= idx < num_layers for idx in active_layers
                    ):
                        raise ValueError("Invalid active donor layer selection")
                if isinstance(blocks, (Sequence, nn.ModuleList)):
                    batch_size = current_latents.shape[0]
                    target_layers = active_layers if active_layers is not None else range(len(blocks))
                    for layer_idx in target_layers:
                        if layer_idx >= len(directive.donor_kv.layers):
                            continue
                        donor_key, donor_value = directive.donor_kv.layers[layer_idx]
                        if donor_key.ndim != 4 or donor_value.ndim != 4 or donor_key.shape != donor_value.shape:
                            raise ValueError(f"Invalid donor K/V tensor geometry at layer {layer_idx}")
                        if donor_key.shape[0] != batch_size:
                            raise ValueError(
                                f"Donor K/V batch size at layer {layer_idx} ({donor_key.shape[0]}) "
                                f"does not match batch_size={batch_size}"
                            )
                        attn = getattr(blocks[layer_idx], "self_attn", None)
                        num_sp_heads = getattr(attn, "num_sp_heads", None)
                        if isinstance(num_sp_heads, int) and donor_key.shape[2] != num_sp_heads:
                            raise ValueError(
                                f"Donor K/V head count at layer {layer_idx} ({donor_key.shape[2]}) "
                                f"does not match num_sp_heads={num_sp_heads}"
                            )
                        head_dim = getattr(attn, "head_dim", None)
                        if isinstance(head_dim, int) and donor_key.shape[3] != head_dim:
                            raise ValueError(
                                f"Donor K/V head dimension at layer {layer_idx} ({donor_key.shape[3]}) "
                                f"does not match head_dim={head_dim}"
                            )
            if not self.enforce_eager:
                torch.compiler.cudagraph_mark_step_begin()
            set_forward_context_denoise_step_idx(step_index)
            # Checkpoint channel contract:
            # [noise/x_t(16), temporal_mask(4), image_latent(16)] -> 36.
            model_input = torch.cat((current_latents.to(dtype=condition.dtype), condition), dim=1)
            commit_probe = self.reuse_last_step_kv and step_index == 3 and not force_clean and block_hooks is None
            block_cache = self._block_cache(
                condition=condition, cache=cache, ar=ar, commit_current=commit_probe, camera_pose=camera_pose
            )
            timestep = torch.full((1,), timestep_value, device=self.device, dtype=torch.int64)
        except BaseException as exc:
            prep_exc = exc
        if _lingbot_any_rank_failed(prep_exc is not None, device=self.device):
            _raise_lingbot_synced_failure(prep_exc, "LingBot denoise probe preparation failed on another rank.")
        assert model_input is not None and timestep is not None
        flow_prediction: torch.Tensor | None = None
        end_exc: BaseException | None = None
        try:
            flow_prediction = self.transformer(
                hidden_states=model_input,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                camera_hidden_states=camera,
                cache=block_cache,
                start_frame=start_frame,
                update_cache=commit_probe,
                camera_modulation_cache=camera_cache,
                donor_kv=None if directive is None else directive.donor_kv,
                donor_weight=None if event is None else event.donor_weight,
                max_donor_share=None if directive is None else directive.max_donor_share,
                share_cap_temperature=0.5 if directive is None else directive.share_cap_temperature,
                active_layers=None if directive is None else directive.active_layers,
            )
            if flow_prediction.shape != current_latents.shape:
                raise RuntimeError(
                    "transformer flow prediction shape must match the 16-channel noise latent, "
                    f"got {tuple(flow_prediction.shape)} and {tuple(current_latents.shape)}."
                )
            if block_hooks is not None and event is not None:
                block_hooks.end_step(event, flow_prediction)
        except BaseException as exc:
            end_exc = exc
        if _is_lingbot_synced_failure(end_exc) or _lingbot_any_rank_failed(end_exc is not None, device=self.device):
            _raise_lingbot_synced_failure(end_exc, "LingBot denoise probe completion failed on another rank.")
        assert flow_prediction is not None
        return flow_prediction

    def apply_transition(
        self,
        current_latents: torch.Tensor,
        flow_prediction: torch.Tensor,
        sigma: float,
        *,
        next_sigma: float | None,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Invert the flow to x0, then re-noise at ``next_sigma``.

        ``next_sigma=None`` marks the final step, so where the caller sits in
        its own loop stays out of this function.
        """
        # The checkpoint's flow parameterization is inverted by
        # x0 = x_t - sigma * flow. Intermediate steps re-noise that x0
        # estimate at the next sigma; the final step keeps x0 as this
        # block's generated latent.
        # The native sampler performs the inversion in FP64 before returning
        # to the FP32 denoise state; rounding the multiply first changes x0.
        # Preserve the existing Ascend path: FP64 device arithmetic is not
        # supported there, and native precision parity is not validated.
        if current_latents.device.type not in ("cpu", "cuda"):
            x0 = current_latents - sigma * flow_prediction.float()
        else:
            x0 = (current_latents.double() - sigma * flow_prediction.double()).to(current_latents.dtype)
        if next_sigma is None:
            return x0
        noise = randn_tensor(current_latents.shape, generator=generator, device=self.device, dtype=torch.float32)
        return (1.0 - next_sigma) * x0 + next_sigma * noise

    def commit_block_kv(
        self,
        *,
        latents: torch.Tensor,
        condition: torch.Tensor,
        camera: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cache: LingBotTransformerCache | None,
        ar: ARBlockContext | None,
        start_frame: int,
        camera_cache: CameraModulationCache | None = None,
        camera_pose: torch.Tensor | None = None,
        force_clean: bool = False,
    ) -> None:
        """Write the finished block's clean x0 into KV and commit its pages.

        By default this is the fifth transformer call, at t=0. Experimental
        reuse only finalizes the pages written by the fourth probe. On the
        stepwise path both modes finalize from ``post_decode()``.
        ``camera_cache`` is as in ``probe_step``.
        """
        if self.reuse_last_step_kv and not force_clean:
            if ar is not None:
                ar.state.commit_paged_context(ar.branch)
            return
        # Commit K/V only for the final clean block, never for noisy probes.
        cache_input: torch.Tensor | None = None
        first_block_key = None
        build_generation = None
        store = self.first_block_kv
        prep_exc: BaseException | None = None
        try:
            cache_input = torch.cat((latents.to(dtype=condition.dtype), condition), dim=1)
            if store is not None and ar is not None and start_frame == 0:
                kv_cache = ar.state.kv_cache
                snapshot_bytes = (
                    2
                    * condition.shape[2]
                    * kv_cache.spec.chunk_size
                    * kv_cache.num_layers
                    * kv_cache.num_kv_heads
                    * kv_cache.head_size
                    * kv_cache.dtype.itemsize
                )
                if snapshot_bytes > store.max_bytes:
                    store = None
        except BaseException as exc:
            prep_exc = exc
        if _lingbot_any_rank_failed(prep_exc is not None, device=self.device):
            _raise_lingbot_synced_failure(prep_exc, "LingBot commit_block_kv preparation failed on another rank.")
        assert cache_input is not None
        if store is not None and ar is not None and start_frame == 0:
            kv_cache = ar.state.kv_cache
            snapshot = None
            lookup_exc: BaseException | None = None
            try:
                first_block_key = FirstBlockKVKey(
                    input_sha256=fingerprint_first_block_inputs(cache_input, prompt_embeds, camera),
                    model_identity=id(self.transformer),
                    model_revision=self.first_block_projection_revision,
                    branch=ar.branch,
                    token_count=condition.shape[2] * kv_cache.spec.chunk_size,
                    num_layers=kv_cache.num_layers,
                    local_heads=kv_cache.num_kv_heads,
                    head_size=kv_cache.head_size,
                    dtype=kv_cache.dtype,
                    device=kv_cache.device,
                )
                snapshot = store.lookup(first_block_key)
            except BaseException as exc:
                lookup_exc = exc
            any_failed, all_hit = _lingbot_first_block_consensus(
                lookup_exc is not None,
                snapshot is not None,
                device=self.device,
            )
            if any_failed:
                _raise_lingbot_synced_failure(lookup_exc, "LingBot first-block KV lookup failed on another rank.")
            if all_hit:
                assert snapshot is not None
                ar.state.restore_first_block(ar.branch, snapshot)
                store.record_restore(first_block_key)
                logger.info("LingBot first-block self K/V cache hit: %s", first_block_key.input_sha256[:12])
                return
        call_prep_exc: BaseException | None = None
        block_cache = None
        timestep: torch.Tensor | None = None
        try:
            if store is not None and first_block_key is not None:
                build_generation = store.begin_build(first_block_key)
            block_cache = self._block_cache(
                condition=condition, cache=cache, ar=ar, commit_current=True, camera_pose=camera_pose
            )
            timestep = torch.zeros(1, device=self.device, dtype=torch.float32)
        except BaseException as exc:
            call_prep_exc = exc
        if _lingbot_any_rank_failed(call_prep_exc is not None, device=self.device):
            _raise_lingbot_synced_failure(
                call_prep_exc, "LingBot commit_block_kv transformer preparation failed on another rank."
            )
        assert timestep is not None
        if not self.enforce_eager:
            torch.compiler.cudagraph_mark_step_begin()
        self.transformer(
            hidden_states=cache_input,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            camera_hidden_states=camera,
            cache=block_cache,
            start_frame=start_frame,
            update_cache=True,
            camera_modulation_cache=camera_cache,
        )
        if ar is not None:
            ar.state.commit_paged_context(ar.branch)
            if first_block_key is not None and build_generation is not None:
                assert store is not None
                layers = ar.state.snapshot_first_block(ar.branch, first_block_key.token_count)
                if store.publish(build_generation, first_block_key, layers):
                    logger.info("LingBot first-block self K/V cache published: %s", first_block_key.input_sha256[:12])

    def generate_block(
        self,
        *,
        condition: torch.Tensor,
        camera: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cache: LingBotTransformerCache | None,
        ar: ARBlockContext | None,
        start_frame: int,
        schedule: tuple[LingBotDMDStep, ...],
        generator: torch.Generator,
        progress_bar: TqdmProgressBar[Any],
        initial_latents: torch.Tensor | None = None,
        camera_pose: torch.Tensor | None = None,
        session_id: str = "",
        pose: CameraTrajectory | None = None,
        camera_actions: LingBotCameraActionFrames | None = None,
    ) -> torch.Tensor:
        """Request mode: all probes of one block, then its commit."""
        plan_exc: BaseException | None = None
        current_latents: torch.Tensor | None = None
        block_hooks: BlockHookContext | None = None
        try:
            block_shape = (1, self.transformer.config.out_channels, *condition.shape[2:5])
            current_latents = (
                randn_tensor(block_shape, generator=generator, device=self.device, dtype=torch.float32)
                if initial_latents is None
                else initial_latents
            )
            hook = self.ar_diffusion_hook
            if hook is not None:
                chunk_index = start_frame // condition.shape[2]
                block_hooks = BlockHookContext(
                    hook,
                    BlockPlannedEvent(
                        session_id or (ar.state.session_id if ar is not None else ""),
                        chunk_index,
                        start_frame,
                        condition.shape[2],
                        current_latents,
                        pose if pose is not None else camera_pose,
                        camera_actions,
                        chunk_index,
                        ar.state if ar is not None else cache,
                    ),
                )
                current_latents = block_hooks.plan.latents
        except BaseException as exc:
            plan_exc = exc
        if _lingbot_any_rank_failed(plan_exc is not None, device=self.device):
            _raise_lingbot_synced_failure(plan_exc, "LingBot block planning failed on another rank.")
        assert current_latents is not None
        # Every forward below -- each probe and the commit -- reads the same camera trajectory, so the camera
        # injector is built once per block: one cache for the whole loop, exactly as the stepwise path holds
        # one per block across its separate calls.
        camera_cache = CameraModulationCache()
        for step_index, step in enumerate(schedule):
            flow_prediction = self.probe_step(
                current_latents=current_latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=cache,
                ar=ar,
                start_frame=start_frame,
                timestep_value=step.timestep,
                step_index=step_index,
                camera_cache=camera_cache,
                camera_pose=camera_pose,
                block_hooks=block_hooks,
                sigma=step.sigma,
                total_steps=len(schedule),
            )
            next_sigma = schedule[step_index + 1].noise_sigma if step_index + 1 < len(schedule) else None
            trans_exc: BaseException | None = None
            try:
                current_latents = self.apply_transition(
                    current_latents, flow_prediction, step.sigma, next_sigma=next_sigma, generator=generator
                )
                progress_bar.update()
            except BaseException as exc:
                trans_exc = exc
            if _lingbot_any_rank_failed(trans_exc is not None, device=self.device):
                _raise_lingbot_synced_failure(trans_exc, "LingBot denoise transition failed on another rank.")
        commit_exc: BaseException | None = None
        try:
            self.commit_block_kv(
                latents=current_latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=cache,
                ar=ar,
                start_frame=start_frame,
                camera_cache=camera_cache,
                camera_pose=camera_pose,
                force_clean=block_hooks is not None,
            )
            if block_hooks is not None:
                block_hooks.clean_commit(current_latents, kv_state=ar.state if ar is not None else cache)
        except BaseException as exc:
            commit_exc = exc
        if _is_lingbot_synced_failure(commit_exc) or _lingbot_any_rank_failed(
            commit_exc is not None, device=self.device
        ):
            _raise_lingbot_synced_failure(commit_exc, "LingBot block commit failed on another rank.")
        return current_latents
