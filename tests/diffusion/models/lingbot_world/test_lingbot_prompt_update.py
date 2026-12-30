# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import multiprocessing as mp
import time
import unittest
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

import pytest
import torch

from vllm_omni.diffusion.attention.conditioning import ConditioningKVScope, TensorConditioningKVStorage
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.interaction.modality_handlers.camera import CameraPose, CameraSession
from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
from vllm_omni.diffusion.models.lingbot_world import dmd_block as lingbot_dmd_block
from vllm_omni.diffusion.models.lingbot_world import pipeline as lingbot_pipeline
from vllm_omni.diffusion.models.lingbot_world import transformer as lingbot_transformer
from vllm_omni.diffusion.models.lingbot_world.camera import CameraTrajectory
from vllm_omni.diffusion.models.lingbot_world.dmd_block import (
    ARBlockContext,
    LingBotDMDBlockRunner,
    LingBotDMDStep,
)
from vllm_omni.diffusion.models.lingbot_world.pipeline import (
    LingBotWorldCausalDMDPipeline,
    _lingbot_any_rank_failed,
    _LingBotARSessionState,
    _LingBotRequestInputs,
)
from vllm_omni.diffusion.models.lingbot_world.transformer import (
    CausalLingBotWorldTransformer3DModel,
    LingBotAttentionCache,
    LingBotCrossAttention,
    LingBotSelfAttention,
    LingBotTransformerCache,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput
from vllm_omni.diffusion.worker import diffusion_model_runner as model_runner_module
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState, StepWait
from vllm_omni.experimental.ar_diffusion.kv_cache.first_block import FirstBlockKVKey, fingerprint_first_block_inputs
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import ARDiffusionPagedLayerInputs
from vllm_omni.experimental.ar_diffusion.spi import (
    ARDiffusionSessionHook,
    ARDiffusionSessionStateBlob,
    BlockExecutionDirective,
    BlockHookContext,
    BlockKVSnapshot,
    BlockPlannedEvent,
    CanonicalBlockInputs,
    ShardingMetadata,
    WindowKVSnapshot,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@dataclass
class _TestOdConfig:
    streaming_output: bool = False


@dataclass
class _TestCrossAttn:
    num_local_heads: int = 1
    head_dim: int = 2
    norm_k: torch.nn.Module = field(default_factory=torch.nn.Identity)
    k: torch.nn.Module = field(default_factory=torch.nn.Identity)
    v: torch.nn.Module = field(default_factory=torch.nn.Identity)


@dataclass
class _TestBlock:
    cross_attn: _TestCrossAttn = field(default_factory=_TestCrossAttn)


@dataclass
class _TestTransformerConfig:
    num_frames_per_block: int = 3
    patch_size: tuple[int, int, int] = (1, 1, 1)
    out_channels: int = 1
    sink_size: int = 3


@dataclass
class _TestTransformer:
    config: _TestTransformerConfig
    dtype: torch.dtype
    ar_diffusion_sharding: ShardingMetadata | type[ShardingMetadata]
    blocks: list[_TestBlock]
    text_embedding: Mock
    allocate_cache: Callable[..., Any] | None = None


@dataclass
class _TestDmdRunner:
    probe_step: Callable[..., Any]
    commit_block_kv: Callable[..., Any]


@dataclass
class _TestWindowBoundary:
    completed_chunks: int = 0


@dataclass
class _TestKVSpec:
    chunk_size: int = 4


@dataclass
class _TestKVCache:
    spec: _TestKVSpec = field(default_factory=_TestKVSpec)
    num_layers: int = 1
    num_kv_heads: int = 1
    head_size: int = 4
    block_size: int = 1
    dtype: torch.dtype = torch.float32
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


@dataclass
class _TestARState:
    session_id: str = "s"
    num_layers: int = 1
    kv_cache: Any = None
    conditioning_kv: ConditioningKVScope | None = None
    completed_chunks: int = 0
    get_kv_caches: Callable[..., list[Any]] = field(default_factory=lambda: (lambda *args, **kwargs: []))
    commit_paged_context: Callable[[str], None] = field(default_factory=lambda: (lambda branch: None))
    clear_cross_attention: Callable[[], None] = field(default_factory=lambda: (lambda: None))
    restore_first_block: Mock = field(default_factory=Mock)
    snapshot_first_block: Callable[..., Any] | None = None
    snapshot_window_kv: Mock = field(default_factory=lambda: Mock(return_value=None))
    prepare_window_restore: Mock | None = None
    reset: Mock = field(default_factory=Mock)

    def _require_window_boundary(self, branch: str) -> _TestWindowBoundary:
        del branch
        return _TestWindowBoundary(completed_chunks=self.completed_chunks)

    def adapter(self, branch: str) -> _TestWindowBoundary:
        del branch
        return _TestWindowBoundary(completed_chunks=self.completed_chunks)


@dataclass
class _TestInputBatch:
    execution_batch: Any = None


@dataclass
class _TestTokenBatch:
    input_ids: list[list[str]]


@dataclass
class _TestDistGroup:
    world_size: int = 1
    device_group: Any = field(default_factory=object)
    cpu_group: Any = field(default_factory=object)

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        return input_


@dataclass
class _PreparedWindowRestore:
    commit: Mock = field(default_factory=Mock)
    abort: Mock = field(default_factory=Mock)


@dataclass
class _TestCoordinator:
    has_modality: Callable[[str], bool]


@dataclass
class _TestInteractionCoordinator:
    maybe_prepare_initial_session: Callable[..., None] = field(default_factory=lambda: (lambda *args, **kwargs: None))


@dataclass
class _WaitPipeline:
    ar_diffusion_step_wait: Callable[[Any], StepWait]


@dataclass
class _WaitRunner:
    pipeline: _WaitPipeline
    state_cache: dict[str, Any]


@dataclass
class _TestARSubRunner:
    is_request_released: Callable[[str], bool]


@dataclass
class _ReleaseCheckRunner:
    state_cache: dict[str, Any]
    _ar_diffusion_runner: _TestARSubRunner | None = None


@dataclass
class _ReleaseCheckSubclassRunner(_ReleaseCheckRunner):
    is_request_released: Callable[[str], bool] = field(default_factory=lambda: (lambda req_id: False))


@dataclass
class _TestSelfAttn:
    num_sp_heads: int = 2
    head_dim: int = 8
    ulysses_world_size: int = 2
    ulysses_rank: int = 0


@dataclass
class _TestPauseState:
    chunk_index: int
    pending_chunk_boundary: bool
    sampling: OmniDiffusionSamplingParams


@dataclass
class _TestPauseRunner:
    state_cache: dict[str, _TestPauseState]
    od_config: _TestOdConfig
    pipeline: Any
    verify_pause_boundary_mock: Mock | None = None
    check_request_released_mock: Mock | None = None


@dataclass
class _TestWorkerStub:
    model_runner: Any


class TestLingBotPromptUpdate(unittest.TestCase):
    def setUp(self):
        pipe = LingBotWorldCausalDMDPipeline.__new__(LingBotWorldCausalDMDPipeline)
        torch.nn.Module.__init__(pipe)
        self.pipe = pipe
        pipe.device = torch.device("cpu")
        pipe.od_config = _TestOdConfig()
        pipe._conditioning_projection_revision = 0
        cross = _TestCrossAttn()
        pipe.transformer = _TestTransformer(
            config=_TestTransformerConfig(),
            dtype=torch.float32,
            ar_diffusion_sharding=ShardingMetadata,
            blocks=[_TestBlock(cross_attn=cross)],
            text_embedding=Mock(side_effect=torch.nn.Identity()),
        )
        pipe._ar_sessions = {"s": _LingBotARSessionState()}
        pipe._streaming_decode_states = {}
        pipe._next_condition_chunk = lambda *args, **kwargs: (torch.ones(1, 1, 3, 1, 1), [])
        self.replay: list[torch.Tensor] = []
        storage = TensorConditioningKVStorage(device=pipe.device, dtype=torch.float32, num_layers=1)
        scope = ConditioningKVScope(storage, "s", num_layers=1)
        pipe._decode_chunk_to_pixels = lambda *args, **kwargs: torch.zeros(3, 1, 1, 3, dtype=torch.uint8)
        pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=lambda **kw: self.replay.append(kw["prompt_embeds"]),
        )
        pipe._ar_diffusion_kv_state = _TestARState(
            kv_cache=storage,
            conditioning_kv=scope,
            clear_cross_attention=scope.invalidate,
        )
        generator = torch.Generator().manual_seed(7)
        inputs = _LingBotRequestInputs(
            prompt="A",
            image=torch.zeros(1),
            camera_trajectory=None,
            camera_actions=None,
            camera_action_script=None,
            height=16,
            width=16,
            num_frames=57,
            num_latent_frames=15,
            output_type="pil",
            max_sequence_length=4,
            flow_shift=5.0,
            generator=generator,
        )
        self.a = torch.ones(1, 4, 2)
        self.b = self.a * 2
        self.state = StepRequestState(
            request_id="s",
            chunk_num_steps=1,
            prompt_embeds=self.a,
            chunk_index=0,
            total_chunks=5,
            interaction_sessions={},
            sampling=OmniDiffusionSamplingParams(generator=generator, extra_args={"stream_request_id": "stream"}),
            extra=dict(
                inputs=inputs,
                dtype=torch.float32,
                block_frames=3,
                schedule=[LingBotDMDStep(1, 0.5, 0.5)],
                initial_noise=torch.ones(1, 1, 15, 1, 1),
                camera_embedding_cache=torch.ones(1, 1, 15, 1, 1),
                camera_trajectory_cache=CameraTrajectory(torch.eye(4).repeat(15, 1, 1), torch.ones(15, 4)),
            ),
        )

    def test_switch_and_reset_reach_denoising(self):
        pipe, state = self.pipe, self.state
        for i, (text, embeds) in enumerate(zip("ABBAA", (self.a, self.b, self.b, self.a, self.a), strict=True)):
            self.assertEqual(state.chunk_index, i)
            if i in (1, 3):
                pipe.bind_step_prompt(state, f"  {text} ", embeds)
            pipe.prepare_next_chunk(state)
            actual, caches = pipe.denoise_step(_TestInputBatch(), states=[state])
            self.assertIs(actual, embeds)
            torch.testing.assert_close(caches[0].key.flatten(2), embeds)
            torch.testing.assert_close(caches[0].value.flatten(2), embeds)
            self.assertEqual(state.extra["inputs"].prompt, text)
            key = (text, 4, "torch.float32")
            self.assertEqual(pipe._ar_sessions["s"].text_cache_key, key)
            self.assertEqual(pipe.transformer.text_embedding.call_count, (1, 2, 2, 3, 3)[i])
            with self.assertRaisesRegex(RuntimeError, "chunk boundary"):
                pipe.bind_step_prompt(state, "changed", self.b)
            metadata = pipe.post_decode(state).output["metadata"]["stream"]
            self.assertEqual(metadata["commit_epoch"], i + 1)
            self.assertEqual(metadata["model_commit_cursor"], (i + 1) * 3)
            self.assertEqual(metadata["pause_boundary"], i < 4)

    def test_token_limit_includes_special_tokens(self):
        def tokenize(texts, *, padding, truncation, add_special_tokens):
            self.assertFalse(truncation or padding)
            return _TestTokenBatch(input_ids=[texts[0].split() + ["eos"] * int(add_special_tokens)])

        self.pipe.tokenizer = tokenize
        self.pipe.encode_prompt = lambda text, **kwargs: (text, kwargs)
        self.assertEqual(
            self.pipe.encode_prompt_update(" a   b c ", max_sequence_length=4),
            ("a b c", dict(max_sequence_length=4, dtype=torch.float32)),
        )
        for text in ("  ", "a b c d"):
            with self.assertRaises(ValueError):
                self.pipe.encode_prompt_update(text, max_sequence_length=4)

    def checkpoint(self, history, text):
        block = torch.ones(1, 1, 3, 1, 1)
        n = len(history)
        return ARDiffusionSessionStateBlob(
            "lingbot_world",
            "old",
            n,
            n,
            torch.Generator().get_state(),
            ShardingMetadata(),
            mode="cold",
            canonical_latents=torch.cat([block] * n, dim=2),
            canonical_inputs=tuple(CanonicalBlockInputs(t, condition=block, camera=block) for t in history),
            text_key=(text, 4, "torch.float32"),
        )

    def test_restore_while_replaced_and_after_reset(self):
        for history, text in (((self.a, self.b), "B"), ((self.a, self.b, self.a), "A")):
            with self.subTest(text=text):
                self.replay.clear()
                self.pipe.restore_session_state(
                    self.checkpoint(history, text),
                    step_state=self.state,
                    active_prompt=text,
                    active_prompt_embeds=history[-1],
                )
                self.assertEqual(len(self.replay), len(history))
                for actual, expected in zip(self.replay, history, strict=True):
                    torch.testing.assert_close(actual, expected)
                self.assertEqual(self.state.extra["inputs"].prompt, text)
                self.pipe.prepare_next_chunk(self.state)
                torch.testing.assert_close(self.state.extra["ar_cross_attention"][0].key.flatten(2), history[-1])
                self.pipe._ar_sessions["s"].pending_encoder_cache = None

    def test_invalid_restore_has_no_side_effects(self):
        blob = self.checkpoint((self.a, self.b), "B")
        for key in (None, ("A", 4, "torch.float32"), ("B", 5, "torch.float32"), ("B", 4, "torch.float16")):
            with self.assertRaises(ValueError):
                self.pipe.restore_session_state(
                    replace(blob, text_key=key), step_state=self.state, active_prompt="B", active_prompt_embeds=self.b
                )
        self.assertEqual(self.state.extra["inputs"].prompt, "A")
        self.assertIs(self.state.prompt_embeds, self.a)
        self.assertFalse(self.replay)

    def test_cold_replay_reuses_content_equal_prompt_embeds(self):
        seen_caches: list[list[object]] = []
        seen_first_entries: list[object] = []

        def record_commit(**kw):
            cross = kw["cache"].cross_attention
            seen_caches.append(cross)
            seen_first_entries.append(cross[0])
            if cross[0] is None:
                cross[0] = f"kv-{len(seen_caches)}"
            self.replay.append(kw["prompt_embeds"])

        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=record_commit,
        )
        history = (self.a, self.a.clone(), self.b, self.b.clone())
        self.pipe.restore_session_state(
            self.checkpoint(history, "B"),
            step_state=self.state,
            active_prompt="B",
            active_prompt_embeds=history[-1],
        )
        self.assertEqual(len(seen_caches), 4)
        self.assertIs(seen_caches[0], seen_caches[1])
        self.assertEqual(seen_first_entries, [None, "kv-1", None, "kv-3"])
        self.assertIsNot(seen_caches[1], seen_caches[2])
        self.assertIs(seen_caches[2], seen_caches[3])
        self.assertEqual(len(seen_caches[0]), 0)
        self.assertEqual(len(seen_caches[2]), 0)

    def test_restore_clears_stale_chunk_tensors(self):
        for stale_key in ("condition", "camera", "camera_cache", "retrieval_pose"):
            self.state.extra[stale_key] = object()
        self.pipe.restore_session_state(
            self.checkpoint((self.a, self.b), "B"),
            step_state=self.state,
            active_prompt="B",
            active_prompt_embeds=self.b,
        )
        for stale_key in ("condition", "camera", "camera_cache", "retrieval_pose"):
            self.assertNotIn(stale_key, self.state.extra)

    def test_checkpoint_rejects_interactive_camera_session(self):
        self.pipe._ar_sessions["s"] = _LingBotARSessionState(next_chunk_index=1)
        self.pipe._ar_diffusion_kv_state.completed_chunks = 3
        self.state.chunk_index = 1
        self.state.extra["camera_tail"] = None
        self.state.extra["camera_pitch"] = 0.0
        self.state.interaction_sessions["camera"] = CameraSession(
            current_pose=CameraPose(translation=(1.0, 0.0, 0.0)),
            has_received_input=True,
        )
        with self.assertRaisesRegex(RuntimeError, "CameraSession"):
            self.pipe.export_session_state(step_state=self.state)
        blob = self.checkpoint((self.a,), "A")
        with self.assertRaisesRegex(RuntimeError, "CameraSession"):
            self.pipe.restore_session_state(blob, step_state=self.state)

    def test_any_rank_failed_helper_and_pre_collective_barriers(self):
        self.assertFalse(_lingbot_any_rank_failed(False))
        self.assertTrue(_lingbot_any_rank_failed(True))

        single_group = _TestDistGroup(world_size=1)
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce") as all_reduce,
        ):
            self.assertFalse(_lingbot_any_rank_failed(False, device=torch.device("cpu")))
            all_reduce.assert_not_called()

        multi_group = _TestDistGroup(world_size=2)

        def peer_failed(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, multi_group.device_group)
            tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=multi_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=peer_failed),
        ):
            self.assertTrue(_lingbot_any_rank_failed(False, device=torch.device("cpu")))

        # Peer failure in post_decode prevents _decode_chunk_to_pixels from running.
        decode_mock = Mock()
        self.pipe._decode_chunk_to_pixels = decode_mock
        self.pipe.prepare_next_chunk(self.state)
        self.state.latents = torch.zeros(1, 1, 3, 1, 1)
        with patch.object(lingbot_pipeline, "_lingbot_any_rank_failed", side_effect=[False, True]):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.post_decode(self.state)
        decode_mock.assert_not_called()

        # Request-mode forward closes cache.worldkv deterministically on block-loop failure.
        worldkv_mock = Mock()
        self.pipe.vae_scale_factor_spatial = 8
        self.pipe._parse_request = lambda req: _LingBotRequestInputs(
            prompt="A",
            image=torch.zeros(1, 3, 16, 16),
            camera_trajectory=CameraTrajectory(torch.eye(4).repeat(5, 1, 1), torch.ones(5, 4)),
            camera_actions=None,
            camera_action_script=None,
            height=16,
            width=16,
            num_frames=5,
            num_latent_frames=3,
            output_type="latent",
            max_sequence_length=4,
            flow_shift=5.0,
            generator=torch.Generator().manual_seed(0),
        )
        self.pipe._ar_diffusion_kv_state = None
        self.pipe.encode_prompt = lambda *args, **kwargs: self.a
        self.pipe._prepare_condition = lambda *args, **kwargs: torch.zeros(1, 20, 3, 2, 2)
        self.pipe._prepare_camera = lambda *args, **kwargs: (torch.zeros(1, 384, 3, 2, 2), None)
        self.pipe.transformer.allocate_cache = lambda **kwargs: LingBotTransformerCache(
            self_attention=[], cross_attention=[], worldkv=worldkv_mock
        )
        self.pipe._generate_block = Mock(side_effect=RuntimeError("boom"))
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.pipe.forward(
                OmniDiffusionRequest(prompt="A", sampling_params=OmniDiffusionSamplingParams(), request_id="r")
            )
        worldkv_mock.close.assert_called_once()

        # export_session_state and restore_session_state propagate peer failure uniformly.
        self.pipe._ar_diffusion_kv_state = _TestARState(completed_chunks=3)
        self.pipe._ar_sessions["s"] = _LingBotARSessionState(next_chunk_index=1)
        self.state.chunk_index = 1
        self.state.extra["camera_tail"] = None
        self.state.extra["camera_pitch"] = 0.0
        with patch.object(lingbot_pipeline, "_lingbot_any_rank_failed", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.export_session_state(
                    step_state=self.state,
                    mode="cold",
                    canonical_latents=torch.ones(1, 1, 3, 1, 1),
                    canonical_inputs=(
                        CanonicalBlockInputs(
                            self.a, condition=torch.ones(1, 1, 3, 1, 1), camera=torch.ones(1, 1, 3, 1, 1)
                        ),
                    ),
                )
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(self.checkpoint((self.a,), "A"), step_state=self.state)

    def test_first_block_kv_consensus_prevents_sp_split_brain(self):
        transformer = Mock(side_effect=lambda **kwargs: None)
        transformer.config = _TestTransformerConfig()
        transformer.worldkv_config = None
        runner = LingBotDMDBlockRunner(
            transformer,
            device=torch.device("cpu"),
            enforce_eager=True,
            first_block_kv_cpu_limit_bytes=1 << 20,
        )
        latents = torch.zeros(1, 1, 3, 2, 2)
        condition = torch.zeros(1, 2, 3, 2, 2)
        camera = torch.zeros(1, 4, 3, 2, 2)
        prompt_embeds = torch.zeros(1, 2, 4)
        cache_input = torch.cat((latents.to(dtype=condition.dtype), condition), dim=1)
        kv_cache = _TestKVCache()
        ar_state = _TestARState(
            kv_cache=kv_cache,
            snapshot_first_block=Mock(return_value=((torch.zeros(12, 1, 4), torch.zeros(12, 1, 4)),)),
        )
        ar = ARBlockContext(state=ar_state, cross_attention=[None], branch="main")
        key = FirstBlockKVKey(
            input_sha256=fingerprint_first_block_inputs(cache_input, prompt_embeds, camera),
            model_identity=id(transformer),
            model_revision=0,
            branch="main",
            token_count=12,
            num_layers=1,
            local_heads=1,
            head_size=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        gen = runner.first_block_kv.begin_build(key)
        self.assertTrue(runner.first_block_kv.publish(gen, key, ((torch.zeros(12, 1, 4), torch.zeros(12, 1, 4)),)))

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        def peer_missed(tensor, *, op, group):
            if op == torch.distributed.ReduceOp.MIN:
                tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=peer_missed),
        ):
            runner.commit_block_kv(
                latents=latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=None,
                ar=ar,
                start_frame=0,
            )
        ar_state.restore_first_block.assert_not_called()
        transformer.assert_called_once()

        seen_min = 0

        def all_ranks_hit(tensor, *, op, group):
            nonlocal seen_min
            if op == torch.distributed.ReduceOp.MIN:
                seen_min += 1

        transformer.reset_mock()
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=all_ranks_hit),
        ):
            runner.commit_block_kv(
                latents=latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=None,
                ar=ar,
                start_frame=0,
            )
        self.assertEqual(seen_min, 1)
        ar_state.restore_first_block.assert_called_once()
        transformer.assert_not_called()

    def test_unused_reprime_helper_removed(self):
        self.assertFalse(hasattr(LingBotWorldCausalDMDPipeline, "_reprime_streaming_decoder"))
        self.assertTrue(hasattr(lingbot_dmd_block, "_lingbot_first_block_consensus"))

    def test_warm_restore_peer_failure_aborts_without_resetting_prior_kv(self):
        prepared = _PreparedWindowRestore()
        reset = Mock()
        self.pipe._ar_diffusion_kv_state.prepare_window_restore = Mock(return_value=prepared)
        self.pipe._ar_diffusion_kv_state.reset = reset
        prior_session = self.pipe._ar_sessions["s"]
        warm_window = WindowKVSnapshot(
            branch="main",
            num_layers=1,
            local_heads=1,
            head_size=2,
            dtype=torch.float32,
            chunk_size=3,
            num_computed_tokens=3,
            completed_chunks=3,
            compacted_tokens=0,
            layers=((torch.zeros(3, 1, 2), torch.zeros(3, 1, 2)),),
            sharding=ShardingMetadata(),
        )
        warm_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=1,
            commit_epoch=1,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="warm",
            window_kv=warm_window,
            text_key=("A", 4, "torch.float32"),
        )
        with patch.object(lingbot_pipeline, "_lingbot_any_rank_failed", side_effect=[False, True]):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(warm_blob, step_state=self.state)
        prepared.abort.assert_called_once()
        prepared.commit.assert_not_called()
        reset.assert_not_called()
        self.assertIs(self.pipe._ar_sessions["s"], prior_session)
        self.assertEqual(self.state.chunk_index, 0)

    def test_cold_replay_clears_cross_attention_before_allocating_replay_cache(self):
        self.pipe._ar_text_caches(self.a, condition_revision=("A", 4, "torch.float32"))
        storage = self.pipe._ar_diffusion_kv_state.kv_cache
        self.assertEqual(len(storage._entries), 1)
        observed_active_entries: list[int] = []
        observed_caches: list[list[object]] = []

        def record_commit(**kw):
            observed_active_entries.append(len(storage._entries))
            cross = kw["cache"].cross_attention
            observed_caches.append(cross)
            if cross[0] is None:
                cross[0] = torch.ones(1, 4, 2)
            self.replay.append(kw["prompt_embeds"])

        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=record_commit,
        )
        self.pipe.restore_session_state(
            self.checkpoint((self.a, self.b), "B"),
            step_state=self.state,
            active_prompt="B",
            active_prompt_embeds=self.b,
        )
        self.assertEqual(observed_active_entries, [0, 0])
        self.assertEqual(len(observed_caches[0]), 0)
        self.assertEqual(len(observed_caches[1]), 0)

    def test_scripted_camera_session_passes_checkpoint_validation(self):
        self.pipe._ar_sessions["s"] = _LingBotARSessionState(next_chunk_index=1)
        self.pipe._ar_diffusion_kv_state.completed_chunks = 3
        self.state.chunk_index = 1
        self.state.extra["camera_tail"] = None
        self.state.extra["camera_pitch"] = 0.0
        self.pipe._interaction_coordinator = _TestCoordinator(has_modality=lambda modality: modality == "camera")
        self.state.interaction_sessions["camera"] = CameraSession(
            last_absolute_poses=torch.eye(4).repeat(3, 1, 1),
            has_received_input=False,
        )
        block = torch.ones(1, 1, 3, 1, 1)
        blob = self.pipe.export_session_state(
            step_state=self.state,
            mode="cold",
            canonical_latents=block,
            canonical_inputs=(CanonicalBlockInputs(self.a, condition=block, camera=block),),
        )
        self.assertEqual(blob.chunk_index, 1)

    def test_runner_defers_chunk_boundary_on_pause_boundary(self):
        from tests.diffusion.test_diffusion_step_pipeline import (
            _make_runner,
            _make_scheduler_output,
            _make_step_request,
            _noop_forward_context,
            _OneStepInteractiveChunkPipeline,
        )
        from vllm_omni.diffusion.data import DiffusionOutput
        from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
        from vllm_omni.diffusion.worker import diffusion_model_runner as model_runner_module

        class _PauseBoundaryPipeline(_OneStepInteractiveChunkPipeline):
            def __init__(self):
                super().__init__()
                self.apply_calls = 0
                self.prepare_next_calls = 0

            def peek_chunk_media(self, state):
                del state
                return ChunkMediaSpec(num_media_frames=4, fps=4.0, num_latent_frames=3)

            def apply_interaction_at_chunk_boundary(self, state):
                del state
                self.apply_calls += 1

            def prepare_next_chunk(self, state):
                del state
                self.prepare_next_calls += 1

            def post_decode(self, state, **kwargs):
                del kwargs
                state.chunk_index += 1
                state.step_in_chunk = 0
                return DiffusionOutput(
                    output={"payload": {}, "metadata": {"stream": {"pause_boundary": True}}},
                    chunk_index=0,
                    total_chunks=3,
                    finished=False,
                )

        runner = _make_runner()
        runner.od_config.streaming_output = True
        pipeline = _PauseBoundaryPipeline()
        runner.pipeline = pipeline
        runner._interaction_coordinator = _TestInteractionCoordinator()
        req = _make_step_request(num_inference_steps=1)
        req.sampling_params.streaming_buffer_seconds = None
        with patch.object(model_runner_module, "set_forward_context", _noop_forward_context):
            model_runner_module.DiffusionModelRunner.execute_stepwise(
                runner,
                _make_scheduler_output(req, step_id=0),
            )
        state = runner.state_cache[req.request_id]
        self.assertTrue(state.pending_chunk_boundary)
        self.assertEqual(pipeline.apply_calls, 0)
        # Initial prepare_next_chunk ran once before step 0, but NOT eagerly after pause_boundary=True.
        self.assertEqual(pipeline.prepare_next_calls, 1)

    def test_dit_failure_and_wait_consensus_and_transformer_pre_qkv_validation(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        def peer_failed(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch.object(model_runner_module.current_omni_platform, "is_available", return_value=False),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_pp_group", return_value=single_group),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_cfg_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=peer_failed),
        ):
            self.assertTrue(model_runner_module._dit_any_rank_failed(False))

        # _apply_step_wait rejects mismatched StepWait across ranks.
        runner = _WaitRunner(
            pipeline=_WaitPipeline(ar_diffusion_step_wait=lambda state: StepWait(timeout_seconds=1.0)),
            state_cache={"req-1": object()},
        )
        scheduled = DiffusionSchedulerOutput(
            step_id=0,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(request_ids=["req-1"]),
            finished_req_ids=set(),
            num_running_reqs=1,
            num_waiting_reqs=0,
        )
        out = BatchRunnerOutput.from_list([RunnerOutput("req-1", finished=False, result=DiffusionOutput())])

        def mismatched_wait(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            # Simulate another rank returning StepWait(timeout_seconds=2.0) on the bounds collective.
            if tensor.ndim == 2:
                tensor[0, 3] = 2.0

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch.object(model_runner_module.current_omni_platform, "is_available", return_value=False),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_pp_group", return_value=single_group),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_cfg_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=mismatched_wait),
        ):
            with self.assertRaisesRegex(RuntimeError, "Inconsistent step wait decision"):
                model_runner_module.DiffusionModelRunner._apply_step_wait(runner, scheduled, out)

        # LingBotSelfAttention validates donor_weight / update_cache / cache before _stock_qkv.
        attn = LingBotSelfAttention.__new__(LingBotSelfAttention)
        torch.nn.Module.__init__(attn)
        attn.ulysses_world_size = 2
        attn._stock_qkv = Mock(side_effect=AssertionError("_stock_qkv must not run on invalid inputs"))
        hidden = torch.zeros(1, 2, 16)
        empty_cache = LingBotTransformerCache(self_attention=[], cross_attention=[])
        with self.assertRaises(ValueError):
            attn.forward(hidden, cache=None, current_start=0, sink_tokens=0)
        with self.assertRaises(ValueError):
            attn.forward(
                hidden,
                cache=empty_cache,
                current_start=0,
                sink_tokens=0,
                update_cache=True,
                donor_kv=(torch.zeros(1), torch.zeros(1)),
                donor_weight=1.0,
            )
        with self.assertRaises(ValueError):
            attn.forward(
                hidden,
                cache=empty_cache,
                current_start=0,
                sink_tokens=0,
                update_cache=False,
                donor_kv=(torch.zeros(1), torch.zeros(1)),
                donor_weight=-1.0,
            )
        attn._stock_qkv.assert_not_called()

    def test_probe_step_and_transformer_pre_collective_donor_validation_sp_agreement(self):
        class _ValidDonorHook(ARDiffusionSessionHook):
            def __init__(self, directive: BlockExecutionDirective) -> None:
                self._directive = directive

            def on_block_planned(self, event: BlockPlannedEvent) -> BlockExecutionDirective:
                del event
                return self._directive

        donor_kv = BlockKVSnapshot(
            layers=((torch.zeros(1, 12, 1, 4), torch.zeros(1, 12, 1, 4)),),
            start_frame=0,
            num_frames=3,
            tokens_per_frame=4,
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            dtype=torch.float32,
        )
        valid_directive = BlockExecutionDirective(
            donor_kv=donor_kv,
            active_layers=frozenset({0}),
            step_attention_weights={0: 0.5},
        )
        event = BlockPlannedEvent(
            session_id="s",
            chunk_index=0,
            start_frame=0,
            num_frames=3,
            latents=torch.zeros(1, 1, 3, 2, 2),
            pose=None,
            camera_actions=None,
            commit_epoch=0,
            kv_state=None,
        )
        ar = ARBlockContext(state=_TestARState(kv_cache=_TestKVCache()), cross_attention=[None], branch="main")
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        transformer = Mock(side_effect=AssertionError("transformer must not run on validation failure"))
        transformer.config = _TestTransformerConfig()
        transformer.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        transformer.worldkv_config = None
        transformer._validate_donor_kv = Mock(return_value=None)
        runner = LingBotDMDBlockRunner(transformer, device=torch.device("cpu"), enforce_eager=True)
        cache = LingBotTransformerCache(self_attention=[None], cross_attention=[None])
        camera = torch.zeros(1, 4, 3, 2, 2)
        latents = torch.zeros(1, 1, 3, 2, 2)
        condition = torch.zeros(1, 2, 3, 2, 2)
        prompt_embeds = torch.zeros(1, 2, 4)

        # Rank 0 has a valid directive, while rank 1 fails pre-collective donor validation.
        hook_ctx_rank0 = BlockHookContext(_ValidDonorHook(valid_directive), event)

        def peer_failed(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=peer_failed),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                runner.probe_step(
                    current_latents=latents,
                    condition=condition,
                    camera=camera,
                    prompt_embeds=prompt_embeds,
                    cache=cache,
                    ar=ar,
                    start_frame=0,
                    timestep_value=100,
                    step_index=0,
                    block_hooks=hook_ctx_rank0,
                    total_steps=1,
                    sigma=1.0,
                )
        transformer.assert_not_called()

        # Verify rank 1's mismatched donor_kv.sharding or out-of-range active_layers is caught locally
        # before any transformer collective runs.
        transformer._validate_donor_kv = Mock(side_effect=ValueError("donor sharding mismatch"))
        with self.assertRaisesRegex(ValueError, "donor sharding mismatch"):
            runner.probe_step(
                current_latents=latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=cache,
                ar=ar,
                start_frame=0,
                timestep_value=100,
                step_index=0,
                block_hooks=hook_ctx_rank0,
                total_steps=1,
                sigma=1.0,
            )
        transformer._validate_donor_kv = Mock(return_value=None)
        transformer.blocks = torch.nn.ModuleList([])
        with self.assertRaisesRegex(ValueError, "Invalid active donor layer selection"):
            runner.probe_step(
                current_latents=latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=cache,
                ar=ar,
                start_frame=0,
                timestep_value=100,
                step_index=0,
                block_hooks=hook_ctx_rank0,
                total_steps=1,
                sigma=1.0,
            )
        transformer.assert_not_called()

        # Direct CausalLingBotWorldTransformer3DModel.forward call also runs pre-collective agreement.
        model = CausalLingBotWorldTransformer3DModel.__new__(CausalLingBotWorldTransformer3DModel)
        torch.nn.Module.__init__(model)
        model.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        model._validate_inputs = Mock(return_value=None)
        model._validate_donor_kv = Mock(return_value=None)
        model._forward = Mock(side_effect=AssertionError("_forward must not run on peer failure"))
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=peer_failed),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                model.forward(
                    hidden_states=latents,
                    timestep=torch.tensor([100.0]),
                    encoder_hidden_states=prompt_embeds,
                    camera_hidden_states=camera,
                    donor_kv=donor_kv,
                    donor_weight=0.5,
                    active_layers=frozenset({0}),
                    cache=cache,
                    start_frame=0,
                    update_cache=False,
                )
        model._forward.assert_not_called()

    def test_non_root_rank_post_decode_emits_pause_boundary_and_runner_syncs_defer(self):
        from tests.diffusion.test_diffusion_step_pipeline import (
            _make_runner,
            _make_scheduler_output,
            _make_step_request,
            _noop_forward_context,
            _OneStepInteractiveChunkPipeline,
        )

        # Non-root SP rank omits video from payload yet still emits pause_boundary metadata.
        self.pipe._decode_chunk_to_pixels = lambda *args, **kwargs: None
        self.pipe.prepare_next_chunk(self.state)
        self.state.latents = torch.zeros(1, 1, 3, 1, 1)
        out = self.pipe.post_decode(self.state)
        self.assertEqual(out.output["payload"], {})
        self.assertEqual(out.output["metadata"]["stream"], {"commit_epoch": 1, "pause_boundary": True})

        # Runner synchronizes defer_next_chunk decision across world_group.
        class _NonRootChunkPipeline(_OneStepInteractiveChunkPipeline):
            supports_chunk_step_grouping = True

            def __init__(self):
                super().__init__()
                self.apply_calls = 0

            def peek_chunk_media(self, state):
                del state
                return ChunkMediaSpec(num_media_frames=4, fps=4.0, num_latent_frames=3)

            def apply_interaction_at_chunk_boundary(self, state):
                del state
                self.apply_calls += 1

            def post_decode(self, state, **kwargs):
                del kwargs
                state.chunk_index += 1
                state.step_in_chunk = 0
                return DiffusionOutput(
                    output={"payload": {}, "metadata": {"stream": {"pause_boundary": False}}},
                    chunk_index=0,
                    total_chunks=3,
                    finished=False,
                )

        runner = _make_runner()
        runner.od_config.streaming_output = True
        runner._chunk_step_grouping = True
        pipeline = _NonRootChunkPipeline()
        runner.pipeline = pipeline
        runner._interaction_coordinator = _TestInteractionCoordinator()
        req = _make_step_request(num_inference_steps=1)
        req.sampling_params.streaming_buffer_seconds = None
        world_group = _TestDistGroup(world_size=2)
        with (
            patch.object(model_runner_module, "set_forward_context", _noop_forward_context),
            patch.object(model_runner_module, "_dit_any_rank_failed", return_value=False),
            patch.object(model_runner_module, "get_chunk_consensus_world_group", return_value=world_group),
            patch.object(
                model_runner_module, "sync_chunk_step_decision", return_value=(True, False, False)
            ) as sync_decision,
        ):
            model_runner_module.DiffusionModelRunner.execute_stepwise(
                runner,
                _make_scheduler_output(req, step_id=0),
            )
        self.assertEqual(
            sync_decision.call_args_list[-1],
            call(world_group, local_proceed=False, local_failed=False),
        )
        self.assertTrue(runner.state_cache[req.request_id].pending_chunk_boundary)
        self.assertEqual(pipeline.apply_calls, 0)

    def test_runner_check_request_released(self):
        active_runner = _ReleaseCheckRunner(
            state_cache={"req-active": object()},
            _ar_diffusion_runner=_TestARSubRunner(is_request_released=lambda req_id: True),
        )
        self.assertFalse(model_runner_module.DiffusionModelRunner.check_request_released(active_runner, "req-active"))
        self.assertTrue(model_runner_module.DiffusionModelRunner.check_request_released(active_runner, "req-done"))

        subclass_runner = _ReleaseCheckSubclassRunner(
            state_cache={},
            is_request_released=lambda req_id: req_id == "req-done",
        )
        self.assertTrue(model_runner_module.DiffusionModelRunner.check_request_released(subclass_runner, "req-done"))
        self.assertFalse(model_runner_module.DiffusionModelRunner.check_request_released(subclass_runner, "req-other"))

        plain_runner = _ReleaseCheckRunner(state_cache={"req-active": object()})
        self.assertFalse(model_runner_module.DiffusionModelRunner.check_request_released(plain_runner, "req-active"))
        self.assertTrue(model_runner_module.DiffusionModelRunner.check_request_released(plain_runner, "req-done"))

    def test_donor_head_geometry_mismatch_rejected_pre_collective_with_sp_consensus(self):
        class _LayerWithAttn(torch.nn.Module):
            def __init__(self, self_attn: _TestSelfAttn) -> None:
                super().__init__()
                self.self_attn = self_attn

        class _AcceptHook(ARDiffusionSessionHook):
            def __init__(self, directive: BlockExecutionDirective) -> None:
                self._directive = directive

            def on_block_planned(self, event: BlockPlannedEvent) -> BlockExecutionDirective:
                del event
                return self._directive

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        model = CausalLingBotWorldTransformer3DModel.__new__(CausalLingBotWorldTransformer3DModel)
        torch.nn.Module.__init__(model)
        model.blocks = torch.nn.ModuleList([_LayerWithAttn(_TestSelfAttn(num_sp_heads=2, head_dim=8))])
        model.ar_diffusion_sharding = lambda: ShardingMetadata(sp_size=2, sp_rank=0)
        model._validate_inputs = Mock(return_value=None)
        model._forward = Mock(side_effect=AssertionError("_forward must not run on geometry mismatch"))

        latents = torch.zeros(1, 1, 3, 2, 2)
        condition = torch.zeros(1, 2, 3, 2, 2)
        camera = torch.zeros(1, 4, 3, 2, 2)
        prompt_embeds = torch.zeros(1, 2, 4)
        cache = LingBotTransformerCache(self_attention=[None], cross_attention=[None])

        bad_heads = BlockKVSnapshot(
            layers=((torch.zeros(1, 12, 1, 8), torch.zeros(1, 12, 1, 8)),),
            start_frame=0,
            num_frames=3,
            tokens_per_frame=4,
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            dtype=torch.float32,
        )
        bad_dim = replace(
            bad_heads,
            layers=((torch.zeros(1, 12, 2, 4), torch.zeros(1, 12, 2, 4)),),
        )
        valid = replace(
            bad_heads,
            layers=((torch.zeros(1, 12, 2, 8), torch.zeros(1, 12, 2, 8)),),
        )

        with self.assertRaisesRegex(ValueError, "num_sp_heads=2"):
            model.forward(
                hidden_states=latents,
                timestep=torch.tensor([100.0]),
                encoder_hidden_states=prompt_embeds,
                camera_hidden_states=camera,
                donor_kv=bad_heads,
                donor_weight=0.5,
                active_layers=frozenset({0}),
                cache=cache,
                start_frame=0,
                update_cache=False,
            )
        with self.assertRaisesRegex(ValueError, "head_dim=8"):
            model.forward(
                hidden_states=latents,
                timestep=torch.tensor([100.0]),
                encoder_hidden_states=prompt_embeds,
                camera_hidden_states=camera,
                donor_kv=bad_dim,
                donor_weight=0.5,
                active_layers=frozenset({0}),
                cache=cache,
                start_frame=0,
                update_cache=False,
            )
        model._forward.assert_not_called()

        # Also check DMDBlockRunner.probe_step catches geometry mismatch before calling transformer.
        probe_transformer = Mock(side_effect=AssertionError("transformer must not run on geometry mismatch"))
        probe_transformer.config = _TestTransformerConfig()
        probe_transformer.blocks = model.blocks
        probe_transformer.worldkv_config = None
        probe_transformer._validate_donor_kv = Mock(return_value=None)
        runner = LingBotDMDBlockRunner(probe_transformer, device=torch.device("cpu"), enforce_eager=True)
        ar = ARBlockContext(state=_TestARState(kv_cache=_TestKVCache()), cross_attention=[None], branch="main")
        event = BlockPlannedEvent(
            session_id="s",
            chunk_index=0,
            start_frame=0,
            num_frames=3,
            latents=latents,
            pose=None,
            camera_actions=None,
            commit_epoch=0,
            kv_state=None,
        )
        for bad_snapshot, pattern in ((bad_heads, "num_sp_heads=2"), (bad_dim, "head_dim=8")):
            hook_ctx = BlockHookContext(
                _AcceptHook(
                    BlockExecutionDirective(
                        donor_kv=bad_snapshot,
                        active_layers=frozenset({0}),
                        step_attention_weights={0: 0.5},
                    )
                ),
                event,
            )
            with self.assertRaisesRegex(ValueError, pattern):
                runner.probe_step(
                    current_latents=latents,
                    condition=condition,
                    camera=camera,
                    prompt_embeds=prompt_embeds,
                    cache=cache,
                    ar=ar,
                    start_frame=0,
                    timestep_value=100,
                    step_index=0,
                    block_hooks=hook_ctx,
                    total_steps=1,
                    sigma=1.0,
                )
        probe_transformer.assert_not_called()

        # Rank 0 valid donor still raises uniformly when peer rank fails geometry check.
        def peer_failed(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=peer_failed),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                model.forward(
                    hidden_states=latents,
                    timestep=torch.tensor([100.0]),
                    encoder_hidden_states=prompt_embeds,
                    camera_hidden_states=camera,
                    donor_kv=valid,
                    donor_weight=0.5,
                    active_layers=frozenset({0}),
                    cache=cache,
                    start_frame=0,
                    update_cache=False,
                )
        model._forward.assert_not_called()

        # LingBotSelfAttention.forward checks donor tensor shape before _stock_qkv.
        attn = LingBotSelfAttention.__new__(LingBotSelfAttention)
        torch.nn.Module.__init__(attn)
        attn.ulysses_world_size = 2
        attn.num_sp_heads = 2
        attn.head_dim = 8
        attn._stock_qkv = Mock(side_effect=AssertionError("_stock_qkv must not run on bad donor shape"))
        with self.assertRaisesRegex(ValueError, "num_sp_heads=2, head_dim=8"):
            attn.forward(
                torch.zeros(1, 2, 16),
                cache=cache,
                current_start=0,
                sink_tokens=0,
                update_cache=False,
                donor_kv=bad_heads.layers[0],
                donor_weight=0.5,
            )
        attn._stock_qkv.assert_not_called()

    def test_prepare_next_chunk_single_collective_on_early_rank_failure(self):
        class _CountingHook(ARDiffusionSessionHook):
            def __init__(self) -> None:
                self.calls = 0

            def on_block_planned(self, event: BlockPlannedEvent) -> BlockExecutionDirective | None:
                del event
                self.calls += 1
                return None

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        hook_rank1 = _CountingHook()
        self.pipe.set_ar_diffusion_hook(hook_rank1)
        self.pipe.prepare_next_chunk(self.state)
        # Rewind for two independent rank runs across prepare_next_chunk.
        self.pipe._ar_sessions["s"] = _LingBotARSessionState()
        self.state.chunk_index = 0
        self.state.extra.pop("ar_diffusion_block_hooks", None)
        hook_rank1.calls = 0

        rank0_calls = 0

        def rank0_all_reduce(tensor, *, op, group):
            nonlocal rank0_calls
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, sp_group.device_group)
            rank0_calls += 1
            self.assertEqual(int(tensor.item()), 1)

        rank1_calls = 0

        def rank1_all_reduce(tensor, *, op, group):
            nonlocal rank1_calls
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, sp_group.device_group)
            rank1_calls += 1
            self.assertEqual(int(tensor.item()), 0)
            tensor.fill_(1)

        # Rank 0 fails early in _next_condition_chunk before BlockHookContext, yet still issues 1 collective.
        self.pipe._next_condition_chunk = Mock(side_effect=RuntimeError("condition/text failure"))
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "condition/text failure"):
                self.pipe.prepare_next_chunk(self.state)
        self.assertEqual(rank0_calls, 1)
        self.assertEqual(hook_rank1.calls, 0)

        # Rank 1 succeeds past BlockHookContext and issues the exact same 1 collective at the end.
        self.pipe._next_condition_chunk = lambda *args, **kwargs: (torch.ones(1, 1, 3, 1, 1), [])
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.prepare_next_chunk(self.state)
        self.assertEqual(rank1_calls, 1)
        self.assertEqual(hook_rank1.calls, 1)

    def test_worker_and_runner_verify_pause_boundary_and_check_request_released(self):
        from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

        # Pipeline clean pause boundary check.
        self.pipe._ar_sessions["s"] = _LingBotARSessionState(next_chunk_index=2, pending_encoder_cache=None)
        self.assertTrue(self.pipe.has_clean_pause_boundary("s", 2))
        self.assertFalse(self.pipe.has_clean_pause_boundary("s", 1))
        self.assertFalse(self.pipe.has_clean_pause_boundary("missing", 2))
        self.pipe._ar_sessions["s"] = _LingBotARSessionState(next_chunk_index=2, pending_encoder_cache=[])
        self.assertFalse(self.pipe.has_clean_pause_boundary("s", 2))

        self.pipe._ar_sessions["s"] = _LingBotARSessionState(next_chunk_index=2, pending_encoder_cache=None)
        sampling = OmniDiffusionSamplingParams()
        sampling.streaming_buffer_seconds = None
        paused_state = _TestPauseState(chunk_index=2, pending_chunk_boundary=True, sampling=sampling)
        runner = _TestPauseRunner(
            state_cache={"s": paused_state},
            od_config=_TestOdConfig(streaming_output=True),
            pipeline=self.pipe,
        )
        self.assertTrue(model_runner_module.DiffusionModelRunner.verify_pause_boundary(runner, "s", 2))
        self.assertFalse(model_runner_module.DiffusionModelRunner.verify_pause_boundary(runner, "s", 1))
        paused_state.pending_chunk_boundary = False
        self.assertFalse(model_runner_module.DiffusionModelRunner.verify_pause_boundary(runner, "s", 2))

        # DiffusionWorker delegates both RPC helpers to model_runner.
        paused_state.pending_chunk_boundary = True
        worker = _TestWorkerStub(
            model_runner=type(
                "_RunnerProxy",
                (),
                {
                    "check_request_released": lambda _self, req_id: req_id == "gone",
                    "verify_pause_boundary": lambda _self, req_id, epoch: req_id == "s" and epoch == 2,
                },
            )()
        )
        self.assertTrue(DiffusionWorker.check_request_released(worker, "gone"))
        self.assertFalse(DiffusionWorker.check_request_released(worker, "s"))
        self.assertTrue(DiffusionWorker.verify_pause_boundary(worker, "s", 2))
        self.assertFalse(DiffusionWorker.verify_pause_boundary(worker, "s", 3))

    def test_runner_aborts_before_prepare_next_chunk_when_peer_interaction_apply_fails(self):
        from tests.diffusion.test_diffusion_step_pipeline import (
            _make_runner,
            _make_scheduler_output,
            _make_step_request,
            _noop_forward_context,
            _OneStepInteractiveChunkPipeline,
        )

        class _DeferredChunkPipeline(_OneStepInteractiveChunkPipeline):
            def __init__(self) -> None:
                super().__init__()
                self.apply_calls = 0
                self.prepare_next_calls = 0

            def peek_chunk_media(self, state):
                del state
                return ChunkMediaSpec(num_media_frames=4, fps=4.0, num_latent_frames=3)

            def apply_interaction_at_chunk_boundary(self, state):
                del state
                self.apply_calls += 1

            def prepare_next_chunk(self, state):
                del state
                self.prepare_next_calls += 1

        # Case 1: _prepare_batch_inputs barrier after interaction setup blocks prepare_next_chunk on peer failure.
        runner = _make_runner()
        runner.od_config.streaming_output = True
        pipeline = _DeferredChunkPipeline()
        runner.pipeline = pipeline
        runner._interaction_coordinator = _TestInteractionCoordinator()
        req = _make_step_request(num_inference_steps=1)
        state = StepRequestState(request_id=req.request_id, sampling=req.sampling_params)
        state.chunk_index = 1
        state.pending_chunk_boundary = True
        runner.state_cache[req.request_id] = state
        with (
            patch.object(model_runner_module, "set_forward_context", _noop_forward_context),
            patch.object(model_runner_module, "_dit_any_rank_failed", side_effect=[False, True]),
        ):
            _, input_batch, error_outputs = model_runner_module.DiffusionModelRunner._prepare_batch_inputs(
                runner, [state], set(), False
            )
        self.assertIsNone(input_batch)
        self.assertEqual(len(error_outputs), 1)
        self.assertEqual(pipeline.apply_calls, 1)
        self.assertEqual(pipeline.prepare_next_calls, 0)

        # Case 2: eager boundary path after post_decode blocks prepare_next_chunk when peer apply fails.
        class _EagerApplyPipeline(_OneStepInteractiveChunkPipeline):
            def __init__(self) -> None:
                super().__init__()
                self.prepare_next_calls = 0

            def peek_chunk_media(self, state):
                del state
                return ChunkMediaSpec(num_media_frames=4, fps=4.0, num_latent_frames=3)

            def apply_interaction_at_chunk_boundary(self, state):
                del state

            def prepare_next_chunk(self, state):
                del state
                self.prepare_next_calls += 1

            def post_decode(self, state, **kwargs):
                del kwargs
                state.chunk_index += 1
                state.step_in_chunk = 0
                return DiffusionOutput(
                    output={"payload": {}, "metadata": {"stream": {"pause_boundary": False}}},
                    chunk_index=0,
                    total_chunks=3,
                    finished=False,
                )

        runner2 = _make_runner()
        runner2.od_config.streaming_output = True
        pipeline2 = _EagerApplyPipeline()
        runner2.pipeline = pipeline2
        runner2._interaction_coordinator = _TestInteractionCoordinator()
        req2 = _make_step_request(num_inference_steps=1)
        req2.sampling_params.streaming_buffer_seconds = None
        with (
            patch.object(model_runner_module, "set_forward_context", _noop_forward_context),
            # 1: prepare_encode, 2: interaction init, 3: initial prepare_next_chunk,
            # 4: step wait skipped (post-apply raises before wait), so 4th call is post-decode apply_interaction barrier.
            patch.object(model_runner_module, "_dit_any_rank_failed", side_effect=[False, False, False, True]),
        ):
            out = model_runner_module.DiffusionModelRunner.execute_stepwise(
                runner2,
                _make_scheduler_output(req2, step_id=0),
            )
        self.assertEqual(pipeline2.prepare_next_calls, 1)
        req_out = out.get_request_output(req2.request_id)
        self.assertIsNotNone(req_out)
        assert req_out is not None
        self.assertIsNotNone(req_out.result)
        assert req_out.result is not None
        self.assertIsNotNone(req_out.result.error)

    def test_post_decode_uint8_frames_failure_barrier_skips_clean_commit_across_ranks(self):
        class _CleanCommitSpyHook(ARDiffusionSessionHook):
            def __init__(self) -> None:
                self.clean_commit_calls = 0

            def on_clean_commit(self, event) -> None:
                del event
                self.clean_commit_calls += 1

        hook = _CleanCommitSpyHook()
        self.pipe.set_ar_diffusion_hook(hook)
        self.pipe.prepare_next_chunk(self.state)
        self.state.latents = torch.zeros(1, 1, 3, 1, 1)

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        # Output rank raises inside _decode_chunk_to_pixels (e.g. _uint8_frames failure):
        # hits the pre-clean_commit _lingbot_any_rank_failed barrier and skips clean_commit.
        rank0_signals: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, sp_group.device_group)
            rank0_signals.append(int(tensor.item()))

        self.pipe._decode_chunk_to_pixels = Mock(side_effect=RuntimeError("_uint8_frames failed"))
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "_uint8_frames failed"):
                self.pipe.post_decode(self.state)
        self.assertEqual(rank0_signals, [0, 0, 1])
        self.assertEqual(hook.clean_commit_calls, 0)

        # Non-output rank (_decode_chunk_to_pixels returns None) hits the same 3 barriers,
        # observes peer failure at the pre-clean_commit barrier, and skips clean_commit uniformly.
        self.pipe.prepare_next_chunk(self.state)
        self.state.latents = torch.zeros(1, 1, 3, 1, 1)
        self.pipe._decode_chunk_to_pixels = lambda *args, **kwargs: None
        rank1_signals: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, sp_group.device_group)
            rank1_signals.append(int(tensor.item()))
            if len(rank1_signals) == 3:
                tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.post_decode(self.state)
        self.assertEqual(rank1_signals, [0, 0, 0])
        self.assertEqual(hook.clean_commit_calls, 0)

    def test_cold_replay_block_geometry_mismatch_barrier(self):
        commit_mock = Mock(side_effect=AssertionError("commit_block_kv must not run on geometry mismatch"))
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=commit_mock,
        )
        reset_mock = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_mock

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        bad_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=1,
            commit_epoch=1,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            canonical_latents=torch.ones(1, 1, 3, 1, 1),
            canonical_inputs=(
                CanonicalBlockInputs(
                    self.a,
                    condition=torch.ones(1, 1, 3, 2, 2),
                    camera=torch.ones(1, 1, 3, 1, 1),
                ),
            ),
            text_key=("A", 4, "torch.float32"),
        )
        rank0_signals: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_signals.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(ValueError, "geometry"):
                self.pipe.restore_session_state(
                    bad_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        # Rank 0 sees: [0 (restore setup), 0 (replay prep), 1 (block prep)]; outer barrier skipped on synced_chunk_failure.
        self.assertEqual(rank0_signals, [0, 0, 1])
        commit_mock.assert_not_called()
        reset_mock.assert_called_once()

        # Peer rank 1 has valid block geometry and hits the exact same block-prep barrier -> raises "another rank".
        reset_mock.reset_mock()
        valid_blob = self.checkpoint((self.a,), "A")
        rank1_signals: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank1_signals.append(int(tensor.item()))
                if len(rank1_signals) == 3:
                    tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(
                    valid_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        self.assertEqual(rank1_signals, [0, 0, 0])
        commit_mock.assert_not_called()
        reset_mock.assert_called_once()

    def test_cold_replay_multi_block_seq_len_mismatch_barrier(self):
        commit_mock = Mock()
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=commit_mock,
        )
        reset_mock = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_mock

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        block0 = torch.ones(1, 1, 3, 2, 2)
        block1_bad = torch.ones(1, 1, 3, 4, 4)
        bad_multi_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            replay_chunk_indices=(0, 1),
            canonical_latents_by_chunk={0: block0, 1: block1_bad},
            canonical_inputs_by_chunk={
                0: CanonicalBlockInputs(self.a, condition=block0, camera=block0),
                1: CanonicalBlockInputs(self.a, condition=block1_bad, camera=block1_bad),
            },
            manifest_block_count=2,
            text_key=("A", 4, "torch.float32"),
        )
        rank0_signals: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_signals.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(ValueError, "initial block"):
                self.pipe.restore_session_state(
                    bad_multi_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        # Block 0 succeeds (prep + commit), block 1 fails pre-collective barrier before commit_block_kv; outer skipped.
        self.assertEqual(rank0_signals, [0, 0, 0, 0, 1])
        commit_mock.assert_called_once()
        reset_mock.assert_called_once()

        # Peer rank 1 has matching (1, 1, 3, 2, 2) for both blocks and fails uniformly on block 1's barrier.
        commit_mock.reset_mock()
        reset_mock.reset_mock()
        valid_multi_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            replay_chunk_indices=(0, 1),
            canonical_latents_by_chunk={0: block0, 1: block0.clone()},
            canonical_inputs_by_chunk={
                0: CanonicalBlockInputs(self.a, condition=block0, camera=block0),
                1: CanonicalBlockInputs(self.a, condition=block0, camera=block0),
            },
            manifest_block_count=2,
            text_key=("A", 4, "torch.float32"),
        )
        rank1_signals: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank1_signals.append(int(tensor.item()))
                if len(rank1_signals) == 5:
                    tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(
                    valid_multi_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        self.assertEqual(rank1_signals, [0, 0, 0, 0, 0])
        commit_mock.assert_called_once()
        reset_mock.assert_called_once()

    def test_cold_replay_initial_block_token_geometry_mismatch_barrier(self):
        commit_mock = Mock(side_effect=AssertionError("commit_block_kv must not run on spec mismatch"))
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=commit_mock,
        )
        self.pipe.transformer.config = _TestTransformerConfig(patch_size=(1, 2, 2))
        self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=1560))

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        bad_block = torch.ones(1, 1, 3, 40, 104)  # 1040 tokens/frame != 1560
        bad_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=1,
            commit_epoch=1,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            canonical_latents=bad_block,
            canonical_inputs=(CanonicalBlockInputs(self.a, condition=bad_block, camera=bad_block),),
            text_key=("A", 4, "torch.float32"),
        )
        rank0_signals: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_signals.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(ValueError, "KV cache spec"):
                self.pipe.restore_session_state(
                    bad_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        self.assertEqual(rank0_signals, [0, 1])
        commit_mock.assert_not_called()

        # Peer rank 1 has 60x104 (1560 tokens/frame) and fails uniformly at the initial replay prep barrier.
        good_block = torch.ones(1, 1, 3, 60, 104)
        good_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=1,
            commit_epoch=1,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            canonical_latents=good_block,
            canonical_inputs=(CanonicalBlockInputs(self.a, condition=good_block, camera=good_block),),
            text_key=("A", 4, "torch.float32"),
        )
        rank1_signals: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank1_signals.append(int(tensor.item()))
                if len(rank1_signals) == 2:
                    tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(
                    good_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        self.assertEqual(rank1_signals, [0, 0])
        commit_mock.assert_not_called()

    def test_cold_replay_plan_divergence_consensus(self):
        from vllm_omni.diffusion.models.lingbot_world.pipeline import _lingbot_replay_plan_consensus

        # Single-rank / uninitialized issues zero collectives.
        with patch("torch.distributed.all_reduce") as all_reduce:
            _lingbot_replay_plan_consensus("cold", 6, (0, 5), (1, 1, 3, 2, 2), 8, device=torch.device("cpu"))
            all_reduce.assert_not_called()

        commit_mock = Mock(side_effect=AssertionError("commit_block_kv must not run when replay plan diverges"))
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=commit_mock,
        )
        self.pipe.transformer.config = _TestTransformerConfig(patch_size=(1, 1, 1), sink_size=3)
        self.pipe.constant_window_replay_indices = lambda total_chunks, *, block_size=None: (0, total_chunks - 1)
        self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=4), block_size=1)
        self.state.total_chunks = 8

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        block = torch.ones(1, 1, 3, 2, 2)
        # Rank 0 has indices=(0, 5) while simulated peer rank 1 has indices=(0, 1, 2, 3, 4, 5).
        rank0_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=6,
            commit_epoch=6,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            replay_chunk_indices=(0, 5),
            canonical_latents_by_chunk={0: block, 5: block.clone()},
            canonical_inputs_by_chunk={
                0: CanonicalBlockInputs(self.a, condition=block, camera=block),
                5: CanonicalBlockInputs(self.a, condition=block, camera=block),
            },
            manifest_block_count=6,
            text_key=("A", 4, "torch.float32"),
        )
        rank1_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=6,
            commit_epoch=6,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="cold",
            replay_chunk_indices=(0, 1, 2, 3, 4, 5),
            canonical_latents=torch.cat([block] * 6, dim=2),
            canonical_inputs=tuple(CanonicalBlockInputs(self.a, condition=block, camera=block) for _ in range(6)),
            text_key=("A", 4, "torch.float32"),
        )
        # Capture rank 1's plan hash directly from a real dry-run of _lingbot_replay_plan_consensus.
        rank1_seen: list[int] = []

        def capture_rank1_hash(tensor, *, op, group):
            if tensor.dtype == torch.int64 and op == torch.distributed.ReduceOp.MIN:
                rank1_seen.append(int(tensor.item()))

        assert rank1_blob.replay_chunk_indices is not None
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=capture_rank1_hash),
        ):
            _lingbot_replay_plan_consensus(
                "cold", 6, rank1_blob.replay_chunk_indices, (1, 1, 3, 2, 2), 0, device=torch.device("cpu")
            )
        self.assertEqual(len(rank1_seen), 1)
        rank1_hash = rank1_seen[0]

        consensus_ops: list[torch.distributed.ReduceOp] = []

        def simulate_divergent_peer(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int64:
                consensus_ops.append(op)
                if len(consensus_ops) <= 2:
                    return
                local_val = int(tensor.item())
                if op == torch.distributed.ReduceOp.MIN:
                    tensor.fill_(min(local_val, rank1_hash))
                elif op == torch.distributed.ReduceOp.MAX:
                    tensor.fill_(max(local_val, rank1_hash))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=simulate_divergent_peer),
        ):
            with self.assertRaisesRegex(RuntimeError, "cold KV replay plan diverges across ranks"):
                self.pipe.restore_session_state(
                    rank0_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        self.assertEqual(
            consensus_ops,
            [
                torch.distributed.ReduceOp.MIN,
                torch.distributed.ReduceOp.MAX,
                torch.distributed.ReduceOp.MIN,
                torch.distributed.ReduceOp.MAX,
            ],
        )
        commit_mock.assert_not_called()

    def test_restore_mode_divergence_consensus(self):
        from vllm_omni.diffusion.models.lingbot_world.pipeline import _lingbot_replay_plan_consensus

        prepare_mock = Mock(side_effect=AssertionError("prepare_window_restore must not run on mode divergence"))
        commit_mock = Mock(side_effect=AssertionError("commit_block_kv must not run on mode divergence"))
        self.pipe._ar_diffusion_kv_state.prepare_window_restore = prepare_mock
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=commit_mock,
        )

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        warm_window = WindowKVSnapshot(
            branch="main",
            num_layers=1,
            local_heads=1,
            head_size=2,
            dtype=torch.float32,
            chunk_size=3,
            num_computed_tokens=3,
            completed_chunks=3,
            compacted_tokens=0,
            layers=((torch.zeros(3, 1, 2), torch.zeros(3, 1, 2)),),
            sharding=ShardingMetadata(),
        )
        warm_blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=1,
            commit_epoch=1,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(),
            mode="warm",
            window_kv=warm_window,
            text_key=("A", 4, "torch.float32"),
        )
        # Capture peer cold checkpoint's mode-consensus hash.
        cold_seen: list[int] = []

        def capture_cold_hash(tensor, *, op, group):
            if tensor.dtype == torch.int64 and op == torch.distributed.ReduceOp.MIN:
                cold_seen.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=capture_cold_hash),
        ):
            _lingbot_replay_plan_consensus("cold", 1, (0, 1), (), 0, device=torch.device("cpu"))
        self.assertEqual(len(cold_seen), 1)
        cold_hash = cold_seen[0]

        consensus_ops: list[torch.distributed.ReduceOp] = []

        def simulate_cold_peer(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int64:
                consensus_ops.append(op)
                local_val = int(tensor.item())
                if op == torch.distributed.ReduceOp.MIN:
                    tensor.fill_(min(local_val, cold_hash))
                elif op == torch.distributed.ReduceOp.MAX:
                    tensor.fill_(max(local_val, cold_hash))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=simulate_cold_peer),
        ):
            with self.assertRaisesRegex(RuntimeError, "restore mode diverges across ranks"):
                self.pipe.restore_session_state(
                    warm_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        self.assertEqual(consensus_ops, [torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.MAX])
        prepare_mock.assert_not_called()
        commit_mock.assert_not_called()

    def test_cold_replay_tp_prompt_reuse_divergence_consensus(self):
        from vllm_omni.diffusion.models.lingbot_world.pipeline import _lingbot_replay_plan_consensus

        commit_mock = Mock()
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=commit_mock,
        )
        reset_mock = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_mock

        single_group = _TestDistGroup(world_size=1)
        tp_group = _TestDistGroup(world_size=2)

        # Rank 0 has prompt history (A, A) -> chunk 1 has same_prompt=True;
        # Peer Rank 1 has prompt history (B, A) -> chunk 1 has same_prompt=False (same shape/dtype).
        rank0_blob = self.checkpoint((self.a, self.a.clone()), "A")
        block = torch.ones(1, 1, 3, 1, 1)
        peer_hash_seen: list[int] = []

        def capture_peer_prompt_hash(tensor, *, op, group):
            if tensor.dtype == torch.int64 and op == torch.distributed.ReduceOp.MIN:
                peer_hash_seen.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=capture_peer_prompt_hash),
        ):
            _lingbot_replay_plan_consensus(
                "cold",
                1,
                (0,),
                tuple(self.a.shape),
                0,
                extra=(str(self.a.dtype), tuple(block.shape), tuple(block.shape)),
                device=torch.device("cpu"),
            )
        self.assertEqual(len(peer_hash_seen), 1)
        peer_chunk1_hash = peer_hash_seen[0]

        int64_pair_index = 0

        def simulate_tp_prompt_divergence(tensor, *, op, group):
            nonlocal int64_pair_index
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int64:
                if op == torch.distributed.ReduceOp.MIN:
                    int64_pair_index += 1
                # Pairs: 1=restore mode, 2=initial replay plan, 3=chunk 0 prompt, 4=chunk 1 prompt.
                if int64_pair_index == 4:
                    local_val = int(tensor.item())
                    if op == torch.distributed.ReduceOp.MIN:
                        tensor.fill_(min(local_val, peer_chunk1_hash))
                    elif op == torch.distributed.ReduceOp.MAX:
                        tensor.fill_(max(local_val, peer_chunk1_hash))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=simulate_tp_prompt_divergence),
        ):
            with self.assertRaisesRegex(RuntimeError, "prompt plan diverges across ranks"):
                self.pipe.restore_session_state(
                    rank0_blob,
                    step_state=self.state,
                    active_prompt="A",
                    active_prompt_embeds=self.a,
                )
        # Chunk 0 committed, chunk 1 aborted before commit_block_kv on prompt reuse divergence.
        commit_mock.assert_called_once()
        reset_mock.assert_called_once()

    def test_cold_replay_commit_block_failure_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        blob = self.checkpoint((self.a, self.b), "B")

        # Rank 0 raises inside commit_block_kv during chunk 0 of 2.
        reset_rank0 = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_rank0
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=Mock(side_effect=RuntimeError("chunk 0 commit failed")),
        )
        rank0_int32_signals: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_int32_signals.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "chunk 0 commit failed"):
                self.pipe.restore_session_state(
                    blob,
                    step_state=self.state,
                    active_prompt="B",
                    active_prompt_embeds=self.b,
                )
        reset_rank0.assert_called_once()

        # Rank 1 succeeds locally in chunk 0 commit_block_kv and must hit the exact same int32 barrier count.
        reset_rank1 = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_rank1
        self.pipe._dmd_block_runner = _TestDmdRunner(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=Mock(return_value=None),
        )
        rank1_int32_signals: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank1_int32_signals.append(int(tensor.item()))
                if len(rank1_int32_signals) == 4:
                    tensor.fill_(1)

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(
                    blob,
                    step_state=self.state,
                    active_prompt="B",
                    active_prompt_embeds=self.b,
                )
        reset_rank1.assert_called_once()
        # Both ranks hit exact 4 barriers: [restore setup, replay prep, chunk 0 prep, chunk 0 commit].
        self.assertEqual(rank0_int32_signals, [0, 0, 0, 1])
        self.assertEqual(rank1_int32_signals, [0, 0, 0, 0])

    def test_cold_replay_real_commit_block_kv_torch_cat_failure_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        blob = self.checkpoint((self.a, self.b), "B")

        class _StubTransformer:
            config = _TestTransformerConfig()
            worldkv_config = None

            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, **kwargs: Any) -> None:
                del kwargs
                self.calls += 1
                if _lingbot_any_rank_failed(False, device=torch.device("cpu")):
                    raise RuntimeError("LingBot transformer pre-collective validation failed on another rank.")

        # Rank 0 uses a real LingBotDMDBlockRunner and hits OOM inside torch.cat on chunk 0.
        stub_rank0 = _StubTransformer()
        runner_rank0 = LingBotDMDBlockRunner(stub_rank0, device=torch.device("cpu"), enforce_eager=True)
        reset_rank0 = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_rank0
        self.pipe._dmd_block_runner = runner_rank0
        rank0_int32_signals: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_int32_signals.append(int(tensor.item()))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            patch.object(lingbot_dmd_block.torch, "cat", side_effect=RuntimeError("CUDA out of memory")),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self.pipe.restore_session_state(
                    blob,
                    step_state=self.state,
                    active_prompt="B",
                    active_prompt_embeds=self.b,
                )
        self.assertEqual(stub_rank0.calls, 0)
        reset_rank0.assert_called_once()

        # Rank 1 uses a real LingBotDMDBlockRunner, succeeds locally on torch.cat, and stops at the exact same
        # pre-first-block/pre-transformer int32 barrier without ever entering self.transformer(...).
        stub_rank1 = _StubTransformer()
        runner_rank1 = LingBotDMDBlockRunner(stub_rank1, device=torch.device("cpu"), enforce_eager=True)
        reset_rank1 = Mock()
        self.pipe._ar_diffusion_kv_state.reset = reset_rank1
        self.pipe._dmd_block_runner = runner_rank1
        rank1_int32_signals: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, sp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                idx = len(rank1_int32_signals)
                rank1_int32_signals.append(int(tensor.item()))
                if idx < len(rank0_int32_signals):
                    tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
            patch("vllm.distributed.get_tp_group", return_value=single_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.restore_session_state(
                    blob,
                    step_state=self.state,
                    active_prompt="B",
                    active_prompt_embeds=self.b,
                )
        self.assertEqual(stub_rank1.calls, 0)
        reset_rank1.assert_called_once()
        # Both ranks execute identical barrier counts:
        # [restore setup, replay prep, chunk 0 prep, commit_block_kv prep].
        # Outer commit_exc skips redundant all_reduce because _lingbot_synced is True.
        self.assertEqual(rank0_int32_signals, [0, 0, 0, 1])
        self.assertEqual(rank1_int32_signals, [0, 0, 0, 0])
        self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def test_cold_replay_real_transformer_rope_torch_cat_failure_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_rank=0)
            block_spy = Mock(side_effect=AssertionError("blocks[0] must not run"))
            mp.setattr(model.blocks[0], "forward", block_spy)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            # Rank 0: torch.cat inside transformer._rotary_embedding raises OOM on chunk 0.
            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0

            orig_rope = model._rotary_embedding
            orig_cat = torch.cat

            def rope_with_cat_oom(*args: Any, **kwargs: Any) -> Any:
                with patch.object(lingbot_transformer.torch, "cat", side_effect=RuntimeError("CUDA out of memory")):
                    return orig_rope(*args, **kwargs)

            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            with (
                patch.object(model, "_rotary_embedding", side_effect=rope_with_cat_oom),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            self.assertIs(lingbot_transformer.torch.cat, orig_cat)
            block_spy.assert_not_called()
            reset_rank0.assert_called_once()

            # Rank 1: _rotary_embedding succeeds locally, hits pre-sp_prepare barrier, and exits symmetrically.
            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            block_spy.assert_not_called()
            reset_rank1.assert_called_once()
            # Identical 7 barriers on both ranks (outer commit_exc skips redundant all_reduce):
            # [restore, replay prep, chunk0 prep, commit prep, commit call_prep,
            #  forward prep, _forward pre-blocks].
            self.assertEqual(rank0_int32_signals, [0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32_signals, [0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def _build_sp2_replay_fixture(
        self,
        mp: pytest.MonkeyPatch,
        *,
        sp_size: int = 2,
        sp_rank: int,
        sp_group: Any = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
    ):
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
        from vllm.model_executor import parameter
        from vllm.model_executor.layers import linear

        from tests.diffusion.ar_diffusion import test_ardiffusion_spi as spi_fixture

        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with set_current_vllm_config(config):
            spi_fixture._set_cpu_parallel(mp, size=sp_size, rank=sp_rank, group=sp_group)
            if tp_size > 1:
                for module in (linear, parameter, lingbot_transformer):
                    mp.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp_size)
                    mp.setattr(module, "get_tensor_model_parallel_rank", lambda: tp_rank)
                if tp_group is not None:
                    mp.setattr(lingbot_transformer, "get_tp_group", lambda: tp_group)
            num_heads = max(2, sp_size * tp_size)
            head_dim = 16 // num_heads
            model = CausalLingBotWorldTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=num_heads,
                attention_head_dim=head_dim,
                in_channels=4,
                out_channels=2,
                text_dim=8,
                freq_dim=8,
                ffn_dim=16,
                num_layers=1,
                num_frames_per_block=3,
                sliding_window_num_frames=6,
                sink_size=1,
                rope_max_seq_len=32,
            ).eval()
            for module in model.modules():
                if isinstance(module, linear.LinearBase):
                    module.cpu_linear = torch.nn.functional.linear  # type: ignore[attr-defined]

            if sp_size > 1:

                def split(_module, _inputs, output):
                    return tuple(
                        tensor.chunk(sp_size, dim=1 if index < 3 else 0)[sp_rank] for index, tensor in enumerate(output)
                    )

                model.sp_prepare.register_forward_hook(split)
            return model

    def test_cold_replay_real_transformer_stage_timestep_oom_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_rank=0)
            block_spy = Mock(side_effect=AssertionError("blocks[0] must not run"))
            mp.setattr(model.blocks[0], "forward", block_spy)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            with (
                patch.object(model, "_stage_timestep_projection", side_effect=RuntimeError("CUDA out of memory")),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            block_spy.assert_not_called()
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            block_spy.assert_not_called()
            reset_rank1.assert_called_once()
            self.assertEqual(rank0_int32_signals, [0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32_signals, [0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def test_cold_replay_real_transformer_stock_qkv_stack_oom_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_rank=0)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            orig_stack = torch.stack

            def stack_oom_on_qkv(tensors, *args: Any, **kwargs: Any):
                if kwargs.get("dim") == 2 and len(tensors) == 3:
                    raise RuntimeError("CUDA out of memory")
                return orig_stack(tensors, *args, **kwargs)

            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            all_to_all_5d_spy = Mock(side_effect=AssertionError("all_to_all_5D must not run"))
            all_to_all_single_spy = Mock(side_effect=AssertionError("all_to_all_single must not run"))
            with (
                patch.object(lingbot_transformer, "all_to_all_5D", all_to_all_5d_spy),
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch.object(lingbot_transformer.torch, "stack", side_effect=stack_oom_on_qkv),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            all_to_all_5d_spy.assert_not_called()
            all_to_all_single_spy.assert_not_called()
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch.object(lingbot_transformer, "all_to_all_5D", all_to_all_5d_spy),
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            all_to_all_5d_spy.assert_not_called()
            all_to_all_single_spy.assert_not_called()
            reset_rank1.assert_called_once()
            # Identical 9 barriers on both ranks (outer commit_exc skips redundant all_reduce):
            # [restore, replay prep, chunk0 prep, commit prep, commit call_prep,
            #  forward prep, _forward pre-blocks, block.forward prep, _stock_qkv pre-all_to_all_single].
            self.assertEqual(rank0_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def test_cold_replay_real_transformer_stock_qkv_alltoall_alloc_oom_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_rank=0)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            orig_empty_like = torch.empty_like

            def empty_like_oom_on_alltoall(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                if tensor.ndim == 6 and tensor.shape[2] == 3:
                    raise RuntimeError("CUDA out of memory")
                return orig_empty_like(tensor, *args, **kwargs)

            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            all_to_all_single_spy = Mock(side_effect=AssertionError("all_to_all_single must not run"))
            with (
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch.object(lingbot_transformer.torch, "empty_like", side_effect=empty_like_oom_on_alltoall),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            all_to_all_single_spy.assert_not_called()
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            all_to_all_single_spy.assert_not_called()
            reset_rank1.assert_called_once()
            self.assertEqual(rank0_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def test_cold_replay_real_transformer_block_modulation_oom_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_rank=0)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            self_attn_spy = Mock(side_effect=AssertionError("self_attn must not run"))
            all_to_all_single_spy = Mock(side_effect=AssertionError("all_to_all_single must not run"))
            with (
                patch.object(model.blocks[0].self_attn, "forward", self_attn_spy),
                patch.object(model.blocks[0].norm1, "forward", side_effect=RuntimeError("CUDA out of memory")),
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            self_attn_spy.assert_not_called()
            all_to_all_single_spy.assert_not_called()
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch.object(model.blocks[0].self_attn, "forward", self_attn_spy),
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            self_attn_spy.assert_not_called()
            all_to_all_single_spy.assert_not_called()
            reset_rank1.assert_called_once()
            # Identical 8 barriers on both ranks:
            # [restore, replay prep, chunk0 prep, commit prep, commit call_prep,
            #  forward prep, _forward pre-blocks, block.forward prep].
            self.assertEqual(rank0_int32_signals, [0, 0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def test_cold_replay_real_transformer_tp2_rope_oom_before_text_embedding(self):
        sp_group = _TestDistGroup(world_size=2)
        tp_group = _TestDistGroup(world_size=2)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0, tp_size=2, tp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(
                mp,
                sp_rank=0,
                sp_group=sp_group.device_group,
                tp_size=2,
                tp_rank=0,
                tp_group=tp_group,
            )
            self.assertEqual(model.c2ws_hidden_states_layer2.tp_size, 2)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 4), value=torch.zeros(1, 12, 1, 4))
            ]

            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            rank0_int32_signals: list[tuple[object, int]] = []

            def rank0_all_reduce(tensor, *, op, group):
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append((group, int(tensor.item())))

            c2ws_layer2_spy = Mock(
                side_effect=AssertionError(
                    "c2ws_hidden_states_layer2 TP all_reduce must not run when _rotary_embedding fails"
                )
            )
            text_embedding_spy = Mock(side_effect=AssertionError("text_embedding must not run"))
            with (
                patch.object(model, "_rotary_embedding", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(model.c2ws_hidden_states_layer2, "forward", c2ws_layer2_spy),
                patch.object(model.text_embedding, "forward", text_embedding_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            c2ws_layer2_spy.assert_not_called()
            text_embedding_spy.assert_not_called()
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[tuple[object, int]] = []

            def rank1_all_reduce(tensor, *, op, group):
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append((group, int(tensor.item())))
                    if idx < len(rank0_int32_signals):
                        peer_group, peer_val = rank0_int32_signals[idx]
                        self.assertIs(group, peer_group)
                        tensor.fill_(max(int(tensor.item()), peer_val))

            with (
                patch.object(model.c2ws_hidden_states_layer2, "forward", c2ws_layer2_spy),
                patch.object(model.text_embedding, "forward", text_embedding_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            c2ws_layer2_spy.assert_not_called()
            text_embedding_spy.assert_not_called()
            reset_rank1.assert_called_once()
            # 7 barriers x 2 groups (sp_group, tp_group) = 14 int32 signals; stops before c2ws_hidden_states_layer2.
            self.assertEqual(len(rank0_int32_signals), 14)
            self.assertEqual(len(rank1_int32_signals), 14)
            self.assertEqual([val for _, val in rank0_int32_signals[-2:]], [1, 1])
            self.assertEqual([val for _, val in rank1_int32_signals[-2:]], [0, 1])

    def test_cold_replay_real_transformer_reverse_alltoall_alloc_oom_symmetric_collectives(self):
        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=2, sp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_rank=0, sp_group=sp_group.device_group)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            orig_empty_like = torch.empty_like

            def empty_like_oom_on_reverse(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                if tensor.ndim == 5:
                    raise RuntimeError("CUDA out of memory")
                return orig_empty_like(tensor, *args, **kwargs)

            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            rank0_alltoall_ndims: list[int] = []

            def rank0_all_to_all_single(output_tensor, input_tensor, group=None):
                self.assertIs(group, sp_group.device_group)
                rank0_alltoall_ndims.append(input_tensor.ndim)
                if input_tensor.ndim != 6:
                    raise AssertionError("reverse all_to_all_single must not run")
                output_tensor.copy_(input_tensor)

            with (
                patch("torch.distributed.all_to_all_single", side_effect=rank0_all_to_all_single),
                patch.object(lingbot_transformer.torch, "empty_like", side_effect=empty_like_oom_on_reverse),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            # Only forward QKV all_to_all_single (6D) ran; reverse (5D) never entered.
            self.assertEqual(rank0_alltoall_ndims, [6])
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            rank1_alltoall_ndims: list[int] = []

            def rank1_all_to_all_single(output_tensor, input_tensor, group=None):
                self.assertIs(group, sp_group.device_group)
                rank1_alltoall_ndims.append(input_tensor.ndim)
                if input_tensor.ndim != 6:
                    raise AssertionError("reverse all_to_all_single must not run")
                output_tensor.copy_(input_tensor)

            with (
                patch("torch.distributed.all_to_all_single", side_effect=rank1_all_to_all_single),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            self.assertEqual(rank1_alltoall_ndims, [6])
            reset_rank1.assert_called_once()
            # Identical 10 barriers on both ranks:
            # 9 through _stock_qkv pre-all_to_all_single + 1 at self_attn reverse pre-all_to_all_single.
            self.assertEqual(rank0_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32_signals, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))

    def test_cold_replay_real_transformer_reverse_sp2_alloc_oom_symmetric_collectives(self):
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers import linear

        from tests.diffusion.ar_diffusion import test_ardiffusion_spi as spi_fixture

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)

        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with pytest.MonkeyPatch.context() as mp, set_current_vllm_config(config):
            spi_fixture._set_cpu_parallel(mp, size=2, rank=0, group=sp_group.device_group)
            attn = LingBotSelfAttention(dim=16, num_heads=2).eval()
            for module in attn.modules():
                if isinstance(module, linear.LinearBase):
                    module.cpu_linear = torch.nn.functional.linear  # type: ignore[attr-defined]
            attn._sp2_weight = torch.empty(0)
            empty_t = torch.empty(0)
            paged_cache = ARDiffusionPagedLayerInputs(
                empty_t, empty_t, empty_t, 1, 4680, empty_t, empty_t, empty_t, empty_t, empty_t, 2340, 4680
            )
            hidden = torch.empty((1, 2340, 5120), dtype=torch.bfloat16)
            rotary = (torch.empty((4680, 64)), torch.empty((4680, 64)))
            fake_qkv = (
                torch.zeros(1, 2340, 1, 8),
                torch.zeros(1, 2340, 1, 8),
                torch.zeros(1, 2340, 1, 8),
            )
            fake_cuda_attn = torch.zeros(4680, 1, 8).as_subclass(_FakeCudaTensor)

            all_to_all_single_spy = Mock(side_effect=AssertionError("reverse SP2 all_to_all_single must not run"))
            reverse_sp2_spy = Mock(side_effect=AssertionError("_reverse_sp2 helper must not run directly"))
            orig_empty_like = torch.empty_like

            def empty_like_oom_on_sp2_reverse(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                if tensor.shape == (2, 2340, 1, 8):
                    raise RuntimeError("CUDA out of memory")
                return orig_empty_like(tensor, *args, **kwargs)

            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            with (
                patch.object(attn, "_gathered_qkv", return_value=fake_qkv),
                patch.object(lingbot_transformer, "paged_write_attn", return_value=fake_cuda_attn),
                patch.object(lingbot_transformer, "_reverse_sp2", reverse_sp2_spy),
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch.object(lingbot_transformer.torch, "empty_like", side_effect=empty_like_oom_on_sp2_reverse),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    attn(hidden, cache=paged_cache, current_start=0, rotary_emb=rotary, sink_tokens=0)

            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch.object(attn, "_gathered_qkv", return_value=fake_qkv),
                patch.object(lingbot_transformer, "paged_write_attn", return_value=fake_cuda_attn),
                patch.object(lingbot_transformer, "_reverse_sp2", reverse_sp2_spy),
                patch("torch.distributed.all_to_all_single", all_to_all_single_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    attn(hidden, cache=paged_cache, current_start=0, rotary_emb=rotary, sink_tokens=0)

            all_to_all_single_spy.assert_not_called()
            reverse_sp2_spy.assert_not_called()
            self.assertEqual(rank0_int32_signals, [1])
            self.assertEqual(rank1_int32_signals, [0])

    def test_cold_replay_real_transformer_tp2_attn_oom_before_out_proj(self):
        single_group = _TestDistGroup(world_size=1)
        tp_group = _TestDistGroup(world_size=2)
        prompt_a = torch.ones(1, 2, 8)
        prompt_b = torch.full((1, 2, 8), 2.0)
        latents_block = torch.ones(1, 2, 3, 2, 4)
        cond_block = torch.ones(1, 2, 3, 2, 4)
        cam_block = torch.ones(1, 384, 3, 2, 4)
        blob = ARDiffusionSessionStateBlob(
            model="lingbot_world",
            session_id="old",
            chunk_index=2,
            commit_epoch=2,
            rng_state=torch.Generator().get_state(),
            sharding=ShardingMetadata(sp_size=1, sp_rank=0, tp_size=2, tp_rank=0),
            mode="cold",
            canonical_latents=torch.cat((latents_block, latents_block), dim=2),
            canonical_inputs=(
                CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
            ),
            text_key=("B", 4, "torch.float32"),
        )

        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_size=1, sp_rank=0, tp_size=2, tp_rank=0, tp_group=tp_group)
            self.assertEqual(model.blocks[0].self_attn._tp_size, 2)
            self.assertEqual(model.blocks[0].self_attn.ulysses_world_size, 1)
            self.pipe.transformer = model
            self.state.prompt_embeds = prompt_a
            self.pipe._ar_diffusion_kv_state.kv_cache = _TestKVCache(spec=_TestKVSpec(chunk_size=2))
            self.pipe._ar_diffusion_kv_state.get_kv_caches = lambda *args, **kwargs: [
                LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
            ]

            out_proj_spy = Mock(side_effect=AssertionError("self_attn.o TP all_reduce must not run"))
            runner_rank0 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank0 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank0
            self.pipe._dmd_block_runner = runner_rank0
            rank0_int32_signals: list[int] = []

            def rank0_all_reduce(tensor, *, op, group):
                if tensor.dtype == torch.int32:
                    self.assertIs(group, tp_group.device_group)
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_signals.append(int(tensor.item()))

            with (
                patch.object(model.blocks[0].self_attn.attn, "forward", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(model.blocks[0].self_attn.o, "forward", out_proj_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.communication_op.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            out_proj_spy.assert_not_called()
            reset_rank0.assert_called_once()

            runner_rank1 = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)
            reset_rank1 = Mock()
            self.pipe._ar_diffusion_kv_state.reset = reset_rank1
            self.pipe._dmd_block_runner = runner_rank1
            rank1_int32_signals: list[int] = []

            def rank1_all_reduce(tensor, *, op, group):
                if tensor.dtype == torch.int32:
                    self.assertIs(group, tp_group.device_group)
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_signals)
                    rank1_int32_signals.append(int(tensor.item()))
                    if idx < len(rank0_int32_signals):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_signals[idx]))

            with (
                patch.object(model.blocks[0].self_attn.o, "forward", out_proj_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.communication_op.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    self.pipe.restore_session_state(
                        blob,
                        step_state=self.state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
            out_proj_spy.assert_not_called()
            reset_rank1.assert_called_once()
            self.assertEqual(len(rank0_int32_signals), len(rank1_int32_signals))
            self.assertEqual(rank0_int32_signals[-1], 1)
            self.assertEqual(rank1_int32_signals[-1], 0)

    def test_ar_text_caches_tp2_kv_alloc_oom_symmetric_collectives(self):
        single_group = _TestDistGroup(world_size=1)
        tp_group = _TestDistGroup(world_size=2)
        cross = self.pipe.transformer.blocks[0].cross_attn

        # Case 1: Rank 0 OOMs inside cross_attn.k before cross_attn.norm_k TP all_reduce.
        norm_k_spy = Mock(side_effect=AssertionError("cross_attn.norm_k TP all_reduce must not run"))
        rank0_int32: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_int32.append(int(tensor.item()))

        with (
            patch.object(cross.k, "forward", side_effect=RuntimeError("CUDA out of memory")),
            patch.object(cross.norm_k, "forward", norm_k_spy),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self.pipe._ar_text_caches(self.a, condition_revision=("tp2_k_oom", 4, "torch.float32"))

        rank1_int32: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                idx = len(rank1_int32)
                rank1_int32.append(int(tensor.item()))
                if idx < len(rank0_int32):
                    tensor.fill_(max(int(tensor.item()), rank0_int32[idx]))

        with (
            patch.object(cross.norm_k, "forward", norm_k_spy),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another TP rank"):
                self.pipe._ar_text_caches(self.a, condition_revision=("tp2_k_oom", 4, "torch.float32"))
        norm_k_spy.assert_not_called()
        self.assertEqual(rank0_int32, [0, 1])
        self.assertEqual(rank1_int32, [0, 0])

        # Case 2: Rank 0 OOMs inside scope.publish (k_pool/v_pool alloc) after norm_k completes.
        scope = self.pipe._ar_diffusion_kv_state.conditioning_kv
        assert scope is not None
        norm_k_calls = [0, 0]
        rank0_pub_int32: list[int] = []
        rank1_pub_int32: list[int] = []

        def count_norm_k(idx):
            def _fn(x):
                norm_k_calls[idx] += 1
                return x

            return _fn

        def rank0_pub_all_reduce(tensor, *, op, group):
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_pub_int32.append(int(tensor.item()))

        with (
            patch.object(cross.norm_k, "forward", side_effect=count_norm_k(0)),
            patch.object(scope, "publish", side_effect=RuntimeError("CUDA out of memory")),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_pub_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self.pipe._ar_text_caches(self.a, condition_revision=("tp2_pub_oom", 4, "torch.float32"))

        def rank1_pub_all_reduce(tensor, *, op, group):
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                idx = len(rank1_pub_int32)
                rank1_pub_int32.append(int(tensor.item()))
                if idx < len(rank0_pub_int32):
                    tensor.fill_(max(int(tensor.item()), rank0_pub_int32[idx]))

        with (
            patch.object(cross.norm_k, "forward", side_effect=count_norm_k(1)),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_pub_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another TP rank"):
                self.pipe._ar_text_caches(self.a, condition_revision=("tp2_pub_oom", 4, "torch.float32"))
        self.assertEqual(norm_k_calls, [1, 1])
        self.assertEqual(rank0_pub_int32, [0, 0, 1])
        self.assertEqual(rank1_pub_int32, [0, 0, 0])

    def test_prepare_next_chunk_tp2_early_condition_oom_skips_ar_text_caches(self):
        single_group = _TestDistGroup(world_size=1)
        tp_group = _TestDistGroup(world_size=2)
        ar_text_spy = Mock(side_effect=AssertionError("_ar_text_caches must not run"))

        rank0_int32: list[int] = []
        rank0_int64: list[int] = []

        def rank0_all_reduce(tensor, *, op, group):
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                rank0_int32.append(int(tensor.item()))
            elif tensor.dtype == torch.int64:
                rank0_int64.append(int(tensor.item()))

        with (
            patch.object(self.pipe, "_next_condition_chunk", side_effect=RuntimeError("CUDA out of memory")),
            patch.object(self.pipe, "_ar_text_caches", ar_text_spy),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=rank0_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                self.pipe.prepare_next_chunk(self.state)

        rank1_int32: list[int] = []
        rank1_int64: list[int] = []

        def rank1_all_reduce(tensor, *, op, group):
            self.assertIs(group, tp_group.device_group)
            if tensor.dtype == torch.int32:
                self.assertIs(op, torch.distributed.ReduceOp.MAX)
                idx = len(rank1_int32)
                rank1_int32.append(int(tensor.item()))
                if idx < len(rank0_int32):
                    tensor.fill_(max(int(tensor.item()), rank0_int32[idx]))
            elif tensor.dtype == torch.int64:
                rank1_int64.append(int(tensor.item()))

        with (
            patch.object(self.pipe, "_ar_text_caches", ar_text_spy),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
            patch("vllm.distributed.get_tp_group", return_value=tp_group),
            patch("torch.distributed.all_reduce", side_effect=rank1_all_reduce),
        ):
            with self.assertRaisesRegex(RuntimeError, "another rank"):
                self.pipe.prepare_next_chunk(self.state)

        ar_text_spy.assert_not_called()
        self.assertEqual(rank0_int64, [])
        self.assertEqual(rank1_int64, [])
        self.assertEqual(rank0_int32, [1])
        self.assertEqual(rank1_int32, [0])

    def test_gathered_qkv_sp2_pre_allgather_and_pre_allreduce_oom_symmetric_collectives(self):
        from vllm import _custom_ops as ops
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

        from tests.diffusion.ar_diffusion import test_ardiffusion_spi as spi_fixture

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with pytest.MonkeyPatch.context() as mp, set_current_vllm_config(config):
            spi_fixture._set_cpu_parallel(mp, size=2, rank=0, group=sp_group.device_group)
            attn = LingBotSelfAttention(dim=16, num_heads=2).eval()
            attn._sp2_weight = torch.empty(16, 24)
            attn._sp2_bias = torch.zeros(24)
            attn._sp2_scale = torch.ones(1, 24)
            hidden = torch.zeros(1, 4, 16)
            rotary = (torch.ones(8, 8), torch.zeros(8, 8))
            quant_out = (torch.zeros(4, 16, dtype=torch.uint8), torch.ones(4, 1))

            # Case A: OOM on new_empty before all_gather_into_tensor.
            all_gather_spy = Mock(side_effect=AssertionError("all_gather_into_tensor must not run"))
            orig_new_empty = torch.Tensor.new_empty

            def oom_on_gather_alloc(self_t: torch.Tensor, size, *args: Any, **kwargs: Any) -> torch.Tensor:
                if tuple(size) == (8, 16):
                    raise RuntimeError("CUDA out of memory")
                return orig_new_empty(self_t, size, *args, **kwargs)

            rank0_int32_a: list[int] = []

            def rank0_ar_a(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_a.append(int(tensor.item()))
                else:
                    raise AssertionError("sums all_reduce must not run")

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch.object(torch.Tensor, "new_empty", oom_on_gather_alloc),
                patch("torch.distributed.all_gather_into_tensor", all_gather_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar_a),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    attn._gathered_qkv(hidden, rotary)

            rank1_int32_a: list[int] = []

            def rank1_ar_a(tensor, *, op, group):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_a)
                    rank1_int32_a.append(int(tensor.item()))
                    if idx < len(rank0_int32_a):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_a[idx]))
                else:
                    raise AssertionError("sums all_reduce must not run")

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch("torch.distributed.all_gather_into_tensor", all_gather_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar_a),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    attn._gathered_qkv(hidden, rotary)

            all_gather_spy.assert_not_called()
            self.assertEqual(rank0_int32_a, [1])
            self.assertEqual(rank1_int32_a, [0])

            # Case B: OOM on torch.stack(sums) before all_reduce(sums).
            rank0_int32_b: list[int] = []

            def rank0_ar_b(tensor, *, op=torch.distributed.ReduceOp.SUM, group=None):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32_b.append(int(tensor.item()))
                else:
                    raise AssertionError("sums all_reduce must not run")

            rank1_int32_b: list[int] = []

            def rank1_ar_b(tensor, *, op=torch.distributed.ReduceOp.SUM, group=None):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32_b)
                    rank1_int32_b.append(int(tensor.item()))
                    if idx < len(rank0_int32_b):
                        tensor.fill_(max(int(tensor.item()), rank0_int32_b[idx]))
                else:
                    raise AssertionError("sums all_reduce must not run")

            gather_calls = [0, 0]

            def ok_all_gather(idx):
                def _fn(out_t, in_t, group=None):
                    self.assertIs(group, sp_group.device_group)
                    gather_calls[idx] += 1

                return _fn

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch.object(torch, "_scaled_mm", return_value=torch.zeros(8, 24)),
                patch.object(lingbot_transformer.torch, "stack", side_effect=RuntimeError("CUDA out of memory")),
                patch("torch.distributed.all_gather_into_tensor", side_effect=ok_all_gather(0)),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar_b),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    attn._gathered_qkv(hidden, rotary)

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch.object(torch, "_scaled_mm", return_value=torch.zeros(8, 24)),
                patch("torch.distributed.all_gather_into_tensor", side_effect=ok_all_gather(1)),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar_b),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    attn._gathered_qkv(hidden, rotary)

            self.assertEqual(gather_calls, [2, 2])
            self.assertEqual(rank0_int32_b, [0, 1])
            self.assertEqual(rank1_int32_b, [0, 0])

    def test_cross_attention_tp2_q_and_attn_oom_symmetric_collectives(self):
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
        from vllm.model_executor import parameter
        from vllm.model_executor.layers import linear

        from tests.diffusion.ar_diffusion import test_ardiffusion_spi as spi_fixture

        single_group = _TestDistGroup(world_size=1)
        tp_group = _TestDistGroup(world_size=2)
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with pytest.MonkeyPatch.context() as mp, set_current_vllm_config(config):
            spi_fixture._set_cpu_parallel(mp, size=1, rank=0)
            for module in (linear, parameter, lingbot_transformer):
                mp.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2)
                mp.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
            mp.setattr(lingbot_transformer, "get_tp_group", lambda: tp_group)
            cross = LingBotCrossAttention(dim=16, num_heads=4).eval()
            for mod in cross.modules():
                if isinstance(mod, linear.LinearBase):
                    mod.cpu_linear = torch.nn.functional.linear  # type: ignore[attr-defined]
            self.assertEqual(cross._tp_size, 2)

            hidden = torch.zeros(1, 3, 16)
            enc = torch.zeros(1, 2, 16)

            # Case A: Rank 0 OOMs in self.q before self.norm_q TP all_reduce.
            norm_q_spy = Mock(side_effect=AssertionError("cross.norm_q TP all_reduce must not run"))
            rank0_a: list[int] = []

            def rank0_ar_a(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_a.append(int(tensor.item()))

            rank1_a: list[int] = []

            def rank1_ar_a(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_a)
                    rank1_a.append(int(tensor.item()))
                    if idx < len(rank0_a):
                        tensor.fill_(max(int(tensor.item()), rank0_a[idx]))

            with (
                patch.object(cross.q, "forward", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(cross.norm_q, "forward", norm_q_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar_a),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    cross(hidden, enc, cache=None)

            with (
                patch.object(cross.norm_q, "forward", norm_q_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar_a),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    cross(hidden, enc, cache=None)

            norm_q_spy.assert_not_called()
            self.assertEqual(rank0_a, [1])
            self.assertEqual(rank1_a, [0])

            # Case B: Rank 0 OOMs in self.attn before self.o TP all_reduce.
            out_proj_spy = Mock(side_effect=AssertionError("cross.o TP all_reduce must not run"))
            rank0_b: list[int] = []

            def rank0_ar_b(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_b.append(int(tensor.item()))

            rank1_b: list[int] = []

            def rank1_ar_b(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_b)
                    rank1_b.append(int(tensor.item()))
                    if idx < len(rank0_b):
                        tensor.fill_(max(int(tensor.item()), rank0_b[idx]))

            with (
                patch.object(cross.attn, "forward", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(cross.o, "forward", out_proj_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar_b),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    cross(hidden, enc, cache=None)

            with (
                patch.object(cross.o, "forward", out_proj_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar_b),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    cross(hidden, enc, cache=None)

            out_proj_spy.assert_not_called()
            self.assertEqual(rank0_b, [0, 0, 1])
            self.assertEqual(rank1_b, [0, 0, 0])

            # Case C: Rank 0 OOMs in self.v before self.norm_k / self.o TP all_reduce.
            norm_k_spy = Mock(side_effect=AssertionError("cross.norm_k TP all_reduce must not run"))
            rank0_c: list[int] = []

            def rank0_ar_c(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_c.append(int(tensor.item()))

            rank1_c: list[int] = []

            def rank1_ar_c(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_c)
                    rank1_c.append(int(tensor.item()))
                    if idx < len(rank0_c):
                        tensor.fill_(max(int(tensor.item()), rank0_c[idx]))

            with (
                patch.object(cross.v, "forward", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(cross.norm_k, "forward", norm_k_spy),
                patch.object(cross.o, "forward", out_proj_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar_c),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    cross(hidden, enc, cache=None)

            with (
                patch.object(cross.norm_k, "forward", norm_k_spy),
                patch.object(cross.o, "forward", out_proj_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar_c),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    cross(hidden, enc, cache=None)

            norm_k_spy.assert_not_called()
            out_proj_spy.assert_not_called()
            self.assertEqual(rank0_c, [0, 1])
            self.assertEqual(rank1_c, [0, 0])

    def test_gathered_qkv_post_allreduce_rotate_sp2_oom_symmetric_collectives(self):
        from vllm import _custom_ops as ops
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

        from tests.diffusion.ar_diffusion import test_ardiffusion_spi as spi_fixture

        sp_group = _TestDistGroup(world_size=2)
        single_group = _TestDistGroup(world_size=1)
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        with pytest.MonkeyPatch.context() as mp, set_current_vllm_config(config):
            spi_fixture._set_cpu_parallel(mp, size=2, rank=0, group=sp_group.device_group)
            attn = LingBotSelfAttention(dim=16, num_heads=2).eval()
            attn._sp2_weight = torch.empty(16, 24)
            attn._sp2_bias = torch.zeros(24)
            attn._sp2_scale = torch.ones(1, 24)
            hidden = torch.empty((1, 2340, 5120), dtype=torch.bfloat16)
            rotary = (torch.empty((4680, 64)), torch.empty((4680, 64)))
            quant_out = (torch.zeros(2340, 16, dtype=torch.uint8), torch.ones(2340, 1))
            mm_out = torch.zeros(4680, 24)
            empty_t = torch.empty(0)
            paged_cache = ARDiffusionPagedLayerInputs(
                empty_t, empty_t, empty_t, 1, 4680, empty_t, empty_t, empty_t, empty_t, empty_t, 2340, 4680
            )
            all_to_all_spy = Mock(side_effect=AssertionError("reverse all_to_all_single must not run"))
            out_proj_spy = Mock(side_effect=AssertionError("attn.o must not run"))

            def ok_all_gather(out_t, in_t, group=None):
                self.assertIs(group, sp_group.device_group)

            # Case A: _rotate_sp2 OOMs AFTER all_reduce(sums) inside _gathered_qkv -> caught by rev_prep_exc (3 int32).
            rank0_int32: list[int] = []

            def rank0_ar(tensor, *, op=torch.distributed.ReduceOp.SUM, group=None):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32.append(int(tensor.item()))

            rank1_int32: list[int] = []

            def rank1_ar(tensor, *, op=torch.distributed.ReduceOp.SUM, group=None):
                self.assertIs(group, sp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32)
                    rank1_int32.append(int(tensor.item()))
                    if idx < len(rank0_int32):
                        tensor.fill_(max(int(tensor.item()), rank0_int32[idx]))

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch.object(torch, "_scaled_mm", return_value=mm_out),
                patch.object(lingbot_transformer, "_rotate_sp2", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(lingbot_transformer, "paged_write_attn", return_value=torch.zeros(4680, 1, 8)),
                patch.object(attn.o, "forward", out_proj_spy),
                patch("torch.distributed.all_gather_into_tensor", side_effect=ok_all_gather),
                patch("torch.distributed.all_to_all_single", all_to_all_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    attn(hidden, cache=paged_cache, current_start=0, rotary_emb=rotary, sink_tokens=0)

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch.object(torch, "_scaled_mm", return_value=mm_out),
                patch.object(lingbot_transformer, "_rotate_sp2", return_value=torch.zeros(1, 4680, 1, 8)),
                patch.object(lingbot_transformer, "paged_write_attn", return_value=torch.zeros(4680, 1, 8)),
                patch.object(attn.o, "forward", out_proj_spy),
                patch("torch.distributed.all_gather_into_tensor", side_effect=ok_all_gather),
                patch("torch.distributed.all_to_all_single", all_to_all_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    attn(hidden, cache=paged_cache, current_start=0, rotary_emb=rotary, sink_tokens=0)

            all_to_all_spy.assert_not_called()
            out_proj_spy.assert_not_called()
            self.assertEqual(rank0_int32, [0, 0, 1])
            self.assertEqual(rank1_int32, [0, 0, 0])

            # Case B: Failure already synced inside _gathered_qkv (gather_prep_exc) does NOT emit duplicate rev_prep_exc.
            rank0_synced: list[int] = []
            rank1_synced: list[int] = []

            def rank0_ar_synced(tensor, *, op=torch.distributed.ReduceOp.SUM, group=None):
                if tensor.dtype == torch.int32:
                    rank0_synced.append(int(tensor.item()))

            def rank1_ar_synced(tensor, *, op=torch.distributed.ReduceOp.SUM, group=None):
                if tensor.dtype == torch.int32:
                    idx = len(rank1_synced)
                    rank1_synced.append(int(tensor.item()))
                    if idx < len(rank0_synced):
                        tensor.fill_(max(int(tensor.item()), rank0_synced[idx]))

            with (
                patch.object(ops, "scaled_fp8_quant", side_effect=RuntimeError("CUDA out of memory")),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar_synced),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    attn(hidden, cache=paged_cache, current_start=0, rotary_emb=rotary, sink_tokens=0)

            with (
                patch.object(ops, "scaled_fp8_quant", return_value=quant_out),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=sp_group),
                patch("vllm.distributed.get_tp_group", return_value=single_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar_synced),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    attn(hidden, cache=paged_cache, current_start=0, rotary_emb=rotary, sink_tokens=0)

            self.assertEqual(rank0_synced, [1])
            self.assertEqual(rank1_synced, [0])

    def test_block_ffn_tp2_oom_before_row_parallel_ffn2(self):
        single_group = _TestDistGroup(world_size=1)
        tp_group = _TestDistGroup(world_size=2)
        with pytest.MonkeyPatch.context() as mp:
            model = self._build_sp2_replay_fixture(mp, sp_size=1, sp_rank=0, tp_size=2, tp_rank=0, tp_group=tp_group)
            block = model.blocks[0]
            self.assertEqual(block.self_attn._tp_size, 2)
            ffn2_spy = Mock(side_effect=AssertionError("ffn[2] TP all_reduce must not run"))
            hidden = torch.zeros(1, 3, 16)
            enc = torch.zeros(1, 2, 16)
            t_proj = torch.zeros(1, 3, 6, 16)
            cam = torch.zeros(1, 3, 16)
            rotary = (torch.ones(3, 4), torch.zeros(3, 4))
            self_cache = LingBotAttentionCache(key=torch.zeros(1, 6, 2, 4), value=torch.zeros(1, 6, 2, 4))

            rank0_int32: list[int] = []

            def rank0_ar(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    rank0_int32.append(int(tensor.item()))

            rank1_int32: list[int] = []

            def rank1_ar(tensor, *, op, group):
                self.assertIs(group, tp_group.device_group)
                if tensor.dtype == torch.int32:
                    self.assertIs(op, torch.distributed.ReduceOp.MAX)
                    idx = len(rank1_int32)
                    rank1_int32.append(int(tensor.item()))
                    if idx < len(rank0_int32):
                        tensor.fill_(max(int(tensor.item()), rank0_int32[idx]))

            with (
                patch.object(block.ffn[0], "forward", side_effect=RuntimeError("CUDA out of memory")),
                patch.object(block.ffn[2], "forward", ffn2_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.communication_op.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank0_ar),
            ):
                with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                    block(
                        hidden,
                        enc,
                        t_proj,
                        cam,
                        self_cache=self_cache,
                        cross_cache=None,
                        current_start=0,
                        sink_tokens=0,
                        update_cache=False,
                        rotary_emb=rotary,
                    )

            with (
                patch.object(block.ffn[2], "forward", ffn2_spy),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("vllm_omni.diffusion.distributed.parallel_state.get_sp_group", return_value=single_group),
                patch("vllm.distributed.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp_group),
                patch("vllm.distributed.communication_op.get_tp_group", return_value=tp_group),
                patch("torch.distributed.all_reduce", side_effect=rank1_ar),
            ):
                with self.assertRaisesRegex(RuntimeError, "another rank"):
                    block(
                        hidden,
                        enc,
                        t_proj,
                        cam,
                        self_cache=self_cache,
                        cross_cache=None,
                        current_start=0,
                        sink_tokens=0,
                        update_cache=False,
                        rotary_emb=rotary,
                    )

            ffn2_spy.assert_not_called()
            # Barriers under TP=2:
            # [block prep, self_attn qkv_proj, self_attn rev_prep_exc, camera_modulation,
            #  cross q, cross k, cross out, ffn prep].
            self.assertEqual(rank0_int32, [0, 0, 0, 0, 0, 0, 0, 1])
            self.assertEqual(rank1_int32, [0, 0, 0, 0, 0, 0, 0, 0])


def _gloo_sp2_cold_replay_worker(rank: int, rendezvous: str, results: Any) -> None:
    import torch.distributed as dist
    from vllm import distributed as vllm_distributed
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as vllm_parallel_state
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.attention import layer as attn_layer
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
    from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state
    from vllm_omni.diffusion.layers.custom_op import CustomOp

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    reset_calls = [0]
    exc_type = ""
    exc_msg = ""
    head_outcome: tuple[str, str, int] = ("", "", 0)
    leased_outcome: tuple[str, str, int, int] = ("", "", 0, 0)
    try:
        sp_group = SimpleNamespace(
            world_size=2,
            rank=rank,
            ulysses_world_size=2,
            ulysses_rank=rank,
            ulysses_group=dist.group.WORLD,
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
        )
        single_group = SimpleNamespace(world_size=1, device_group=None, cpu_group=None)
        with pytest.MonkeyPatch.context() as mp:
            for module in (linear, parameter, lingbot_transformer):
                mp.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
                mp.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
            mp.setattr(attn_layer, "get_attn_backend_for_role", lambda **kwargs: (SDPABackend, None))
            mp.setattr(CustomOp, "dispatch_forward", lambda op: op.forward_native)
            mp.setattr(lingbot_transformer, "get_sp_group", lambda: sp_group)
            mp.setattr(omni_parallel_state, "get_sp_group", lambda: sp_group)
            mp.setattr(vllm_distributed, "get_tp_group", lambda: single_group)
            mp.setattr(vllm_parallel_state, "get_tp_group", lambda: single_group)

            config = VllmConfig(device_config=DeviceConfig(device="cpu"))
            with set_current_vllm_config(config):
                model = CausalLingBotWorldTransformer3DModel(
                    patch_size=(1, 2, 2),
                    num_attention_heads=2,
                    attention_head_dim=8,
                    in_channels=4,
                    out_channels=2,
                    text_dim=8,
                    freq_dim=8,
                    ffn_dim=16,
                    num_layers=1,
                    num_frames_per_block=3,
                    sliding_window_num_frames=6,
                    sink_size=1,
                    rope_max_seq_len=32,
                ).eval()
                for module in model.modules():
                    if isinstance(module, linear.LinearBase):
                        module.cpu_linear = torch.nn.functional.linear  # type: ignore[attr-defined]

                def split(_module, _inputs, output):
                    return tuple(
                        tensor.chunk(2, dim=1 if index < 3 else 0)[rank] for index, tensor in enumerate(output)
                    )

                model.sp_prepare.register_forward_hook(split)

            pipe = LingBotWorldCausalDMDPipeline.__new__(LingBotWorldCausalDMDPipeline)
            torch.nn.Module.__init__(pipe)
            pipe.device = torch.device("cpu")
            pipe.od_config = _TestOdConfig()
            pipe._conditioning_projection_revision = 0
            pipe._ar_sessions = {}
            pipe._streaming_decode_states = {}
            pipe.transformer = model
            pipe._dmd_block_runner = LingBotDMDBlockRunner(model, device=torch.device("cpu"), enforce_eager=True)

            storage = TensorConditioningKVStorage(device=pipe.device, dtype=torch.float32, num_layers=1)
            scope = ConditioningKVScope(storage, "old", num_layers=1)

            def _reset():
                reset_calls[0] += 1

            ar_state = _TestARState(
                session_id="old",
                kv_cache=_TestKVCache(spec=_TestKVSpec(chunk_size=2)),
                conditioning_kv=scope,
                clear_cross_attention=scope.invalidate,
                get_kv_caches=lambda *args, **kwargs: [
                    LingBotAttentionCache(key=torch.zeros(1, 12, 1, 8), value=torch.zeros(1, 12, 1, 8))
                ],
                reset=Mock(side_effect=_reset),
            )
            pipe._ar_diffusion_kv_state = ar_state

            prompt_a = torch.ones(1, 2, 8)
            prompt_b = torch.full((1, 2, 8), 2.0)
            latents_block = torch.ones(1, 2, 3, 2, 4)
            cond_block = torch.ones(1, 2, 3, 2, 4)
            cam_block = torch.ones(1, 384, 3, 2, 4)
            blob = ARDiffusionSessionStateBlob(
                model="lingbot_world",
                session_id="old",
                chunk_index=2,
                commit_epoch=2,
                rng_state=torch.Generator().get_state(),
                sharding=ShardingMetadata(sp_size=2, sp_rank=rank),
                mode="cold",
                canonical_latents=torch.cat((latents_block, latents_block), dim=2),
                canonical_inputs=(
                    CanonicalBlockInputs(prompt_a, condition=cond_block, camera=cam_block),
                    CanonicalBlockInputs(prompt_b, condition=cond_block, camera=cam_block),
                ),
                text_key=("B", 4, "torch.float32"),
            )
            generator = torch.Generator().manual_seed(7)
            step_state = StepRequestState(
                request_id="old",
                chunk_num_steps=1,
                prompt_embeds=prompt_a,
                chunk_index=0,
                total_chunks=5,
                interaction_sessions={},
                sampling=OmniDiffusionSamplingParams(generator=generator, extra_args={"stream_request_id": "stream"}),
                extra=dict(
                    inputs=_LingBotRequestInputs(
                        prompt="B",
                        image=torch.zeros(1),
                        camera_trajectory=None,
                        camera_actions=None,
                        camera_action_script=None,
                        height=16,
                        width=16,
                        num_frames=57,
                        num_latent_frames=15,
                        output_type="pil",
                        max_sequence_length=4,
                        flow_shift=5.0,
                        generator=generator,
                    ),
                    dtype=torch.float32,
                    block_frames=3,
                    schedule=[LingBotDMDStep(1, 0.5, 0.5)],
                    initial_noise=torch.ones(1, 2, 15, 2, 4),
                    camera_embedding_cache=torch.ones(1, 384, 15, 2, 4),
                    camera_trajectory_cache=CameraTrajectory(torch.eye(4).repeat(15, 1, 1), torch.ones(15, 4)),
                ),
            )

            orig_empty_like = torch.empty_like
            with mp.context() as oom_mp:
                if rank == 0:

                    def oom_on_reverse_empty_like(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                        if tensor.ndim == 5:
                            raise RuntimeError("CUDA out of memory")
                        return orig_empty_like(tensor, *args, **kwargs)

                    oom_mp.setattr(lingbot_transformer.torch, "empty_like", oom_on_reverse_empty_like)

                try:
                    pipe.restore_session_state(
                        blob,
                        step_state=step_state,
                        active_prompt="B",
                        active_prompt_embeds=prompt_b,
                    )
                except BaseException as exc:
                    exc_type = type(exc).__name__
                    exc_msg = str(exc)

            # B2: Real Gloo SP2 self.head OOM before self.sp_output_gather.
            sp_gather_calls = [0]
            orig_sp_gather = model.sp_output_gather.forward

            def _counted_sp_gather(*args: Any, **kwargs: Any) -> torch.Tensor:
                sp_gather_calls[0] += 1
                return orig_sp_gather(*args, **kwargs)

            mp.setattr(model.sp_output_gather, "forward", _counted_sp_gather)
            if rank == 0:
                mp.setattr(model.head, "forward", Mock(side_effect=RuntimeError("CUDA out of memory")))
            head_cache = model.allocate_cache(
                batch_size=1,
                latent_height=2,
                latent_width=4,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            try:
                model(
                    hidden_states=torch.ones(1, 4, 3, 2, 4),
                    timestep=torch.zeros(1),
                    encoder_hidden_states=torch.ones(1, 2, 8),
                    camera_hidden_states=torch.ones(1, 384, 3, 2, 4),
                    cache=head_cache,
                    start_frame=0,
                    update_cache=False,
                )
            except BaseException as exc:
                head_outcome = (type(exc).__name__, str(exc), sp_gather_calls[0])

            # B7: Real Gloo SP2 self_attn with _projection_lease when rank 0 fails in attn before all_to_all_4D.
            all_to_all_calls = [0]
            lease_finish_calls = [0]
            orig_all_to_all_4d = lingbot_transformer.all_to_all_4D

            def _counted_all_to_all_4d(*args: Any, **kwargs: Any) -> Any:
                all_to_all_calls[0] += 1
                return orig_all_to_all_4d(*args, **kwargs)

            class _TestProjectionLease:
                def __init__(self) -> None:
                    self.projection_input = torch.zeros(1, 3, 5120)

                def mark_projection_written(self) -> None:
                    pass

                def finish(self) -> tuple[torch.Tensor]:
                    lease_finish_calls[0] += 1
                    return (torch.zeros(1, 3, 16),)

            with mp.context() as leased_mp:
                leased_mp.setattr(lingbot_transformer, "all_to_all_4D", _counted_all_to_all_4d)
                if rank == 0:
                    leased_mp.setattr(
                        model.blocks[0].self_attn.attn,
                        "forward",
                        Mock(side_effect=RuntimeError("CUDA out of memory")),
                    )
                try:
                    model.blocks[0].self_attn(
                        torch.zeros(1, 2, 16),
                        cache=None,
                        current_start=0,
                        rotary_emb=None,
                        sink_tokens=0,
                        update_cache=False,
                        kv_capture=[],
                        _projection_lease=_TestProjectionLease(),  # type: ignore[arg-type]
                    )
                except BaseException as exc:
                    leased_outcome = (type(exc).__name__, str(exc), all_to_all_calls[0], lease_finish_calls[0])
    finally:
        dist.destroy_process_group()
        results.put((rank, exc_type, exc_msg, reset_calls[0], head_outcome, leased_outcome))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_cold_replay_two_process_gloo_rank0_oom_no_hang(tmp_path):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    rendezvous = (tmp_path / "gloo_rendezvous").as_uri()
    procs = [ctx.Process(target=_gloo_sp2_cold_replay_worker, args=(rank, rendezvous, results)) for rank in (0, 1)]
    try:
        for proc in procs:
            proc.start()
        deadline = time.monotonic() + 180.0
        for proc in procs:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [proc.is_alive() for proc in procs]
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
        for proc in procs:
            proc.join(timeout=5.0)
    assert not any(alive), "Gloo SP2 peer hung on single-rank OOM during cold replay"
    for proc in procs:
        assert proc.exitcode == 0

    outcomes = {
        rank: (exc_type, exc_msg, resets, head_res, leased_res)
        for rank, exc_type, exc_msg, resets, head_res, leased_res in (
            results.get(timeout=5),
            results.get(timeout=5),
        )
    }
    assert outcomes[0][0] == "RuntimeError"
    assert "CUDA out of memory" in outcomes[0][1]
    assert outcomes[0][2] == 1
    assert "RuntimeError" in outcomes[1][0] or "SyncedFailureError" in outcomes[1][0]
    assert "another rank" in outcomes[1][1]
    assert outcomes[1][2] == 1
    assert outcomes[0][3] == ("RuntimeError", "CUDA out of memory", 0)
    assert "another rank" in outcomes[1][3][1] and outcomes[1][3][2] == 0
    assert outcomes[0][4] == ("RuntimeError", "CUDA out of memory", 0, 0)
    assert outcomes[1][4][0] == "_LingBotSyncedFailureError"
    assert "another rank" in outcomes[1][4][1] and outcomes[1][4][2:] == (0, 0)


def _gloo_tp2_worker(rank: int, rendezvous: str, results: Any) -> None:
    import torch.distributed as dist
    from vllm import distributed as vllm_distributed
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import communication_op as vllm_comm_op
    from vllm.distributed import parallel_state as vllm_parallel_state
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from vllm_omni.diffusion.attention import layer as attn_layer
    from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
    from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state
    from vllm_omni.diffusion.layers.custom_op import CustomOp

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    chunk_outcome: tuple[str, str, int] = ("", "", 0)
    cross_outcome: tuple[str, str, int] = ("", "", 0)
    encode_outcome: tuple[str, str, int] = ("", "", 0)
    ffn_outcome: tuple[str, str, int] = ("", "", 0)
    runner_outcome: tuple[int, str, list[bool]] = (0, "", [])
    probe_outcome: tuple[str, str] = ("", "")
    b5_outcome: tuple[tuple[str, str], tuple[str, str, int, int]] = (("", ""), ("", "", 0, 0))
    try:

        def _world_all_reduce(x: torch.Tensor) -> torch.Tensor:
            dist.all_reduce(x, group=dist.group.WORLD)
            return x

        tp_group = SimpleNamespace(
            world_size=2,
            rank=rank,
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
            all_reduce=_world_all_reduce,
        )
        single_group = SimpleNamespace(
            world_size=1,
            rank=0,
            ulysses_world_size=1,
            ulysses_rank=0,
            ulysses_group=None,
            device_group=None,
            cpu_group=None,
        )
        with pytest.MonkeyPatch.context() as mp:
            for module in (linear, parameter, lingbot_transformer):
                mp.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2)
                mp.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
            mp.setattr(attn_layer, "get_attn_backend_for_role", lambda **kwargs: (SDPABackend, None))
            mp.setattr(CustomOp, "dispatch_forward", lambda op: op.forward_native)
            mp.setattr(lingbot_transformer, "get_sp_group", lambda: single_group)
            mp.setattr(lingbot_transformer, "get_tp_group", lambda: tp_group)
            mp.setattr(omni_parallel_state, "get_sp_group", lambda: single_group)
            mp.setattr(vllm_distributed, "get_tp_group", lambda: tp_group)
            mp.setattr(vllm_parallel_state, "get_tp_group", lambda: tp_group)
            mp.setattr(vllm_comm_op, "get_tp_group", lambda: tp_group)

            # 1) prepare_next_chunk under TP2 with Rank 0 failing in _next_condition_chunk before _ar_text_caches.
            ar_text_calls = [0]
            pipe = LingBotWorldCausalDMDPipeline.__new__(LingBotWorldCausalDMDPipeline)
            torch.nn.Module.__init__(pipe)
            pipe.device = torch.device("cpu")
            pipe.od_config = _TestOdConfig()
            pipe._conditioning_projection_revision = 0
            pipe._ar_sessions = {"old": _LingBotARSessionState()}
            pipe._streaming_decode_states = {}
            mp.setattr(LingBotWorldCausalDMDPipeline, "ar_diffusion_hook", property(lambda _self: None))
            storage = TensorConditioningKVStorage(device=pipe.device, dtype=torch.float32, num_layers=1)
            scope = ConditioningKVScope(storage, "old", num_layers=1)
            pipe._ar_diffusion_kv_state = _TestARState(
                session_id="old",
                kv_cache=storage,
                conditioning_kv=scope,
                clear_cross_attention=scope.invalidate,
            )

            def _cond_chunk(*args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                if rank == 0:
                    raise RuntimeError("CUDA out of memory")
                return torch.ones(1, 1, 3, 1, 1), []

            orig_ar_text = pipe._ar_text_caches

            def _counted_ar_text(*args: Any, **kwargs: Any) -> Any:
                ar_text_calls[0] += 1
                return orig_ar_text(*args, **kwargs)

            pipe._next_condition_chunk = _cond_chunk  # type: ignore[method-assign]
            pipe._ar_text_caches = _counted_ar_text  # type: ignore[method-assign]
            generator = torch.Generator().manual_seed(7)
            step_state = StepRequestState(
                request_id="old",
                chunk_num_steps=1,
                prompt_embeds=torch.ones(1, 4, 2),
                chunk_index=0,
                total_chunks=2,
                interaction_sessions={},
                sampling=OmniDiffusionSamplingParams(generator=generator),
                extra=dict(
                    inputs=_LingBotRequestInputs(
                        prompt="A",
                        image=torch.zeros(1),
                        camera_trajectory=None,
                        camera_actions=None,
                        camera_action_script=None,
                        height=16,
                        width=16,
                        num_frames=57,
                        num_latent_frames=15,
                        output_type="pil",
                        max_sequence_length=4,
                        flow_shift=5.0,
                        generator=generator,
                    ),
                    dtype=torch.float32,
                    block_frames=3,
                    schedule=[LingBotDMDStep(1, 0.5, 0.5)],
                    initial_noise=torch.ones(1, 1, 6, 1, 1),
                    camera_embedding_cache=torch.ones(1, 1, 6, 1, 1),
                    camera_trajectory_cache=CameraTrajectory(torch.eye(4).repeat(6, 1, 1), torch.ones(6, 4)),
                ),
            )
            try:
                pipe.prepare_next_chunk(step_state)
            except BaseException as exc:
                chunk_outcome = (type(exc).__name__, str(exc), ar_text_calls[0])

            # 2) Real LingBotCrossAttention & CausalLingBotWorldTransformer3DModel under TP2 across 2 OS Gloo processes.
            config = VllmConfig(device_config=DeviceConfig(device="cpu"))
            with set_current_vllm_config(config):
                model = CausalLingBotWorldTransformer3DModel(
                    patch_size=(1, 2, 2),
                    num_attention_heads=4,
                    attention_head_dim=4,
                    in_channels=4,
                    out_channels=2,
                    text_dim=8,
                    freq_dim=8,
                    ffn_dim=16,
                    num_layers=1,
                    num_frames_per_block=3,
                    sliding_window_num_frames=6,
                    sink_size=1,
                    rope_max_seq_len=32,
                ).eval()
                for mod in model.modules():
                    if isinstance(mod, linear.LinearBase):
                        mod.cpu_linear = torch.nn.functional.linear  # type: ignore[attr-defined]
            cross = model.blocks[0].cross_attn
            o_calls = [0]
            orig_o = cross.o.forward

            def _counted_o(*args: Any, **kwargs: Any) -> torch.Tensor:
                o_calls[0] += 1
                return orig_o(*args, **kwargs)

            with mp.context() as cross_mp:
                cross_mp.setattr(cross.o, "forward", _counted_o)
                if rank == 0:
                    cross_mp.setattr(cross.attn, "forward", Mock(side_effect=RuntimeError("CUDA out of memory")))
                try:
                    cross(torch.zeros(1, 3, 16), torch.zeros(1, 2, 16), cache=None)
                except BaseException as exc:
                    cross_outcome = (type(exc).__name__, str(exc), o_calls[0])

            # 3) Real prepare_encode under TP2 with Rank 0 failing inside encode_prompt before _ar_text_caches.
            pipe.transformer = model
            pipe._ar_height = 16
            pipe._ar_width = 16
            pipe.vae_scale_factor_spatial = 4
            pipe.vae_scale_factor_temporal = 4
            mp.setattr(
                pipe,
                "_parse_request",
                lambda _req: _LingBotRequestInputs(
                    prompt="A",
                    image=torch.zeros(1),
                    camera_trajectory=None,
                    camera_actions=None,
                    camera_action_script=None,
                    height=16,
                    width=16,
                    num_frames=9,
                    num_latent_frames=3,
                    output_type="pil",
                    max_sequence_length=4,
                    flow_shift=5.0,
                    generator=torch.Generator().manual_seed(7),
                ),
            )

            def _encode_prompt(*args: Any, **kwargs: Any) -> torch.Tensor:
                del args, kwargs
                if rank == 0:
                    raise RuntimeError("CUDA out of memory")
                return torch.ones(1, 2, 8)

            mp.setattr(pipe, "encode_prompt", _encode_prompt)
            encode_state = StepRequestState(
                request_id="old",
                prompt="A",
                chunk_num_steps=1,
                chunk_index=0,
                interaction_sessions={},
                sampling=OmniDiffusionSamplingParams(generator=torch.Generator().manual_seed(7)),
                extra={},
            )
            ar_text_calls[0] = 0
            try:
                pipe.prepare_encode(encode_state)
            except BaseException as exc:
                encode_outcome = (type(exc).__name__, str(exc), ar_text_calls[0])

            # 4) Real CausalLingBotWorldTransformer3DModel + LingBotAttentionBlock.ffn[0] OOM before ffn[2].
            ffn2_calls = [0]
            orig_ffn2 = model.blocks[0].ffn[2].forward

            def _counted_ffn2(*args: Any, **kwargs: Any) -> torch.Tensor:
                ffn2_calls[0] += 1
                return orig_ffn2(*args, **kwargs)

            with mp.context() as ffn_mp:
                ffn_mp.setattr(model.blocks[0].ffn[2], "forward", _counted_ffn2)
                if rank == 0:
                    ffn_mp.setattr(
                        model.blocks[0].ffn[0], "forward", Mock(side_effect=RuntimeError("CUDA out of memory"))
                    )
                cache = model.allocate_cache(
                    batch_size=1,
                    latent_height=4,
                    latent_width=4,
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                )
                try:
                    model(
                        hidden_states=torch.ones(1, 4, 3, 4, 4),
                        timestep=torch.zeros(1),
                        encoder_hidden_states=torch.ones(1, 2, 8),
                        camera_hidden_states=torch.ones(1, 384, 3, 4, 4),
                        cache=cache,
                        start_frame=0,
                        update_cache=False,
                    )
                except BaseException as exc:
                    ffn_outcome = (type(exc).__name__, str(exc), ffn2_calls[0])
            # 5) B1: DiffusionModelRunner._prepare_batch_inputs under real Gloo TP2 with Rank 0 prepare_encode OOM.
            pipe.enable_diffusion_pipeline_profiler = False
            dit_sync_calls: list[bool] = []
            orig_dit_sync = model_runner_module._dit_any_rank_failed

            def _counted_dit_sync(local_failed: bool) -> bool:
                dit_sync_calls.append(local_failed)
                return orig_dit_sync(local_failed)

            mp.setattr(model_runner_module, "_dit_any_rank_failed", _counted_dit_sync)
            runner = object.__new__(model_runner_module.DiffusionModelRunner)
            runner.pipeline = pipe
            runner.release_step_requests = Mock()
            runner._initialize_generator = Mock(return_value=None)  # type: ignore[method-assign]
            runner_state = StepRequestState(
                request_id="old-runner",
                prompt="A",
                chunk_num_steps=1,
                chunk_index=0,
                interaction_sessions={},
                sampling=OmniDiffusionSamplingParams(generator=torch.Generator().manual_seed(7)),
                extra={},
            )
            prepared, batch, errs = model_runner_module.DiffusionModelRunner._prepare_batch_inputs(
                runner, [runner_state], ["old-runner"]
            )
            err_msg = ""
            if errs and errs[0].result is not None and errs[0].result.error is not None:
                err_msg = str(errs[0].result.error)
            runner_outcome = (
                len(prepared) + (1 if batch is not None else 0) + (0 if len(errs) == 1 else 10),
                err_msg,
                list(dit_sync_calls),
            )

            # 6) B3: LingBotDMDBlockRunner.probe_step under real Gloo TP2, SP1 with Rank 0 model.head OOM.
            block_runner = LingBotDMDBlockRunner(transformer=model, device=torch.device("cpu"), enforce_eager=True)
            probe_cache = model.allocate_cache(
                batch_size=1,
                latent_height=4,
                latent_width=4,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            with mp.context() as probe_mp:
                if rank == 0:
                    probe_mp.setattr(model.head, "forward", Mock(side_effect=RuntimeError("CUDA out of memory")))
                try:
                    block_runner.probe_step(
                        current_latents=torch.ones(1, 2, 3, 4, 4),
                        condition=torch.ones(1, 2, 3, 4, 4),
                        camera=torch.ones(1, 384, 3, 4, 4),
                        prompt_embeds=torch.ones(1, 2, 8),
                        cache=probe_cache,
                        ar=None,
                        start_frame=0,
                        timestep_value=1,
                        step_index=0,
                        total_steps=4,
                        sigma=1.0,
                    )
                except BaseException as exc:
                    probe_outcome = (type(exc).__name__, str(exc))

            # 7) B5: probe_step torch.full timestep OOM & generate_block apply_transition OOM under real Gloo TP2, SP1.
            ts_outcome: tuple[str, str] = ("", "")
            orig_full = torch.full
            with mp.context() as ts_mp:
                if rank == 0:

                    def _fail_timestep_full(*args: Any, **kwargs: Any) -> torch.Tensor:
                        if args == ((1,), 1) and kwargs.get("dtype") == torch.int64:
                            raise RuntimeError("CUDA out of memory")
                        return orig_full(*args, **kwargs)

                    ts_mp.setattr(lingbot_dmd_block.torch, "full", _fail_timestep_full)
                try:
                    block_runner.probe_step(
                        current_latents=torch.ones(1, 2, 3, 4, 4),
                        condition=torch.ones(1, 2, 3, 4, 4),
                        camera=torch.ones(1, 384, 3, 4, 4),
                        prompt_embeds=torch.ones(1, 2, 8),
                        cache=probe_cache,
                        ar=None,
                        start_frame=0,
                        timestep_value=1,
                        step_index=0,
                        total_steps=4,
                        sigma=1.0,
                    )
                except BaseException as exc:
                    ts_outcome = (type(exc).__name__, str(exc))

            gen_outcome: tuple[str, str, int, int] = ("", "", 0, 0)
            gen_cache = model.allocate_cache(
                batch_size=1,
                latent_height=4,
                latent_width=4,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            probe_calls = [0]
            commit_calls = [0]
            orig_probe = block_runner.probe_step
            orig_commit = block_runner.commit_block_kv

            def _counted_probe(*args: Any, **kwargs: Any) -> torch.Tensor:
                probe_calls[0] += 1
                return orig_probe(*args, **kwargs)

            def _counted_commit(*args: Any, **kwargs: Any) -> None:
                commit_calls[0] += 1
                orig_commit(*args, **kwargs)

            with mp.context() as gen_mp:
                gen_mp.setattr(block_runner, "probe_step", _counted_probe)
                gen_mp.setattr(block_runner, "commit_block_kv", _counted_commit)
                if rank == 0:
                    gen_mp.setattr(
                        block_runner, "apply_transition", Mock(side_effect=RuntimeError("CUDA out of memory"))
                    )
                try:
                    block_runner.generate_block(
                        condition=torch.ones(1, 2, 3, 4, 4),
                        camera=torch.ones(1, 384, 3, 4, 4),
                        prompt_embeds=torch.ones(1, 2, 8),
                        cache=gen_cache,
                        ar=None,
                        start_frame=0,
                        schedule=(LingBotDMDStep(1, 0.5, 0.5), LingBotDMDStep(2, 0.25, 0.25)),
                        generator=torch.Generator().manual_seed(7),
                        progress_bar=SimpleNamespace(update=lambda: None),  # type: ignore[arg-type]
                    )
                except BaseException as exc:
                    gen_outcome = (type(exc).__name__, str(exc), probe_calls[0], commit_calls[0])
            b5_outcome = (ts_outcome, gen_outcome)
    finally:
        dist.destroy_process_group()
        results.put(
            (rank, chunk_outcome, cross_outcome, encode_outcome, ffn_outcome, runner_outcome, probe_outcome, b5_outcome)
        )


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_cold_replay_two_process_gloo_tp2_early_or_cross_oom_no_hang(tmp_path):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    rendezvous = (tmp_path / "gloo_tp2_rendezvous").as_uri()
    procs = [ctx.Process(target=_gloo_tp2_worker, args=(rank, rendezvous, results)) for rank in (0, 1)]
    try:
        for proc in procs:
            proc.start()
        deadline = time.monotonic() + 180.0
        for proc in procs:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [proc.is_alive() for proc in procs]
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
        for proc in procs:
            proc.join(timeout=5.0)
    assert not any(alive), "Gloo TP2 peer hung on single-rank OOM"
    for proc in procs:
        assert proc.exitcode == 0

    outcomes = {
        rank: (chunk_res, cross_res, encode_res, ffn_res, runner_res, probe_res, b5_res)
        for rank, chunk_res, cross_res, encode_res, ffn_res, runner_res, probe_res, b5_res in (
            results.get(timeout=5),
            results.get(timeout=5),
        )
    }
    assert outcomes[0][0] == ("RuntimeError", "CUDA out of memory", 0)
    assert "another rank" in outcomes[1][0][1] and outcomes[1][0][2] == 0
    assert outcomes[0][1] == ("RuntimeError", "CUDA out of memory", 0)
    assert "another rank" in outcomes[1][1][1] and outcomes[1][1][2] == 0
    assert outcomes[0][2] == ("RuntimeError", "CUDA out of memory", 0)
    assert "another rank" in outcomes[1][2][1] and outcomes[1][2][2] == 0
    assert outcomes[0][3] == ("RuntimeError", "CUDA out of memory", 0)
    assert "another rank" in outcomes[1][3][1] and outcomes[1][3][2] == 0
    assert outcomes[0][4][0] == 0 and "CUDA out of memory" in outcomes[0][4][1]
    assert outcomes[1][4][0] == 0 and "another rank" in outcomes[1][4][1]
    assert outcomes[0][4][2] == [False] and outcomes[1][4][2] == [False]
    assert outcomes[0][5] == ("RuntimeError", "CUDA out of memory")
    assert outcomes[1][5][0] == "_LingBotSyncedFailureError" and "another rank" in outcomes[1][5][1]
    assert outcomes[0][6][0] == ("RuntimeError", "CUDA out of memory")
    assert outcomes[1][6][0][0] == "_LingBotSyncedFailureError" and "another rank" in outcomes[1][6][0][1]
    assert outcomes[0][6][1] == ("RuntimeError", "CUDA out of memory", 1, 0)
    assert outcomes[1][6][1][0] == "_LingBotSyncedFailureError"
    assert "another rank" in outcomes[1][6][1][1] and outcomes[1][6][1][2:] == (1, 0)
