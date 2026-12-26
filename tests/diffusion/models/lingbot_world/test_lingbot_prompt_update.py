# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.conditioning import ConditioningKVScope, TensorConditioningKVStorage
from vllm_omni.diffusion.models.lingbot_world.camera import CameraTrajectory
from vllm_omni.diffusion.models.lingbot_world.dmd_block import LingBotDMDStep
from vllm_omni.diffusion.models.lingbot_world.pipeline import (
    LingBotWorldCausalDMDPipeline,
    _LingBotARSessionState,
    _LingBotRequestInputs,
)
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.experimental.ar_diffusion.spi import ARDiffusionSessionStateBlob, CanonicalBlockInputs, ShardingMetadata
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class TestLingBotPromptUpdate(unittest.TestCase):
    def setUp(self):
        pipe = LingBotWorldCausalDMDPipeline.__new__(LingBotWorldCausalDMDPipeline)
        torch.nn.Module.__init__(pipe)
        self.pipe = pipe
        pipe.device = torch.device("cpu")
        pipe.od_config = SimpleNamespace()
        pipe._conditioning_projection_revision = 0
        cross = SimpleNamespace(
            num_local_heads=1, head_dim=2, norm_k=torch.nn.Identity(), k=torch.nn.Identity(), v=torch.nn.Identity()
        )
        pipe.transformer = SimpleNamespace(
            config=SimpleNamespace(num_frames_per_block=3, patch_size=(1, 1, 1), out_channels=1),
            dtype=torch.float32,
            ar_diffusion_sharding=ShardingMetadata,
            blocks=[SimpleNamespace(cross_attn=cross)],
            text_embedding=Mock(side_effect=torch.nn.Identity()),
        )
        pipe._ar_sessions = {"s": _LingBotARSessionState()}
        pipe._streaming_decode_states = {}
        pipe._next_condition_chunk = lambda *args, **kwargs: (torch.ones(1, 1, 3, 1, 1), [])
        self.replay: list[torch.Tensor] = []
        storage = TensorConditioningKVStorage(device=pipe.device, dtype=torch.float32, num_layers=1)
        scope = ConditioningKVScope(storage, "s", num_layers=1)
        pipe._decode_chunk_to_pixels = lambda *args, **kwargs: torch.zeros(3, 1, 1, 3, dtype=torch.uint8)
        pipe._dmd_block_runner = SimpleNamespace(
            probe_step=lambda **kw: (kw["prompt_embeds"], kw["ar"].cross_attention),
            commit_block_kv=lambda **kw: self.replay.append(kw["prompt_embeds"]),
        )
        pipe._ar_diffusion_kv_state = SimpleNamespace(
            session_id="s",
            num_layers=1,
            _require_window_boundary=lambda branch: SimpleNamespace(completed_chunks=0),
            get_kv_caches=lambda *args, **kwargs: [],
            commit_paged_context=lambda branch: None,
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
            actual, caches = pipe.denoise_step(SimpleNamespace(), states=[state])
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
            return SimpleNamespace(input_ids=[texts[0].split() + ["eos"] * int(add_special_tokens)])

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
