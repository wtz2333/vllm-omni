# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keyboard camera actions for ABot-World."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

_ACTION_ORDER = ("w", "a", "s", "d", "i", "j", "k", "l")
ACTION_KEYS: tuple[str, ...] = _ACTION_ORDER
CAMERA_ACTION_SCRIPT_KEY = "camera_action_script"
PREPROCESSED_CAMERA_ACTION_SCRIPT_KEY = "_abot_camera_action_script"
_VALID_ACTIONS = frozenset(_ACTION_ORDER)
_ACTION_BIT_INDEX = {action: idx for idx, action in enumerate(_ACTION_ORDER)}
_ACTION_CONTROL_DIM = 32


def _normalize_actions(value: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a sequence of ABot action keys.")
    actions: set[str] = set()
    for item in value:
        if not isinstance(item, str) or item.lower() not in _VALID_ACTIONS:
            raise ValueError(f"{field} supports only W/A/S/D/I/J/K/L action keys.")
        actions.add(item.lower())
    return tuple(action for action in _ACTION_ORDER if action in actions)


def _normalize_frames(value: object, *, field: str) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a sequence of per-frame action lists.")
    return tuple(_normalize_actions(actions, field=f"{field}[{index}]") for index, actions in enumerate(value))


def _normalize_state_transitions(value: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("ABot state-mode camera actions require non-empty transitions.")
    normalized: list[tuple[str, ...]] = []
    previous_timestamp: int | None = None
    for index, transition in enumerate(value):
        if not isinstance(transition, Mapping):
            raise ValueError("Each ABot camera state transition must be a mapping.")
        timestamp = transition.get("client_ts_ms")
        if timestamp is not None:
            if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
                raise ValueError("client_ts_ms must be a non-negative integer when provided.")
            if previous_timestamp is not None and timestamp < previous_timestamp:
                raise ValueError("client_ts_ms values must be monotonic within one event.")
            previous_timestamp = timestamp
        normalized.append(
            _normalize_actions(
                transition.get("actions"),
                field=f"camera state transitions[{index}].actions",
            )
        )
    return tuple(normalized)


def parse_abot_camera_action_script(
    value: object,
    *,
    frames_per_chunk: int = 3,
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Validate a request-scoped action script, one frame list per chunk."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("camera_action_script must be a sequence of chunks.")
    chunks = tuple(
        _normalize_frames(chunk, field=f"camera_action_script[{index}]") for index, chunk in enumerate(value)
    )
    if any(len(chunk) != frames_per_chunk for chunk in chunks):
        raise ValueError(
            f"camera_action_script must contain exactly {frames_per_chunk} latent-frame action lists per chunk."
        )
    return chunks


@dataclass(frozen=True)
class ABotCameraUpdate:
    """One validated mid-generation camera update.

    ``actions`` holds key-state transitions in ``state`` mode and one action
    list per latent frame in ``script`` mode.
    """

    mode: Literal["state", "script"]
    actions: tuple[tuple[str, ...], ...]


def parse_abot_camera_update(payload: Mapping[str, object]) -> ABotCameraUpdate:
    """Validate an ABot ``multi_modal_data.camera`` interaction payload."""

    mode = payload.get("mode")
    if mode == "state":
        if set(payload) != {"mode", "transitions"}:
            raise ValueError("ABot state-mode camera updates take exactly mode and transitions.")
        return ABotCameraUpdate(mode="state", actions=_normalize_state_transitions(payload["transitions"]))
    if mode == "script":
        if set(payload) != {"mode", "frames"}:
            raise ValueError("ABot script-mode camera updates take exactly mode and frames.")
        return ABotCameraUpdate(
            mode="script",
            actions=_normalize_frames(payload["frames"], field="camera action script frames"),
        )
    raise ValueError("ABot camera updates require mode='state' or mode='script'.")


def encode_discrete_actions(
    camera_actions: Sequence[Sequence[str]] | None,
    *,
    frames_per_chunk: int = 3,
) -> list[int]:
    """Encode per-frame discrete action keys into 8-bit integer bitmasks."""
    if frames_per_chunk <= 0:
        raise ValueError("frames_per_chunk must be positive.")
    if camera_actions is None:
        return [0] * frames_per_chunk
    frames = _normalize_frames(camera_actions, field="camera_actions")
    if len(frames) != frames_per_chunk:
        raise ValueError(f"Expected {frames_per_chunk} latent-frame action lists, got {len(frames)}.")
    encoded: list[int] = []
    for frame_actions in frames:
        mask = 0
        for key in frame_actions:
            mask |= 1 << _ACTION_BIT_INDEX[key]
        encoded.append(mask)
    return encoded


def decode_discrete_actions(
    encoded_masks: Sequence[int],
    *,
    frames_per_chunk: int = 3,
) -> tuple[tuple[str, ...], ...]:
    """Decode 8-bit integer bitmasks back into canonical per-frame action tuples."""
    if frames_per_chunk <= 0:
        raise ValueError("frames_per_chunk must be positive.")
    if not isinstance(encoded_masks, Sequence) or isinstance(encoded_masks, (str, bytes)):
        raise ValueError("encoded_masks must be a sequence of integers.")
    if len(encoded_masks) != frames_per_chunk:
        raise ValueError(f"Expected {frames_per_chunk} action bitmasks, got {len(encoded_masks)}.")
    valid_mask = (1 << len(_ACTION_ORDER)) - 1
    frames: list[tuple[str, ...]] = []
    for index, raw in enumerate(encoded_masks):
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0 or raw > valid_mask:
            raise ValueError(f"encoded_masks[{index}] must be an integer in [0, {valid_mask}], got {raw!r}.")
        frames.append(tuple(key for bit, key in enumerate(_ACTION_ORDER) if raw & (1 << bit)))
    return tuple(frames)


def encode_discrete_action_chunks(
    chunks: Sequence[Sequence[Sequence[str]] | None],
    *,
    frames_per_chunk: int = 3,
) -> list[list[int]]:
    """Encode a chunk sequence into compact per-chunk 8-bit action bitmasks."""
    return [encode_discrete_actions(chunk, frames_per_chunk=frames_per_chunk) for chunk in chunks]


def decode_discrete_action_chunks(
    encoded_chunks: Sequence[Sequence[int]],
    *,
    frames_per_chunk: int = 3,
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Decode compact per-chunk action bitmasks into canonical chunk tuples."""
    return tuple(decode_discrete_actions(chunk, frames_per_chunk=frames_per_chunk) for chunk in encoded_chunks)


def dense_action_condition_bytes(
    num_chunks: int,
    *,
    frames_per_chunk: int = 3,
    height: int = 512,
    width: int = 832,
    dtype_bytes: int = 2,
) -> int:
    """Exact byte size of dense [1, 32, frames_per_chunk, H, W] action tensors."""
    if num_chunks < 0 or frames_per_chunk <= 0 or height <= 0 or width <= 0 or dtype_bytes <= 0:
        raise ValueError("Action condition byte calculation requires valid positive geometry.")
    return num_chunks * _ACTION_CONTROL_DIM * frames_per_chunk * height * width * dtype_bytes


def build_abot_action_tensor(
    camera_actions: Sequence[Sequence[str]] | None,
    *,
    num_latent_frames: int,
    height: int,
    width: int,
    device: object,
    dtype: object,
) -> object:
    """Deterministically build [1, 32, num_latent_frames, height, width] action tensor."""
    import torch

    t = torch.zeros(1, num_latent_frames, len(_ACTION_ORDER), device=device, dtype=dtype)
    if camera_actions is not None:
        frames = _normalize_frames(camera_actions, field="camera_actions")
        for fi, actions in enumerate(frames):
            if fi >= num_latent_frames:
                break
            for action in actions:
                t[0, fi, _ACTION_BIT_INDEX[action]] = 1.0
    t = t.unsqueeze(2).unsqueeze(2).expand(-1, -1, height, width, -1)
    t = t.permute(0, 4, 1, 2, 3).contiguous()
    return t.repeat_interleave(4, dim=1).to(dtype=dtype)
