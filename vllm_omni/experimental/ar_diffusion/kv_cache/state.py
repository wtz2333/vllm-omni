# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-facing session state backed by paged AR-Diffusion KV storage."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import gcd
from typing import TYPE_CHECKING, cast

import torch
from vllm.logger import init_logger

from vllm_omni.experimental.ar_diffusion.kv_cache.conditioning import ConditioningKVScope
from vllm_omni.experimental.ar_diffusion.kv_cache.first_block import FirstBlockKVSnapshot
from vllm_omni.experimental.ar_diffusion.kv_cache.lifecycle import KVBackend, KVCacheLifecycle
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import (
    ChunkWindowManager,
    StagedWindowBlocks,
    chunk_window_compacted_tokens,
    compute_slot_mapping,
    visible_window_blocks,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedForwardContext,
    ARDiffusionPagedLayerContext,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.experimental.ar_diffusion.spi import ShardingMetadata, WindowKVSnapshot


@dataclass(frozen=True)
class PagedKVTask:
    """One legacy paged-attention request to prepare and optionally commit."""

    kv_branch: str
    seq_len: int
    commit_current: bool


if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.manager import (
        ARDiffusionKVCache,
        ARDiffusionRequestAdapter,
    )
    from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV, WorldKVConfig

_log = init_logger(__name__)


class PreparedWindowRestore:
    """Staged warm window restore that can be committed or aborted atomically."""

    def __init__(
        self,
        *,
        state: ARDiffusionKVState,
        kv_branch: str,
        adapter: ARDiffusionRequestAdapter,
        staged_blocks: StagedWindowBlocks,
        completed_chunks: int,
        compacted_tokens: int,
        committed_tokens: int,
    ) -> None:
        self._state = state
        self._kv_branch = kv_branch
        self._adapter = adapter
        self._staged_blocks = staged_blocks
        self._completed_chunks = completed_chunks
        self._compacted_tokens = compacted_tokens
        self._committed_tokens = committed_tokens
        self._committed = False
        self._aborted = False

    def commit(self) -> None:
        if self._committed:
            return
        if self._aborted:
            raise RuntimeError("Cannot commit an aborted window restore")
        self._staged_blocks.commit()
        self._state.kv_cache.history_staging_state.signature = None
        self._adapter._completed_chunks = self._completed_chunks
        self._adapter.compacted_tokens = self._compacted_tokens
        self._state._committed[self._kv_branch] = self._committed_tokens
        self._committed = True

    def abort(self) -> None:
        if self._committed or self._aborted:
            return
        self._staged_blocks.abort()
        self._aborted = True


class ARDiffusionKVState(KVBackend[PagedKVTask, list[ARDiffusionPagedLayerContext]], KVCacheLifecycle[str]):
    """Runner-owned KV state for one session and any number of KV branches.

    KV branches are addressed by the names in ``ARDiffusionKVCacheSpec``. Each
    branch owns an independent request adapter and therefore independent
    resident self-attention blocks. Named cross-attention allocations are also
    session-scoped and are released by :meth:`close`.
    """

    def __init__(
        self,
        kv_cache: ARDiffusionKVCache,
        session_id: str,
        adapters: Mapping[str, ARDiffusionRequestAdapter],
        *,
        num_layers: int,
    ) -> None:
        expected = tuple(kv_branch.name for kv_branch in kv_cache.kv_branches)
        if set(adapters) != set(expected):
            raise ValueError(
                "AR-Diffusion session adapters must match the configured KV branches; "
                f"expected {expected}, got {tuple(adapters)}"
            )
        self.kv_cache: ARDiffusionKVCache = kv_cache
        self.session_id = session_id
        self.adapters = dict(adapters)
        self.num_layers = num_layers
        self._committed: dict[str, int] = dict.fromkeys(expected, 0)
        self._paged_pending: dict[str, ARDiffusionPagedForwardContext | None] = dict.fromkeys(expected)
        self._paged_tasks: dict[str, PagedKVTask] = {}
        self._closed = False
        self._released = False
        self._pending_cross: object | None = None
        self.release_errors: tuple[str, ...] | None = None
        self._segments: dict[str, ARDiffusionSegmentedKVState] = {}
        self._worldkv_memories: dict[str, WorldKV] = {}
        self.conditioning_kv = ConditioningKVScope(kv_cache, session_id, num_layers)

    def worldkv(self, kv_branch: str, config: WorldKVConfig, *, tokens_per_frame: int) -> WorldKV:
        """Return runner-owned policy memory; its capacity is reserved by the model spec."""
        from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV

        self.adapter(kv_branch)
        if kv_branch not in self._worldkv_memories:
            self._worldkv_memories[kv_branch] = WorldKV(
                config,
                num_layers=self.num_layers,
                tokens_per_frame=tokens_per_frame,
            )
        memory = self._worldkv_memories[kv_branch]
        if (memory.config, memory.tokens_per_frame) != (config, tokens_per_frame):
            raise ValueError("WorldKV configuration cannot change within a session")
        return memory

    def segmented(self, kv_branch: str) -> ARDiffusionSegmentedKVState:
        """Return this branch's runner-owned exact-token segment state."""
        adapter = self.adapter(kv_branch)
        if kv_branch not in self._segments:
            self._segments[kv_branch] = ARDiffusionSegmentedKVState(self.kv_cache, adapter.request_id, kv_branch)
        return self._segments[kv_branch]

    @property
    def kv_branch_names(self) -> tuple[str, ...]:
        return tuple(self.adapters)

    def adapter(self, kv_branch: str) -> ARDiffusionRequestAdapter:
        """Return the request adapter for one logical KV branch."""
        if self._closed:
            raise RuntimeError(f"AR-Diffusion session {self.session_id!r} is closed")
        try:
            adapter = self.adapters[kv_branch]
            self.kv_cache._require_current_adapter(adapter)
            return adapter
        except KeyError as exc:
            raise KeyError(f"Unknown AR-Diffusion KV branch {kv_branch!r}; expected {self.kv_branch_names}") from exc

    def get_kv_caches(
        self,
        kv_branch: str,
        seq_len: int | None = None,
        commit_current: bool = False,
    ) -> list[ARDiffusionPagedLayerContext]:
        if seq_len is None:
            raise ValueError("AR-Diffusion paged self-attention requires seq_len in get_kv_caches()")
        return self.prepare_paged_context(kv_branch, seq_len, commit_current)

    def prepare(self, tasks: Sequence[PagedKVTask]) -> list[list[ARDiffusionPagedLayerContext]]:
        """Prepare branch-local paged views, without converting segmented KV."""
        if len({task.kv_branch for task in tasks}) != len(tasks):
            raise ValueError("A paged KV batch cannot write the same branch twice")
        for task in tasks:
            self.adapter(task.kv_branch)
            if task.seq_len <= 0:
                raise ValueError("seq_len must be positive")
            if task.seq_len % self.kv_cache.spec.chunk_size:
                raise AssertionError("AR-Diffusion expects frame-aligned seq_len")
            pending = self._paged_pending.get(task.kv_branch)
            if pending is not None and pending.commit_current and pending._allocated_video and not pending._committed:
                raise RuntimeError("AR-Diffusion paged context replaced before its managed current chunk was committed")
        views = [self._prepare_paged_context(task.kv_branch, task.seq_len, task.commit_current) for task in tasks]
        self._paged_tasks.update((task.kv_branch, task) for task in tasks)
        return views

    def publish(self, tasks: Sequence[PagedKVTask]) -> None:
        """Advance only the prepared branches after their successful forward."""
        if len({task.kv_branch for task in tasks}) != len(tasks):
            raise ValueError("A paged KV batch cannot publish the same branch twice")
        for task in tasks:
            self.adapter(task.kv_branch)
            ctx = self._paged_pending.get(task.kv_branch)
            if ctx is None or self._paged_tasks.get(task.kv_branch) is not task:
                raise RuntimeError("Paged KV publication does not match a prepared task")
        for task in tasks:
            self._commit_paged_context(task.kv_branch)

    def prepare_paged_context(
        self,
        kv_branch: str,
        seq_len: int,
        commit_current: bool,
    ) -> list[ARDiffusionPagedLayerContext]:
        return self.prepare((PagedKVTask(kv_branch, seq_len, commit_current),))[0]

    def _prepare_paged_context(
        self, kv_branch: str, seq_len: int, commit_current: bool
    ) -> list[ARDiffusionPagedLayerContext]:
        """Return per-layer paged attention contexts for one KV branch forward.

        Allocation is lazy so distributed workers allocate only for KV branches
        they actually execute.
        """
        if self.kv_cache.segmented_spec is not None:
            raise RuntimeError("Segmented KV capabilities must use segmented() instead of frame-window contexts")
        cs = self.kv_cache.spec.chunk_size
        if int(seq_len) % cs != 0:
            raise AssertionError(
                f"AR-Diffusion expects frame-aligned seq_len (multiple of chunk_size={cs}), got {seq_len}"
            )

        pending = self._paged_pending.get(kv_branch)
        if pending is not None and pending.commit_current and pending._allocated_video and not pending._committed:
            raise RuntimeError("AR-Diffusion paged context replaced before its managed current chunk was committed")

        adapter = self.adapter(kv_branch)
        forward_ctx = ARDiffusionPagedForwardContext(
            kv_cache=self.kv_cache,
            adapter=adapter,
            kv_branch=kv_branch,
            history_block_ids=self.kv_cache.window_block_ids(adapter),
            seq_len=int(seq_len),
            commit_current=bool(commit_current),
            max_video_tokens=int(
                self.kv_cache.spec.sliding_window + self.kv_cache.spec.sink_chunks * self.kv_cache.spec.chunk_size
            ),
        )
        self._paged_pending[kv_branch] = forward_ctx
        _log.debug(
            "AR-Diffusion GET [%s] source=paged-attn layers=%d history_blocks=%d seq_len=%d commit_current=%s",
            kv_branch,
            self.num_layers,
            len(forward_ctx.history_block_ids),
            int(seq_len),
            bool(commit_current),
        )
        return [ARDiffusionPagedLayerContext(layer_idx=i, forward_ctx=forward_ctx) for i in range(self.num_layers)]

    def commit_paged_context(self, kv_branch: str) -> None:
        """Commit managed current blocks after one successful KV branch forward."""
        self.adapter(kv_branch)
        ctx = self._paged_pending.get(kv_branch)
        if ctx is not None:
            self.publish((self._paged_tasks[kv_branch],))

    def _commit_paged_context(self, kv_branch: str) -> None:
        self.adapter(kv_branch)
        ctx = self._paged_pending.get(kv_branch)
        if ctx is None:
            return
        if ctx.commit_current and ctx._allocated_video:
            n_chunks = ctx.seq_len // self.kv_cache.spec.chunk_size
            for _ in range(n_chunks):
                self.kv_cache.commit_chunk(ctx.adapter)
            self._committed[kv_branch] += ctx.seq_len
            _log.debug(
                "AR-Diffusion COMMIT [%s] new_tokens=%d chunks=%d resident=%d/%d",
                kv_branch,
                ctx.seq_len,
                n_chunks,
                len(self.kv_cache.window_block_ids(ctx.adapter)),
                self.kv_cache.spec.window_chunks,
            )
        ctx.mark_committed()
        self._paged_pending[kv_branch] = None
        self._paged_tasks.pop(kv_branch, None)

    def snapshot_first_block(self, kv_branch: str, token_count: int) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Copy a successfully committed opening block into immutable CPU storage."""
        adapter = self.adapter(kv_branch)
        if token_count <= 0 or token_count % self.kv_cache.spec.chunk_size:
            raise ValueError("first-block snapshot length must be a positive whole number of frames")
        if adapter.num_computed_tokens != token_count or self._paged_pending[kv_branch] is not None:
            raise RuntimeError("first-block K/V can be published only after its complete commit")
        slots = compute_slot_mapping(
            self.kv_cache.block_table(adapter), torch.arange(token_count), self.kv_cache.block_size
        )
        if any(int(block) == self.kv_cache.null_block_id for block in self.kv_cache.block_table(adapter)):
            raise RuntimeError("first-block K/V was evicted before snapshot publication")
        slots = slots.to(self.kv_cache.device)
        layers = []
        for layer in range(self.num_layers):
            key = self.kv_cache._k_pools[layer].index_select(0, slots).cpu().contiguous()
            value = self.kv_cache._v_pools[layer].index_select(0, slots).cpu().contiguous()
            layers.append((key, value))
        return tuple(layers)

    def restore_first_block(self, kv_branch: str, snapshot: FirstBlockKVSnapshot) -> None:
        """Copy a read-only snapshot into this request's newly owned video pages."""
        adapter = self.adapter(kv_branch)
        kv_cache = self.kv_cache
        key = snapshot.key
        if adapter.completed_chunks or self._committed[kv_branch]:
            raise RuntimeError("first-block K/V can only be restored into an empty request")
        if key.branch != kv_branch or key.num_layers != self.num_layers:
            raise ValueError("first-block snapshot has an incompatible branch or layer count")
        if (key.local_heads, key.head_size, key.dtype, key.device) != (
            kv_cache.num_kv_heads,
            kv_cache.head_size,
            kv_cache.dtype,
            kv_cache.device,
        ):
            raise ValueError("first-block snapshot has an incompatible storage representation")
        chunk_size = kv_cache.spec.chunk_size
        if key.token_count <= 0 or key.token_count % chunk_size:
            raise ValueError("first-block snapshot has an invalid token count")
        for start in range(0, key.token_count, chunk_size):
            kv_cache.allocate_token_slots(adapter, chunk_size)
            for layer, (k, v) in enumerate(snapshot.layers):
                kv_cache.write_chunk_kv(
                    layer,
                    k[start : start + chunk_size].to(kv_cache.device).unsqueeze(0),
                    v[start : start + chunk_size].to(kv_cache.device).unsqueeze(0),
                    adapter,
                )
            kv_cache.commit_chunk(adapter)
        self._committed[kv_branch] = key.token_count
        self._paged_pending[kv_branch] = None

    def _require_window_boundary(self, kv_branch: str) -> ARDiffusionRequestAdapter:
        adapter = self.adapter(kv_branch)
        if self.kv_cache.segmented_spec is not None or kv_branch in self._worldkv_memories:
            raise ValueError("Window snapshots require runner-owned frame-window KV")
        if self._paged_pending[kv_branch] is not None:
            raise RuntimeError("Window snapshots require a completed KV commit")
        return adapter

    def _resident_positions(self, blocks: tuple[int, ...], token_count: int) -> torch.Tensor:
        size = self.kv_cache.block_size
        return torch.tensor(
            [position for index in blocks for position in range(index * size, min((index + 1) * size, token_count))],
            dtype=torch.long,
        )

    def _max_window_blocks(self) -> int:
        cache = self.kv_cache
        return visible_window_blocks(
            chunk_size=cache.spec.chunk_size,
            block_size=cache.block_size,
            sink_tokens=cache.spec.sink_chunks * cache.spec.chunk_size,
            window_tokens=cache.spec.sliding_window,
        )

    def snapshot_window_kv(
        self,
        kv_branch: str,
        *,
        target_device: torch.device | str | None = "cpu",
        sharding: ShardingMetadata | None = None,
    ) -> WindowKVSnapshot:
        adapter = self._require_window_boundary(kv_branch)
        cache = self.kv_cache
        count = adapter.num_computed_tokens
        table = cache.block_table(adapter)
        block_count = -(-count // cache.block_size)
        indices = tuple(index for index, block in enumerate(table[:block_count]) if block != cache.null_block_id)
        max_blocks = self._max_window_blocks()
        if len(indices) > max_blocks:
            raise ValueError(f"Resident window blocks ({len(indices)}) exceed configured capacity cap ({max_blocks})")
        slots = compute_slot_mapping(table, self._resident_positions(indices, count), cache.block_size).to(cache.device)
        layers = tuple(
            (
                key.index_select(0, slots).detach().to(device=target_device),
                value.index_select(0, slots).detach().to(device=target_device),
            )
            for key, value in zip(cache._k_pools, cache._v_pools, strict=True)
        )
        return WindowKVSnapshot(
            branch=kv_branch,
            num_layers=self.num_layers,
            local_heads=cache.num_kv_heads,
            head_size=cache.head_size,
            dtype=cache.dtype,
            chunk_size=cache.spec.chunk_size,
            num_computed_tokens=count,
            completed_chunks=adapter.completed_chunks,
            compacted_tokens=adapter.compacted_tokens,
            layers=layers,
            sharding=sharding or ShardingMetadata(),
            committed_tokens=self._committed[kv_branch],
            block_size=cache.block_size,
            resident_block_indices=indices,
            window_policy=(cache.spec.window_chunks, cache.spec.sink_chunks, cache.spec.reset_at_boundary),
        )

    def prepare_window_restore(
        self, kv_branch: str, snapshot: WindowKVSnapshot, *, expected_sharding: ShardingMetadata | None = None
    ) -> PreparedWindowRestore:
        """Validate snapshot, allocate replacement blocks, and stage K/V without mutating live state."""
        adapter = self._require_window_boundary(kv_branch)
        cache = self.kv_cache
        (expected_sharding or ShardingMetadata()).validate_compatible(snapshot.sharding)
        if (
            snapshot.branch != kv_branch
            or snapshot.num_layers != self.num_layers
            or len(snapshot.layers) != self.num_layers
            or (snapshot.local_heads, snapshot.head_size, snapshot.dtype, snapshot.chunk_size)
            != (cache.num_kv_heads, cache.head_size, cache.dtype, cache.spec.chunk_size)
            or snapshot.block_size not in (None, cache.block_size)
            or snapshot.window_policy
            not in (None, (cache.spec.window_chunks, cache.spec.sink_chunks, cache.spec.reset_at_boundary))
        ):
            raise ValueError("Window KV snapshot has incompatible storage geometry")
        count = snapshot.num_computed_tokens
        completed = snapshot.completed_chunks
        compacted = snapshot.compacted_tokens
        committed = snapshot.committed_tokens
        if committed is None:
            committed = completed * snapshot.chunk_size
        total_tokens = adapter.num_prompt_tokens + completed * snapshot.chunk_size
        if (
            min(count, completed, compacted, committed) < 0
            or count + compacted != total_tokens
            or compacted % cache.block_size
            or compacted % snapshot.chunk_size
            or committed > completed * snapshot.chunk_size
        ):
            raise ValueError("Window KV snapshot has invalid token counters")

        block_count = -(-count // cache.block_size)
        max_blocks = self._max_window_blocks()
        gap_limit = cache.spec.chunk_size // gcd(cache.spec.chunk_size, cache.block_size)
        if block_count >= max_blocks + gap_limit:
            raise ValueError("Window KV snapshot block table exceeds configured capacity cap")

        expected_compacted = chunk_window_compacted_tokens(
            total_tokens,
            chunk_size=cache.spec.chunk_size,
            block_size=cache.block_size,
            sliding_window=cache.spec.sliding_window,
            sink_chunks=cache.spec.sink_chunks,
            reset_at_boundary=cache.spec.reset_at_boundary,
        )
        expected_count = total_tokens - expected_compacted
        if compacted != expected_compacted or count != expected_count:
            raise ValueError(
                "Window KV snapshot eviction state does not match completed_chunks: "
                f"expected (num_computed_tokens={expected_count}, compacted_tokens={expected_compacted}), "
                f"got (num_computed_tokens={count}, compacted_tokens={compacted})"
            )

        indices = snapshot.resident_block_indices
        if indices is None:
            indices = tuple(range(block_count))
        if tuple(sorted(set(indices))) != indices or any(index < 0 or index >= block_count for index in indices):
            raise ValueError("Window KV snapshot has invalid resident block indices")
        if len(indices) > max_blocks:
            raise ValueError(
                f"Window KV snapshot exceeds configured capacity cap: {len(indices)} > {max_blocks} blocks"
            )
        manager = cast(ChunkWindowManager, cache.manager.coordinator.single_type_managers[0])
        sink_tokens = cache.spec.sink_chunks * cache.spec.chunk_size
        first_gap = -(-sink_tokens // cache.block_size)
        first_recent = (sink_tokens + manager.get_num_skipped_tokens(count)) // cache.block_size
        if indices != tuple(i for i in range(block_count) if i < first_gap or i >= first_recent):
            raise ValueError("Window KV snapshot resident pages do not match the sink and recent window")
        positions = self._resident_positions(indices, count)
        if positions.numel() > max_blocks * cache.block_size:
            raise ValueError("Window KV snapshot exceeds configured token capacity cap")
        shape = (positions.numel(), cache.num_kv_heads, cache.head_size)
        if any(tensor.shape != shape or tensor.dtype != cache.dtype for pair in snapshot.layers for tensor in pair):
            raise ValueError(f"Window KV snapshot layers must contain {shape} tensors in {cache.dtype}")

        staged_blocks = manager.prepare_window_blocks(adapter.request_id, block_count, indices)
        try:
            slots = compute_slot_mapping(staged_blocks.table_ids, positions, cache.block_size).to(cache.device)
            use_cuda_pinned = (
                cache.device.type == "cuda"
                and positions.numel() > 0
                and all(pair[0].device.type == "cpu" and pair[1].device.type == "cpu" for pair in snapshot.layers)
            )
            if use_cuda_pinned:
                k_pin = [torch.empty(shape, dtype=cache.dtype, pin_memory=True) for _ in range(2)]
                v_pin = [torch.empty(shape, dtype=cache.dtype, pin_memory=True) for _ in range(2)]
                events: list[torch.Event | None] = [None, None]
                for layer, (key, value) in enumerate(snapshot.layers):
                    buf = layer & 1
                    ev = events[buf]
                    if ev is not None:
                        ev.synchronize()
                    k_pin[buf].copy_(key)
                    v_pin[buf].copy_(value)
                    cache._k_pools[layer].index_copy_(0, slots, k_pin[buf].to(cache.device, non_blocking=True))
                    cache._v_pools[layer].index_copy_(0, slots, v_pin[buf].to(cache.device, non_blocking=True))
                    done = torch.Event(device=cache.device)
                    done.record()
                    events[buf] = done
                for ev in events:
                    if ev is not None:
                        ev.synchronize()
            else:
                for layer, (key, value) in enumerate(snapshot.layers):
                    cache._k_pools[layer].index_copy_(0, slots, key.to(cache.device))
                    cache._v_pools[layer].index_copy_(0, slots, value.to(cache.device))
        except BaseException:
            staged_blocks.abort()
            raise
        return PreparedWindowRestore(
            state=self,
            kv_branch=kv_branch,
            adapter=adapter,
            staged_blocks=staged_blocks,
            completed_chunks=completed,
            compacted_tokens=compacted,
            committed_tokens=committed,
        )

    def restore_window_kv(
        self, kv_branch: str, snapshot: WindowKVSnapshot, *, expected_sharding: ShardingMetadata | None = None
    ) -> None:
        staged = self.prepare_window_restore(kv_branch, snapshot, expected_sharding=expected_sharding)
        try:
            staged.commit()
        except BaseException:
            staged.abort()
            raise

    def advance_replay_position(self, kv_branch: str, skipped_tokens: int) -> None:
        """Account for a skipped interval without allocating its pages."""
        adapter = self._require_window_boundary(kv_branch)
        chunk_size = self.kv_cache.spec.chunk_size
        if skipped_tokens < 0 or skipped_tokens % self.kv_cache.block_size or skipped_tokens % chunk_size:
            raise ValueError("Skipped tokens must align to KV block and chunk sizes")
        adapter._completed_chunks += skipped_tokens // chunk_size
        adapter.compacted_tokens += skipped_tokens
        self._committed[kv_branch] += skipped_tokens

    def is_cross_attention_populated(self, kv_branch: str, cache_name: str) -> bool:
        self.adapter(kv_branch)
        return self.kv_cache.is_cross_attention_populated(self.session_id, cache_name, kv_branch)

    def populate_cross_attention(
        self,
        kv_branch: str,
        cache_name: str,
        layer_kv: Iterable[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Publish one named logical-branch cache after all layers are written.

        The iterable is consumed once in layer order. If projection, validation,
        or copying fails, the previous complete cache (if any) remains visible.
        """
        self.adapter(kv_branch)
        self.kv_cache.populate_cross_attention(self.session_id, cache_name, kv_branch, layer_kv)

    def get_cross_attention_kv(self, kv_branch: str, cache_name: str) -> list[dict[str, torch.Tensor | bool]]:
        """Return all layers for one populated named cross-attention cache."""
        if not self.is_cross_attention_populated(kv_branch, cache_name):
            raise RuntimeError(
                f"AR-Diffusion cross-attention cache {cache_name!r} for KV branch {kv_branch!r} "
                "was read before it was populated"
            )
        return [
            self.kv_cache.read_cross_attention_kv(self.session_id, cache_name, i, kv_branch)
            for i in range(self.num_layers)
        ]

    def clear_cross_attention(self) -> None:
        """Invalidate all named cross-attention caches without dropping self-KV.

        Prompt changes may preserve the autoregressive world history while
        requiring fresh text projections. This operation deliberately leaves
        branch adapters and their resident self-attention blocks untouched.
        """
        if self._closed:
            raise RuntimeError(f"AR-Diffusion session {self.session_id!r} is closed")
        self.conditioning_kv.invalidate()
        self.kv_cache.release_cross_attention(self.session_id)

    def finish_request(self, owner: str | None = None) -> None:
        """Finish a compute call while keeping all branches' session history."""
        if owner is not None and owner != self.session_id:
            raise ValueError("KV lifecycle owner does not match the bound session")
        for kv_branch in self.adapters:
            self.kv_cache.finish_request(self.adapter(kv_branch))

    def release_history(self, owner: str) -> None:
        """Release this session's backend state after its compute has retired."""
        if owner != self.session_id:
            raise ValueError("KV lifecycle owner does not match the bound session")
        self.close()

    def close(self) -> None:
        """Release all self- and cross-attention storage owned by this session."""
        if self._released:
            return
        cross_sessions = getattr(self.kv_cache, "_cross_sessions", None)
        if not self._closed:
            self._closed = True
            self._pending_cross = cross_sessions.get(self.session_id) if cross_sessions is not None else None
        for memory in self._worldkv_memories.values():
            memory.close()
        self._worldkv_memories.clear()
        for segments in self._segments.values():
            segments.close()
        self._segments.clear()
        errors: list[Exception] = []
        replaced = False
        adapters_map = getattr(self.kv_cache, "_adapters", None)
        for adapter in self.adapters.values():
            if adapters_map is not None:
                current = adapters_map.get(adapter.request_id)
                if current is not adapter:
                    replaced |= current is not None
                    continue
            try:
                self.kv_cache.release_history(adapter)
            except Exception as exc:  # noqa: BLE001 - release all owned storage even on failure
                errors.append(exc)
        if replaced or (cross_sessions is not None and cross_sessions.get(self.session_id) is not self._pending_cross):
            self._pending_cross = None
        if self._pending_cross is not None:
            try:
                self.kv_cache.release_cross_attention(self.session_id)
                self._pending_cross = None
            except Exception as exc:  # noqa: BLE001 - still close the independent scope
                errors.append(exc)
        try:
            self.conditioning_kv.close()
        except Exception as exc:  # noqa: BLE001 - preserve the first cleanup failure
            errors.append(exc)
        self._paged_pending = dict.fromkeys(self.adapters)
        self._paged_tasks.clear()
        if errors:
            raise errors[0]
        self._released = True

    def reset(self, *, keep_cross_attention: Collection[str] = ()) -> None:
        """Release resident blocks and reopen this session with fresh adapters.

        ``keep_cross_attention`` names allocations whose conditioning remains
        valid across a model-internal window reset. Ordinary session reset
        should leave it empty.
        """
        unknown = set(keep_cross_attention) - set(self.kv_cache.cross_attention_lengths)
        if unknown:
            raise KeyError(f"Unknown AR-Diffusion cross-attention caches to keep: {sorted(unknown)}")
        request_ids = {kv_branch: adapter.request_id for kv_branch, adapter in self.adapters.items()}
        for memory in self._worldkv_memories.values():
            memory.close()
        self._worldkv_memories.clear()
        if keep_cross_attention:
            for segments in self._segments.values():
                segments.close()
            self._segments.clear()
            for adapter in self.adapters.values():
                self.kv_cache.release_history(adapter)
            self.kv_cache.retain_cross_attention(self.session_id, keep_cross_attention)
            self.conditioning_kv.retain(keep_cross_attention)
        else:
            self.close()
        self.adapters = {
            kv_branch: self.kv_cache.begin_request(request_id) for kv_branch, request_id in request_ids.items()
        }
        self._committed = dict.fromkeys(self.adapters, 0)
        self._paged_pending = dict.fromkeys(self.adapters)
        self._paged_tasks.clear()
        self._closed = False
        self._released = False
        if not keep_cross_attention:
            self.conditioning_kv = ConditioningKVScope(self.kv_cache, self.session_id, self.num_layers)
        _log.info(
            "AR-Diffusion RESET session=%s KV branches=%s kept_cross=%s",
            self.session_id,
            self.kv_branch_names,
            sorted(keep_cross_attention),
        )
