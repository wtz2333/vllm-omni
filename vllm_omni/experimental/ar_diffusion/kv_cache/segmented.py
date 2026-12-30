# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact, transactional token segments in the runner-owned paged KV pool.

The model chooses which immutable segments to retain and their order. Storage,
publication, rollback, and contiguous attention staging belong to the runtime.
This path does not change the frame-window attention contract.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm_omni.experimental.ar_diffusion.kv_cache.paged import compute_slot_mapping

if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache, ARDiffusionRequestAdapter


@dataclass(frozen=True, eq=False)
class SegmentHandle:
    """An opaque allocation identity with an exact count of initialized rows."""

    num_tokens: int


@dataclass(frozen=True)
class SegmentSnapshot:
    """Copy-on-write protected snapshot of one committed segment across all layers."""

    num_tokens: int
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    sp_rank: int = 0
    sp_size: int = 1

    def __post_init__(self) -> None:
        if self.sp_size <= 0:
            raise ValueError(f"SegmentSnapshot sp_size must be positive, got {self.sp_size}")
        if not 0 <= self.sp_rank < self.sp_size:
            raise ValueError(f"SegmentSnapshot sp_rank={self.sp_rank} out of range for sp_size={self.sp_size}")


def _current_sp_identity() -> tuple[int, int]:
    from vllm_omni.diffusion.distributed import parallel_state as omni_parallel_state

    try:
        sp_group = omni_parallel_state.get_sp_group()
    except AssertionError:
        return 0, 1
    sp_size = int(getattr(sp_group, "world_size", 1) or 1)
    sp_rank = int(getattr(sp_group, "rank_in_group", 0) or 0)
    return sp_rank, sp_size


@dataclass(frozen=True)
class ReadOverlaySpec:
    """Temporary read-only view transformation over committed history segments."""

    replace: Mapping[SegmentHandle, SegmentSnapshot] = field(default_factory=dict)
    drop: tuple[SegmentHandle, ...] = ()
    refresh: tuple[SegmentHandle, ...] = ()
    append: tuple[SegmentSnapshot, ...] = ()


@dataclass(frozen=True)
class _OverlayWrite:
    start: int
    stop: int
    slots: torch.Tensor
    snapshot: SegmentSnapshot | None = None


@dataclass(frozen=True)
class _RestoreSpan:
    start: int
    stop: int
    slots: torch.Tensor


class ScopedReadOverlay:
    """Context manager applying a temporary read-only overlay over staged history.

    Exiting the scope (normally or via exception) restores native staging rows
    from the immutable paged KV pools and clears the active overlay guard.
    """

    def __init__(self, state: ARDiffusionSegmentedKVState, spec: ReadOverlaySpec) -> None:
        self._state = state
        self.spec = spec
        self.skip_tokens = 0
        self._writes: tuple[_OverlayWrite, ...] = ()
        self._restore_spans: tuple[_RestoreSpan, ...] = ()
        self._replaced_row_spans: tuple[tuple[int, int], ...] = ()
        self._replaced_slots: torch.Tensor | None = None
        self._append_snapshots: tuple[SegmentSnapshot, ...] = ()
        self._appended_row_spans: tuple[tuple[int, int], ...] = ()
        self._appended_layers: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        self._revision = -1
        self._staging_ref: SegmentedStaging | None = None
        self._active = False
        self._applied = False
        self._restored = False
        self._layer_reads: dict[int, int] = {}
        self._total_layer_reads = 0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def applied(self) -> bool:
        return self._applied

    @property
    def restored(self) -> bool:
        return self._restored

    @property
    def layers_read(self) -> frozenset[int]:
        return frozenset(self._layer_reads)

    @property
    def total_layer_reads(self) -> int:
        return self._total_layer_reads

    @property
    def effective_rows(self) -> int | None:
        if not self._layer_reads:
            return None
        return next(iter(self._layer_reads.values()))

    @property
    def replaced_row_spans(self) -> tuple[tuple[int, int], ...]:
        """Replacement donor spans indexed relative to the overlaid attention view."""
        return self._replaced_row_spans

    @property
    def appended_row_spans(self) -> tuple[tuple[int, int], ...]:
        """Appended donor spans indexed relative to the overlaid attention view."""
        return self._appended_row_spans

    def replaced_native_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Gather the original rows for replaced spans from the committed KV pages."""
        if not self._active:
            raise RuntimeError("ScopedReadOverlay is not active")
        if self._replaced_slots is None:
            return None
        self._state._validate_layer(layer_idx)
        cache = self._state.cache
        return (
            cache._k_pools[layer_idx].index_select(0, self._replaced_slots),
            cache._v_pools[layer_idx].index_select(0, self._replaced_slots),
        )

    def _configure(
        self,
        *,
        skip_tokens: int,
        writes: tuple[_OverlayWrite, ...],
        restore_spans: tuple[_RestoreSpan, ...],
        append_snapshots: tuple[SegmentSnapshot, ...],
        revision: int,
    ) -> None:
        self.skip_tokens = skip_tokens
        self._writes = writes
        self._restore_spans = restore_spans
        self._revision = revision
        replaced = [write for write in writes if write.snapshot is not None]
        self._replaced_row_spans = tuple((write.start - skip_tokens, write.stop - skip_tokens) for write in replaced)
        if len(replaced) == 1:
            self._replaced_slots = replaced[0].slots
        elif replaced:
            self._replaced_slots = torch.cat([write.slots for write in replaced])
        self._append_snapshots = append_snapshots
        cursor = self._state.history_tokens - skip_tokens
        appended_spans = []
        for snapshot in append_snapshots:
            stop = cursor + snapshot.num_tokens
            appended_spans.append((cursor, stop))
            cursor = stop
        self._appended_row_spans = tuple(appended_spans)

    def _stage_appended_layers(self, staging: SegmentedStaging) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Materialize temporary overlay append rows (bounded by ``max_pending_tokens``)."""
        offset = self._appended_row_spans[0][0]
        num_tokens = self._appended_row_spans[-1][1] - offset
        layers = []
        for layer_idx, (key, value) in enumerate(staging.layers):
            key_append = key.new_empty((num_tokens, *key.shape[1:]))
            value_append = value.new_empty((num_tokens, *value.shape[1:]))
            for (start, stop), snapshot in zip(self._appended_row_spans, self._append_snapshots, strict=True):
                key_donor, value_donor = snapshot.layers[layer_idx]
                key_append[start - offset : stop - offset].copy_(key_donor)
                value_append[start - offset : stop - offset].copy_(value_donor)
            layers.append((key_append, value_append))
        return tuple(layers)

    def _apply(self, staging: SegmentedStaging) -> None:
        if not self._active:
            raise RuntimeError("ScopedReadOverlay is not active")
        if self._state.commit_active:
            raise RuntimeError("Cannot apply a read overlay while a segmented KV commit is active")
        if staging.owner is not self._state or staging.revision != self._revision:
            raise RuntimeError("Segmented staging identity or revision changed before applying read overlay")
        try:
            if self._append_snapshots and not self._appended_layers:
                self._appended_layers = self._stage_appended_layers(staging)
            if self._writes:
                k_pools = self._state.cache._k_pools
                v_pools = self._state.cache._v_pools
                for layer_idx, (key, value) in enumerate(staging.layers):
                    for write in self._writes:
                        k_rows = key[write.start : write.stop]
                        v_rows = value[write.start : write.stop]
                        if write.snapshot is not None:
                            k_donor, v_donor = write.snapshot.layers[layer_idx]
                            k_rows.copy_(k_donor)
                            v_rows.copy_(v_donor)
                        else:
                            torch.index_select(k_pools[layer_idx], 0, write.slots, out=k_rows)
                            torch.index_select(v_pools[layer_idx], 0, write.slots, out=v_rows)
        except BaseException:
            staging.revision = -1
            self._applied = False
            raise
        self._staging_ref = staging
        self._applied = True

    def _deactivate(self) -> None:
        self._appended_layers = ()
        self._replaced_slots = None
        self._staging_ref = None
        self._active = False

    def _record_layer_read(self, layer_idx: int, row_count: int) -> None:
        previous = self.effective_rows
        if previous is not None and previous != row_count:
            raise RuntimeError(f"Inconsistent overlaid attention row count across layers: {previous} vs {row_count}")
        self._layer_reads[layer_idx] = row_count
        self._total_layer_reads += 1

    def __enter__(self) -> ScopedReadOverlay:
        if self._active or self._restored:
            raise RuntimeError("ScopedReadOverlay cannot be entered more than once")
        self._state._enter_overlay(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._active:
            return
        self._state._exit_overlay(self)


@dataclass
class SegmentedStaging:
    """Worker-local, fixed-address K/V buffers shared by successive sessions."""

    layers: list[tuple[torch.Tensor, torch.Tensor]]
    capacity: int
    owner: object | None = None
    revision: int = -1


@dataclass
class _Allocation:
    adapter: ARDiffusionRequestAdapter
    slots: torch.Tensor


@dataclass
class _Pending:
    handles: tuple[SegmentHandle, ...]
    slots: torch.Tensor
    written_layers: set[int] = field(default_factory=set)


class ARDiffusionSegmentedKVState:
    """Session/branch-local immutable segments backed by a shared KV manager.

    Call ``prepare_layer_views`` outside compilation/capture before a forward.
    Each layer then assembles current rows into stable contiguous buffers. A
    clean forward may stage those rows into unpublished paged allocations;
    ``commit`` publishes only after all layers succeed. Noisy forwards write
    only staging, so neither failures nor denoise steps mutate committed KV.
    """

    def __init__(self, cache: ARDiffusionKVCache, request_id: str, kv_branch: str) -> None:
        if cache.segmented_spec is None:
            raise RuntimeError("Segmented KV requires a segmented cache capability")
        self.cache: ARDiffusionKVCache = cache
        self.spec = cache.segmented_spec
        self.request_id = request_id
        self.kv_branch = kv_branch
        self._allocations: dict[SegmentHandle, _Allocation] = {}
        self._retained: tuple[SegmentHandle, ...] = ()
        self._pending: _Pending | None = None
        self._next_id = 0
        self._revision = 0
        self._closed = False
        self._prepared: tuple[int, int] | None = None
        self._assembled: set[int] = set()
        self._active_overlay: ScopedReadOverlay | None = None
        self.history_gathers = 0

    @property
    def history_tokens(self) -> int:
        return sum(handle.num_tokens for handle in self._retained)

    @property
    def handles(self) -> tuple[SegmentHandle, ...]:
        return self._retained

    @property
    def commit_active(self) -> bool:
        return self._pending is not None

    @property
    def overlay_active(self) -> bool:
        return self._active_overlay is not None

    @property
    def active_read_overlay(self) -> ScopedReadOverlay | None:
        return self._active_overlay

    def overlay_donor_spans(self) -> tuple[tuple[int, int], ...]:
        """All donor spans indexed relative to the overlaid attention view."""
        overlay = self._active_overlay
        if overlay is None:
            return ()
        return overlay.replaced_row_spans + overlay.appended_row_spans

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Segmented KV session is closed")

    def _check_no_overlay(self, action: str) -> None:
        if self._active_overlay is not None:
            raise RuntimeError(f"Cannot {action} while a segmented KV read overlay is active")

    def _staging(self) -> SegmentedStaging:
        return self.cache.segmented_staging[self.cache._kv_branch_index(self.kv_branch)]

    @staticmethod
    def _sp_identity() -> tuple[int, int]:
        return _current_sp_identity()

    def _validate_sp_identity(self, sp_rank: int, sp_size: int, *, context: str) -> None:
        expected_sp_rank, expected_sp_size = self._sp_identity()
        if (sp_rank, sp_size) != (expected_sp_rank, expected_sp_size):
            raise ValueError(
                f"{context} SP identity (sp_rank={sp_rank}, sp_size={sp_size}) "
                f"does not match worker (sp_rank={expected_sp_rank}, sp_size={expected_sp_size})"
            )

    def _validate_snapshot(self, snapshot: SegmentSnapshot, expected_tokens: int | None = None) -> None:
        if not isinstance(snapshot, SegmentSnapshot):
            raise TypeError(f"Expected SegmentSnapshot, got {type(snapshot).__name__}")
        self._validate_sp_identity(snapshot.sp_rank, snapshot.sp_size, context="SegmentSnapshot")
        if snapshot.num_tokens <= 0:
            raise ValueError("SegmentSnapshot num_tokens must be positive")
        if expected_tokens is not None and snapshot.num_tokens != expected_tokens:
            raise ValueError(
                f"SegmentSnapshot token count {snapshot.num_tokens} does not match expected {expected_tokens}"
            )
        if len(snapshot.layers) != self.cache.num_layers:
            raise ValueError(
                f"SegmentSnapshot layer count {len(snapshot.layers)} does not match cache {self.cache.num_layers}"
            )
        expected_shape = (snapshot.num_tokens, self.cache.num_kv_heads, self.cache.head_size)
        for layer_idx, pair in enumerate(snapshot.layers):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError(f"SegmentSnapshot layer {layer_idx} must be a (key, value) tuple")
            key, value = pair
            if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
                raise TypeError(f"SegmentSnapshot layer {layer_idx} must contain torch.Tensor pairs")
            if tuple(key.shape) != expected_shape or tuple(value.shape) != expected_shape:
                raise ValueError(f"SegmentSnapshot layer {layer_idx} expected shape {expected_shape}")
            if key.dtype != self.cache.dtype or value.dtype != self.cache.dtype:
                raise ValueError(f"SegmentSnapshot layer {layer_idx} must use dtype {self.cache.dtype}")

    def snapshot_segments(
        self,
        handles: Sequence[SegmentHandle],
        *,
        target_device: torch.device | str | None = None,
    ) -> tuple[SegmentSnapshot, ...]:
        """Return copy-on-write protected snapshots of committed segments."""
        self._check_open()
        retained = set(self._retained)
        for handle in handles:
            if handle not in retained:
                raise ValueError("snapshot_segments requires committed segment handles owned by this session")
        dst = self.cache.device if target_device is None else torch.device(target_device)
        sp_rank, sp_size = self._sp_identity()
        snapshots: list[SegmentSnapshot] = []
        for handle in handles:
            slots = self._allocations[handle].slots
            layers = tuple(
                (
                    k_pool.index_select(0, slots).to(device=dst).contiguous(),
                    v_pool.index_select(0, slots).to(device=dst).contiguous(),
                )
                for k_pool, v_pool in zip(self.cache._k_pools, self.cache._v_pools, strict=True)
            )
            snapshots.append(
                SegmentSnapshot(num_tokens=handle.num_tokens, layers=layers, sp_rank=sp_rank, sp_size=sp_size)
            )
        return tuple(snapshots)

    def snapshot_assembled_media(
        self,
        *,
        target_device: torch.device | str | None = None,
    ) -> SegmentSnapshot:
        """Snapshot the most recently assembled current-media rows without committing."""
        self._check_open()
        self._check_no_overlay("snapshot assembled media")
        if self._pending is not None:
            raise RuntimeError("Cannot snapshot assembled media while a segmented KV commit is active")
        if self._prepared is None:
            raise RuntimeError("prepare_layer_views() and assemble() must precede snapshot_assembled_media()")
        if len(self._assembled) != self.cache.num_layers:
            raise RuntimeError("Every transformer layer must be assembled before snapshot_assembled_media()")
        staging = self._staging()
        if staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("Segmented staging changed before snapshot_assembled_media()")
        media_tokens = self._prepared[0]
        start = self.history_tokens
        end = start + media_tokens
        dst = self.cache.device if target_device is None else torch.device(target_device)
        sp_rank, sp_size = self._sp_identity()
        layers = tuple(
            (
                key[start:end].detach().to(device=dst, copy=True, memory_format=torch.contiguous_format),
                value[start:end].detach().to(device=dst, copy=True, memory_format=torch.contiguous_format),
            )
            for key, value in staging.layers
        )
        return SegmentSnapshot(num_tokens=media_tokens, layers=layers, sp_rank=sp_rank, sp_size=sp_size)

    def import_segments(
        self,
        snapshots: Sequence[SegmentSnapshot],
        *,
        replace_retained: bool = True,
    ) -> tuple[SegmentHandle, ...]:
        """Allocate paged segments from snapshots and publish them into retained history."""
        self._check_open()
        if self._pending is not None:
            raise RuntimeError("Cannot import segments while a segmented KV commit is active")
        self._check_no_overlay("import segments")
        snaps = tuple(snapshots)
        for snap in snaps:
            self._validate_snapshot(snap)
            if snap.num_tokens > self.spec.max_pending_tokens:
                raise ValueError(
                    f"SegmentSnapshot num_tokens {snap.num_tokens} exceeds max_pending_tokens "
                    f"{self.spec.max_pending_tokens}"
                )
        base_handles = () if replace_retained else self._retained
        total_segments = len(base_handles) + len(snaps)
        total_tokens = sum(h.num_tokens for h in base_handles) + sum(s.num_tokens for s in snaps)
        if total_segments > self.spec.max_retained_segments:
            raise ValueError("Imported segment count exceeds the declared retained segment bound")
        if total_tokens > self.spec.max_retained_tokens:
            raise ValueError("Imported token count exceeds the declared retained token bound")
        handles = self._allocate_segments(tuple(snap.num_tokens for snap in snaps))
        try:
            for handle, snap in zip(handles, snaps, strict=True):
                slots = self._allocations[handle].slots
                for layer_idx, (k_src, v_src) in enumerate(snap.layers):
                    k_dev = k_src.to(device=self.cache.device, dtype=self.cache.dtype)
                    v_dev = v_src.to(device=self.cache.device, dtype=self.cache.dtype)
                    self.cache._k_pools[layer_idx].index_copy_(0, slots, k_dev)
                    self.cache._v_pools[layer_idx].index_copy_(0, slots, v_dev)
        except BaseException:
            for handle in handles:
                if handle in self._allocations:
                    try:
                        self._release(handle)
                    except BaseException:
                        pass
            raise
        self._publish_retention(base_handles + handles)
        return handles

    def read_overlay(self, overlay_spec: ReadOverlaySpec) -> ScopedReadOverlay:
        """Create a scoped read-only overlay over staged committed history."""
        self._check_open()
        if not isinstance(overlay_spec, ReadOverlaySpec):
            raise TypeError(f"Expected ReadOverlaySpec, got {type(overlay_spec).__name__}")
        return ScopedReadOverlay(self, overlay_spec)

    def _enter_overlay(self, overlay: ScopedReadOverlay) -> None:
        self._check_open()
        if self._pending is not None:
            raise RuntimeError("Cannot enter a read overlay while a segmented KV commit is active")
        if self._active_overlay is not None:
            raise RuntimeError("A segmented KV read overlay is already active")
        spec = overlay.spec
        retained_set = set(self._retained)
        drop_handles = tuple(spec.drop)
        refresh_handles = tuple(spec.refresh)
        replace_map = dict(spec.replace)
        append_snapshots = tuple(spec.append)
        if len(drop_handles) != len(set(drop_handles)):
            raise ValueError("ReadOverlaySpec.drop must not contain duplicate handles")
        if len(refresh_handles) != len(set(refresh_handles)):
            raise ValueError("ReadOverlaySpec.refresh must not contain duplicate handles")
        drop_set = set(drop_handles)
        refresh_set = set(refresh_handles)
        replace_set = set(replace_map)
        if (drop_set & replace_set) or (drop_set & refresh_set) or (replace_set & refresh_set):
            raise ValueError("ReadOverlaySpec drop, replace, and refresh handle sets must be disjoint")
        for handle in (*drop_handles, *refresh_handles, *replace_map):
            if handle not in retained_set:
                raise ValueError("ReadOverlaySpec references a handle that is not currently retained")
        for handle, snapshot in replace_map.items():
            self._validate_snapshot(snapshot, expected_tokens=handle.num_tokens)
        for snapshot in append_snapshots:
            self._validate_snapshot(snapshot)
        if len(append_snapshots) > self.spec.max_pending_segments:
            raise ValueError(
                f"ReadOverlaySpec.append segment count {len(append_snapshots)} exceeds "
                f"max_pending_segments {self.spec.max_pending_segments}"
            )
        append_tokens = sum(snapshot.num_tokens for snapshot in append_snapshots)
        if append_tokens > self.spec.max_pending_tokens:
            raise ValueError(
                f"ReadOverlaySpec.append token count {append_tokens} exceeds "
                f"max_pending_tokens {self.spec.max_pending_tokens}"
            )
        skip_tokens = sum(handle.num_tokens for handle in drop_handles)
        total_overlay_tokens = self.history_tokens - skip_tokens + append_tokens
        max_overlay_tokens = self.spec.max_retained_tokens + self.spec.max_pending_tokens
        if total_overlay_tokens > max_overlay_tokens:
            raise ValueError(
                f"ReadOverlaySpec total overlay token count {total_overlay_tokens} exceeds "
                f"max_retained_tokens + max_pending_tokens ({max_overlay_tokens})"
            )

        native_spans: list[tuple[int, int, SegmentHandle]] = []
        offset = 0
        for handle in self._retained:
            stop = offset + handle.num_tokens
            native_spans.append((offset, stop, handle))
            offset = stop

        writes: list[_OverlayWrite] = []
        cursor = skip_tokens
        for orig_start, _, handle in native_spans:
            if handle in drop_set:
                continue
            stop = cursor + handle.num_tokens
            if handle in replace_map or handle in refresh_set or cursor != orig_start:
                writes.append(_OverlayWrite(cursor, stop, self._allocations[handle].slots, replace_map.get(handle)))
            cursor = stop

        restore_spans: list[_RestoreSpan] = []
        if writes:
            for orig_start, orig_stop, handle in native_spans:
                if any(orig_start < write.stop and write.start < orig_stop for write in writes):
                    restore_spans.append(_RestoreSpan(orig_start, orig_stop, self._allocations[handle].slots))

        overlay._configure(
            skip_tokens=skip_tokens,
            writes=tuple(writes),
            restore_spans=tuple(restore_spans),
            append_snapshots=append_snapshots,
            revision=self._revision,
        )
        overlay._active = True
        self._active_overlay = overlay
        staging = self._staging()
        if staging.owner is self and staging.revision == self._revision:
            try:
                overlay._apply(staging)
            except BaseException:
                self._active_overlay = None
                overlay._deactivate()
                raise

    def _exit_overlay(self, overlay: ScopedReadOverlay) -> None:
        if self._active_overlay is not overlay:
            overlay._deactivate()
            return
        try:
            if overlay._applied and not self._closed:
                staging = self._staging()
                if (
                    staging is not overlay._staging_ref
                    or staging.owner is not self
                    or staging.revision != overlay._revision
                    or self._pending is not None
                ):
                    if staging.owner is self:
                        staging.revision = -1
                    raise RuntimeError("Segmented staging identity or native history changed during read overlay")
                if overlay._restore_spans:
                    try:
                        for layer_idx, (key, value) in enumerate(staging.layers):
                            k_pool = self.cache._k_pools[layer_idx]
                            v_pool = self.cache._v_pools[layer_idx]
                            for span in overlay._restore_spans:
                                torch.index_select(k_pool, 0, span.slots, out=key[span.start : span.stop])
                                torch.index_select(v_pool, 0, span.slots, out=value[span.start : span.stop])
                    except BaseException:
                        if staging.owner is self:
                            staging.revision = -1
                        raise
            overlay._restored = True
        finally:
            self._active_overlay = None
            overlay._deactivate()

    def prepare_layer_views(self, media_tokens: int, condition_tokens: int) -> None:
        """Admit the shape and stage history once, outside a captured forward.

        Long, unpinned conditioning may grow the buffers after a memory check.
        Ordinary forwards keep the original addresses, and unchanged history
        is never gathered again during a chunk's denoise/clean forwards.
        """
        self._check_open()
        if self.cache.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare segmented KV views outside CUDA graph capture")
        if media_tokens <= 0 or media_tokens > self.spec.max_pending_tokens:
            raise ValueError(f"Segmented current rows must be in [1, {self.spec.max_pending_tokens}]")
        if condition_tokens < 0:
            raise ValueError("Segmented conditioning rows must be non-negative")
        if self._pending is not None:
            raise RuntimeError("Prepare segmented views before beginning a commit")
        needed = self.history_tokens + media_tokens + condition_tokens
        self.cache.ensure_segmented_staging(self.kv_branch, needed)
        staging = self._staging()
        overlay = self._active_overlay
        if staging.owner is not self or staging.revision != self._revision:
            if self._retained:
                slots = torch.cat([self._allocations[handle].slots for handle in self._retained])
                for index, (key, value) in enumerate(staging.layers):
                    torch.index_select(self.cache._k_pools[index], 0, slots, out=key[: self.history_tokens])
                    torch.index_select(self.cache._v_pools[index], 0, slots, out=value[: self.history_tokens])
                self.history_gathers += 1
            staging.owner, staging.revision = self, self._revision
            if overlay is not None:
                overlay._applied = False
                overlay._apply(staging)
        elif overlay is not None and (not overlay._applied or overlay._staging_ref is not staging):
            overlay._apply(staging)
        self._prepared = (int(media_tokens), int(condition_tokens))
        self._assembled.clear()

    def retained_layer_views(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Borrow prepared history rows for models that position cached keys in attention."""
        self._check_open()
        staging = self._staging()
        if self._prepared is None or staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("prepare_layer_views() must precede reading segmented history")
        count = self.history_tokens
        return tuple((key[:count], value[:count]) for key, value in staging.layers)

    def condition_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow this layer's staged condition rows for the prepared shape.

        A model that keeps condition K/V elsewhere writes them here before
        ``assemble`` and passes ``None`` for them; the rows stay valid until
        the next forward assembles this layer.
        """
        self._check_open()
        self._validate_layer(layer_idx)
        staging = self._staging()
        if self._prepared is None or staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("prepare_layer_views() must precede reading condition views")
        media_tokens, condition_tokens = self._prepared
        start = self.history_tokens + media_tokens
        key, value = staging.layers[layer_idx]
        return key[start : start + condition_tokens], value[start : start + condition_tokens]

    def assemble(
        self,
        layer_idx: int,
        k_condition: torch.Tensor | None,
        v_condition: torch.Tensor | None,
        k_media: torch.Tensor,
        v_media: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``[history | appended donors | media | condition]`` for attention.

        ``None`` condition K/V keep the rows already written through
        ``condition_views``.
        """
        self._check_open()
        self._validate_layer(layer_idx)
        staging = self._staging()
        if self._prepared is None or staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("prepare_layer_views() must precede segmented attention")
        if (k_condition is None) != (v_condition is None):
            raise ValueError("Pass both condition key and value, or neither")
        media_tokens, condition_tokens = self._prepared
        checked = [(k_media, v_media, media_tokens)]
        if k_condition is not None:
            checked.append((k_condition, v_condition, condition_tokens))
        for key, value, count in checked:
            expected = (count, self.cache.num_kv_heads, self.cache.head_size)
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError(f"Segmented KV expected key/value shape {expected}")
            if key.dtype != self.cache.dtype or value.dtype != self.cache.dtype:
                raise ValueError(f"Segmented KV must use {self.cache.dtype}")
            device = staging.layers[layer_idx][0].device
            if key.device != device or value.device != device:
                raise ValueError(f"Segmented KV must be on {device}")
        key, value = staging.layers[layer_idx]
        start = self.history_tokens
        media_end = start + media_tokens
        end = media_end + condition_tokens
        key[start:media_end].copy_(k_media)
        value[start:media_end].copy_(v_media)
        if k_condition is not None:
            key[media_end:end].copy_(k_condition)
            value[media_end:end].copy_(v_condition)
        self._assembled.add(layer_idx)
        overlay = self._active_overlay
        if overlay is None:
            return key[:end], value[:end]
        if self._pending is not None:
            raise RuntimeError("Segmented KV read overlay cannot be used during a commit")
        if not overlay._applied or overlay._staging_ref is not staging:
            raise RuntimeError("Segmented KV read overlay is not applied to current staging")
        start_row = overlay.skip_tokens
        if overlay._appended_layers:
            key_append, value_append = overlay._appended_layers[layer_idx]
            key = torch.cat((key[start_row:start], key_append, key[start:end]))
            value = torch.cat((value[start_row:start], value_append, value[start:end]))
        else:
            key, value = key[start_row:end], value[start_row:end]
        overlay._record_layer_read(layer_idx, key.shape[0])
        return key, value

    def begin_commit(self, segment_lengths: Sequence[int]) -> tuple[SegmentHandle, ...]:
        """Reserve one unpublished segment per contiguous current-media span."""
        self._check_open()
        self._check_no_overlay("begin a segmented KV commit")
        lengths = tuple(int(length) for length in segment_lengths)
        if self._pending is not None:
            raise RuntimeError("A segmented KV commit is already active")
        staging = self._staging()
        if self._prepared is None or staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("prepare_layer_views() must precede begin_commit()")
        if sum(lengths) != self._prepared[0]:
            raise ValueError("Pending segment lengths must exactly cover current media rows")
        return self._reserve_pending(lengths)

    def _reserve_pending(self, lengths: tuple[int, ...]) -> tuple[SegmentHandle, ...]:
        if (
            not lengths
            or len(lengths) > self.spec.max_pending_segments
            or any(length <= 0 for length in lengths)
            or sum(lengths) > self.spec.max_pending_tokens
        ):
            raise ValueError("Invalid segmented KV pending segment lengths")
        handles = self._allocate_segments(lengths)
        try:
            pending_slots = torch.cat([self._allocations[handle].slots for handle in handles])
        except BaseException:
            for handle in handles:
                if handle in self._allocations:
                    try:
                        self._release(handle)
                    except BaseException:
                        pass
            raise
        self._pending = _Pending(handles, pending_slots)
        self._assembled.clear()
        return handles

    def _allocate_segments(self, lengths: tuple[int, ...]) -> tuple[SegmentHandle, ...]:
        handles: list[SegmentHandle] = []
        empty_slots = torch.empty(0, dtype=torch.long, device=self.cache.device)
        try:
            for length in lengths:
                handle = SegmentHandle(length)
                request_id = f"{self.request_id}__segment_{self._next_id}"
                self._next_id += 1
                adapter = self.cache.begin_segment(request_id, length)
                handles.append(handle)
                self._allocations[handle] = _Allocation(adapter, empty_slots)
                slots = compute_slot_mapping(self.cache.block_table(adapter), range(length), self.cache.block_size)
                self._allocations[handle].slots = slots.to(device=self.cache.device)
        except BaseException:
            for handle in handles:
                if handle in self._allocations:
                    try:
                        self._release(handle)
                    except BaseException:
                        pass
            raise
        return tuple(handles)

    def stage_replacement(
        self,
        segment_lengths: Sequence[int],
        layers: Iterable[tuple[torch.Tensor, torch.Tensor]],
        *,
        sp_rank: int | None = None,
        sp_size: int | None = None,
    ) -> tuple[SegmentHandle, ...]:
        """Stage archived rows in new pages, leaving committed handles available.

        Each local layer supplies a CPU K/V pair in cache dtype, each shaped
        ``(sum(segment_lengths), num_kv_heads, head_size)`` in segment order.
        After rank agreement, commit can interleave these handles with survivors
        in checkpoint order. A failed copy or rollback preserves the old pages.
        """
        self._check_open()
        self._check_no_overlay("stage a replacement")
        if self._pending is not None:
            raise RuntimeError("Finish the active commit before staging a replacement")
        if sp_rank is not None or sp_size is not None:
            expected_sp_rank, expected_sp_size = self._sp_identity()
            self._validate_sp_identity(
                expected_sp_rank if sp_rank is None else sp_rank,
                expected_sp_size if sp_size is None else sp_size,
                context="stage_replacement",
            )
        lengths = tuple(segment_lengths)
        staging = self._staging()
        handles = self._reserve_pending(lengths)
        staging.owner, staging.revision = None, -1
        self._prepared = None
        count = sum(lengths)
        expected = (count, self.cache.num_kv_heads, self.cache.head_size)
        try:
            assert self._pending is not None
            for layer, (key, value) in enumerate(layers):
                self._validate_layer(layer)
                for source, buffer, pool in zip(
                    (key, value), staging.layers[layer], (self.cache._k_pools[layer], self.cache._v_pools[layer])
                ):
                    if (
                        source.device.type != "cpu"
                        or tuple(source.shape) != expected
                        or source.dtype != self.cache.dtype
                    ):
                        raise ValueError("Replacement requires matching CPU KV rows in the cache dtype")
                    buffer[:count].copy_(source, non_blocking=False)
                    pool.index_copy_(0, self._pending.slots, buffer[:count])
                self._pending.written_layers.add(layer)
            self.validate_commit(retain=handles)
        except BaseException:
            self.rollback()
            raise
        return handles

    def stage(self, layer_idx: int) -> None:
        """Write this clean layer's assembled media into unpublished pages."""
        self._check_open()
        self._check_no_overlay("stage segmented KV")
        self._validate_layer(layer_idx)
        pending = self._pending
        if pending is None:
            raise RuntimeError("begin_commit() must precede stage()")
        if layer_idx in pending.written_layers:
            raise RuntimeError("Segmented KV layer staged more than once")
        if layer_idx not in self._assembled:
            raise RuntimeError("Assemble this clean layer before staging it")
        staging = self._staging()
        if staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("Segmented staging changed during a clean commit")
        key, value = staging.layers[layer_idx]
        start = self.history_tokens
        end = start + pending.slots.numel()
        key_rows, value_rows = key[start:end], value[start:end]
        if start and key.device.type == "npu":
            key_rows, value_rows = key_rows.clone(), value_rows.clone()
        self.cache._k_pools[layer_idx].index_copy_(0, pending.slots, key_rows)
        self.cache._v_pools[layer_idx].index_copy_(0, pending.slots, value_rows)
        pending.written_layers.add(layer_idx)

    def _validate_retention(self, handles: Sequence[SegmentHandle]) -> tuple[SegmentHandle, ...]:
        retained = tuple(handles)
        if len(retained) != len(set(retained)) or any(handle not in self._allocations for handle in retained):
            raise ValueError("Retention requires unique segment handles owned by this session")
        if len(retained) > self.spec.max_retained_segments:
            raise ValueError("Segmented KV retained segment count exceeds the declared bound")
        if sum(handle.num_tokens for handle in retained) > self.spec.max_retained_tokens:
            raise ValueError("Segmented KV retained token count exceeds the declared bound")
        return retained

    def validate_commit(self, *, retain: Sequence[SegmentHandle]) -> tuple[SegmentHandle, ...]:
        """Validate publication without mutation so distributed peers can agree first."""
        self._check_open()
        self._check_no_overlay("validate a segmented KV commit")
        pending = self._pending
        if pending is None:
            raise RuntimeError("No segmented KV commit is active")
        if len(pending.written_layers) != self.cache.num_layers:
            raise RuntimeError("Segmented KV commit is missing transformer layers")
        return self._validate_retention(retain)

    def commit(self, *, retain: Sequence[SegmentHandle]) -> None:
        """Publish all layers together, then release excluded allocations."""
        retained = self.validate_commit(retain=retain)
        self._pending = None
        self._publish_retention(retained)

    def pending_layer_views(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Borrow initialized pending rows for archival before publication.

        Call after staging every layer. These views exclude temporary condition
        rows and must be copied before commit/rollback or another forward.
        """
        self._check_open()
        self._check_no_overlay("read pending archive views")
        pending = self._pending
        if pending is None or len(pending.written_layers) != self.cache.num_layers:
            raise RuntimeError("Stage every pending KV layer before reading archive views")
        staging = self._staging()
        if staging.owner is not self or staging.revision != self._revision:
            raise RuntimeError("Segmented staging changed before archival")
        start = self.history_tokens
        end = start + pending.slots.numel()
        return tuple((key[start:end], value[start:end]) for key, value in staging.layers)

    def retain(self, handles: Sequence[SegmentHandle]) -> None:
        """Drop/reorder committed segments without changing their valid rows."""
        self._check_open()
        self._check_no_overlay("change retention")
        if self._pending is not None:
            raise RuntimeError("Cannot change retention during a segmented KV commit")
        self._publish_retention(self._validate_retention(handles))

    def _publish_retention(self, retained: tuple[SegmentHandle, ...]) -> None:
        if retained != self._retained:
            self._retained = retained
            self._revision += 1
            self._prepared = None
        self._assembled.clear()
        keep = set(retained)
        first_error: BaseException | None = None
        for handle in tuple(self._allocations):
            if handle not in keep:
                try:
                    self._release(handle)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

    def rollback(self) -> None:
        if self._pending is not None:
            remaining: list[SegmentHandle] = []
            first_error: BaseException | None = None
            for handle in self._pending.handles:
                if handle not in self._allocations:
                    continue
                try:
                    self._release(handle)
                except BaseException as exc:
                    remaining.append(handle)
                    if first_error is None:
                        first_error = exc
            if remaining:
                self._pending = _Pending(tuple(remaining), self._pending.slots, self._pending.written_layers)
                self._assembled.clear()
                assert first_error is not None
                raise first_error
            self._pending = None
        self._assembled.clear()

    def _release(self, handle: SegmentHandle) -> None:
        self.cache.release_history(self._allocations[handle].adapter)
        self._allocations.pop(handle, None)

    def close(self) -> None:
        """Release committed and pending allocations; safe to call twice."""
        if self._closed:
            return
        if self._active_overlay is not None:
            self._active_overlay._deactivate()
            self._active_overlay = None
        first_error: BaseException | None = None
        try:
            self.rollback()
        except BaseException as exc:
            first_error = exc
        for handle in tuple(self._allocations):
            if self._pending is not None and handle in self._pending.handles:
                continue
            try:
                self._release(handle)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        self._retained = tuple(handle for handle in self._retained if handle in self._allocations)
        self._prepared = None
        if first_error is not None:
            raise first_error
        staging = self._staging()
        if staging.owner is self:
            staging.owner, staging.revision = None, -1
        self._retained = ()
        self._closed = True

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.cache.num_layers:
            raise IndexError(f"Invalid segmented KV layer {layer_idx}")
