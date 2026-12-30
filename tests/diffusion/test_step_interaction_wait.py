# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch

from tests.diffusion.test_diffusion_engine_rpc_routing import _make_engine_with_loop, _stop_engine
from tests.diffusion.test_diffusion_scheduler import _make_step_request
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionExecutionMode
from vllm_omni.diffusion.sched import DiffusionRequestStatus, StepScheduler
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput
from vllm_omni.diffusion.worker import diffusion_model_runner as runner_mod
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState, StepWait
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _scheduler():
    scheduler = StepScheduler()
    scheduler.initialize(OmniDiffusionConfig(max_num_seqs=1, diffusion_attention_schedule=None))
    scheduler.add_request(_make_step_request("held"))
    return scheduler


def _chunk(wait=StepWait()):
    return RunnerOutput(request_id="held", step_index=3, result=DiffusionOutput(), wait_for_interaction=wait)


def test_indefinite_wait_retains_admission_and_wakes_without_a_fake_step():
    scheduler = _scheduler()
    scheduler.update_from_output(scheduler.schedule(), _chunk())
    scheduler.add_request(_make_step_request("queued"))
    assert scheduler.get_execution_wait_timeout(1e12) is None
    assert scheduler.schedule().scheduled_request_ids == []
    assert scheduler._running == ["held"]
    scheduler.notify_interaction("held")
    resumed = scheduler.schedule()
    assert resumed.scheduled_request_ids == ["held"]
    assert resumed.step_resumes == {"held": "interaction"}
    assert scheduler.get_execution_wait_timeout(1e12) == 0


def test_interaction_before_output_update_is_not_lost():
    scheduler = _scheduler()
    scheduled = scheduler.schedule()
    scheduler.notify_interaction("held")
    scheduler.update_from_output(scheduled, _chunk())
    assert scheduler.schedule().step_resumes == {"held": "interaction"}
    # A previously consumed interaction must not wake the following window.
    scheduler.update_from_output(scheduler.schedule(), _chunk())
    assert scheduler.get_execution_wait_timeout(1e12) is None


@pytest.mark.parametrize("accepted_prompt", [False, True])
def test_host_deadline_and_accepted_prompt_priority(monkeypatch, accepted_prompt):
    now = [100.0]
    monkeypatch.setattr("vllm_omni.diffusion.sched.step_scheduler.time.monotonic", lambda: now[0])
    scheduler = _scheduler()
    scheduler.update_from_output(scheduler.schedule(), _chunk(StepWait(2)))
    assert scheduler.get_execution_wait_timeout(100.5) == 1.5
    now[0] = 103
    if accepted_prompt:
        scheduler.notify_interaction("held")
    resumed = scheduler.schedule()
    assert resumed.step_resumes == {"held": "interaction" if accepted_prompt else "timeout"}
    # Once sent to the Worker, a late prompt cannot change the chosen reason.
    scheduler.notify_interaction("held")
    assert resumed.step_resumes == {"held": "interaction" if accepted_prompt else "timeout"}


def test_abort_discards_wait_and_frees_admission():
    scheduler = _scheduler()
    scheduler.update_from_output(scheduler.schedule(), _chunk())
    scheduler.finish_requests("held", DiffusionRequestStatus.FINISHED_ABORTED)
    scheduler.notify_interaction("held")
    scheduler.pop_request_state("held")
    scheduler.add_request(_make_step_request("queued"))
    assert scheduler.schedule().scheduled_request_ids == ["queued"]
    assert "held" not in scheduler._request_progress
    assert scheduler.get_execution_wait_timeout(1e12) == 0


def test_finite_deadline_wakes_only_its_request_among_indefinite_waits(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("vllm_omni.diffusion.sched.step_scheduler.time.monotonic", lambda: now[0])
    scheduler = _scheduler()
    scheduler.max_num_running_reqs = 2
    scheduler.add_request(_make_step_request("finite"))
    scheduled = scheduler.schedule()
    scheduler.update_from_output(
        scheduled,
        BatchRunnerOutput.from_list([_chunk(), RunnerOutput("finite", step_index=3, wait_for_interaction=StepWait(2))]),
    )
    assert scheduler.get_execution_wait_timeout(now[0]) == 2
    now[0] += 2
    resumed = scheduler.schedule()
    assert resumed.scheduled_request_ids == ["finite"] and resumed.step_resumes == {"finite": "timeout"}
    scheduler.finish_requests("finite", DiffusionRequestStatus.FINISHED_COMPLETED)
    scheduler.schedule()  # Deliver terminal bookkeeping before waiting again.
    assert scheduler.get_execution_wait_timeout(now[0]) is None
    scheduler.notify_interaction("held")
    assert scheduler.schedule().step_resumes == {"held": "interaction"}


@pytest.mark.parametrize("wake", ["interaction", "timeout", "abort", "shutdown"])
def test_engine_sleeps_without_executing_held_request(monkeypatch, wake):
    scheduler = _scheduler()
    engine = _make_engine_with_loop(None, scheduler=scheduler, start_loop=False)
    engine.execution_mode = DiffusionExecutionMode.STEP_BATCH
    engine._request_cancellations = None
    sleeping = threading.Event()
    resumed = threading.Event()
    executions = []
    condition_wait = engine._cv.wait

    def observe_wait(timeout=None):
        progress = scheduler._request_progress.get("held")
        if progress is not None and progress.wait_deadline is not None:
            sleeping.set()
        return condition_wait(timeout)

    monkeypatch.setattr(engine._cv, "wait", observe_wait)

    def execute(output):
        executions.append(output)
        if len(executions) == 1:
            return BatchRunnerOutput.from_list([_chunk(StepWait(0.1) if wake == "timeout" else StepWait())])
        resumed.set()
        return BatchRunnerOutput.from_list([RunnerOutput("held", step_index=3, finished=True)])

    engine.execute_fn = execute
    engine._loop_started = True
    engine.worker_thread = threading.Thread(target=engine._busy_loop, daemon=True)
    engine.worker_thread.start()
    try:
        assert sleeping.wait(5), "Engine did not enter the event wait"
        assert len(executions) == 1
        if wake == "interaction":
            engine.collective_rpc("submit_interaction", args=("held", {"event": {"prompt": "new"}}), timeout=5)
        elif wake == "abort":
            engine.abort("held")
            # A following RPC is a barrier: aborts are drained first.
            engine.collective_rpc("barrier", timeout=5)
            assert any(call["method"] == "release_step_requests" for call in engine.executor.calls)
        if wake in {"interaction", "timeout"}:
            assert resumed.wait(5)
            assert len(executions) == 2
            assert executions[-1].step_resumes == {"held": wake}
        else:
            assert len(executions) == 1
    finally:
        _stop_engine(engine)


def test_failed_interaction_rpc_does_not_wake(monkeypatch):
    scheduler = _scheduler()
    scheduler.update_from_output(scheduler.schedule(), _chunk())
    engine = _make_engine_with_loop(None, scheduler=scheduler, start_loop=False)

    def reject(**kwargs):
        raise ValueError("invalid prompt")

    monkeypatch.setattr(engine.executor, "collective_rpc", reject)
    task = engine._submit_rpc("submit_interaction", None, ("held", {}), None, None)
    engine._process_rpc_queue()
    with pytest.raises(ValueError, match="invalid prompt"):
        task.future.result()
    assert scheduler.get_execution_wait_timeout(1e12) is None
    assert scheduler._request_progress["held"].interaction_generation == 0


def test_stepwise_wait_consensus_completes_all_groups_before_raising(monkeypatch):
    @dataclass
    class _Coord:
        world_size: int
        cpu_group: object
        device_group: object | None = None

    sp_group = object()
    tp_group = object()
    monkeypatch.setattr(
        runner_mod,
        "_active_model_parallel_coordinators",
        lambda: [_Coord(2, sp_group, sp_group), _Coord(2, tp_group, tp_group)],
    )
    monkeypatch.setattr(runner_mod.current_omni_platform, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    consensus_groups: list[object] = []

    def fake_all_reduce(tensor, op=None, group=None):
        if tensor.dtype == torch.float64:
            consensus_groups.append(group)
            if group is sp_group:
                # Diverge across SP ranks before TP runs.
                tensor[0, 0] = 1.0

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = Mock()
    runner.pipeline.ar_diffusion_step_wait = Mock(return_value=None)
    runner.state_cache = {"req-1": object()}  # type: ignore[dict-item]
    sched_out = DiffusionSchedulerOutput(
        step_id=0,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(request_ids=["req-1"]),
        finished_req_ids=set(),
        num_running_reqs=1,
        num_waiting_reqs=0,
    )
    batch_out = BatchRunnerOutput.from_list([RunnerOutput(request_id="req-1", result=DiffusionOutput())])

    with pytest.raises(RuntimeError, match="Inconsistent step wait decision across DiT ranks"):
        DiffusionModelRunner._apply_step_wait(runner, sched_out, batch_out)

    assert consensus_groups == [sp_group, tp_group]


def test_stepwise_wait_consensus_sp2_tp2_all_ranks_raise(monkeypatch):
    @dataclass
    class _Coord:
        world_size: int
        cpu_group: object
        device_group: object | None = None

    class _PairGroup:
        def __init__(self) -> None:
            self._b1 = threading.Barrier(2, timeout=2.0)
            self._b2 = threading.Barrier(2, timeout=2.0)
            self._lock = threading.Lock()
            self._tensors: list[torch.Tensor] = []

        def all_reduce_max(self, tensor: torch.Tensor) -> None:
            with self._lock:
                self._tensors.append(tensor.clone())
            self._b1.wait()
            reduced = torch.maximum(self._tensors[0], self._tensors[1])
            tensor.copy_(reduced)
            self._b2.wait()
            with self._lock:
                if self._tensors:
                    self._tensors.clear()

    sp_01, sp_23 = _PairGroup(), _PairGroup()
    tp_02, tp_13 = _PairGroup(), _PairGroup()
    rank_local = threading.local()

    def _coords_for_rank() -> list[_Coord]:
        r = rank_local.rank
        sp = sp_01 if r in (0, 1) else sp_23
        tp = tp_02 if r in (0, 2) else tp_13
        return [_Coord(2, sp, sp), _Coord(2, tp, tp)]

    monkeypatch.setattr(runner_mod, "_active_model_parallel_coordinators", _coords_for_rank)
    monkeypatch.setattr(runner_mod.current_omni_platform, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, op=None, group=None: group.all_reduce_max(tensor)
    )

    errors: dict[int, Exception] = {}
    errors_lock = threading.Lock()

    def run_rank(rank: int) -> None:
        rank_local.rank = rank
        runner = object.__new__(DiffusionModelRunner)
        runner.pipeline = Mock()
        # Only rank 3 requests StepWait(); ranks 0, 1, 2 return None.
        runner.pipeline.ar_diffusion_step_wait = Mock(return_value=StepWait() if rank == 3 else None)
        runner.state_cache = {"req-1": object()}  # type: ignore[dict-item]
        sched_out = DiffusionSchedulerOutput(
            step_id=0,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData(request_ids=["req-1"]),
            finished_req_ids=set(),
            num_running_reqs=1,
            num_waiting_reqs=0,
        )
        batch_out = BatchRunnerOutput.from_list([RunnerOutput(request_id="req-1", result=DiffusionOutput())])
        try:
            DiffusionModelRunner._apply_step_wait(runner, sched_out, batch_out)
        except Exception as exc:
            with errors_lock:
                errors[rank] = exc

    threads = [threading.Thread(target=run_rank, args=(r,), daemon=True) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert set(errors.keys()) == {0, 1, 2, 3}
    for r in range(4):
        assert isinstance(errors[r], RuntimeError)
        assert "Inconsistent step wait decision across DiT ranks" in str(errors[r])


def test_stepwise_prep_tp2_syncs_before_prepare_encode_and_skips_duplicate_synced_error(monkeypatch):
    # (a) Under tp_size=2, if _initialize_generator fails on rank 0, _dit_any_rank_failed(True)
    # fires BEFORE pipeline.prepare_encode so rank 1 never enters prepare_encode.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: Mock(world_size=2))
    assert runner_mod._tp_group_world_size() == 2

    barrier = threading.Barrier(2, timeout=5.0)
    rank_flags: list[bool] = [False, False]
    rank_local = threading.local()

    def _sync_failure(local_failed: bool) -> bool:
        r = rank_local.rank
        rank_flags[r] = local_failed
        barrier.wait()
        return any(rank_flags)

    monkeypatch.setattr(runner_mod, "_dit_any_rank_failed", _sync_failure)

    prep_calls: dict[int, int] = {}
    outputs_by_rank: dict[int, tuple[list[StepRequestState], object, list[RunnerOutput]]] = {}

    def run_tp2_rank(rank: int) -> None:
        rank_local.rank = rank
        pipeline = Mock()
        pipeline.enable_diffusion_pipeline_profiler = False
        pipeline.prepare_encode = Mock(side_effect=lambda _s: prep_calls.__setitem__(rank, prep_calls.get(rank, 0) + 1))

        runner = object.__new__(DiffusionModelRunner)
        runner.pipeline = pipeline
        runner.release_step_requests = Mock()
        if rank == 0:
            runner._initialize_generator = Mock(side_effect=RuntimeError("rank-0 bad seed"))  # type: ignore[method-assign]
        else:
            runner._initialize_generator = Mock(return_value=None)  # type: ignore[method-assign]

        state = StepRequestState(request_id="req-tp2", sampling=OmniDiffusionSamplingParams())
        outputs_by_rank[rank] = DiffusionModelRunner._prepare_batch_inputs(runner, [state], ["req-tp2"])

    t0 = threading.Thread(target=run_tp2_rank, args=(0,), daemon=True)
    t1 = threading.Thread(target=run_tp2_rank, args=(1,), daemon=True)
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert not t0.is_alive() and not t1.is_alive()
    assert prep_calls == {}
    for r in (0, 1):
        prepared, batch, errs = outputs_by_rank[r]
        assert prepared == []
        assert batch is None
        assert len(errs) == 1
        assert errs[0].finished is True
        assert errs[0].result is not None and errs[0].result.error is not None

    # (b) When rank 0 raises a _lingbot_synced=True RuntimeError and rank 1 raises _LingBotSyncedFailureError
    # from prepare_encode under tp_size=2, BOTH ranks skip the post-prepare_encode _dit_any_rank_failed symmetrically.
    from vllm_omni.diffusion.models.lingbot_world.transformer import _LingBotSyncedFailureError

    sync_calls: list[bool] = []

    def _record_sync(f: bool) -> bool:
        sync_calls.append(f)
        return f

    monkeypatch.setattr(runner_mod, "_dit_any_rank_failed", _record_sync)

    synced_err = RuntimeError("lingbot already synced")
    synced_err._lingbot_synced = True  # type: ignore[attr-defined]
    peer_synced_err = _LingBotSyncedFailureError("LingBot pre-text encode preparation failed on another rank.")
    for err in (synced_err, peer_synced_err):
        sync_calls.clear()
        pipeline_synced = Mock()
        pipeline_synced.enable_diffusion_pipeline_profiler = False
        pipeline_synced.prepare_encode = Mock(side_effect=err)

        runner_synced = object.__new__(DiffusionModelRunner)
        runner_synced.pipeline = pipeline_synced
        runner_synced.release_step_requests = Mock()
        runner_synced._initialize_generator = Mock(return_value=None)  # type: ignore[method-assign]
        state_synced = StepRequestState(request_id="req-synced", sampling=OmniDiffusionSamplingParams())
        prepared, batch, errs = DiffusionModelRunner._prepare_batch_inputs(
            runner_synced, [state_synced], ["req-synced"]
        )
        assert prepared == []
        assert batch is None
        assert len(errs) == 1
        # Only the pre-encode tp_size=2 sync ran (before prepare_encode); no post-prepare_encode _dit_any_rank_failed!
        assert sync_calls == [False]

    # (c) Under tp_size=1, _dit_any_rank_failed is called once (unchanged contract), including when
    # _initialize_generator fails before prepare_encode and when prepare_encode raises _lingbot_synced=True.
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: Mock(world_size=1))
    assert runner_mod._tp_group_world_size() == 1

    sync_calls_tp1: list[bool] = []

    def _record_sync_tp1(f: bool) -> bool:
        sync_calls_tp1.append(f)
        return f

    monkeypatch.setattr(runner_mod, "_dit_any_rank_failed", _record_sync_tp1)

    pipeline_tp1 = Mock()
    pipeline_tp1.enable_diffusion_pipeline_profiler = False
    pipeline_tp1.prepare_encode = Mock()

    runner_tp1 = object.__new__(DiffusionModelRunner)
    runner_tp1.pipeline = pipeline_tp1
    runner_tp1.release_step_requests = Mock()
    runner_tp1._initialize_generator = Mock(side_effect=RuntimeError("tp1 init failed"))  # type: ignore[method-assign]
    state_tp1 = StepRequestState(request_id="req-tp1", sampling=OmniDiffusionSamplingParams())
    prepared, batch, errs = DiffusionModelRunner._prepare_batch_inputs(runner_tp1, [state_tp1], ["req-tp1"])
    assert prepared == []
    assert batch is None
    assert len(errs) == 1
    pipeline_tp1.prepare_encode.assert_not_called()
    assert sync_calls_tp1 == [True]

    # Under tp_size=1, _lingbot_synced=True skips even that single outer _dit_any_rank_failed call.
    sync_calls_tp1.clear()
    runner_tp1._initialize_generator = Mock(return_value=None)  # type: ignore[method-assign]
    pipeline_tp1.prepare_encode = Mock(side_effect=synced_err)
    prepared, batch, errs = DiffusionModelRunner._prepare_batch_inputs(
        runner_tp1,
        [StepRequestState(request_id="req-tp1-synced", sampling=OmniDiffusionSamplingParams())],
        ["req-tp1-synced"],
    )
    assert prepared == [] and batch is None and len(errs) == 1
    assert sync_calls_tp1 == []
