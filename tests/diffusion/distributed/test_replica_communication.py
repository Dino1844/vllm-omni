# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from functools import partial
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist
from vllm.platforms import current_platform

from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP, run_ranks
from tests.diffusion.offloader.dlo_helpers import dlo_config
from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.cancellation import (
    RequestCancellationRegistry,
    check_request_cancellation,
    request_cancellation_scope,
)
from vllm_omni.diffusion.data import (
    DiffusionParallelConfig,
    DiffusionRequestAbortedError,
    OmniDiffusionConfig,
    OmniSleepTask,
    OmniWakeTask,
)
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.distributed.cohort_control import GenerationFault
from vllm_omni.diffusion.distributed.group_coordinator import DataParallelGroupCoordinator, DPPhase
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import (
    DiffusionWorker,
    WorkerProc,
)
from vllm_omni.diffusion.worker.dp_progress import DPProgress
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVCacheConfig, OmniKVTransferManager
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def _check_local_control(rank: int) -> None:
    worker = object.__new__(DiffusionWorker)
    worker.bootstrap_spec = replace(BOOTSTRAP, dp_rank=rank, dp_size=4)
    for _ in range(rank + 1):
        assert worker._run_and_gather_rank_values("local probe", lambda: rank) == [rank]

    registry = RequestCancellationRegistry()
    try:
        signal = registry.create("request")
        if rank != 1:
            registry.cancel(["request"])
        with request_cancellation_scope([signal], independent_dp=True):
            if rank == 1:
                check_request_cancellation()
            else:
                with pytest.raises(DiffusionRequestAbortedError):
                    check_request_cancellation()
    finally:
        registry.close()


@pytest.mark.parametrize("wave", [False, True])
def test_only_wave_cancellation_votes_across_world(monkeypatch, wave):
    world_group = object()
    monkeypatch.setattr(parallel_state, "_WORLD", SimpleNamespace(world_size=4, cpu_group=world_group))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    votes = []

    def reduce(signal, *, op, group):
        assert signal.device.type == "cpu"
        assert op == dist.ReduceOp.MIN
        votes.append(group)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    with request_cancellation_scope([None], independent_dp=not wave):
        check_request_cancellation()
    assert votes == ([world_group] if wave else [])


def _check_wave_vae(rank: int) -> None:
    vae = DistributedVaeMixin()
    vae.use_tiling = True
    vae.init_distributed()
    vae.set_parallel_size(4)
    assert vae.is_distributed_enabled()

    def split(tensor):
        tiles = [TileTask(i, (i,), tile) for i, tile in enumerate(tensor.split(1))]
        return tiles, GridSpec(split_dims=(0,), grid_shape=(4,))

    operator = DistributedOperator(
        split=split,
        exec=lambda task: task.tensor + rank,
        merge=lambda tiles, _: torch.cat([tiles[(i,)] for i in range(4)]),
    )
    torch.testing.assert_close(vae.distributed_executor.execute(torch.zeros(4), operator), torch.arange(4.0))


def _check_kv_receive(rank: int, mode: str) -> None:
    runner = object.__new__(DiffusionModelRunner)
    runner.device = torch.device("cpu")
    runner.pipeline = SimpleNamespace(device=runner.device)
    runner.kv_transfer_manager = OmniKVTransferManager(OmniKVCacheConfig(need_recv_cache=True))
    config = OmniDiffusionConfig(parallel_config=DiffusionParallelConfig(diffusion_dp_mode=mode, data_parallel_size=2))
    req = OmniDiffusionRequest(
        prompt="test",
        request_id=f"request-{rank}" if mode == "cross_engine" else "wave",
        sampling_params=OmniDiffusionSamplingParams(seed=123),
    )

    def receive(request, cfg_kv_collect_func, target_device):
        request.kv_metadata = {"rank": rank}
        return True

    fetch = Mock(side_effect=receive)
    runner.kv_transfer_manager.receive_multi_kv_cache = fetch
    runner._prepare_request_for_forward(req, od_config=config)
    source = rank if mode == "cross_engine" else 0
    assert fetch.call_count == int(rank == source)
    assert req.kv_metadata == {"rank": source}


def _make_lifecycle_worker(rank: int) -> DiffusionWorker:
    worker = object.__new__(DiffusionWorker)
    worker.bootstrap_spec = None
    worker.rank = rank
    worker.stage_id = 7
    worker.device = torch.device("cpu")

    def sleep(level):
        if level == 2 and rank == 3:
            raise RuntimeError("allocator sleep failed")
        return (rank + 1) * 1024**3

    def wake_up(tags):
        if tags is None and rank == 1:
            raise RuntimeError("allocator wake failed")
        return True

    worker.sleep = sleep
    worker.wake_up = wake_up
    return worker


def _mock_device_telemetry(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(current_omni_platform, "synchronize", lambda: None)
    patch.setattr(current_omni_platform, "get_free_memory", lambda _: 2 * 1024**3)
    patch.setattr(current_omni_platform, "get_device_total_memory", lambda: 8 * 1024**3)
    patch.setattr(current_omni_platform, "get_device_name", lambda: "CPU")


def test_sleep_and_wake_without_distributed(monkeypatch):
    _mock_device_telemetry(monkeypatch)
    worker = _make_lifecycle_worker(0)
    assert worker.handle_sleep_task(OmniSleepTask(task_id="sleep")).freed_bytes == 1024**3
    assert worker.handle_wake_task({"task_id": "wake"}).status == "SUCCESS"


def _check_wave_control(worker: DiffusionWorker) -> None:
    assert worker._run_and_gather_rank_values("legacy probe", lambda: worker.rank) == [0, 1, 2, 3]
    registry = RequestCancellationRegistry()
    try:
        signal = registry.create("wave-request")
        if worker.rank != 1:
            registry.cancel(["wave-request"])
        with request_cancellation_scope([signal]):
            check_request_cancellation()
            registry.cancel(["wave-request"])
            with pytest.raises(DiffusionRequestAbortedError):
                check_request_cancellation()
    finally:
        registry.close()

    ack = worker.handle_wake_task(OmniWakeTask(task_id="wake"))
    if worker.rank == 0:
        assert ack.status == "ERROR" and ack.error_msg == "rank 1: allocator wake failed"
    else:
        assert ack is None

    proc = object.__new__(WorkerProc)
    proc.gpu_id = worker.rank
    proc.result_mq = object()
    proc.drain_async_outputs = lambda: True
    proc.worker = SimpleNamespace(execute_method=lambda method, *args: getattr(worker, method)(*args))
    for level in (1, 2):
        result, replied = proc._execute_rpc(
            {
                "method": "handle_sleep_task",
                "args": (OmniSleepTask(task_id="legacy", level=level),),
                "output_rank": 0,
                "exec_all_ranks": True,
                "collect_rank_status": True,
            }
        )
        assert replied is (worker.rank == 0)
        if replied:
            assert [status["rank"] for status in result["rank_statuses"]] == [0, 1, 2, 3]
            ack = result["result"]
            if level == 1:
                assert ack.status == "SUCCESS" and ack.freed_bytes == 10 * 1024**3
            else:
                assert ack.status == "ERROR" and "rank 3: allocator sleep failed" in ack.error_msg


def _run_replica_worker(rank: int, init_method: str) -> None:
    torch.set_num_threads(1)
    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=4, timeout=timeout)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dist, "new_group", partial(dist.new_group, timeout=timeout))
        patch.setattr(current_platform, "is_cuda_alike", lambda: False)
        patch.setattr(current_omni_platform, "get_torch_device", lambda _: torch.device("cpu"))
        patch.setattr(current_omni_platform, "get_device_count", lambda: 4)
        patch.setattr(current_omni_platform, "set_device", lambda _: None)
        _mock_device_telemetry(patch)
        try:
            parallel_state.init_distributed_environment(world_size=4, rank=rank, local_rank=rank, backend="gloo")
            parallel_state.initialize_model_parallel(data_parallel_size=2, tensor_parallel_size=2, backend="gloo")
            _check_wave_control(_make_lifecycle_worker(rank))
            parallel_state.destroy_model_parallel()

            parallel_state.initialize_model_parallel(data_parallel_size=4, backend="gloo")
            _check_local_control(rank)
            _check_wave_vae(rank)
            _check_kv_receive(rank, "wave")
            _check_kv_receive(rank, "cross_engine")
        finally:
            parallel_state.destroy_distributed_env()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_wave_collectives_and_independent_controls_on_gloo(tmp_path):
    run_ranks(_run_replica_worker, (tmp_path / "rendezvous").as_uri(), nprocs=4)


@pytest.fixture
def dp_group():
    group = object.__new__(DataParallelGroupCoordinator)
    group.rank_in_group = 0
    group.cpu_group = Mock()
    group.cpu_group.get_group_store.return_value = dist.TCPStore("127.0.0.1", 0, None, True)
    return group


def test_dp_work_precedes_barriers_and_idle_keys_are_reclaimed(dp_group, monkeypatch):
    dp_group.init_request_sync(37)
    store = dp_group.cpu_group.get_group_store()
    before = store.num_keys()
    peer = (1, 0, 0)

    def reduce(state, op, group):
        assert op == dist.ReduceOp.MAX and group is dp_group.cpu_group
        torch.maximum(state, state.new_tensor(peer), out=state)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    assert dp_group.sync_dp_state(False, 1) == (True, False)
    peer = (0, 0, 0)
    for _ in range(3):
        assert dp_group.sync_dp_state(False, 1) == (False, False)
        dp_group.wake_up()
        dp_group.wait_for_work()
    peer = (0, 1, -1)
    assert dp_group.sync_dp_state(False, 1) == (False, True)
    assert store.num_keys() == before
    with pytest.raises(RuntimeError, match="lifecycle disagreement"):
        dp_group.sync_dp_state(False, 2)


@pytest.mark.parametrize("arrival", ["before_sleep", "before_assist", "during_assist", "cancel", "fault"])
def test_one_dp_role_per_exchange(dp_group, monkeypatch, arrival):
    """Force the publication race on either side of the worker's role decision."""
    worker = object.__new__(DiffusionWorker)
    monkeypatch.setenv("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "90")
    worker.od_config = dlo_config()
    worker.device = torch.device("cpu")
    worker.model_runner = Mock()
    monkeypatch.setattr("vllm_omni.diffusion.worker.diffusion_worker.get_dp_group", lambda: dp_group)
    roles = []
    publish = Event()
    registry = RequestCancellationRegistry()
    first = True

    def wait_for_publication():
        publish.set()
        with worker._dp._cv:
            assert worker._dp._cv.wait_for(lambda: worker._dp._pending, 5)

    def reduce(state, op, group):
        nonlocal first
        if not first:
            return
        first = False
        assert not state[0]
        if arrival != "during_assist":
            wait_for_publication()
        if arrival == "cancel":
            registry.cancel(["request"])
        if arrival == "fault":
            worker._dp._fail("interrupted during exchange")
        if arrival != "before_sleep":
            state[0] = 1

    def assist():
        roles.append("assist")
        wait_for_publication()

    binding = worker.model_runner.bind_dp_forward.return_value
    binding.roots = [None]
    binding.assist.side_effect = lambda index: assist()
    monkeypatch.setattr(dist, "all_reduce", reduce)
    worker.bootstrap_spec = replace(BOOTSTRAP, generation=37)
    worker._start_dp()
    try:
        assert worker._dp._wave_timeout_s == 90
        worker.model_runner.bind_dp_forward.assert_called_once_with(dp_group, 37, None)
        assert publish.wait(5)
        with request_cancellation_scope([registry.create("request")], independent_dp=True):
            if arrival == "fault":
                with pytest.raises(GenerationFault, match="during exchange") as exc, worker._dp._participate():
                    pytest.fail("Cannot grant a forward on a failed worker")
                assert exc.value.generation == 37
                assert not roles
                return
            if arrival == "cancel":
                with pytest.raises(DiffusionRequestAbortedError, match="after shared call"), worker._dp._participate():
                    check_request_cancellation()
                    roles.append("real")
                with pytest.raises(DiffusionRequestAbortedError, match="before shared call"), worker._dp._participate():
                    pytest.fail("Cancelled request must not publish again")
            else:
                with worker._dp._participate():
                    roles.append("real")
        assert roles == (["assist", "real"] if arrival == "during_assist" else ["real"])
        assert worker._dp.fault is None
    finally:
        registry.close()
        progress = worker._dp
        worker._stop_dp()
    assert all(not thread.is_alive() for thread in progress._threads)
    worker.model_runner.unbind_dp_forward.assert_called_once()


@pytest.mark.parametrize("error", [dist.DistStoreError("wait timeout"), dist.DistNetworkError("timed out")])
def test_idle_timeout_is_retried_but_disconnect_is_terminal(dp_group, error):
    dp_group.init_request_sync(37)
    dp_group._wake_key = "wake/1"
    dp_group._reader = Mock()
    dp_group._reader.get.side_effect = [error, b"wake", dist.DistNetworkError("disconnected")]
    assert dp_group.wait_for_work()
    with pytest.raises(dist.DistNetworkError, match="disconnected"):
        dp_group.wait_for_work()
    dp_group.device_group = dp_group.cpu_group = None
    dp_group.destroy()
    assert dp_group._reader is dp_group._writer is None


@pytest.mark.parametrize("abort_first", [False, True])
def test_idle_wake_and_abort_have_one_winner(dp_group, abort_first):
    dp_group.init_request_sync(37)
    dp_group._wake_key = "wake/1"
    dp_group.wake_up(abort=abort_first)
    dp_group.wake_up(abort=not abort_first)
    assert dp_group.wait_for_work() is not abort_first


@pytest.mark.parametrize("source", ["forward", "barrier", "late_publication", "close"])
def test_idle_store_write_does_not_hold_publication_lock(dp_group, source):
    progress = DPProgress(dp_group, BOOTSTRAP, torch.device("cpu"), Mock(), wave_timeout_s=30)
    dp_group.init_request_sync(37)
    dp_group._wake_key = "wake/1"
    entered, release = Event(), Event()
    writes = []

    def delayed_write(key, expected, value):
        writes.append((key, expected, value))
        entered.set()
        assert release.wait(5)

    dp_group._writer = Mock(compare_set=delayed_write)
    progress._waiting = True

    def notify():
        if source == "close":
            progress.close()
        elif source == "late_publication":
            progress._waiting = False

            def vote(pending, phase):
                with progress._cv:
                    progress._pending = 1
                return 0, False

            dp_group.sync_dp_state = vote
            dp_group.wait_for_work = lambda: False
            progress._progress()
        elif source == "barrier":
            with pytest.raises(RuntimeError, match="stopped"):
                progress.wait_for_shutdown()
        else:
            with pytest.raises(RuntimeError, match="stopped"), progress._participate():
                pytest.fail("unexpected grant")

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(notify)
        try:
            assert entered.wait(5)
            assert progress._cv.acquire(timeout=1), "TCPStore write blocked the watchdog"
            try:
                assert writes == [("wake/1", b"", b"abort" if source == "close" else b"wake")]
            finally:
                progress._cv.release()
        finally:
            release.set()
            with progress._cv:
                progress._stopped.set()
                progress._cv.notify_all()
        future.result(timeout=5)


@pytest.mark.parametrize("late", [False, True])
def test_failed_barrier_wake_fails_the_generation(dp_group, late):
    progress = DPProgress(dp_group, BOOTSTRAP, torch.device("cpu"), Mock(), wave_timeout_s=30)
    dp_group.init_request_sync(37)
    dp_group._wake_key = "wake/1"
    dp_group._writer = Mock()
    dp_group._writer.compare_set.side_effect = [dist.DistNetworkError("disconnected"), b"abort"]
    if late:

        def vote(pending, phase):
            progress._barrier_phase = DPPhase.SHUTDOWN
            return 0, False

        dp_group.sync_dp_state = vote
        progress._progress()
    else:
        progress._waiting = True
        with pytest.raises(dist.DistNetworkError, match="disconnected"):
            progress.wait_for_shutdown()
    assert progress._stopped.is_set() and progress._barrier_phase == DPPhase.IDLE
    assert isinstance(progress.fault, GenerationFault)
    dp_group._writer.compare_set.assert_called_with("wake/1", b"", b"abort")


def test_peer_wake_cannot_reclaim_an_epoch_during_local_write(dp_group, monkeypatch):
    """A delayed compare_set against an already deleted key would recreate it."""
    asleep, writing, release, woke, voted = (Event() for _ in range(5))
    progress = DPProgress(dp_group, BOOTSTRAP, torch.device("cpu"), Mock(), wave_timeout_s=30)
    dp_group.init_request_sync(37)
    writer = dp_group._writer
    read = dp_group.wait_for_work
    store = dp_group.cpu_group.get_group_store()
    before = store.num_keys()

    def delayed_write(key, expected, value):
        if key == "wake/1" and value == b"wake":
            writing.set()
            assert release.wait(5)
        return writer.compare_set(key, expected, value)

    def wait():
        asleep.set()
        result = read()
        woke.set()
        return result

    def reduce(state, op, group):
        if state[0]:
            voted.set()

    def publish():
        with progress._participate():
            pass

    monkeypatch.setattr(dist, "all_reduce", reduce)
    dp_group.wait_for_work = wait
    dp_group._writer = Mock(wraps=writer, compare_set=delayed_write)
    progress._threads[0].start()
    try:
        assert asleep.wait(5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            forward = executor.submit(publish)
            try:
                assert writing.wait(5)
                writer.compare_set("wake/1", b"", b"wake")
                assert woke.wait(5)
                assert not voted.wait(0.1)
            finally:
                release.set()
            forward.result(timeout=5)
        progress.wait_for_shutdown()
        assert voted.is_set() and store.num_keys() == before
    finally:
        progress.close()


def _run_early_shutdown(rank: int, port: int) -> None:
    store = dist.TCPStore("127.0.0.1", port, 2, rank == 0, timeout=timedelta(seconds=15))
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2)
    group = object.__new__(DataParallelGroupCoordinator)
    group.rank = group.rank_in_group = rank
    group.ranks = [0, 1]
    group.cpu_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=10))
    group.device_group = None
    try:
        for generation, case in enumerate(("cold", "partial", "timeout", "warmup_timeout", "different_phases")):
            runner = Mock(roots=[None])
            progress = DPProgress(
                group,
                replace(BOOTSTRAP, generation=generation, dp_rank=rank),
                torch.device("cpu"),
                runner,
                wave_timeout_s=30,
            )
            callback = Mock()
            progress.set_fault_callback(callback)
            progress.start()
            try:
                if case == "partial":
                    progress._barrier(DPPhase.LEADER_WARM, time.monotonic() + 5)
                if case in ("timeout", "warmup_timeout"):
                    if rank == 0:
                        with pytest.raises(TimeoutError, match="barrier"):
                            if case == "timeout":
                                progress.wait_for_shutdown(timeout_s=0.1)
                            else:
                                progress._barrier(DPPhase.LEADER_WARM, time.monotonic() + 0.1)
                    assert progress._stopped.wait(4)
                    assert progress._barrier_phase == DPPhase.IDLE
                    assert progress.fault is not None
                elif case == "different_phases":
                    with pytest.raises(GenerationFault, match="aborted"):
                        target = DPPhase.LEADER_WARM if rank else DPPhase.SHUTDOWN
                        progress._barrier(target, time.monotonic() + 5)
                else:
                    progress.wait_for_shutdown()
                    assert progress.fault is None
                progress.wait_for_shutdown()
            finally:
                progress.close()
            assert all(not thread.is_alive() for thread in progress._threads)
            callback.assert_not_called()
            assert all(not thread.is_alive() for thread in progress._threads)
            dist.barrier()
    finally:
        group.destroy()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_early_shutdown_releases_both_ranks():
    run_ranks(_run_early_shutdown, get_open_port())


def test_worker_leaves_busy_loop_when_dp_shutdown_times_out():
    proc = object.__new__(WorkerProc)
    proc._running = True
    proc.bootstrap_spec = BOOTSTRAP
    proc.gpu_id = 0
    proc.worker = Mock()
    proc.worker.wait_for_shutdown.side_effect = TimeoutError("test")
    proc.recv_message = Mock(return_value={"type": "shutdown"})
    proc._worker_busy_loop()
    assert not proc._running
    proc.worker.wait_for_shutdown.assert_called_once()


@pytest.mark.parametrize(
    "warmup_done,age,expired", [(False, 130, False), (False, 201, True), (True, 201, False), (True, 401, True)]
)
def test_watchdog_uses_configured_phase_budget(monkeypatch, warmup_done, age, expired):
    from vllm_omni.diffusion.worker import dp_progress

    monkeypatch.setattr(dp_progress, "time", SimpleNamespace(monotonic=lambda: age))
    progress = DPProgress(
        Mock(), replace(BOOTSTRAP, startup_timeout_s=200), torch.device("cpu"), Mock(), wave_timeout_s=400
    )
    progress._stopped.wait = Mock(side_effect=[False, True])
    progress._warmup_done = warmup_done
    progress._local_since = 0
    progress._monitor()
    assert bool(progress.fault) is expired


@pytest.mark.parametrize("use_stream", [False, True])
def test_watchdog_selects_worker_device_once_before_event_cleanup(monkeypatch, use_stream):
    device = torch.device("cuda:1" if use_stream else "cpu")
    stream = Mock() if use_stream else None
    progress = DPProgress(Mock(), BOOTSTRAP, device, Mock(), stream, wave_timeout_s=30)
    calls = Mock()
    monkeypatch.setattr(current_omni_platform, "set_device", calls.select)
    progress._stopped.wait = Mock(side_effect=[False, False, True])
    if use_stream:
        calls.event.query.return_value = True
        progress._events.append((calls.event, time.monotonic()))

    progress._monitor()

    assert progress.fault is None
    assert calls.mock_calls == ([call.select(device), call.event.query()] if use_stream else [])


def test_watchdog_device_selection_failure_stops_generation(monkeypatch):
    progress = DPProgress(Mock(), BOOTSTRAP, torch.device("cuda:1"), Mock(), Mock(), wave_timeout_s=30)
    monkeypatch.setattr(current_omni_platform, "set_device", Mock(side_effect=RuntimeError("device unavailable")))
    progress._stopped.wait = Mock(return_value=True)

    progress._monitor()

    assert progress._stopped.is_set()
    with pytest.raises(GenerationFault, match="device unavailable"):
        progress._check()


def test_warmup_requires_a_real_forward():
    progress = DPProgress(Mock(is_first_rank=True), BOOTSTRAP, torch.device("cpu"), Mock(), wave_timeout_s=30)
    with pytest.raises(RuntimeError, match="missed the real"):
        progress.warmup(lambda: None, timeout_s=1)


def test_warmup_waits_for_trailing_gpu_events():
    progress = DPProgress(Mock(), BOOTSTRAP, torch.device("cpu"), Mock(), wave_timeout_s=30)
    progress._events.append((Mock(query=Mock(return_value=False)), time.monotonic()))
    with pytest.raises(TimeoutError, match="GPU"):
        progress._drain(time.monotonic() + 0.01)


def test_fault_releases_local_waiter_before_blocked_notification():
    from threading import Event, Thread

    progress = DPProgress(Mock(), BOOTSTRAP, torch.device("cpu"), Mock(), wave_timeout_s=30)
    entered, release, done = Event(), Event(), Event()
    observed = []

    def report(fault):
        entered.set()
        release.wait(10)

    def request():
        try:
            with progress._participate():
                pytest.fail("unexpected grant")
        except GenerationFault as fault:
            observed.append(fault)
            done.set()

    progress.set_fault_callback(report)
    worker = Thread(target=request)
    worker.start()
    with progress._cv:
        assert progress._cv.wait_for(lambda: progress._pending, 5)
    notifier = Thread(target=progress._fail, args=("first fault",))
    notifier.start()
    try:
        assert entered.wait(5)
        assert done.wait(2), "local request still blocked by external report"
        assert observed == [progress.fault]
    finally:
        release.set()
        worker.join(5)
        notifier.join(5)


def test_each_pending_root_gets_a_turn_before_barrier(dp_group, monkeypatch):
    dp_group.init_request_sync(37, roots=2)

    def reduce(state, op, group):
        assert state.tolist() == [0, 1, 0, 0]
        state[0] = 1

    monkeypatch.setattr(dist, "all_reduce", reduce)
    assert [dp_group.sync_dp_state(2, 0)[0] for _ in range(6)] == [1, 2, 1, 2, 1, 2]


def test_delayed_fault_only_wakes_its_own_epoch(dp_group):
    dp_group.init_request_sync(37)
    dp_group._wake_key = "wake/1"
    wake = dp_group.prepare_wake(abort=True)
    dp_group._wake_key = "wake/2"
    wake()
    assert dp_group._reader.get("wake/1") == b"abort"
    assert not dp_group._reader.check(["wake/2"])
