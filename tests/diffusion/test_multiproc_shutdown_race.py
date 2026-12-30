# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for MultiprocDiffusionExecutor shutdown / delayed-pump race.

Reproduces hsliuustc0106's #6439 review finding: `shutdown()` joins each result
pump thread with a 2s timeout and only warns if it survives. A pump blocked
inside `unpack_diffusion_output_shm` can resume AFTER `_completed_outputs` was
cleared and repopulate the dictionary, reintroducing the leak this PR was meant
to close.

Late outputs and chunks must release their named SHM segments without
materializing the discarded arrays or repopulating the cache.
"""

import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import zmq
from vllm.v1.engine.exceptions import EngineDeadError

from tests.diffusion.distributed.dp_group_helpers import make_mp_executor
from vllm_omni.diffusion import ipc
from vllm_omni.diffusion.data import (
    AsyncDiffusionOutput,
    AsyncOutputKind,
    DiffusionOutput,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeBatchOutput:
    """Batch-level output exposing per-request results (mirrors test_result_pump helper)."""

    def __init__(self, results):
        self._results = results

    def get_request_output(self, req_id):
        result = self._results.get(req_id)
        if result is None:
            return None
        return MagicMock(result=result)


def _run_pump_with_one_msg(executor, msg):
    """Drive the pump thread with one *msg*.

    After the single msg, dequeue blocks until ``_pump_stop`` is set so the
    pump loops out cleanly. Returns the pump thread. The caller finishes the
    pump with ``_finish_pump``; the message's delivery completes before the
    second dequeue call, so joining the thread is a deterministic barrier for
    "delivery handled".
    """
    call_count = [0]

    def mock_dequeue(timeout=None):
        call_count[0] += 1
        if call_count[0] == 1:
            return msg
        while not executor._pump_stop.is_set():
            time.sleep(0.02)
        raise TimeoutError

    executor._result_mq.dequeue = mock_dequeue
    t = threading.Thread(target=executor._result_pump, daemon=True)
    t.start()
    return t


def _finish_pump(executor, pump_thread):
    executor._pump_stop.set()
    pump_thread.join(timeout=5.0)
    assert not pump_thread.is_alive(), "pump thread did not exit"


class TestResultPumpDelayedAfterShutdown:
    """Reproduce hsliuustc0106's finding: a pump blocked inside SHM unpack can
    resume after shutdown clears `_completed_outputs` and repopulate it.

    Without gating, the assertions here fail (leak reintroduced through the
    late-write path). With gating on `_closed`, deliveries after shutdown are
    discarded. `entered_unpack` proves the pump is inside the mocked unpack
    BEFORE `_closed` is set, so the post-unpack race path is really exercised
    (a fixed sleep could let the pump take the early closed gate instead).
    """

    def test_result_pump_delayed_after_shutdown_single(self, mocker):
        """Single-output pump path: late unpack must not repopulate the dict."""
        executor = make_mp_executor()

        entered_unpack = threading.Event()
        unpack_gate = threading.Event()

        def _blocked_unpack(*_args, **_kwargs):
            entered_unpack.set()
            unpack_gate.wait(timeout=10.0)

        mocker.patch(
            "vllm_omni.diffusion.executor.multiproc_executor.unpack_diffusion_output_shm",
            side_effect=_blocked_unpack,
        )

        mocker.patch("vllm_omni.diffusion.executor.multiproc_executor._RESULT_PUMP_JOIN_TIMEOUT_S", 0)
        discard = mocker.spy(ipc, "_unlink_shm_handle")
        msg = AsyncDiffusionOutput(
            kind=AsyncOutputKind.OUTPUT_READY,
            async_output_id="abc-single",
            output=DiffusionOutput(output="late"),
        )
        queued, buffered = [DiffusionOutput(output=np.ones(300_000, dtype=np.float32)) for _ in range(2)]
        for output in (queued, buffered):
            ipc.pack_diffusion_output_shm(output)
        executor._result_mqs = [executor._result_mq]
        executor._result_mq.dequeue.side_effect = [msg, queued, TimeoutError]
        executor._sync_result_buffer.put(buffered)
        executor._start_result_pump()
        thread = executor._result_pump_threads[0]
        try:
            assert entered_unpack.wait(timeout=5)
            executor.shutdown()
            assert thread.is_alive()
            discard.assert_called_once_with(buffered.output)
            unpack_gate.set()
            _finish_pump(executor, thread)
            assert discard.call_args_list == [mocker.call(buffered.output), mocker.call(queued.output)]
            assert not executor._completed_outputs
        finally:
            unpack_gate.set()
            thread.join(timeout=5)
            for output in (queued, buffered):
                ipc._unlink_shm_handle(output.output)

    @pytest.mark.parametrize("terminal", ["_closed", "_is_failed"])
    def test_result_pump_delayed_after_shutdown_batch_split(self, mocker, terminal):
        """Batch-split pump path: late unpack must not repopulate the dict."""
        executor = make_mp_executor()

        entered_unpack = threading.Event()
        unpack_gate = threading.Event()

        def _blocked_unpack(*_args, **_kwargs):
            entered_unpack.set()
            unpack_gate.wait(timeout=10.0)

        mocker.patch(
            "vllm_omni.diffusion.executor.multiproc_executor.unpack_diffusion_output_shm",
            side_effect=_blocked_unpack,
        )

        batch_id = "batch-delayed"
        # Pre-populate batch split map so pump goes down the batch path,
        # WITHOUT registering per-request waiters (they are the ones aborted).
        with executor._futures_lock:
            executor._batch_split_map[batch_id] = {
                f"{batch_id}/r-a": "r-a",
                f"{batch_id}/r-b": "r-b",
            }

        outputs = {
            "r-a": DiffusionOutput(output="late-a"),
            "r-b": DiffusionOutput(output="late-b"),
        }
        msg = AsyncDiffusionOutput(
            kind=AsyncOutputKind.OUTPUT_READY,
            async_output_id=batch_id,
            output=_FakeBatchOutput(outputs),
        )

        pump_thread = _run_pump_with_one_msg(executor, msg)

        assert entered_unpack.wait(timeout=5.0), "pump never reached SHM unpack"

        setattr(executor, terminal, True)
        with executor._futures_lock:
            executor._completed_outputs.clear()

        # Release the pump so it enters _deliver_batch_split with no waiters
        # registered; without gating, both per-request results land in
        # _completed_outputs.
        unpack_gate.set()

        _finish_pump(executor, pump_thread)

        assert executor._completed_outputs == {}, (
            f"delayed batch-split pump repopulated dict after shutdown: {list(executor._completed_outputs)}"
        )

    @pytest.mark.parametrize("kind", [AsyncOutputKind.OUTPUT_READY, AsyncOutputKind.CHUNK_READY])
    @pytest.mark.parametrize("delivery", ["late", "error", "drain"])
    def test_discard_unlinks_shm_without_copying(self, mocker, kind, delivery):
        executor = make_mp_executor()
        executor._closed = delivery != "error"
        unpack = mocker.spy(ipc, "_array_from_shm")
        output = DiffusionOutput(output=np.ones(300_000, dtype=np.float32))
        ipc.pack_diffusion_output_shm(output)
        handle = output.output
        msg = AsyncDiffusionOutput(
            kind=kind,
            async_output_id="discard",
            output=output,
            error="failed" if delivery == "error" else None,
        )

        def dequeue(timeout):
            if executor._pump_stop.is_set():
                raise TimeoutError
            executor._pump_stop.set()
            return msg

        try:
            if delivery == "drain":
                executor._result_mq.dequeue.side_effect = [msg, TimeoutError]
                executor._drain_unclaimed_shm_outputs([executor._result_mq])
            else:
                executor._result_mq.dequeue = dequeue
                executor._result_pump()
            unpack.assert_not_called()
            with pytest.raises(FileNotFoundError):
                shared_memory.SharedMemory(name=handle["name"])
            if delivery != "error":
                assert not executor._completed_outputs
            assert not executor._output_futures
        finally:
            ipc._unlink_shm_handle(handle)


@pytest.mark.parametrize("location", ["stale", "buffer", "late"])
def test_discard_unclaimed_sync_result(location, mocker):
    executor = make_mp_executor()
    output = DiffusionOutput(output=np.ones(300_000, dtype=np.float32))
    reply = ipc.pack_diffusion_output_shm({"type": ipc.DIFFUSION_RPC_RESULT_ENVELOPE, "result": output, "wave_id": 1})
    handle = output.output
    unpack = mocker.spy(ipc, "_array_from_shm")
    try:
        if location == "stale":
            executor._sync_result_buffer.put(reply)
            executor._sync_result_buffer.put({"wave_id": 2})
            assert executor._receive_rpc_reply(2, None, "execute") == {"wave_id": 2}
        elif location == "buffer":
            executor._sync_result_buffer.put(reply)
            executor.shutdown()
        else:
            executor._closed = True

            def dequeue(timeout):
                if executor._pump_stop.is_set():
                    raise TimeoutError
                executor._pump_stop.set()
                return reply

            executor._result_mq.dequeue = dequeue
            executor._result_pump()
        assert executor._sync_result_buffer.empty()
        unpack.assert_not_called()
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=handle["name"])
    finally:
        ipc._unlink_shm_handle(handle)


@pytest.mark.parametrize("delay", ["step", "buffer", "unpack"])
def test_late_reply_respects_rpc_deadline(delay, mocker):
    from vllm_omni.diffusion.executor import multiproc_executor as module
    from vllm_omni.diffusion.worker.utils import RunnerOutput

    executor = make_mp_executor()
    executor.od_config.step_execution = delay != "buffer"
    executor._failure_callbacks = []
    writer = module.MessageQueue(n_reader=1, n_local_reader=1, max_chunks=1, max_chunk_bytes=4096)
    reader = module.MessageQueue.create_from_handle(writer.export_handle(), 0)
    executor._result_mq = reader
    output = DiffusionOutput(output=np.ones(300_000, dtype=np.float32))
    reply = ipc.pack_diffusion_output_shm(RunnerOutput("id", result=output))
    handle = output.output
    unpack = mocker.spy(ipc, "_array_from_shm")
    clock = mocker.patch.object(module, "time")
    clock.monotonic.return_value = 0.0
    executor._dp_wave_timeout_s = 1.0

    try:
        if delay == "buffer":
            executor._sync_result_buffer.put(reply)
            target, method = executor._sync_result_buffer, "get"
        else:
            writer.enqueue(reply)
            target, method = (module, "unpack_diffusion_output_shm") if delay == "unpack" else (reader, "dequeue")
        operation = getattr(target, method)

        def delayed(*args, **kwargs):
            result = operation(*args, **kwargs)
            clock.monotonic.return_value = 1.1
            return result

        mocker.patch.object(target, method, delayed)
        with pytest.raises(TimeoutError, match="timed out"):
            if delay == "buffer":
                executor.collective_rpc("list_loras", timeout=1)
            else:
                executor.execute_step(MagicMock())
        assert executor.is_dead == (delay != "buffer")
        assert unpack.call_count == int(delay == "unpack")
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=handle["name"])
    finally:
        ipc._unlink_shm_handle(handle)
        reader.shutdown()
        writer.shutdown()


@pytest.mark.parametrize("timed_out", [False, True])
def test_shutdown_leaves_active_step_queue_to_rpc_reader(timed_out, mocker):
    executor = make_mp_executor()
    executor.od_config.step_execution = True
    active, idle = executor._result_mq, MagicMock()
    executor._result_mqs = [active, idle]
    entered, release = threading.Event(), threading.Event()

    def dequeue(timeout):
        active.dequeue.side_effect = ["late", TimeoutError]
        entered.set()
        assert release.wait(5)
        if timed_out:
            raise TimeoutError
        return "reply"

    discard = mocker.patch("vllm_omni.diffusion.executor.multiproc_executor.discard_diffusion_output_shm")
    active.dequeue.side_effect = dequeue
    idle.dequeue.side_effect = ["idle", TimeoutError]
    with ThreadPoolExecutor(1) as pool:
        rpc = pool.submit(executor.collective_rpc, "list_loras", 10)
        try:
            assert entered.wait(5)
            executor.shutdown()
            assert active.dequeue.call_count == 1
            discard.assert_called_once_with("idle")
        finally:
            release.set()
        if timed_out:
            with pytest.raises(EngineDeadError):
                rpc.result(timeout=5)
        else:
            assert rpc.result(timeout=5) == ["reply"]
    assert [call.args for call in discard.call_args_list] == [("idle",), ("late",)]


class TestDropOutputAfterShutdown:
    """`drop_output()` runs from the abort path and must be a no-op once the
    executor has entered shutdown, so it does not race the pump into an
    already-torn-down `_output_futures` / `_completed_outputs`.
    """

    def test_drop_output_after_shutdown_is_noop(self):
        executor = make_mp_executor()
        executor._closed = True

        # Before the gate, `drop_output` would register a placeholder waiter
        # in `_output_futures`. After shutdown, that would leak past teardown.
        executor.drop_output("abc-abort")

        assert executor._output_futures == {}, (
            f"drop_output registered waiter after shutdown: {list(executor._output_futures)}"
        )
        assert executor._completed_outputs == {}


@pytest.mark.parametrize("failure", [TimeoutError, SystemExit])
def test_worker_startup_failure_rolls_back_broadcast_before_ready(monkeypatch, failure):
    from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
    from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

    executor = object.__new__(MultiprocDiffusionExecutor)
    names = []

    def interrupt(handle, wake_events):
        names.append(handle.buffer_handle[-1])
        raise failure("interrupted before ready")

    monkeypatch.setattr(executor, "_launch_workers", interrupt)
    with pytest.raises(failure, match="interrupted before ready"):
        executor.__init__(SimpleNamespace(dp_wave_timeout_s=1), bootstrap_spec=BOOTSTRAP)
    assert len(names) == 1
    assert executor._broadcast_mq is None
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=names[0])
    executor.shutdown()
    executor.shutdown()


def _assert_rings_gone(names):
    leaked = []
    for name in names:
        try:
            segment = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            continue
        # Clean up test-owned segments even on a regression.
        leaked.append(name)
        segment.close()
        segment.unlink()
    assert not leaked, f"still have named SHM segments {leaked}"


def test_control_ring_allocation_failure_releases_earlier_rings(monkeypatch):
    from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
    from vllm_omni.diffusion.executor import multiproc_executor as module

    executor = object.__new__(module.MultiprocDiffusionExecutor)
    constructor = module.ShmRingBuffer
    names: list[str] = []

    def allocate(*args):
        if names:
            raise OSError("control allocation failed")
        ring = constructor(*args)
        names.extend([executor._broadcast_mq.buffer.shared_memory.name, ring.shared_memory.name])
        return ring

    monkeypatch.setattr(module, "ShmRingBuffer", allocate)
    config = SimpleNamespace(dp_wave_timeout_s=1, worker_extension_cls=None)
    with pytest.raises(OSError, match="control allocation failed") as failure:
        executor.__init__(config, bootstrap_spec=BOOTSTRAP)
    assert failure.traceback and not executor._processes
    assert len(set(names)) == 2
    _assert_rings_gone(names)


@pytest.mark.parametrize("action", ["unlink", "close"])
def test_interrupted_reply_ring_cleanup_preserves_ownership_for_retry(monkeypatch, action):
    from vllm_omni.diffusion.executor.multiproc_executor import _BroadcastQueue

    executor = make_mp_executor(step_execution=True)
    cleaner = executor._shutdown_cleaner
    cleaner.broadcast_mq = _BroadcastQueue(1, 1, max_chunks=1, max_chunk_bytes=4096)
    names = [cleaner.create_reply_buffer()[-1] for _ in range(2)]
    segment = cleaner.reply_buffers[-1].shared_memory
    original = getattr(segment, action)
    interrupted = False

    def interrupt_once():
        nonlocal interrupted
        original()
        if not interrupted:
            interrupted = True
            raise SystemExit(128 + signal.SIGTERM)

    try:
        monkeypatch.setattr(segment, action, interrupt_once)
        with pytest.raises(SystemExit):
            executor.shutdown()
        assert executor._shutdown_cleaner is cleaner
        executor.shutdown()
        assert executor._shutdown_cleaner is None
    finally:
        executor.shutdown()
        _assert_rings_gone(names)


def test_reply_ring_supports_overflow_and_draining_after_name_release(monkeypatch):
    from vllm_omni.diffusion.executor import multiproc_executor as module
    from vllm_omni.diffusion.worker.diffusion_worker import _ReplyQueue

    executor = object.__new__(module.MultiprocDiffusionExecutor)
    writers = []

    def launch(*args):
        writer = _ReplyQueue(executor._shutdown_cleaner.create_reply_buffer())
        writers.append(writer)
        return [], [writer.export_handle()], None

    monkeypatch.setattr(executor, "_launch_workers", launch)
    monkeypatch.setattr(
        executor, "_init_broadcast_queue", lambda n: module._BroadcastQueue(n, n, max_chunks=2, max_chunk_bytes=4096)
    )
    executor.__init__(SimpleNamespace(dp_wave_timeout_s=1, num_gpus=1, step_execution=True))
    writer, reader = writers[0], executor._result_mq
    handle = writer.buffer.handle()
    try:
        assert not writer.buffer.is_creator and not reader.buffer.is_creator
        assert reader.buffer.handle() == handle
        _assert_rings_gone([handle[-1]])
        with pytest.raises(FileNotFoundError, match="Missing executor reply ring"):
            _ReplyQueue(handle)
        # Synchronize subscription before forcing a real overflow via XPUB.
        for endpoint in (writer, reader):
            endpoint.local_socket.setsockopt(zmq.RCVTIMEO, 5000)
            endpoint.wait_until_ready()
        for payload in [b"small", b"x" * 8192]:
            writer.enqueue(payload, timeout=5)
            assert reader.dequeue(timeout=5) == payload
        writer.enqueue("late", timeout=5)
        writer.shutdown()
        assert reader.dequeue(timeout=5) == "late"
    finally:
        executor.shutdown()
        reader.shutdown()


def _kill_worker_in_reply_ring_init(rank, config, *args, **kwargs):
    """Exit inside the ring constructor, before a queue or READY can be published."""
    from vllm.distributed.device_communicators.shm_broadcast import ShmRingBuffer

    from vllm_omni.diffusion.worker import WorkerProc

    original = ShmRingBuffer.__init__
    names = []

    def track(ring, *args, **kwargs):
        original(ring, *args, **kwargs)
        names.append(ring.shared_memory.name)
        if len(names) == config.kill_at:
            config.probe.write_text("\n".join(names))
            os.kill(os.getpid(), signal.SIGKILL)

    with patch.object(ShmRingBuffer, "__init__", track):
        WorkerProc.worker_main(rank, config, *args, **kwargs)


@pytest.mark.parametrize(("cross_engine", "kill_at"), [(False, 2), (True, 2), (True, 3)])
def test_worker_killed_in_reply_ring_constructor_leaves_no_shm(monkeypatch, tmp_path, cross_engine, kill_at):
    from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
    from vllm_omni.diffusion.executor import multiproc_executor as module

    monkeypatch.setattr(module.WorkerProc, "worker_main", _kill_worker_in_reply_ring_init)
    config = SimpleNamespace(
        dp_wave_timeout_s=1,
        num_gpus=1,
        worker_extension_cls=None,
        log_level="WARNING",
        master_port=12345,
        parallel_config=SimpleNamespace(enable_expert_parallel=False, use_hsdp=False, hsdp_replicate_size=1),
        probe=tmp_path / "queues",
        kill_at=kill_at,
    )
    with pytest.raises(RuntimeError, match="DiffusionWorker-0"):
        module.MultiprocDiffusionExecutor(config, bootstrap_spec=BOOTSTRAP if cross_engine else None)
    # Each worker attaches the broadcast, result, then optional control ring.
    names = config.probe.read_text().splitlines()
    assert len(set(names)) == kill_at
    _assert_rings_gone(names)


def _kill_worker_before_model_load(*args, **kwargs):
    """Spawn the real WorkerProc and kill it after queue creation, before readiness."""
    from vllm_omni.diffusion.worker import WorkerProc

    def kill(worker, *args, **kwargs):
        queues = (worker.mq, worker.result_mq, worker.control_mq)
        worker.od_config.probe.write_text("\n".join(mq.buffer.shared_memory.name for mq in queues))
        os.kill(os.getpid(), signal.SIGKILL)

    WorkerProc._create_worker = kill
    WorkerProc.worker_main(*args, **kwargs)


@pytest.mark.asyncio
async def test_failed_generations_reap_worker_queues_before_retry(monkeypatch, tmp_path):
    from dataclasses import replace

    from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
    from vllm_omni.diffusion.executor import multiproc_executor as module
    from vllm_omni.engine.cohort_controller import CohortState, DiffusionCohortController
    from vllm_omni.engine.diffusion_cohort import CohortRecoveryPolicy, DiffusionCohort
    from vllm_omni.engine.stage_pool import StagePool

    monkeypatch.setattr(module.WorkerProc, "worker_main", _kill_worker_before_model_load)
    config = SimpleNamespace(
        dp_wave_timeout_s=1,
        worker_extension_cls=None,
        log_level="WARNING",
        parallel_config=SimpleNamespace(enable_expert_parallel=False, use_hsdp=False, hsdp_replicate_size=1),
    )
    checked_generations = []

    def recover(stage_id, failed_group, generation):
        config.probe = tmp_path / f"queues-{generation}"
        spec = replace(BOOTSTRAP, generation=generation, startup_timeout_s=60)
        executor = object.__new__(module.MultiprocDiffusionExecutor)
        with pytest.raises(RuntimeError, match="DiffusionWorker-0") as failure:
            executor.__init__(config, bootstrap_spec=spec)
        names = config.probe.read_text().splitlines()
        assert len(set(names)) == 3
        _assert_rings_gone(names)
        assert not executor._processes
        executor.shutdown()
        checked_generations.append(generation)
        raise failure.value

    peers = [SimpleNamespace(stage_type="diffusion", shutdown_async=AsyncMock()) for _ in range(2)]
    group = DiffusionCohort(0)
    group._peers.update(enumerate(peers))
    pool = StagePool(0, peers)
    controller = DiffusionCohortController(
        [pool],
        {0: [group]},
        recovery_fn=recover,
        recovery_policy=CohortRecoveryPolicy(max_restarts=3, backoff_s=0),
    )
    controller.retire_member_group(0, 0, "worker lost")
    await controller._stage_records[0][0].task
    assert checked_generations == [1, 2, 3]
    assert controller.cohort_states(0) == {group.group_id: CohortState.FAILED}


@pytest.mark.parametrize("ready", ["both", "eof", "missing_control"])
def test_worker_launch_reports_the_failed_process_before_pipe_eof(ready, mocker):
    from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
    from vllm_omni.diffusion.executor import multiproc_executor as module

    executor = make_mp_executor(bootstrap_spec=BOOTSTRAP)
    ctx = executor._mp_context = MagicMock()
    reader, writer = module.mp.Pipe(duplex=False)
    ctx.Pipe.return_value = reader, writer
    process = ctx.Process.return_value
    process.name, process.sentinel, process.exitcode = "DiffusionWorker-0", 101, 27
    process.is_alive.return_value = False
    executor._shutdown_cleaner.broadcast_mq.buffer = SimpleNamespace(max_chunk_bytes=4096, max_chunks=1)

    def publish():
        if ready != "eof":
            writer.send({"status": "ready", "result_handle": "queue"})

    process.start.side_effect = publish
    mocker.patch.object(module.mp, "set_start_method")
    mocker.patch.object(module, "set_multiprocessing_worker_envs")
    shutdown = mocker.patch.object(module, "shutdown")
    handles = [reader, process.sentinel] if ready == "both" else [reader]
    mocker.patch.object(module.multiprocessing.connection, "wait", return_value=handles)
    if ready == "missing_control":
        assert executor._launch_workers(MagicMock(), [MagicMock()]) == ([process], ["queue"], None)
    else:
        with pytest.raises(RuntimeError, match="DiffusionWorker-0.*exit code 27") as exc:
            executor._launch_workers(MagicMock(), [MagicMock()])
        assert isinstance(exc.value.__cause__, EOFError) is (ready == "eof")
        shutdown.assert_called_once_with([process], timeout=1.0)
    kwargs = ctx.Process.call_args.kwargs["kwargs"]
    names = [kwargs["result_buffer"][-1], kwargs["control_buffer"][-1]]
    assert len(set(names)) == 2
    assert reader.closed and writer.closed
    executor.shutdown()
    _assert_rings_gone(names)


@pytest.mark.parametrize("step", [True, False])
def test_dead_executor_preserves_original_failure_while_polling(step):
    executor = make_mp_executor()
    executor.od_config.step_execution = step
    executor._failure_cause = RuntimeError("peer disconnected")
    executor._is_failed = True
    with pytest.raises(EngineDeadError, match="peer disconnected") as exc:
        executor._dequeue_one_with_failure_polling(time.monotonic() + 0.1, "probe")
    assert exc.value.__cause__ is executor._failure_cause


def test_result_pump_stops_on_failed_generation(mocker):
    from vllm_omni.diffusion.executor import multiproc_executor as module

    executor = make_mp_executor()
    log = mocker.patch.object(module.logger, "exception")

    def dequeue(timeout):
        executor._is_failed = True
        if executor._result_mq.dequeue.call_count > 1:
            executor._pump_stop.set()
        raise OSError("peer closed")

    executor._result_mq.dequeue.side_effect = dequeue
    executor._result_pump()
    executor._result_mq.dequeue.assert_called_once()
    log.assert_not_called()
