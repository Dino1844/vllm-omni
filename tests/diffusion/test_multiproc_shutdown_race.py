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

import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from unittest.mock import MagicMock

import numpy as np
import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.diffusion import ipc
from vllm_omni.diffusion.data import (
    AsyncDiffusionOutput,
    AsyncOutputKind,
    DiffusionOutput,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_executor():
    """Minimal MultiprocDiffusionExecutor-like object; mirrors test_result_pump helper."""
    from vllm_omni.diffusion.executor.multiproc_executor import (
        MultiprocDiffusionExecutor,
    )

    od_config = MagicMock()
    od_config.step_execution = False

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = od_config
    executor._rpc_id_counter = 0
    executor._rpc_id_lock = threading.Lock()
    executor._rpc_futures = {}
    executor._output_futures = {}
    executor._completed_outputs = {}
    executor._dropped_output_ids = OrderedDict()
    executor._batch_split_map = {}
    executor._futures_lock = threading.RLock()
    executor._pump_stop = threading.Event()
    executor._sync_result_buffer = queue.Queue()
    executor._result_mq = MagicMock()
    executor._result_mqs = []
    executor._broadcast_mq = MagicMock()
    executor._broadcast_mq_lock = threading.Lock()
    executor._shutdown_lock = threading.Lock()
    executor._closed = False
    executor._is_failed = False
    executor._finalizer = MagicMock()
    executor._shutdown_cleaner = None
    executor._processes = []
    return executor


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
        executor = _make_executor()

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
        executor = _make_executor()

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
        executor = _make_executor()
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
    executor = _make_executor()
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

    executor = _make_executor()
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
    mocker.patch.object(module, "_DLO_DP_WAVE_TIMEOUT_S", 1.0)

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
    executor = _make_executor()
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
        executor = _make_executor()
        executor._closed = True

        # Before the gate, `drop_output` would register a placeholder waiter
        # in `_output_futures`. After shutdown, that would leak past teardown.
        executor.drop_output("abc-abort")

        assert executor._output_futures == {}, (
            f"drop_output registered waiter after shutdown: {list(executor._output_futures)}"
        )
        assert executor._completed_outputs == {}


@pytest.mark.parametrize("ready", ["both", "eof", "missing_control"])
def test_worker_launch_reports_the_failed_process_before_pipe_eof(ready, mocker):
    from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
    from vllm_omni.diffusion.executor import multiproc_executor as module

    executor = _make_executor()
    executor.bootstrap_spec = BOOTSTRAP
    ctx = executor._mp_context = MagicMock()
    reader, writer = module.mp.Pipe(duplex=False)
    ctx.Pipe.return_value = reader, writer
    process = ctx.Process.return_value
    process.name, process.sentinel, process.exitcode = "DiffusionWorker-0", 101, 27
    mocker.patch.object(module.mp, "set_start_method")
    mocker.patch.object(module, "set_multiprocessing_worker_envs")
    shutdown = mocker.patch.object(module, "shutdown")
    handles = [reader, process.sentinel] if ready == "both" else [reader]
    mocker.patch.object(module.multiprocessing.connection, "wait", return_value=handles)
    if ready == "missing_control":
        process.start.side_effect = lambda: writer.send({"status": "ready", "result_handle": "queue"})
        assert executor._launch_workers(MagicMock(), [MagicMock()]) == ([process], ["queue"], None)
    else:
        with pytest.raises(RuntimeError, match="DiffusionWorker-0.*exit code 27") as exc:
            executor._launch_workers(MagicMock(), [MagicMock()])
        assert isinstance(exc.value.__cause__, EOFError) is (ready == "eof")
        shutdown.assert_called_once_with([process], timeout=1.0)
    assert reader.closed and writer.closed


@pytest.mark.parametrize("step", [True, False])
def test_dead_executor_preserves_original_failure_while_polling(step):
    executor = _make_executor()
    executor.od_config.step_execution = step
    executor._failure_cause = RuntimeError("peer disconnected")
    executor._is_failed = True
    with pytest.raises(EngineDeadError, match="peer disconnected") as exc:
        executor._dequeue_one_with_failure_polling(time.monotonic() + 0.1, "probe")
    assert exc.value.__cause__ is executor._failure_cause


def test_result_pump_stops_on_failed_generation(mocker):
    from vllm_omni.diffusion.executor import multiproc_executor as module

    executor = _make_executor()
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
