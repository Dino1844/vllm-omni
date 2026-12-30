# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import concurrent.futures
import contextlib
import multiprocessing as mp
import multiprocessing.connection
import os
import queue
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from ctypes import c_double
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from multiprocessing.synchronize import Event
from typing import TYPE_CHECKING, Any

import zmq
from vllm.distributed.device_communicators.shm_broadcast import Handle, MessageQueue, ShmRingBuffer
from vllm.logger import init_logger
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.executor.multiproc_executor import set_multiprocessing_worker_envs
from vllm.v1.utils import shutdown

from vllm_omni.diffusion.data import (
    SHUTDOWN_MESSAGE,
    AsyncDiffusionOutput,
    AsyncOutputKind,
    DiffusionOutput,
    uses_rank_local_dp_concurrency,
)
from vllm_omni.diffusion.distributed.cohort_control import GenerationFault
from vllm_omni.diffusion.executor.abstract import DiffusionExecutor
from vllm_omni.diffusion.executor.async_output_cache import AsyncOutputFutureMixin
from vllm_omni.diffusion.ipc import (
    DIFFUSION_RPC_RESULT_ENVELOPE,
    discard_diffusion_output_shm,
    unpack_diffusion_output_shm,
)
from vllm_omni.diffusion.sched.request_scheduler import (
    build_rank_local_dp_extra_args_signature,
    build_request_batch_sampling_params_key,
    is_empty_dp_prompt,
    text_encoder_input_signature,
    uses_text_encoder_allgather,
)
from vllm_omni.diffusion.utils.future_utils import try_set_exception, try_set_result
from vllm_omni.diffusion.worker import WorkerProc
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
    from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

logger = init_logger(__name__)

_DEQUEUE_TIMEOUT_S = 5.0
_WORKER_SHUTDOWN_GRACE_S = 15.0
# TorchNPU runtime finalization can outlast application-level worker cleanup.
_NPU_WORKER_SHUTDOWN_GRACE_S = 60.0
_WORKER_TERMINATE_GRACE_S = 5.0
_WORKER_KILL_GRACE_S = 5.0
_RESULT_PUMP_JOIN_TIMEOUT_S = 2.0
_BROADCAST_ENQUEUE_TIMEOUT_S = 5.0


class _BroadcastTimeoutError(TimeoutError):
    """The writer deadline expired before workers could see this RPC."""


class _BroadcastQueue(MessageQueue):
    """Keep local RPCs unpublished when the native writer outlives the deadline."""

    publish_by: float | None = None

    @contextlib.contextmanager
    def acquire_write(self, timeout: float | None = None) -> Iterator[memoryview]:
        """Abort before vLLM commits the slot, including its overflow marker."""
        deadline = self.publish_by
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Broadcast expired before acquiring a slot")
            timeout = min(remaining, timeout) if timeout is not None else remaining
        with super().acquire_write(timeout) as slot:
            yield slot
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Broadcast expired before publication")


@dataclass
class _ExecutorShutdownCleaner:
    """Finalizer that shuts down executor worker processes."""

    broadcast_mq: MessageQueue | None = None
    num_workers: int = 0
    processes: list[BaseProcess] | None = None
    broadcast_mq_lock: threading.Lock | None = None
    reply_buffers: list[ShmRingBuffer] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def create_reply_buffer(self) -> tuple[int, int, int, str]:
        """Own the ring before spawning its writer, even if it dies before READY."""
        assert self.broadcast_mq is not None
        # Match vLLM's chunk defaults without keeping the broadcast ring
        # alive in a traceback if the reply allocation fails.
        ring = ShmRingBuffer(1, self.broadcast_mq.buffer.max_chunk_bytes, self.broadcast_mq.buffer.max_chunks)
        self.reply_buffers.append(ring)
        return ring.handle()

    def release_reply_buffers(self) -> None:
        # A startup SIGTERM raises SystemExit. Let it reach the rollback path
        # instead of disappearing inside ShmRingBuffer.__del__. Keep each
        # owner until its name and its local mapping have both been released.
        while self.reply_buffers:
            ring = self.reply_buffers[-1]
            if ring.is_creator:
                with contextlib.suppress(FileNotFoundError):
                    ring.shared_memory.unlink()
                ring.is_creator = False
            ring.shared_memory.close()
            self.reply_buffers.pop()

    def __call__(self) -> None:
        """Clean up background resources."""
        # The worker monitor and an explicit shutdown may race. A retry must
        # not signal/join the same Process objects while cleanup is in flight.
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._cleanup()
        finally:
            self._lock.release()

    def _cleanup(self) -> None:
        if self.broadcast_mq is not None:
            lock = self.broadcast_mq_lock
            acquired = True if lock is None else lock.acquire(timeout=1.0)
            try:
                if acquired:
                    for _ in range(self.num_workers):
                        self.broadcast_mq.enqueue(SHUTDOWN_MESSAGE, timeout=1.0)
                else:
                    logger.warning("Timed out acquiring broadcast_mq_lock during shutdown; proceeding to terminate")
            except Exception as exc:
                logger.warning("Failed to send shutdown signal: %s", exc)
            finally:
                if acquired and lock is not None:
                    lock.release()
                self.broadcast_mq = None

        if self.processes:
            alive = [proc for proc in self.processes if proc.is_alive()]
            shutdown_grace = (
                _NPU_WORKER_SHUTDOWN_GRACE_S if current_omni_platform.is_npu() else _WORKER_SHUTDOWN_GRACE_S
            )
            for action, grace in (
                (None, shutdown_grace),
                ("terminate", _WORKER_TERMINATE_GRACE_S),
                ("kill", _WORKER_KILL_GRACE_S),
            ):
                if not alive:
                    break
                if action is not None:
                    for proc in alive:
                        try:
                            logger.warning("Calling %s on diffusion worker %s (pid=%s)", action, proc.name, proc.pid)
                            getattr(proc, action)()
                        except OSError:
                            logger.exception("Failed to %s diffusion worker %s (pid=%s)", action, proc.name, proc.pid)

                deadline = time.monotonic() + grace
                for proc in alive:
                    try:
                        proc.join(max(0.0, deadline - time.monotonic()))
                    except OSError:
                        logger.exception("Failed to join diffusion worker %s (pid=%s)", proc.name, proc.pid)
                alive = [proc for proc in alive if proc.is_alive()]

            logger.info("Diffusion worker exit codes: %s", [(proc.pid, proc.exitcode) for proc in self.processes])
            self.processes = alive
            if alive:
                logger.error(
                    "Diffusion worker cleanup incomplete after kill: %s; retaining processes for shutdown retry",
                    [(proc.name, proc.pid) for proc in alive],
                )
                return

        # Roll back rings whose writers or readers never finished startup.
        self.release_reply_buffers()


class MultiprocDiffusionExecutor(AsyncOutputFutureMixin, DiffusionExecutor):
    uses_multiproc: bool = True

    def __init__(self, od_config: OmniDiffusionConfig, *, bootstrap_spec: BootstrapSpec | None = None) -> None:
        self.bootstrap_spec = bootstrap_spec
        self._dp_wave_timeout_s = od_config.dp_wave_timeout_s
        super().__init__(od_config)

    @property
    def local_world_size(self) -> int:
        if self.bootstrap_spec is not None:
            return 1
        return self.od_config.num_gpus or 1

    def _init_executor(self) -> None:
        self._processes: list[BaseProcess] = []
        self._closed = False
        self._is_failed = False
        self._shutdown_lock = threading.Lock()
        self._failure_callbacks: list[Callable[[], None]] = []
        # The executor pins a spawn context instead of relying on the global
        # start method: wake_events below are created here, in _init_executor,
        # while _launch_workers only switches the global start method to spawn
        # later. mp.Event() would therefore come from the default (fork)
        # context and then be pickled into spawn-Process args, which is
        # unsupported — sync primitives must come from the same context as the
        # processes that consume them.
        self._mp_context = mp.get_context("spawn")
        self._result_mq: MessageQueue | None = None
        self._result_mqs: list[MessageQueue] = []
        self._control_pump_thread: threading.Thread | None = None
        self._active_step_queue: MessageQueue | None = None
        self._forward_progress: c_double | None = None
        self._rpc_wave_id: int = 0

        self._broadcast_mq: _BroadcastQueue | None = None
        self._broadcast_mq_lock = threading.Lock()

        # Async output: result pump thread for dispatching AsyncDiffusionOutput
        # messages in request-mode (step_execution=False).
        self._rpc_id_counter = 0
        self._rpc_id_lock = threading.Lock()
        self._rpc_futures: dict[str, concurrent.futures.Future[AsyncDiffusionOutput]] = {}
        self._output_futures: dict[str, concurrent.futures.Future[DiffusionOutput]] = {}
        self._completed_outputs: dict[str, concurrent.futures.Future[DiffusionOutput]] = {}
        self._batch_split_map: dict[str, dict[str, str]] = {}  # batch_id -> {per_req_id: request_id}
        # Bounded memory of ids drained by drop_output() so a late
        # wait_output_ready() fails fast instead of hanging on a new Future.
        self._dropped_output_ids: OrderedDict[str, None] = OrderedDict()
        self._futures_lock = threading.RLock()
        self._chunk_ready_handler: Callable[..., None] | None = None
        self._pump_stop = threading.Event()
        # When pumps are active they are the sole readers of the worker result
        # queues; non-async messages are placed here for collective_rpc().
        self._sync_result_buffer: queue.Queue = queue.Queue()

        # A timeout or stage SIGTERM can interrupt any part of startup. Set
        # up the complete shutdown path before creating the first IPC queue.
        cleaner = _ExecutorShutdownCleaner(processes=self._processes, broadcast_mq_lock=self._broadcast_mq_lock)
        self._shutdown_cleaner: _ExecutorShutdownCleaner | None = cleaner
        self._finalizer = weakref.finalize(self, cleaner)
        try:
            num_workers = self.local_world_size
            self.wake_events = [self._mp_context.Event() for _ in range(num_workers)]
            self._broadcast_mq = self._init_broadcast_queue(num_workers)
            cleaner.broadcast_mq = self._broadcast_mq
            broadcast_handle = self._broadcast_mq.export_handle()
            _, result_handles, control_handle = self._launch_workers(broadcast_handle, self.wake_events)
            cleaner.num_workers = num_workers

            self._result_mqs = [self._init_result_queue(handle) for handle in result_handles]
            self._result_mq = self._result_mqs[0]
            control_mq = None
            if self.bootstrap_spec is not None:
                if control_handle is None:
                    raise RuntimeError("Cross-engine worker did not publish its control queue")
                control_mq = self._init_result_queue(control_handle)

            # Handles are used once at bootstrap. All writers and readers
            # now have their own mappings, so the names can go away.
            cleaner.release_reply_buffers()
            if not self.od_config.step_execution:
                self._start_result_pump()
            if control_mq is not None:
                self._control_pump_thread = threading.Thread(
                    target=self._control_pump, args=(control_mq,), daemon=True, name="DiffusionControlPump"
                )
                self._control_pump_thread.start()
            self._start_worker_monitor()
        except BaseException:
            self.shutdown()
            raise

    def _init_broadcast_queue(self, num_workers: int) -> _BroadcastQueue:
        return _BroadcastQueue(
            n_reader=num_workers,
            n_local_reader=num_workers,
            local_reader_ranks=list(range(num_workers)),
        )

    def _init_result_queue(self, result_handle: Handle | None) -> MessageQueue:
        if result_handle is None:
            raise RuntimeError("Failed to get result queue handle from workers")
        return MessageQueue.create_from_handle(result_handle, 0)

    def _raise_if_dead(self) -> None:
        if self.is_dead:
            cause = self._failure_cause
            raise EngineDeadError(str(cause) if cause is not None else "") from cause

    def _ensure_open(self) -> _BroadcastQueue:
        if self._closed:
            raise RuntimeError("DiffusionExecutor is closed.")
        self._raise_if_dead()
        if self._result_mq is None:
            raise RuntimeError("Result queue is closed")
        mq = self._broadcast_mq
        if mq is None:
            raise RuntimeError("Broadcast queue is closed")
        return mq

    def _enqueue_broadcast(self, msg: Any, *, deadline: float | None) -> None:
        """Bound the single-writer lock and queue waits by the same RPC deadline."""
        send_by = time.monotonic() + _BROADCAST_ENQUEUE_TIMEOUT_S
        if deadline is not None:
            send_by = min(send_by, deadline)

        while True:
            self._ensure_open()
            remaining = send_by - time.monotonic()
            if remaining <= 0:
                raise _BroadcastTimeoutError("Timed out acquiring the broadcast queue lock")
            if self._broadcast_mq_lock.acquire(timeout=min(0.05, remaining)):
                break
        try:
            while True:
                mq = self._ensure_open()
                remaining = send_by - time.monotonic()
                if remaining <= 0:
                    raise _BroadcastTimeoutError("Timed out waiting for the broadcast queue")
                mq.publish_by = send_by
                try:
                    mq.enqueue(msg, timeout=min(0.05, remaining))
                    return
                except TimeoutError:
                    continue
                finally:
                    mq.publish_by = None
        finally:
            self._broadcast_mq_lock.release()

    def _dequeue_one_with_failure_polling(
        self,
        deadline: float | None,
        method: str,
        result_mq: MessageQueue | None = None,
    ) -> Any:
        """Block until one result message, polling ``_is_failed`` between chunk timeouts.

        When async output is enabled, the pumps are the sole readers of the
        worker result queues; non-async messages are placed in
        _sync_result_buffer, so this method reads from there instead.
        In step mode the engine serializes RPCs. The active reader owns its
        queue through shutdown, including any replies still waiting behind it.
        """
        while True:
            self._raise_if_dead()
            if deadline is None:
                chunk_timeout = _DEQUEUE_TIMEOUT_S
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"RPC call to {method} timed out.")
                chunk_timeout = min(_DEQUEUE_TIMEOUT_S, remaining)
            if not self.od_config.step_execution:
                try:
                    return self._sync_result_buffer.get(timeout=chunk_timeout)
                except queue.Empty:
                    continue
            with self._futures_lock:
                self._raise_if_dead()
                queue_to_read = result_mq if result_mq is not None else self._result_mq
                if queue_to_read is None:
                    raise RuntimeError("Result queue is closed")
                self._active_step_queue = queue_to_read
            try:
                return queue_to_read.dequeue(timeout=chunk_timeout)
            except (TimeoutError, zmq.error.Again):
                continue
            finally:
                with self._futures_lock:
                    self._active_step_queue = None
                    drain = self._pump_stop.is_set()
                if drain:
                    self._drain_unclaimed_shm_outputs([queue_to_read])

    @staticmethod
    def _raise_for_rpc_error_dict(response: Any) -> None:
        if isinstance(response, dict) and response.get("status") == "error":
            raise RuntimeError(
                f"Worker failed with error '{response.get('error')}', "
                "please check the stack trace above for the root cause"
            )

    @staticmethod
    def _unwrap_rpc_result_envelope(response: Any) -> Any:
        if not (isinstance(response, dict) and response.get("type") == DIFFUSION_RPC_RESULT_ENVELOPE):
            return response

        rank_statuses = response.get("rank_statuses") or []
        failed = [status for status in rank_statuses if not status.get("ok", False)]
        if failed:
            details = "; ".join(
                f"rank {status.get('rank')}: {status.get('error_type') or 'Error'}: {status.get('error')}"
                for status in failed
            )
            tracebacks = "\n\n".join(
                f"rank {status.get('rank')} traceback:\n{status['traceback']}"
                for status in failed
                if status.get("traceback")
            )
            if tracebacks:
                details = f"{details}\n\n{tracebacks}"
            method = response.get("method", "<unknown>")
            raise RuntimeError(f"RPC '{method}' failed on worker rank(s): {details}")

        result = response.get("result")
        if isinstance(result, bool):
            # Only bool-returning RPCs participate in the all-rank AND.
            # Non-bool results leave bool_result unset and are ignored here.
            bool_results = [
                status.get("bool_result") for status in rank_statuses if status.get("bool_result") is not None
            ]
            if bool_results and not all(bool_results):
                return False
        return result

    @staticmethod
    def _handle_rpc_response(response: Any) -> Any:
        MultiprocDiffusionExecutor._raise_for_rpc_error_dict(response)
        response = MultiprocDiffusionExecutor._unwrap_rpc_result_envelope(response)
        # After unwrapping, a worker method result may itself be the same
        # {"status": "error"} shape produced by worker_busy_loop transport
        # failures. Preserve the pre-envelope error handling for that case.
        MultiprocDiffusionExecutor._raise_for_rpc_error_dict(response)
        return response

    _MAX_STALE_DISCARDS = 16

    def _check_reply_deadline(self, deadline: float | None, method: str, response: Any) -> None:
        """Queue waits and already resolved futures can return after their timeout."""
        if deadline is None or time.monotonic() < deadline:
            return
        discard_diffusion_output_shm(response)
        if isinstance(response, AsyncDiffusionOutput) and response.async_output_id:
            self.drop_output(response.async_output_id)
        raise TimeoutError(f"RPC call to {method} timed out.")

    def _receive_rpc_reply(
        self,
        expected_wave_id: int,
        deadline: float | None,
        method: str,
        result_mq: MessageQueue | None = None,
    ) -> Any:
        """Receive the matching wave within the same budget, including SHM unpacking."""
        for _ in range(self._MAX_STALE_DISCARDS):
            response = self._dequeue_one_with_failure_polling(deadline, method, result_mq)
            self._check_reply_deadline(deadline, method, response)
            wave_id = response.get("wave_id") if isinstance(response, dict) else None
            if wave_id is None or wave_id == expected_wave_id:
                try:
                    unpack_diffusion_output_shm(response)
                except Exception as exc:
                    logger.warning("SHM unpack failed (data may already be inline): %s", exc)
                self._check_reply_deadline(deadline, method, response)
                return response
            logger.warning(
                "Discarding stale RPC response (wave_id=%s, expected=%s, method=%s)",
                wave_id,
                expected_wave_id,
                method,
            )
            discard_diffusion_output_shm(response)
        raise TimeoutError(
            f"Discarded {self._MAX_STALE_DISCARDS} stale RPC responses "
            f"without finding wave_id={expected_wave_id} for method={method}."
        )

    def _launch_workers(
        self,
        broadcast_handle: Handle,
        wake_events: list[Event],
    ) -> tuple[list[BaseProcess], list[Handle], Handle | None]:
        od_config = self.od_config
        # The shared registry is only valid as a spawn argument. Request RPCs
        # serialize od_config with ordinary pickle, which cannot carry it.
        sharing_registry = vars(od_config).pop("_sharing_worker_registry", None)
        logger.info("Starting server...")

        num_gpus = self.local_world_size
        # Without this, every worker inherits one Torch thread per core, so an
        # N-GPU run oversubscribes the host by N x core_count. Honours a
        # user-provided OMP_NUM_THREADS.
        # Fix the per-worker thread count: core_count -> core_count / N.
        set_multiprocessing_worker_envs(local_world_size=num_gpus)
        mp.set_start_method("spawn", force=True)
        mp_context = getattr(self, "_mp_context", mp.get_context("spawn"))
        # The cleaner shares this list, including ranks that started before
        # another rank failed to spawn or reach readiness.
        processes = self._processes

        # Extract worker_extension_cls and custom_pipeline_args from od_config
        worker_extension_cls = od_config.worker_extension_cls
        custom_pipeline_args = getattr(od_config, "custom_pipeline_args", None)

        readers: dict[multiprocessing.connection.Connection, int] = {}
        result_handles: dict[int, Handle] = {}
        control_handle: Handle | None = None
        bootstrap = self.bootstrap_spec
        if bootstrap is not None:
            self._forward_progress = mp_context.RawValue("d", 0.0)
        deadline = time.monotonic() + bootstrap.startup_timeout_s if bootstrap is not None else None

        cleaner = self._shutdown_cleaner
        assert cleaner is not None
        try:
            for local_rank in range(num_gpus):
                reader, writer = mp_context.Pipe(duplex=False)
                readers[reader] = local_rank
                with writer:
                    process = mp_context.Process(
                        target=WorkerProc.worker_main,
                        args=(
                            local_rank,
                            od_config,
                            writer,
                            broadcast_handle,
                            wake_events[local_rank],
                            worker_extension_cls,
                            custom_pipeline_args,
                        ),
                        kwargs={
                            "sharing_registry": sharing_registry,
                            "parent_pid": os.getpid(),
                            "result_buffer": cleaner.create_reply_buffer(),
                            **(
                                {
                                    "bootstrap_spec": bootstrap,
                                    "forward_progress": self._forward_progress,
                                    "control_buffer": cleaner.create_reply_buffer(),
                                }
                                if bootstrap is not None
                                else {}
                            ),
                        },
                        name=f"DiffusionWorker-{local_rank}",
                        daemon=True,
                    )
                    process.start()
                    processes.append(process)

            sentinels = {process.sentinel: process for process in processes}
            while readers:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                ready = multiprocessing.connection.wait([*sentinels, *readers], timeout=remaining)
                if not ready:
                    raise TimeoutError("Diffusion workers did not join before the bootstrap deadline")
                for sentinel, process in sentinels.items():
                    if sentinel in ready:
                        raise RuntimeError(
                            f"{process.name} exited during initialization (exit code {process.exitcode})"
                        )
                for item in ready:
                    assert isinstance(item, multiprocessing.connection.Connection)
                    rank = readers[item]
                    try:
                        data = item.recv()
                    except (EOFError, ConnectionError) as exc:
                        process = processes[rank]
                        raise RuntimeError(
                            f"{process.name} closed its initialization pipe (exit code {process.exitcode})"
                        ) from exc
                    readers.pop(item)
                    item.close()
                    if data.get("status") != "ready" or data.get("result_handle") is None:
                        raise RuntimeError(f"Diffusion worker {rank} did not initialize its result queue")
                    result_handles[rank] = data["result_handle"]
                    if bootstrap is not None:
                        control_handle = data.get("control_handle")
        except BaseException:
            shutdown(processes, timeout=1.0)
            raise
        finally:
            for reader in readers:
                reader.close()

        logger.debug("All workers are ready")
        return processes, [result_handles[rank] for rank in range(num_gpus)], control_handle

    @property
    def is_dead(self) -> bool:
        """Whether the executor is shut down or a worker has failed fatally."""
        return self._closed or self._is_failed

    def _start_worker_monitor(self) -> None:
        # Monitors worker process liveness. If any die unexpectedly,
        # logs an error, shuts down the executor and invokes the failure
        # callback to inform the engine.
        sentinels = [p.sentinel for p in self._processes]
        if not sentinels:
            return

        def _monitor() -> None:
            try:
                finished = multiprocessing.connection.wait(sentinels)
            except OSError:
                return

            if self._closed:
                return

            dead = [p for p in self._processes if p.sentinel in finished]
            if dead:
                details = []
                for p in dead:
                    code = p.exitcode
                    # Negative exitcode == killed by signal N (-9 = SIGKILL/OOM,
                    # -11 = SIGSEGV). Surface this so callers don't only see
                    # "died unexpectedly" with no root cause.
                    if code is not None and code < 0:
                        try:
                            import signal as _signal

                            sig = _signal.Signals(-code).name
                        except (ValueError, ImportError):
                            sig = f"signal {-code}"
                        details.append(f"{p.name}(exitcode={code}, {sig})")
                    else:
                        details.append(f"{p.name}(exitcode={code})")
                logger.error(
                    "Diffusion worker(s) died unexpectedly: %s",
                    details,
                )
                self._is_failed = True

            self.shutdown()

            self._notify_failure()

        t = threading.Thread(target=_monitor, daemon=True, name="diffusion-worker-monitor")
        t.start()

    def _fail_closed_on_dp_wave_timeout(self, exc: TimeoutError) -> None:
        """Shut down every rank after a partial DP wave times out.

        Once one rank is stuck in a DLO AllGather, that process group cannot be
        reused safely. Shutting down the executor converts an otherwise
        permanent request hang into a bounded engine failure and lets the
        caller restart.
        """
        if isinstance(exc, _BroadcastTimeoutError):
            return
        logger.error(
            "DLO DP collective wave timed out after %.1fs; shutting down the worker group: %s",
            self._dp_wave_timeout_s,
            exc,
        )
        self._is_failed = True
        self.shutdown()
        self._notify_failure()

    def _notify_failure(self) -> None:
        with self._futures_lock:
            callbacks, self._failure_callbacks = self._failure_callbacks, []
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.exception("failure_callback raised")

    def register_failure_callback(
        self,
        callback: Callable[[], None],
    ) -> None:
        """Register a callback invoked when a worker process dies."""
        with self._futures_lock:
            self._failure_callbacks.append(callback)

    def register_chunk_ready_handler(
        self,
        handler: Callable[[str, int, DiffusionOutput | None, str | None], None] | None,
    ) -> None:
        """Register the engine callback for in-flight ``CHUNK_READY`` media.

        The result pump unpacks shared memory, caches the payload for
        ``wait_output_ready``, then calls ``handler`` without holding
        ``_futures_lock`` and without resolving the execute RPC future.
        """
        self._chunk_ready_handler = handler

    def execute_request(
        self,
        scheduler_output: DiffusionSchedulerOutput,
    ) -> BaseRunnerOutput:
        """Adapt request-mode scheduler output to worker execute_model RPCs.

        Returns a BatchRunnerOutput with one RunnerOutput per scheduled request.
        In async mode the result may carry async_output_id instead of the final output.
        """
        from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

        self._ensure_open()
        new_reqs = scheduler_output.scheduled_new_reqs
        if self.bootstrap_spec is not None and (len(new_reqs) != 1 or len(scheduler_output.scheduled_request_ids) != 1):
            raise ValueError("A cross_engine worker accepts exactly one new request")
        runner_outputs: list[RunnerOutput] = []

        # Validate every envelope before selecting a dispatch path. In
        # particular, keep identity errors outside the RPC error wrapper so an
        # invalid request cannot be forwarded or converted into a worker output.
        from vllm_omni.diffusion.sched.interface import validate_new_request_data_identity

        for new_req in new_reqs:
            validate_new_request_data_identity(new_req)

        # Rank-local DP concurrency: when a supported sharded-weight mode is
        # active and multiple requests are scheduled, send every complete
        # NewRequestData envelope in one broadcast RPC. Each rank picks one
        # envelope, keeping its request and Diffusion KV metadata inseparable.
        # All ranks reply (unique_reply_rank=None) so we collect dp_size
        # responses and match by dp_rank.
        if self.bootstrap_spec is None and len(new_reqs) > 1 and uses_rank_local_dp_concurrency(self.od_config):
            # Reuse the request scheduler's complete compatibility key.
            # Sharded-weight collectives require every DP rank to execute the
            # same collective schedule, including shape, CFG, denoise steps,
            # output count, and LoRA settings. Two default (None) step counts
            # are valid and resolve identically inside the same pipeline.
            # add_request() already resolved each attention schedule against
            # this service config and rejected invalid ones at submission.
            attention_schedule_config = self.od_config.diffusion_attention_schedule
            compatibility_keys = [
                build_request_batch_sampling_params_key(nr.req, attention_schedule_config) for nr in new_reqs
            ]
            if any(key != compatibility_keys[0] for key in compatibility_keys[1:]):
                raise ValueError(
                    "Rank-local DP concurrency requires compatible shape, CFG, "
                    "denoise schedule, output count, and LoRA settings for all "
                    "requests in one collective wave."
                )
            extra_args_signatures = {build_rank_local_dp_extra_args_signature(nr.req) for nr in new_reqs}
            if len(extra_args_signatures) > 1:
                raise ValueError(
                    "DP multi-concurrency requires all concurrent requests to "
                    "share identical extra_args. Different extra_args can change "
                    "the forward schedule and cause AllGather deadlock."
                )
            if uses_text_encoder_allgather(self.od_config):
                encoder_signatures = {text_encoder_input_signature(nr.req.prompt) for nr in new_reqs}
                if len(encoder_signatures) > 1:
                    raise ValueError(
                        "DLO text_encoder AllGather requires every concurrent request "
                        "to provide the same positive/negative prompt embedding fields."
                    )
            empty_prompt_ids = [nr.request_id for nr in new_reqs if is_empty_dp_prompt(nr.req.prompt)]
            if empty_prompt_ids:
                raise ValueError(
                    "DP multi-concurrency requires a non-empty prompt for every request; "
                    f"empty prompt request IDs: {empty_prompt_ids}."
                )

            try:
                results = self.collective_rpc(
                    "execute_model",
                    timeout=self._dp_wave_timeout_s,
                    args=(new_reqs, self.od_config, scheduler_output.kv_prefetch_job),
                    unique_reply_rank=None,
                    exec_all_ranks=True,
                )
                results = results if isinstance(results, list) else [results]
                for i, new_req in enumerate(new_reqs):
                    res = results[i] if i < len(results) else results[0]
                    if isinstance(res, DiffusionOutput):
                        runner_outputs.append(
                            RunnerOutput(
                                request_id=new_req.request_id,
                                step_index=None,
                                finished=True,
                                result=res,
                            )
                        )
                    else:
                        raise RuntimeError(f"Unexpected response type [{i}]: {type(res)!r}")
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    self._fail_closed_on_dp_wave_timeout(exc)
                for new_req in new_reqs:
                    runner_outputs.append(
                        RunnerOutput(
                            request_id=new_req.request_id,
                            step_index=None,
                            finished=True,
                            result=DiffusionOutput.from_exception(exc),
                        )
                    )
            return BatchRunnerOutput.from_list(runner_outputs)

        for new_req in new_reqs:
            req = new_req.req
            try:
                args: tuple = (req, self.od_config, scheduler_output.kv_prefetch_job)
                if new_req.diffusion_kv_metadata is not None:
                    args += (new_req.diffusion_kv_metadata,)
                result = self.collective_rpc(
                    "execute_model",
                    args=args,
                    unique_reply_rank=0,
                    exec_all_ranks=True,
                    timeout=self._dp_wave_timeout_s if self.bootstrap_spec is None else None,
                )
                if isinstance(result, AsyncDiffusionOutput) and result.kind == AsyncOutputKind.COMPUTE_DONE:
                    if self.bootstrap_spec is not None and not result.async_output_id:
                        raise RuntimeError(f"Missing async output ID for {new_req.request_id!r}")
                    runner_outputs.append(
                        RunnerOutput(
                            request_id=new_req.request_id,
                            step_index=None,
                            finished=True,
                            result=None,
                            async_output_id=result.async_output_id,
                        )
                    )
                elif isinstance(result, DiffusionOutput):
                    runner_outputs.append(
                        RunnerOutput(
                            request_id=new_req.request_id,
                            step_index=None,
                            finished=True,
                            result=result,
                        )
                    )
                else:
                    raise RuntimeError(f"Unexpected response type: {type(result)!r}")
            except Exception as exc:
                if self.bootstrap_spec is None and isinstance(exc, TimeoutError):
                    self._fail_closed_on_dp_wave_timeout(exc)
                runner_outputs.append(
                    RunnerOutput(
                        request_id=new_req.request_id,
                        step_index=None,
                        finished=True,
                        result=DiffusionOutput.from_exception(exc),
                    )
                )

        return BatchRunnerOutput.from_list(runner_outputs)

    def execute_batch(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Execute request-mode work through the unified request-batch path.

        A scheduler wave with one request is the conservative serial case and
        uses the single-request worker RPC. Waves with multiple requests use the
        fused request-batch RPC and require pipeline request-batch support.

        When async output is enabled, per-request async_output_ids are
        propagated through RunnerOutput so the engine waits in
        step_streaming() instead of blocking the busy loop here.
        """
        from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput

        self._ensure_open()
        if self.bootstrap_spec is not None or len(scheduler_output.scheduled_new_reqs) <= 1:
            return self.execute_request(scheduler_output)

        parallel_config = getattr(self.od_config, "parallel_config", None)
        dp_size = getattr(parallel_config, "data_parallel_size", 1)
        if dp_size > 1 and uses_rank_local_dp_concurrency(self.od_config):
            # Each rank runs one request; fused pipeline batching is unnecessary.
            return self.execute_request(scheduler_output)

        try:
            result = self.collective_rpc(
                "execute_model_batch",
                args=(scheduler_output, self.od_config),
                unique_reply_rank=0,
                exec_all_ranks=True,
                timeout=self._dp_wave_timeout_s,
            )
        except TimeoutError as exc:
            # A rank that never replied leaves the process group unusable, so
            # tear the worker group down instead of letting the next wave hang
            # on it too. Mirrors the execute_request() contract.
            self._fail_closed_on_dp_wave_timeout(exc)
            raise
        if isinstance(result, AsyncDiffusionOutput) and result.kind == AsyncOutputKind.COMPUTE_DONE:
            # Propagate async_output_id to per-request RunnerOutputs so the
            # engine waits in step_streaming() instead of blocking here.
            batch_id = result.async_output_id
            if batch_id is None:
                raise RuntimeError("Batch COMPUTE_DONE is missing its async output id")
            per_req_map: dict[str, str] = {}
            runner_outputs: list[RunnerOutput] = []
            for new_req in scheduler_output.scheduled_new_reqs:
                per_req_id = f"{batch_id}/{new_req.request_id}"
                per_req_map[per_req_id] = new_req.request_id
                runner_outputs.append(
                    RunnerOutput(
                        request_id=new_req.request_id,
                        step_index=None,
                        finished=True,
                        result=None,
                        async_output_id=per_req_id,
                    )
                )
            # The worker's background D2H/SHM thread can publish OUTPUT_READY
            # before this call returns. In that case the pump found no split
            # map and cached the whole batch output under batch_id, so adopt it
            # here instead of registering a map nothing will ever consume.
            with self._futures_lock:
                early = self._completed_outputs.pop(batch_id, None)
                if early is None:
                    self._batch_split_map[batch_id] = per_req_map
            if early is not None:
                logger.debug("Batch %s output arrived before split map; splitting now", batch_id)
                try:
                    batch_output = early.result()
                    error = None
                except Exception as exc:
                    batch_output = None
                    error = str(exc)
                self._deliver_batch_split(per_req_map, batch_output, error)
            return BatchRunnerOutput.from_list(runner_outputs)
        if not isinstance(result, BatchRunnerOutput):
            raise RuntimeError(f"Unexpected response type for execute_batch: {type(result)!r}")
        return result

    def execute_step(self, scheduler_output: DiffusionSchedulerOutput) -> BaseRunnerOutput:
        """Forward step-mode scheduler output to worker execute_stepwise RPC."""
        from vllm_omni.diffusion.worker.utils import BaseRunnerOutput

        self._ensure_open()
        try:
            result = self.collective_rpc(
                "execute_stepwise",
                args=(scheduler_output,),
                unique_reply_rank=0,
                exec_all_ranks=True,
                timeout=self._dp_wave_timeout_s,
            )
        except TimeoutError as exc:
            self._fail_closed_on_dp_wave_timeout(exc)
            raise

        if isinstance(result, BaseRunnerOutput):
            return result
        raise RuntimeError(f"Unexpected response type for execute_step: {type(result)!r}")

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
        exec_all_ranks: bool = False,
    ) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        self._ensure_open()
        if self.bootstrap_spec is not None and method == "check_health":
            self._check_reply_deadline(deadline, method, response=None)
            self.check_health()
            self._check_reply_deadline(deadline, method, response=None)
            return None if unique_reply_rank is not None else [None]
        multi_rank_reply = unique_reply_rank is None and exec_all_ranks
        dp_size = 1
        if self.bootstrap_spec is None:
            dp_size = getattr(getattr(self.od_config, "parallel_config", None), "data_parallel_size", 1) or 1
        collect_rank_status = unique_reply_rank is None and not multi_rank_reply
        rpc_request = {
            "type": "rpc",
            "method": method,
            "args": args,
            "kwargs": kwargs or {},
            "output_rank": None if multi_rank_reply else (unique_reply_rank if unique_reply_rank is not None else 0),
            "exec_all_ranks": unique_reply_rank is None or exec_all_ranks,
            "collect_rank_status": collect_rank_status,
        }

        # ── Path 1: async execute_model / execute_model_batch ──
        # Request-mode methods use the compute_done/output_ready split
        # so the D2H copy runs on a side stream in the worker background
        # thread while the default stream is free for the next forward.
        # pump routes the result back to a Future via rpc_id.
        if (
            not self.od_config.step_execution
            and method in ("execute_model", "execute_model_batch")
            and not multi_rank_reply
        ):
            track_progress = self.bootstrap_spec is not None and timeout is None and method == "execute_model"
            if track_progress:
                deadline = time.monotonic() + self._dp_wave_timeout_s
            rpc_id = self._next_rpc_id()
            rpc_request["rpc_id"] = rpc_id
            fut: concurrent.futures.Future[AsyncDiffusionOutput] = concurrent.futures.Future()
            with self._futures_lock:
                self._ensure_open()
                self._rpc_futures[rpc_id] = fut
            try:
                self._enqueue_broadcast(rpc_request, deadline=deadline)
            except Exception as exc:
                with self._futures_lock:
                    self._rpc_futures.pop(rpc_id, None)
                if self.bootstrap_spec is not None and not isinstance(exc, TimeoutError):
                    fault = GenerationFault(self.bootstrap_spec.generation, f"Failed to publish {method}: {exc}")
                    self._handle_generation_fault(fault)
                    raise fault from exc
                raise
            try:
                if track_progress and self._forward_progress is not None:
                    assert deadline is not None
                    while True:
                        deadline = max(deadline, self._forward_progress.value + self._dp_wave_timeout_s)
                        remaining = deadline - time.monotonic()
                        if fut.done() or remaining <= 0:
                            break
                        concurrent.futures.wait([fut], timeout=remaining)
                result = fut.result(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
                self._check_reply_deadline(deadline, method, result)
                return result
            except (TimeoutError, concurrent.futures.TimeoutError) as exc:
                if self.bootstrap_spec is not None:
                    fault = GenerationFault(
                        self.bootstrap_spec.generation, f"RPC call to {method} timed out after publication"
                    )
                    self._handle_generation_fault(fault)
                    raise fault from exc
                raise TimeoutError(f"RPC call to {method} timed out.") from exc
            finally:
                if not fut.done():
                    with self._futures_lock:
                        self._rpc_futures.pop(rpc_id, None)

        # ── Path 2: step-execution or other non-execute_model RPCs ──
        # _dequeue_one_with_failure_polling reads from _sync_result_buffer
        # when pump is active (request-mode), or result_mq directly otherwise.
        self._rpc_wave_id += 1
        wave_id = self._rpc_wave_id
        rpc_request["wave_id"] = wave_id

        try:
            # Broadcast RPC request to all workers via unified message queue
            self._enqueue_broadcast(rpc_request, deadline=deadline)

            # Determine number of responses to collect:
            # - unique_reply_rank=None + exec_all_ranks=True: all DP ranks reply
            #   (N responses, one per DP worker).
            # - Otherwise: 1 response (only rank 0 or specified rank)
            num_responses = max(1, dp_size) if multi_rank_reply else 1

            if num_responses > 1:
                # DP multi-concurrency: collect num_responses replies, sort by dp_rank.
                result_mqs: list[MessageQueue | None] = [None] * num_responses
                if self.od_config.step_execution:
                    parallel_config = self.od_config.parallel_config
                    replica_size = (
                        getattr(parallel_config, "tensor_parallel_size", 1)
                        * getattr(parallel_config, "sequence_parallel_size", 1)
                        * getattr(parallel_config, "pipeline_parallel_size", 1)
                        * getattr(parallel_config, "cfg_parallel_size", 1)
                    )
                    primary_ranks = [dp_rank * replica_size for dp_rank in range(num_responses)]
                    all_result_mqs = getattr(self, "_result_mqs", [])
                    if not all_result_mqs or primary_ranks[-1] >= len(all_result_mqs):
                        raise RuntimeError(
                            "Missing result queues for DP primary ranks "
                            f"{primary_ranks}; available queues: {len(all_result_mqs)}"
                        )
                    result_mqs = [all_result_mqs[rank] for rank in primary_ranks]
                tagged: list[tuple[int, Any]] = []
                collected_errors: list[str] = []
                for result_mq in result_mqs:
                    response = self._receive_rpc_reply(wave_id, deadline, method, result_mq)
                    if isinstance(response, dict) and response.get("status") == "error":
                        collected_errors.append(str(response.get("error", "unknown")))
                    else:
                        response = MultiprocDiffusionExecutor._handle_rpc_response(response)
                        if isinstance(response, dict) and "dp_rank" in response:
                            tagged.append((response["dp_rank"], response["output"]))
                        else:
                            tagged.append((len(tagged), response))
                if collected_errors:
                    raise RuntimeError(f"Worker error: {collected_errors[0]}")
                tagged.sort(key=lambda x: x[0])
                responses = [r for _, r in tagged]
            else:
                result_mq = (
                    self._result_mqs[unique_reply_rank] if self.od_config.step_execution and unique_reply_rank else None
                )
                response = self._receive_rpc_reply(wave_id, deadline, method, result_mq)
                responses = [self._handle_rpc_response(response)]

            return responses[0] if unique_reply_rank is not None else responses
        except Exception as e:
            logger.error(f"RPC call failed: {e}")
            raise

    # ------------------------------------------------------------------
    # Async output: result pump
    # ------------------------------------------------------------------

    def _start_result_pump(self) -> None:
        self._pump_stop.clear()
        result_mqs = self._result_mqs or ([self._result_mq] if self._result_mq is not None else [])
        self._result_pump_threads = [
            threading.Thread(
                target=self._result_pump,
                args=(result_mq,),
                daemon=True,
                name=f"DiffusionResultPump-{rank}",
            )
            for rank, result_mq in enumerate(result_mqs)
        ]
        for thread in self._result_pump_threads:
            thread.start()
        logger.info("Async result pump started for %d worker queue(s)", len(self._result_pump_threads))

    def _handle_generation_fault(self, fault: GenerationFault) -> None:
        with self._futures_lock:
            if self.is_dead:
                return
            self._failure_cause = fault
            self._is_failed = True
            pending_futs = self._take_pending_futures_locked()
        logger.error("%s", fault)
        for fut in pending_futs:
            try_set_exception(fut, fault)
        self._notify_failure()

    def _take_pending_futures_locked(self) -> list[concurrent.futures.Future[Any]]:
        pending: list[concurrent.futures.Future[Any]] = [*self._rpc_futures.values(), *self._output_futures.values()]
        self._rpc_futures.clear()
        self._output_futures.clear()
        self._batch_split_map.clear()
        self._completed_outputs.clear()
        self._dropped_output_ids.clear()
        return pending

    def _control_pump(self, control_mq: MessageQueue) -> None:
        """Report terminal worker failures independently of bulk outputs."""
        assert self.bootstrap_spec is not None
        generation = self.bootstrap_spec.generation
        while not self._pump_stop.is_set() and not self.is_dead:
            try:
                fault = control_mq.dequeue(timeout=1.0)
            except (TimeoutError, zmq.error.Again):
                continue
            except Exception as exc:
                fault = GenerationFault(generation, f"Worker control queue failed: {exc}")
            if not isinstance(fault, GenerationFault) or fault.generation != generation:
                fault = GenerationFault(generation, "Invalid worker fault notification")
            self._handle_generation_fault(fault)
            return

    def _result_pump(self, result_mq: MessageQueue | None = None) -> None:
        """Sole reader of one worker result queue when async output is enabled.

        Dispatches AsyncDiffusionOutput messages to the appropriate future:
        * RPC_RESULT / COMPUTE_DONE → _rpc_futures[rpc_id]
        * OUTPUT_READY → _output_futures[async_output_id]
        * CHUNK_READY → wait_output_ready cache, then the chunk handler.
          The execute RPC future stays pending.
        """
        result_mq = result_mq or self._result_mq
        if result_mq is None:
            return

        while not self._pump_stop.is_set():
            try:
                msg = result_mq.dequeue(timeout=1.0)
            except TimeoutError:
                continue
            except Exception:
                if self.is_dead:
                    break
                logger.exception("Result pump dequeue failed")
                continue

            if self.is_dead:
                discard_diffusion_output_shm(msg)
                continue
            if not isinstance(msg, AsyncDiffusionOutput):
                # Non-async message: place into the sync buffer for
                # collective_rpc() to consume via Path 2.
                self._sync_result_buffer.put(msg)
                continue

            if msg.kind in (AsyncOutputKind.RPC_RESULT, AsyncOutputKind.COMPUTE_DONE):
                with self._futures_lock:
                    fut = self._rpc_futures.pop(msg.rpc_id, None) if msg.rpc_id else None
                if fut is not None and not fut.done():
                    if msg.error:
                        try_set_exception(fut, RuntimeError(msg.error))
                    else:
                        try_set_result(fut, msg)
                elif (
                    self.bootstrap_spec is not None and msg.kind == AsyncOutputKind.COMPUTE_DONE and msg.async_output_id
                ):
                    self.drop_output(msg.async_output_id)
            elif msg.kind == AsyncOutputKind.CHUNK_READY:
                self._deliver_chunk_ready(msg)
            elif msg.kind == AsyncOutputKind.OUTPUT_READY:
                batch_id = msg.async_output_id
                with self._futures_lock:
                    per_req_map = self._batch_split_map.pop(batch_id, None) if batch_id else None
                if per_req_map is not None:
                    # Batch result: split into per-request DiffusionOutputs.
                    try:
                        unpack_diffusion_output_shm(msg.output)
                    except Exception:
                        logger.exception("SHM unpack failed for batch %s", batch_id)
                    self._deliver_batch_split(per_req_map, msg.output, msg.error)
                else:
                    # Single-request result: unpack SHM first, then resolve or cache atomically.
                    output_result: DiffusionOutput | None = None
                    exc: Exception | None = None
                    if msg.error:
                        discard_diffusion_output_shm(msg.output)
                        exc = RuntimeError(msg.error)
                    else:
                        try:
                            unpack_diffusion_output_shm(msg.output)
                            output_result = msg.output
                        except Exception as e:
                            logger.exception("SHM unpack failed in result pump")
                            exc = e

                    if batch_id:
                        with self._futures_lock:
                            self._finish_output(batch_id, output_result, exc)

        if self._closed:
            self._drain_unclaimed_shm_outputs([result_mq])

    def _deliver_chunk_ready(self, msg: AsyncDiffusionOutput) -> None:
        """Unpack one in-flight chunk and notify the engine.

        ``CHUNK_READY`` does not resolve ``_rpc_futures``. A successful payload
        is cached like ``OUTPUT_READY`` so ``wait_output_ready`` can materialize
        it. The handler runs without ``_futures_lock``.
        """
        output_result: DiffusionOutput | None = None
        exc: Exception | None = None
        if msg.output is not None and not msg.error:
            try:
                unpack_diffusion_output_shm(msg.output)
                output_result = msg.output
            except Exception as e:
                logger.exception("SHM unpack failed for chunk %s", msg.async_output_id)
                exc = e
        elif msg.error:
            exc = RuntimeError(msg.error)
            discard_diffusion_output_shm(msg.output)

        if self.is_dead:
            return

        async_output_id = msg.async_output_id
        if output_result is not None and async_output_id and output_result.async_output_id is None:
            output_result.async_output_id = async_output_id

        if async_output_id and output_result is not None and exc is None:
            with self._futures_lock:
                if self.is_dead:
                    return
                self._finish_output(async_output_id, output_result, None)

        handler = getattr(self, "_chunk_ready_handler", None)
        if handler is None:
            return
        error = None if exc is None else str(exc)
        try:
            handler(
                msg.request_id or "",
                -1 if msg.chunk_index is None else msg.chunk_index,
                output_result,
                error,
            )
        except Exception:
            logger.exception("CHUNK_READY handler failed for %s", async_output_id)

    def _deliver_batch_split(
        self,
        per_req_map: dict[str, str],
        batch_output: Any,
        error: str | None = None,
    ) -> None:
        """Resolve per-request futures from one batch-level output."""
        if self.is_dead:
            return
        for per_req_id, req_id in per_req_map.items():
            req_output = batch_output.get_request_output(req_id) if batch_output is not None else None
            per_req_result: DiffusionOutput
            if req_output is not None and req_output.result is not None:
                per_req_result = req_output.result
            elif error:
                per_req_result = DiffusionOutput(error=error)
            else:
                per_req_result = DiffusionOutput(error="No output result for batch request")
            with self._futures_lock:
                self._finish_output(per_req_id, per_req_result, None)

    def describe_pending_state(self, async_output_id: str | None = None) -> str:
        """Summarize async-output bookkeeping for diagnosing stuck waits."""
        with self._futures_lock:
            waiting = list(self._output_futures)
            cached = list(self._completed_outputs)
            batches = list(self._batch_split_map)
            rpcs = list(self._rpc_futures)
        return (
            f"async_output_id={async_output_id} "
            f"waiting={len(waiting)}{waiting[:5]} "
            f"cached={len(cached)}{cached[:5]} "
            f"unsplit_batches={len(batches)}{batches[:5]} "
            f"pending_rpcs={len(rpcs)}{rpcs[:5]}"
        )

    def _next_rpc_id(self) -> str:
        with self._rpc_id_lock:
            self._rpc_id_counter += 1
            return str(self._rpc_id_counter)

    def check_health(self) -> None:
        if self._is_failed:
            self._raise_if_dead()
        self._ensure_open()
        for p in self._processes:
            if not p.is_alive():
                self._is_failed = True
                raise EngineDeadError(f"Worker process {p.name} is dead")

    def _drain_unclaimed_shm_outputs(self, result_mqs: list[MessageQueue]) -> None:
        """Drain only queues owned by this reader and the thread-safe sync buffer."""
        for mq in result_mqs:
            if mq is None:
                continue
            while True:
                try:
                    msg = mq.dequeue(timeout=0.01)
                except (TimeoutError, zmq.error.Again):
                    break
                except Exception:
                    logger.warning("Failed to drain worker result queue", exc_info=True)
                    break
                discard_diffusion_output_shm(msg)
        while True:
            try:
                discard_diffusion_output_shm(self._sync_result_buffer.get_nowait())
            except queue.Empty:
                break

    def shutdown(self) -> None:
        self._closed = True
        pending_futs: list[concurrent.futures.Future[Any]] = []
        with self._shutdown_lock:
            cleaner = getattr(self, "_shutdown_cleaner", None)
            finalizer = getattr(self, "_finalizer", None)
            try:
                if finalizer is not None and finalizer.alive:
                    finalizer()
                elif cleaner is not None:
                    cleaner()
            finally:
                pump_threads = getattr(self, "_result_pump_threads", [])
                with self._futures_lock:
                    self._pump_stop.set()
                    step_queue = self._active_step_queue
                unowned = [
                    mq
                    for rank, mq in enumerate(getattr(self, "_result_mqs", []))
                    if mq is not step_queue and (rank >= len(pump_threads) or not pump_threads[rank].is_alive())
                ]
                for thread in (*pump_threads, getattr(self, "_control_pump_thread", None)):
                    if thread is None or thread is threading.current_thread() or not thread.is_alive():
                        continue
                    thread.join(timeout=_RESULT_PUMP_JOIN_TIMEOUT_S)
                    if thread.is_alive():
                        logger.warning("Pump thread %s did not stop before shutdown", thread.name)
                self._drain_unclaimed_shm_outputs(unowned)
                self._broadcast_mq = None
                self._result_mq = None
                self._result_mqs = []
                self._control_pump_thread = None
                self._result_pump_threads = []
                with self._futures_lock:
                    pending_futs = self._take_pending_futures_locked()
                self._processes = (cleaner.processes or []) if cleaner is not None else []
                if not self._processes and (cleaner is None or not cleaner.reply_buffers):
                    self._shutdown_cleaner = None
        for fut in pending_futs:
            if not fut.done():
                try_set_exception(fut, RuntimeError("Executor shut down"))
