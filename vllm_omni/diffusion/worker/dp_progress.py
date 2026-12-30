# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-owned progress for independently scheduled diffusion replicas."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from ctypes import c_double
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
from vllm_omni.diffusion.distributed.cohort_control import GenerationFault
from vllm_omni.diffusion.distributed.group_coordinator import DataParallelGroupCoordinator, DPPhase
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.worker.dp_forward import DPForwardBinding
    from vllm_omni.metrics.prometheus import DiffusionDPMetrics

logger = init_logger(__name__)


class DPProgress:
    """The worker publishes a forward. Only the progress thread votes or assists."""

    def __init__(
        self,
        group: DataParallelGroupCoordinator,
        bootstrap: BootstrapSpec,
        device: torch.device,
        binding: DPForwardBinding,
        stream: Any | None = None,
        *,
        wave_timeout_s: float,
        metrics: tuple[DiffusionDPMetrics, ...] = (),
    ) -> None:
        self._group = group
        self._bootstrap = bootstrap
        self._wave_timeout_s = wave_timeout_s
        self.metrics = metrics
        self.device = device
        self._binding = binding
        self.fault: GenerationFault | None = None
        self._fault_reported = False
        self._on_fault: Callable[[GenerationFault], None] | None = None
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._events: deque[tuple[torch.Event, float]] = deque()
        self._local_since: float | None = None
        self.forward_progress: c_double | None = None
        self._active_since: float | None = None
        self._phase = DPPhase.IDLE
        self._warmup_done = False
        self._real: set[int] = set()
        self._assisted: set[int] = set()
        self._cv = threading.Condition()
        self._pending = 0
        self._running = self._waiting = False
        self._wake_in_flight = False
        self._barrier_phase = DPPhase.IDLE
        self._loop: ExitStack | None = None
        self._shared_stream = stream
        self._threads = (
            threading.Thread(target=self._progress, name="DPProgress", daemon=True),
            threading.Thread(target=self._monitor, name="DPWatchdog", daemon=True),
        )

    def start(self) -> None:
        generation = self._bootstrap.generation
        with torch.inference_mode(False):
            self._group.init_request_sync(generation, len(self._binding.roots))
        for thread in self._threads:
            thread.start()

    def _stop_locked(self) -> Callable[[], None] | None:
        self._stopped.set()
        self._cv.notify_all()
        return self._group.prepare_wake(abort=True) if self._waiting else None

    def close(self) -> None:
        with self._cv:
            wake = self._stop_locked()
        if wake is not None:
            wake()
        for thread in self._threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(5.0)
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeError("Cannot release model weights while DP progress is running")
        self._publish_metrics()
        self._on_fault = None

    def set_fault_callback(self, callback: Callable[[GenerationFault], None]) -> None:
        with self._cv:
            self._on_fault = callback
            fault = self.fault
            if fault is None or self._fault_reported:
                return
            self._fault_reported = True
        callback(fault)

    def _fail(self, reason: str, *, notify: bool = True) -> None:
        with self._cv:
            if self.fault is not None:
                return
            fault = self.fault = GenerationFault(self._bootstrap.generation, reason)
            self._barrier_phase = DPPhase.IDLE
            wake = self._stop_locked()
            callback = self._on_fault if notify else None
            self._fault_reported = not notify or callback is not None
        try:
            if callback is not None:
                callback(fault)
        finally:
            if wake is not None:
                wake()

    def _check(self) -> None:
        if self.fault is not None:
            raise self.fault
        if self._stopped.is_set():
            raise RuntimeError("DP worker stopped")

    def _mark_progress(self) -> None:
        self._local_since = time.monotonic()
        if self.forward_progress is not None:
            self.forward_progress.value = self._local_since

    @contextmanager
    def request(self) -> Iterator[None]:
        self._check()
        with self._binding.request(self._participate):
            self._mark_progress()
            try:
                yield
                self._check()
            finally:
                self._local_since = None
                if self._shared_stream is not None:
                    self._track_event(current_omni_platform.current_stream())

    def _track_event(self, stream: Any) -> None:
        if stream is not None:
            event = torch.Event(device=stream.device)
            event.record(stream)
            with self._lock:
                self._events.append((event, time.monotonic()))

    def _assist(self, root: int) -> None:
        stream = current_omni_platform.stream(self._shared_stream) if self._shared_stream is not None else nullcontext()
        with torch.no_grad(), stream:
            self._binding.assist(root)

    def _end_denoise(self) -> None:
        with self._cv:
            self._loop = None
            self._cv.notify_all()

    def _signal_wake(self, wake: Callable[[], None]) -> None:
        try:
            wake()
        except Exception as exc:
            # Fail while the idle epoch is still pinned so peers get an abort.
            if not self._stopped.is_set():
                self._fail(f"DP wake failed: {exc}")
            raise

    @contextmanager
    def _publish(self) -> Iterator[None]:
        """Publish one forward or barrier under the lock, then signal the captured idle epoch."""
        with self._cv:
            self._check()
            if self._pending or self._running or self._barrier_phase:
                raise RuntimeError("Concurrent DP forwards or lifecycle transition")
            yield
            self._cv.notify_all()
            if not self._waiting:
                return
            wake = self._group.prepare_wake()
            self._wake_in_flight = True
        try:
            self._signal_wake(wake)
        finally:
            with self._cv:
                self._wake_in_flight = False
                self._cv.notify_all()

    @contextmanager
    def _participate(self, root: int = 1) -> Iterator[None]:
        """A cancellation may skip a future forward, never a published one."""
        from vllm_omni.diffusion.cancellation import defer_request_cancellation, is_local_request_cancelled
        from vllm_omni.diffusion.data import DiffusionRequestAbortedError

        self._check()
        if is_local_request_cancelled():
            raise DiffusionRequestAbortedError("Request cancelled before shared call")
        self._mark_progress()
        try:
            loop = get_forward_context().denoise_scope if is_forward_context_available() else None
            with self._publish():
                if loop is not None and self._loop is not loop:
                    loop.callback(self._end_denoise)
                    self._loop = loop
                self._pending = root
            with self._cv:
                self._cv.wait_for(lambda: self._running or self._stopped.is_set())
                self._check()
            with defer_request_cancellation():
                yield
            self._track_event(self._shared_stream)
            self._real.add(root)
            self._mark_progress()
            with self._cv:
                self._running = False
                self._cv.notify_all()
        except BaseException as exc:
            self._fail(f"Shared forward failed: {exc}")
            raise
        if is_local_request_cancelled():
            raise DiffusionRequestAbortedError("Request cancelled after shared call")

    def _wait_for_work(self, phase: DPPhase) -> bool:
        """Account for work published between the vote and going idle."""
        with self._cv:
            self._waiting = True
            stopped = self._stopped.is_set()
            changed = self._pending or phase != self._barrier_phase or stopped
            wake = self._group.prepare_wake(abort=stopped) if changed else None
        resume = False
        try:
            if wake is not None:
                self._signal_wake(wake)
            resume = self._group.wait_for_work()
            return resume
        finally:
            with self._cv:
                self._waiting = False
                # A peer can wake us before our own write finishes. The next
                # vote lets rank zero delete the key, so finish writing first.
                if resume and self._wake_in_flight:
                    self._cv.wait_for(lambda: not self._wake_in_flight or self._stopped.is_set())

    def _progress(self) -> None:
        """Choose a role once per vote. A later publication waits for the next vote."""
        try:
            if self._shared_stream is not None:
                current_omni_platform.set_device(self.device)
            while True:
                with self._cv:
                    pending = self._pending
                    phase = DPPhase.ABORT if self._stopped.is_set() else self._barrier_phase
                vote_start = time.monotonic()
                vote = self._group.sync_dp_state(pending, phase)
                vote_wait = time.monotonic() - vote_start
                if vote is None:
                    break
                work, complete = vote
                if not work and not complete:
                    if not self._wait_for_work(phase):
                        break
                    continue
                with self._cv:
                    if complete:
                        self._phase = phase
                        self._barrier_phase = DPPhase.IDLE
                        self._cv.notify_all()
                        if phase == DPPhase.SHUTDOWN:
                            return
                        continue
                    self._active_since = time.monotonic()
                    self._cv.wait_for(lambda: self._loop is None or self._pending or self._stopped.is_set())
                    if phase != DPPhase.SHUTDOWN:
                        self._check()
                    real = self._pending == work
                    # Count the committed role before granting the forward.
                    # The caller may finish before this thread runs again.
                    metrics = self.metrics[work - 1] if self.metrics and self._phase == DPPhase.PEERS_WARM else None
                    if metrics is not None:
                        metrics.vote_wait_s += vote_wait
                        if real:
                            metrics.real_steps += 1
                        else:
                            metrics.assist_steps += 1
                    if real:
                        self._pending = 0
                        self._running = True
                        self._cv.notify_all()
                        self._cv.wait_for(lambda: not self._running or self._stopped.is_set())
                        self._check()
                if not real:
                    assist_start = time.monotonic()
                    self._assist(work)
                    if metrics is not None:
                        metrics.assist_s += time.monotonic() - assist_start
                    self._track_event(self._shared_stream)
                    self._assisted.add(work)
                self._active_since = None
            if not self._stopped.is_set():
                self._fail("Peer aborted the DP rendezvous", notify=False)
        except BaseException as exc:
            if not self._stopped.is_set() and self.fault is None:
                self._fail(f"DP progress failed: {exc}")
                logger.exception("Unexpected DP progress failure")

    def _pending_gpu_since(self) -> float | None:
        with self._lock:
            while self._events:
                event, start = self._events[0]
                if not event.query():
                    return start
                self._events.popleft()
        return None

    def _publish_metrics(self) -> None:
        for metrics in self.metrics:
            try:
                if metrics.publish():
                    logger.info(
                        "DP progress generation=%d backend=%s rank=%d root=%s real=%d assist=%d "
                        "vote_wait_s=%.4f assist_s=%.4f",
                        self._bootstrap.generation,
                        metrics.backend,
                        self._bootstrap.dp_rank,
                        metrics.root,
                        metrics.real_steps,
                        metrics.assist_steps,
                        metrics.vote_wait_s,
                        metrics.assist_s,
                    )
            except Exception:
                logger.warning("Failed to publish diffusion DP metrics", exc_info=True)

    def _monitor(self) -> None:
        try:
            if self._shared_stream is not None:
                # Releasing completed events can initialize this thread's default device.
                current_omni_platform.set_device(self.device)
            next_report = time.monotonic() + 10.0
            while not self._stopped.wait(0.25):
                timeout = self._wave_timeout_s if self._warmup_done else self._bootstrap.startup_timeout_s
                for label, start in (
                    ("commit", self._active_since),
                    ("pipeline", self._local_since),
                    ("GPU", self._pending_gpu_since()),
                ):
                    if start is not None and time.monotonic() - start > timeout:
                        raise TimeoutError(f"DP {label} stalled for more than {timeout:g}s")
                if time.monotonic() >= next_report:
                    self._publish_metrics()
                    next_report = time.monotonic() + 10.0
        except Exception as exc:
            if not self._stopped.is_set():
                self._fail(str(exc))

    def _barrier(self, target: DPPhase, deadline: float) -> None:
        with self._publish():
            if target != DPPhase.SHUTDOWN and target != self._phase + 1:
                raise RuntimeError(f"Unexpected DP transition {self._phase.name} to {target.name}")
            self._barrier_phase = target
        with self._cv:
            if self._cv.wait_for(lambda: self._phase == target or self._stopped.is_set(), deadline - time.monotonic()):
                self._check()
                return
        self._fail(f"DP {target.name} barrier timed out", notify=False)
        raise TimeoutError(f"DP {target.name} barrier timed out")

    def _drain(self, deadline: float) -> None:
        while self._pending_gpu_since() is not None:
            self._check()
            if time.monotonic() >= deadline:
                raise TimeoutError("Shared GPU work did not finish")
            time.sleep(0.005)

    def warmup(self, run_forward: Callable[[], None], timeout_s: float) -> None:
        """Exercise both roles and drain their device work before reporting readiness."""
        self._check()
        if self._warmup_done:
            return
        deadline = time.monotonic() + timeout_s
        real_phase = DPPhase.LEADER_WARM if self._group.is_first_rank else DPPhase.PEERS_WARM
        for phase in (DPPhase.LEADER_WARM, DPPhase.PEERS_WARM):
            if phase == real_phase:
                run_forward()
                if not self._real or len(self._real) != len(self._binding.roots):
                    raise RuntimeError("Warmup missed the real DiT or decoder forward")
            self._barrier(phase, deadline)
        self._drain(deadline)
        if not self._assisted or len(self._assisted) != len(self._binding.roots):
            raise RuntimeError("Warmup missed the assisting forward")
        self._warmup_done = True

    def wait_for_shutdown(self, timeout_s: float = 5.0) -> None:
        if self.fault is not None or self._phase == DPPhase.SHUTDOWN:
            return
        deadline = time.monotonic() + timeout_s
        self._barrier(DPPhase.SHUTDOWN, deadline)
        self._drain(deadline)
