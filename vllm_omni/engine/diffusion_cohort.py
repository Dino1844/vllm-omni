# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process and rendezvous ownership for one local diffusion DP stage."""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import timedelta
from threading import Lock
from typing import TYPE_CHECKING, cast

import regex as re
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.bootstrap import remaining_startup_time
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from threading import Event

    from torch.distributed import TCPStore
    from vllm.v1.engine.utils import EngineZmqAddresses

    from vllm_omni.diffusion.distributed.bootstrap import BootstrapSpec
    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProcManager
    from vllm_omni.engine.stage_client import StagePoolClient
    from vllm_omni.engine.stage_init_utils import ReplicaInitPlan

logger = init_logger(__name__)

_GENERATION_SUFFIX_RE = re.compile(r"/g\d+$")
_DEFAULT_COHORT_MAX_RESTARTS = 2
_DEFAULT_COHORT_RECOVERY_BACKOFF_S = 1.0
_DEFAULT_COHORT_RECOVERY_MAX_BACKOFF_S = 30.0
_DEFAULT_COHORT_HEALTHY_RESET_S = 600.0

# Recovery threads share the local endpoint namespace. Hold the lock only
# while claiming or returning names, never during spawn, warmup or bind.
_ENDPOINT_LOCK = Lock()
_RESERVED_ENDPOINTS: set[str] = set()


def _seconds_from_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        pass
    else:
        if math.isfinite(value):
            return max(0.0, value)
    logger.warning("Ignoring invalid %s=%r", name, raw)
    return default


@dataclass(frozen=True, slots=True)
class CohortRecoveryPolicy:
    """Bounded restart policy for failed coupled diffusion cohorts."""

    max_restarts: int = _DEFAULT_COHORT_MAX_RESTARTS
    backoff_s: float = _DEFAULT_COHORT_RECOVERY_BACKOFF_S
    max_backoff_s: float = _DEFAULT_COHORT_RECOVERY_MAX_BACKOFF_S
    healthy_reset_s: float = _DEFAULT_COHORT_HEALTHY_RESET_S

    def __post_init__(self) -> None:
        if not isinstance(self.max_restarts, int) or self.max_restarts < 0:
            raise ValueError(f"max_restarts must be a non-negative integer, got {self.max_restarts}")
        for name in ("backoff_s", "max_backoff_s", "healthy_reset_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")

    @classmethod
    def from_env(cls) -> CohortRecoveryPolicy:
        raw_max = os.environ.get("VLLM_OMNI_COHORT_MAX_RESTARTS")
        max_restarts = _DEFAULT_COHORT_MAX_RESTARTS
        if raw_max is not None:
            try:
                max_restarts = max(0, int(raw_max.strip()))
            except ValueError:
                logger.warning("Ignoring invalid VLLM_OMNI_COHORT_MAX_RESTARTS=%r", raw_max)

        return cls(
            max_restarts=max_restarts,
            backoff_s=_seconds_from_env("VLLM_OMNI_COHORT_RECOVERY_BACKOFF_S", _DEFAULT_COHORT_RECOVERY_BACKOFF_S),
            max_backoff_s=_seconds_from_env(
                "VLLM_OMNI_COHORT_RECOVERY_MAX_BACKOFF_S", _DEFAULT_COHORT_RECOVERY_MAX_BACKOFF_S
            ),
            healthy_reset_s=_seconds_from_env("VLLM_OMNI_COHORT_HEALTHY_RESET_S", _DEFAULT_COHORT_HEALTHY_RESET_S),
        )

    def delay_for_attempt(self, attempt: int) -> float:
        if attempt <= 0 or self.backoff_s <= 0:
            return 0.0
        try:
            delay = math.ldexp(self.backoff_s, attempt - 1)
        except OverflowError:
            return self.max_backoff_s
        return min(self.max_backoff_s, delay)


def next_generation_plans(plans: Sequence[ReplicaInitPlan], next_generation: int) -> list[ReplicaInitPlan]:
    """Return cohort init plans targeting a fresh rendezvous generation."""
    if next_generation <= 0:
        raise ValueError(f"next_generation must be positive, got {next_generation}")
    rebuilt: list[ReplicaInitPlan] = []
    for plan in plans:
        spec = plan.bootstrap_spec
        if spec is None:
            raise ValueError("Cannot advance generation for a replica without a BootstrapSpec")
        prefix = spec.store_prefix
        if prefix:
            if _GENERATION_SUFFIX_RE.search(prefix):
                prefix = _GENERATION_SUFFIX_RE.sub(f"/g{next_generation}", prefix)
            else:
                prefix = f"{prefix.rstrip('/')}/g{next_generation}"
        new_spec = replace(
            spec,
            generation=next_generation,
            master_port=0,
            store_prefix=prefix,
        )
        rebuilt.append(replace(plan, bootstrap_spec=new_spec))
    return rebuilt


class UnconfirmedCohortExitError(RuntimeError):
    """Keep ownership of processes whose exit could not be confirmed."""

    def __init__(self, cohort: DiffusionCohort) -> None:
        self.cohort = cohort
        super().__init__(f"Cohort {cohort.group_id!r} generation {cohort.generation} still has live peers")


class DiffusionCohort:
    """Own every spawned rank until its exit is confirmed, even before publication."""

    def __init__(self, stage_id: int, group_id: str | None = None, *, generation: int = 0) -> None:
        self.stage_id = stage_id
        self.group_id = group_id or f"stage:{stage_id}:dp"
        self.generation = generation
        self._store: TCPStore | None = None
        self._peers: dict[int, StageDiffusionProcManager | StageDiffusionClient] = {}
        self._member_ids: tuple[int, ...] = ()
        self._endpoints: set[str] = set()

    @property
    def replica_ids(self) -> tuple[int, ...]:
        """Pool slots owned by the group at publication, before any exits."""
        return tuple(self._peers) or self._member_ids

    @property
    def has_pending_exits(self) -> bool:
        """Whether any process or client is still owned by the cohort."""
        return bool(self._peers)

    def _allocate(self, plans: Sequence[ReplicaInitPlan], deadline: float) -> list[BootstrapSpec]:
        from torch.distributed import TCPStore

        first = plans[0].bootstrap_spec
        if first is None or len(plans) != first.dp_size:
            raise ValueError("Diffusion cohort startup requires every configured DP rank")
        self.generation = first.generation
        self._member_ids = tuple(plan.replica_id for plan in plans)
        specs: list[BootstrapSpec] = []
        devices: set[str] = set()
        for rank, plan in enumerate(plans):
            spec = plan.bootstrap_spec
            if (
                spec is None
                or spec.dp_size != len(plans)
                or spec.dp_rank != rank
                or plan.replica_id != plans[0].replica_id + rank
            ):
                raise ValueError("Diffusion cohort startup requires one bootstrap assignment per DP rank")
            if replace(spec, dp_rank=0, visible_device=first.visible_device) != first:
                raise ValueError("Diffusion cohort peers must share one rendezvous and generation")
            device = spec.visible_device
            if device is None and current_omni_platform.device_type == "cpu":
                specs.append(spec)
                continue
            if (
                not device
                or device.strip() != device
                or device.lower() == "cpu"
                or device.startswith("-")
                or "," in device
            ):
                raise ValueError(f"Diffusion stage {self.stage_id} needs one distinct device per DP rank")
            canonical = str(int(device)) if device.isdecimal() else device
            if canonical in devices:
                raise ValueError(f"Diffusion stage {self.stage_id} needs one distinct device per DP rank")
            devices.add(canonical)
            specs.append(spec)

        if first.master_port == 0:
            self._store = TCPStore(
                first.master_addr,
                0,
                world_size=None,
                is_master=True,
                timeout=timedelta(seconds=max(0.001, deadline - time.monotonic())),
                wait_for_workers=False,
            )
            specs = [replace(spec, master_port=self._store.port) for spec in specs]
        return specs

    def start(
        self,
        plans: Sequence[ReplicaInitPlan],
        spawn: Callable[[ReplicaInitPlan, BootstrapSpec, EngineZmqAddresses], StageDiffusionProcManager],
        addresses: Sequence[EngineZmqAddresses],
        cancelled: Event,
        stage_init_timeout: float,
    ) -> list[StagePoolClient | None]:
        started_at = time.monotonic()
        from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
        from vllm_omni.diffusion.stage_diffusion_proc import (
            StageDiffusionProcManager,
            validate_cohort_addresses,
        )

        if self._endpoints or self._peers:
            raise RuntimeError("Cannot restart a cohort before all previous peers have exited")
        if len(addresses) != len(plans):
            raise ValueError("Diffusion cohort startup requires one address pair per rank")
        timeouts = [plan.bootstrap_spec.startup_timeout_s for plan in plans if plan.bootstrap_spec is not None]
        if stage_init_timeout > 0:
            timeouts.append(stage_init_timeout)
        deadline = started_at + min(timeouts)
        remaining_startup_time(deadline, cancelled, "before rendezvous")
        specs = self._allocate(plans, deadline)
        started: list[StageDiffusionProcManager] = []
        clients: list[StagePoolClient | None] = []
        try:
            # Peers can connect as soon as they finish warmup. Claim both
            # directions for every rank before the first process can start.
            endpoints = validate_cohort_addresses(addresses)
            with _ENDPOINT_LOCK:
                conflicts = endpoints & _RESERVED_ENDPOINTS
                if conflicts:
                    raise ValueError(f"Diffusion address {min(conflicts)!r} is already reserved")
                _RESERVED_ENDPOINTS.update(endpoints)
                self._endpoints = endpoints

            for plan, spec, pair in zip(plans, specs, addresses, strict=True):
                remaining = remaining_startup_time(deadline, cancelled, "before spawn")
                manager = spawn(plan, replace(spec, startup_timeout_s=remaining), pair)
                self._peers[plan.replica_id] = manager
                if manager.addresses != pair:
                    raise ValueError("Diffusion backend did not use its reserved addresses")
                started.append(manager)

            StageDiffusionProcManager.wait_for_cohort_startup(started, deadline, cancelled)
            # A second bind can silently unlink an IPC socket created by
            # another process while these workers were loading.
            if validate_cohort_addresses(addresses) != self._endpoints:
                raise ValueError("Diffusion endpoints changed during startup")
            for plan, manager in zip(plans, started, strict=True):
                remaining_startup_time(deadline, cancelled, "while binding diffusion clients")
                client = StageDiffusionClient.from_addresses(
                    plan.metadata, manager.addresses.inputs[0], manager.addresses.outputs[0], proc_manager=manager
                )
                self._peers[plan.replica_id] = client
                clients.append(cast("StagePoolClient", client))
            remaining_startup_time(deadline, cancelled, "before publication")
        except BaseException:
            self.shutdown()
            raise
        return clients

    def _release_resources(self) -> None:
        self._store = None
        with _ENDPOINT_LOCK:
            _RESERVED_ENDPOINTS.difference_update(self._endpoints)
            self._endpoints.clear()

    def _confirm_exit(self, rank: int) -> None:
        self._peers.pop(rank, None)
        if not self._peers:
            self._release_resources()

    async def shutdown_async(self) -> None:
        """Run ZMQ cleanup on its owning loop. A cancelled task leaves its peer registered."""

        async def stop(rank: int, client: StageDiffusionClient) -> None:
            try:
                await client.shutdown_async()
            except Exception:
                logger.exception("Could not stop diffusion stage %d rank %d", self.stage_id, rank)
            else:
                self._confirm_exit(rank)

        await asyncio.gather(
            *(stop(rank, cast("StageDiffusionClient", client)) for rank, client in list(self._peers.items()))
        )

    def shutdown(self) -> None:
        """Roll back startup or retry unconfirmed exits after the loop stops."""
        if not self._peers:
            self._release_resources()
            return
        peers = list(self._peers.items())
        with ThreadPoolExecutor(max_workers=len(peers)) as reaper:
            futures = {rank: reaper.submit(peer.shutdown) for rank, peer in peers}
            for rank, future in futures.items():
                try:
                    future.result()
                except Exception:
                    logger.exception("Could not stop diffusion stage %d rank %d", self.stage_id, rank)
                else:
                    self._confirm_exit(rank)
