# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Group lifecycle and control policy for local cross-engine diffusion stages."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.diffusion.stage_control import ensure_cohort_control_supported
from vllm_omni.engine.diffusion_cohort import CohortRecoveryPolicy, DiffusionCohort, UnconfirmedCohortExitError

if TYPE_CHECKING:
    from vllm_omni.engine.stage_client import StageClient, StagePoolClient
    from vllm_omni.engine.stage_pool import StagePool

logger = init_logger(__name__)

CohortRecoveryFn = Callable[
    [int, DiffusionCohort, int],
    tuple[DiffusionCohort, Sequence["StagePoolClient"]],
]


class CohortState(Enum):
    ACTIVE = "active"
    RETIRING = "retiring"
    RECOVERING = "recovering"
    FAILED = "failed"


@dataclass
class _ManagedCohort:
    pool: StagePool
    cohort: DiffusionCohort
    member_ids: tuple[int, ...]
    state: CohortState = CohortState.ACTIVE
    restart_count: int = 0
    healthy_since: float = field(default_factory=time.monotonic)
    task: asyncio.Task[None] | None = None
    # A worker may finish after its asyncio waiter was cancelled. Retain
    # ownership until publication or synchronous cleanup after executor exit.
    candidate: DiffusionCohort | None = None


class DiffusionCohortController:
    """Own coupled groups on the orchestrator loop. StagePool owns routing."""

    def __init__(
        self,
        stage_pools: Sequence[StagePool],
        cohorts_by_stage: Mapping[int, Sequence[DiffusionCohort]],
        *,
        recovery_fn: CohortRecoveryFn | None = None,
        recovery_policy: CohortRecoveryPolicy | None = None,
        cancel_recovery: Callable[[], None] | None = None,
    ) -> None:
        pools = {pool.stage_id: pool for pool in stage_pools}
        self._recovery_fn = recovery_fn
        self._policy = recovery_policy
        self._cancel_recovery = cancel_recovery
        self._stopping = asyncio.Event()
        self.on_recovered: Callable[[int, tuple[int, ...]], None] | None = None
        self._stage_records: dict[int, list[_ManagedCohort]] = {}
        self._member_records: dict[tuple[int, int], _ManagedCohort] = {}

        for stage_id, cohorts in cohorts_by_stage.items():
            if not cohorts:
                continue
            pool = pools.get(stage_id)
            if pool is None:
                raise ValueError(f"No StagePool registered for coupled diffusion stage {stage_id}")
            records: list[_ManagedCohort] = []
            seen: set[int] = set()
            for cohort in cohorts:
                members = tuple(cohort.replica_ids)
                if cohort.stage_id != stage_id or not members:
                    raise ValueError(f"Invalid diffusion cohort for stage {stage_id}")
                if any(r.cohort.group_id == cohort.group_id for r in records):
                    raise ValueError(f"Duplicate cohort ID {cohort.group_id!r} on stage {stage_id}")
                record = _ManagedCohort(pool, cohort, members)
                records.append(record)
                for member in members:
                    if member in seen:
                        raise ValueError("Each coupled replica must belong to exactly one local cohort")
                    seen.add(member)
                    self._member_records[stage_id, member] = record
            if seen != set(pool.live_replica_ids()):
                raise ValueError("Each coupled replica must belong to exactly one local cohort")
            self._stage_records[stage_id] = records

    def owns_stage(self, stage_id: int) -> bool:
        return stage_id in self._stage_records

    def has_healthy_group(self, stage_id: int, healthy: Mapping[int, StageClient]) -> bool:
        """Return whether one active group still owns every client the frontend probed."""
        for record in self._stage_records.get(stage_id, ()):
            pool, cohort = record.pool, record.cohort
            if record.state is not CohortState.ACTIVE:
                continue
            intact = all(
                member in healthy and pool.clients[member] is healthy[member] and pool.is_replica_available(member)
                for member in record.member_ids
            )
            # Recovery runs on another thread and can replace all slots during the check.
            if (
                intact
                and record.cohort is cohort
                and record.state is CohortState.ACTIVE
                and not pool.is_stage_unavailable
            ):
                return True
        return False

    def targets_cohort(self, stage_ids: Sequence[int] | None) -> bool:
        if stage_ids is None:
            return bool(self._stage_records)
        return any(self.owns_stage(stage_id) for stage_id in stage_ids)

    def validate_control(self, method: str, stage_ids: Sequence[int] | None = None) -> None:
        if self.targets_cohort(stage_ids):
            ensure_cohort_control_supported(method)

    def cohorts_for_stage(self, stage_id: int) -> tuple[DiffusionCohort, ...]:
        return tuple(record.cohort for record in self._stage_records.get(stage_id, ()))

    def cohort_states(self, stage_id: int) -> dict[str, CohortState]:
        return {r.cohort.group_id: r.state for r in self._stage_records.get(stage_id, ())}

    def failure_members(self, stage_id: int, replica_id: int) -> tuple[int, ...]:
        record = self._member_records.get((stage_id, replica_id))
        return record.member_ids if record and record.state is CohortState.ACTIVE else ()

    def retire_member_group(self, stage_id: int, replica_id: int, reason: str) -> tuple[tuple[int, ...], list[str]]:
        """Detach every member and collect its requests before the first await."""
        members = self.failure_members(stage_id, replica_id)
        if not members:
            return (), []
        record = self._member_records[stage_id, replica_id]
        pool = record.pool
        record.state = CohortState.RETIRING
        affected = [req for member in members for req in pool.detach_replica_slot(member)]
        if not pool.live_num_replicas:
            pool.set_stage_unavailable(reason)

        policy = self._policy
        if policy and policy.healthy_reset_s and time.monotonic() - record.healthy_since >= policy.healthy_reset_s:
            record.restart_count = 0
        record.task = asyncio.create_task(
            self._retire_and_recover(record), name=f"cohort-retire-s{stage_id}-{record.cohort.group_id}"
        )
        pool.notify_membership_changed()
        return members, affected

    async def _retire_and_recover(self, record: _ManagedCohort) -> None:
        old = record.cohort
        policy = self._policy
        try:
            await old.shutdown_async()
            if old.has_pending_exits:
                raise UnconfirmedCohortExitError(old)
            if not policy or not self._recovery_fn:
                return

            generation = old.generation
            while record.restart_count < policy.max_restarts and not self._stopping.is_set():
                record.state = CohortState.RECOVERING
                record.restart_count += 1
                generation += 1
                delay = policy.delay_for_attempt(record.restart_count)
                if delay:
                    try:
                        await asyncio.wait_for(self._stopping.wait(), timeout=delay)
                        return
                    except asyncio.TimeoutError:
                        pass

                logger.warning(
                    "Rebuilding stage %d cohort %s generation %d (attempt %d/%d)",
                    old.stage_id,
                    old.group_id,
                    generation,
                    record.restart_count,
                    policy.max_restarts,
                )
                try:
                    result = await asyncio.to_thread(self._rebuild, record, generation)
                    if result is None:
                        return
                    group, clients = result
                    if self._stopping.is_set():
                        await group.shutdown_async()
                        return
                    self._publish(record, group, clients, generation)
                except UnconfirmedCohortExitError:
                    raise
                except Exception as exc:
                    if self._stopping.is_set() and record.candidate is None:
                        # Shutdown interrupted startup before publication.
                        return
                    logger.exception("Could not recover cohort %s generation %d", old.group_id, generation)
                    if not record.pool.live_num_replicas:
                        record.pool.set_stage_unavailable(str(exc))
                    if record.candidate is not None:
                        await record.candidate.shutdown_async()
                        if record.candidate.has_pending_exits:
                            raise UnconfirmedCohortExitError(record.candidate) from exc
                        record.candidate = None
                    continue

                if self.on_recovered is not None:
                    self.on_recovered(old.stage_id, record.member_ids)
                record.pool.notify_membership_changed()
                logger.info("Recovered stage %d cohort %s generation %d", old.stage_id, old.group_id, generation)
                return
        except Exception as exc:
            logger.exception("Cannot safely restart stage %d cohort %s", old.stage_id, old.group_id)
            if not record.pool.live_num_replicas:
                record.pool.set_stage_unavailable(str(exc))
        finally:
            if record.state is not CohortState.ACTIVE:
                record.state = CohortState.FAILED

    def _rebuild(
        self, record: _ManagedCohort, generation: int
    ) -> tuple[DiffusionCohort, Sequence[StagePoolClient]] | None:
        """Run blocking startup off-loop and retain unpublished peers for teardown."""
        assert self._recovery_fn is not None
        if self._stopping.is_set():
            return None
        try:
            group, clients = self._recovery_fn(record.pool.stage_id, record.cohort, generation)
        except UnconfirmedCohortExitError as exc:
            record.candidate = exc.cohort
            raise
        record.candidate = group
        if self._stopping.is_set():
            group.shutdown()
            return None
        return group, clients

    @staticmethod
    def _publish(
        record: _ManagedCohort, group: DiffusionCohort, clients: Sequence[StagePoolClient], generation: int
    ) -> None:
        """Validate the complete replacement before publishing any of its slots."""
        pool = record.pool
        if (
            group.stage_id != pool.stage_id
            or group.group_id != record.cohort.group_id
            or group.generation != generation
            or group.replica_ids != record.member_ids
            or len(clients) != len(record.member_ids)
            or any(client is None for client in clients)
        ):
            raise ValueError(f"Invalid replacement for cohort {record.cohort.group_id!r} generation {generation}")
        pool.validate_replica_slots(record.member_ids, clients)
        try:
            for member, client in zip(record.member_ids, clients, strict=True):
                pool.attach_replica_slot(member, client)
        except Exception:
            for member in record.member_ids:
                pool.detach_replica_slot(member)
            raise
        record.cohort = group
        record.candidate = None
        record.state = CohortState.ACTIVE
        record.healthy_since = time.monotonic()
        pool.clear_stage_unavailable()

    def _stop_recovery(self) -> None:
        if self._stopping.is_set():
            return
        self._stopping.set()
        # A rebuild already running in asyncio.to_thread cannot be stopped
        # by cancelling its waiter. Wake the runtime's blocking startup path.
        if self._cancel_recovery is not None:
            self._cancel_recovery()

    def shutdown_async(self, reason: str = "stage shutting down") -> asyncio.Future[list[None]]:
        """Stop retries immediately and join any in-flight startup and teardown."""
        self._stop_recovery()
        tasks = []
        for stage_id, records in self._stage_records.items():
            for record in records:
                self.retire_member_group(stage_id, record.member_ids[0], reason)
                if record.task is not None:
                    tasks.append(record.task)
        # Each caller can abandon its wait without cancelling the shared
        # retirement tasks. The next shutdown rejoins those same tasks.
        return asyncio.shield(asyncio.gather(*tasks))

    def shutdown_sync(self) -> None:
        """Retry unconfirmed exits after the orchestrator and its executor stop."""
        self._stop_recovery()
        for records in self._stage_records.values():
            for record in records:
                record.cohort.shutdown()
                if record.candidate is not None:
                    record.candidate.shutdown()
