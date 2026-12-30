# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded generation + 1 auto-recovery and state machine for DiffusionCohortController."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from itertools import chain, repeat
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from tests.diffusion.distributed.dp_group_helpers import BOOTSTRAP
from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
from vllm_omni.engine import stage_runtime
from vllm_omni.engine.cohort_controller import CohortState, DiffusionCohortController
from vllm_omni.engine.diffusion_cohort import (
    CohortRecoveryPolicy,
    DiffusionCohort,
    UnconfirmedCohortExitError,
    next_generation_plans,
)
from vllm_omni.engine.duplex.messages import DuplexSessionError
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_init_utils import LogicalStageInitPlan, ReplicaInitPlan
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def _client(replica_id: int, generation: int = 0) -> Mock:
    return Mock(
        spec=StageDiffusionClient,
        stage_type="diffusion",
        final_output=True,
        default_sampling_params=OmniDiffusionSamplingParams(),
        request_address=f"ipc:///tmp/diff-s0-r{replica_id}-g{generation}",
        shutdown_async=AsyncMock(),
        shutdown=Mock(),
        collective_rpc_async=AsyncMock(),
    )


def _metadata(stage_id: int = 0):
    return make_stage_metadata(
        stage_id=stage_id,
        stage_type="diffusion",
        final_output=True,
        final_output_type="image",
        default_sampling_params=OmniDiffusionSamplingParams(),
    )


def _cohort(stage_id: int, group_id: str, clients: dict[int, Any], *, generation: int = 0) -> DiffusionCohort:
    group = DiffusionCohort(stage_id, group_id=group_id, generation=generation)
    group._peers.update(clients)
    group._member_ids = tuple(clients)
    return group


def test_next_generation_plans_advances_generation_resets_port_and_rewrites_prefix():
    plans = [
        ReplicaInitPlan(
            replica_id=rank,
            num_replicas=2,
            launch_mode="local",
            stage_cfg=object(),
            metadata=make_stage_metadata(stage_id=0, stage_type="diffusion", replica_id=rank),
            stage_connector_spec={},
            omni_kv_connector=(None, None, None),
            bootstrap_spec=replace(
                BOOTSTRAP,
                generation=0,
                master_port=41234,
                dp_rank=rank,
                visible_device=str(rank),
                store_prefix="omni/s0/c0/g0",
            ),
            dp_group_id="omni/s0/dp0",
        )
        for rank in range(2)
    ]
    rebuilt = next_generation_plans(plans, 2)
    assert [p.replica_id for p in rebuilt] == [0, 1]
    assert [p.bootstrap_spec.generation for p in rebuilt] == [2, 2]
    assert [p.bootstrap_spec.master_port for p in rebuilt] == [0, 0]
    assert [p.bootstrap_spec.store_prefix for p in rebuilt] == ["omni/s0/c0/g2", "omni/s0/c0/g2"]
    assert [p.bootstrap_spec.visible_device for p in rebuilt] == ["0", "1"]


def test_cohort_recovery_policy_parses_env(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_COHORT_MAX_RESTARTS", "4")
    monkeypatch.setenv("VLLM_OMNI_COHORT_RECOVERY_BACKOFF_S", "0.5")
    monkeypatch.setenv("VLLM_OMNI_COHORT_RECOVERY_MAX_BACKOFF_S", "3.0")
    monkeypatch.setenv("VLLM_OMNI_COHORT_HEALTHY_RESET_S", "120.0")
    policy = CohortRecoveryPolicy.from_env()
    assert policy == CohortRecoveryPolicy(max_restarts=4, backoff_s=0.5, max_backoff_s=3.0, healthy_reset_s=120.0)
    assert policy.delay_for_attempt(1) == 0.5
    assert policy.delay_for_attempt(2) == 1.0
    assert policy.delay_for_attempt(4) == 3.0


@pytest.mark.asyncio
async def test_single_cohort_recovers_after_shutdown_and_resumes_routing():
    events: list[str] = []
    old_clients = [_client(0, 0), _client(1, 0)]
    for idx, client in enumerate(old_clients):

        async def _stop(i: int = idx) -> None:
            await asyncio.sleep(0.01)
            events.append(f"old-shutdown-{i}")

        client.shutdown_async.side_effect = _stop

    group0 = _cohort(0, "omni/s0/dp0", {0: old_clients[0], 1: old_clients[1]}, generation=0)
    recovered_clients = [_client(0, 1), _client(1, 1)]
    membership_events = 0

    def _on_membership() -> None:
        nonlocal membership_events
        membership_events += 1

    def _recover(stage_id: int, failed_group: DiffusionCohort, next_gen: int):
        assert stage_id == 0
        # Old peers must have completely exited before generation + 1 spawns.
        assert not failed_group.has_pending_exits
        assert sorted(events) == ["old-shutdown-0", "old-shutdown-1"]
        events.append(f"spawn-g{next_gen}")
        new_group = _cohort(
            0, failed_group.group_id, {0: recovered_clients[0], 1: recovered_clients[1]}, generation=next_gen
        )
        return new_group, recovered_clients

    pool = StagePool(0, list(old_clients), prefer_idle_replica=True)
    pool.membership_listener = _on_membership
    controller = DiffusionCohortController(
        [pool],
        {0: [group0]},
        recovery_fn=_recover,
        recovery_policy=CohortRecoveryPolicy(max_restarts=2, backoff_s=0.0),
    )

    output: asyncio.Queue[Any] = asyncio.Queue()
    orch = Orchestrator(
        asyncio.Queue(), output, asyncio.Queue(), [pool], stage_metadata=[_metadata(0)], cohort_controller=controller
    )
    orch.request_states["inflight"] = OrchestratorRequestState(request_id="inflight", stage_submit_ts={0: 1.0})
    pool.bind_request_to_replica("inflight", 0)

    await orch._handle_dead_replica(0, 0, EngineDeadError("OOM in shared forward"), failed_request_id="inflight")

    # In-flight request fails immediately with 503 while recovery runs in background.
    err = output.get_nowait()
    assert err.request_id == "inflight" and err.status_code == 503
    assert pool.live_replica_ids() == []
    assert controller.cohort_states(0) == {"omni/s0/dp0": CohortState.RETIRING}

    await _wait_for_retirement(controller)

    assert not pool.is_stage_unavailable
    assert controller.cohort_states(0) == {"omni/s0/dp0": CohortState.ACTIVE}
    assert pool.live_replica_ids() == [0, 1]
    assert pool.clients == recovered_clients
    assert controller.cohorts_for_stage(0)[0].generation == 1
    assert sorted(events[:2]) == ["old-shutdown-0", "old-shutdown-1"]
    assert events[2] == "spawn-g1"
    assert membership_events >= 2
    assert pool.select_replica_id("after-recovery") in (0, 1)

    await controller.shutdown_async()
    for client in recovered_clients:
        client.shutdown_async.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_s,elapsed_s,reset", [(600, 601, True), (600, 5, False), (0, 601, False)])
async def test_healthy_window_resets_restart_budget(reset_s, elapsed_s, reset):
    clients_g0 = [_client(0, 0), _client(1, 0)]
    group0 = _cohort(0, "omni/s0/dp0", {0: clients_g0[0], 1: clients_g0[1]}, generation=0)
    built_generations: list[int] = []

    def _recover(stage_id: int, failed_group: DiffusionCohort, next_gen: int):
        del stage_id
        built_generations.append(next_gen)
        new_clients = [_client(0, next_gen), _client(1, next_gen)]
        return _cohort(
            0, failed_group.group_id, {0: new_clients[0], 1: new_clients[1]}, generation=next_gen
        ), new_clients

    pool = StagePool(0, list(clients_g0), prefer_idle_replica=True)
    controller = DiffusionCohortController(
        [pool],
        {0: [group0]},
        recovery_fn=_recover,
        recovery_policy=CohortRecoveryPolicy(max_restarts=1, backoff_s=0.0, healthy_reset_s=reset_s),
    )

    controller.retire_member_group(0, 0, "first transient fault")
    rec = controller._stage_records[0][0]
    await _wait_for_retirement(controller)
    assert built_generations == [1]
    assert rec.restart_count == 1

    # Simulate a healthy interval without depending on wall-clock timing.
    rec.healthy_since -= elapsed_s
    controller.retire_member_group(0, 0, "second transient fault")
    await _wait_for_retirement(controller)
    assert built_generations == ([1, 2] if reset else [1])
    expected_state = CohortState.ACTIVE if reset else CohortState.FAILED
    assert controller.cohort_states(0) == {"omni/s0/dp0": expected_state}

    await controller.shutdown_async()


@pytest.mark.asyncio
async def test_two_cohorts_recover_failed_group_while_healthy_group_keeps_serving():
    clients = [_client(i, 0) for i in range(4)]
    group0 = _cohort(0, "omni/s0/dp0", {0: clients[0], 1: clients[1]}, generation=0)
    group1 = _cohort(0, "omni/s0/dp1", {2: clients[2], 3: clients[3]}, generation=0)
    rebuilt_g0 = [_client(0, 1), _client(1, 1)]

    def _recover(stage_id: int, failed_group: DiffusionCohort, next_gen: int):
        assert stage_id == 0
        assert failed_group is group0
        assert next_gen == 1
        return _cohort(0, failed_group.group_id, {0: rebuilt_g0[0], 1: rebuilt_g0[1]}, generation=next_gen), rebuilt_g0

    pool = StagePool(0, list(clients), prefer_idle_replica=True)
    controller = DiffusionCohortController(
        [pool],
        {0: [group0, group1]},
        recovery_fn=_recover,
        recovery_policy=CohortRecoveryPolicy(max_restarts=1, backoff_s=0.0),
    )

    controller.retire_member_group(0, 0, "group0 fault")
    # Group 1 stays routable while group 0 is recovering.
    assert pool.live_replica_ids() == [2, 3]
    assert not pool.is_stage_unavailable
    assert pool.select_replica_id("during-recovery") in (2, 3)

    await _wait_for_retirement(controller)

    assert pool.live_replica_ids() == [0, 1, 2, 3]
    assert pool.clients[:2] == rebuilt_g0
    assert pool.clients[2:] == clients[2:]
    clients[2].shutdown_async.assert_not_awaited()
    clients[3].shutdown_async.assert_not_awaited()

    await controller.shutdown_async()


@pytest.mark.asyncio
async def test_cohort_recovery_exhausts_budget_and_fails_closed():
    old_clients = [_client(0, 0), _client(1, 0)]
    group0 = _cohort(0, "omni/s0/dp0", {0: old_clients[0], 1: old_clients[1]}, generation=0)
    seen_generations: list[int] = []

    def _always_fail(stage_id: int, failed_group: DiffusionCohort, next_gen: int):
        del stage_id, failed_group
        seen_generations.append(next_gen)
        raise RuntimeError(f"GPU broken on gen {next_gen}")

    pool = StagePool(0, list(old_clients), prefer_idle_replica=True)
    controller = DiffusionCohortController(
        [pool],
        {0: [group0]},
        recovery_fn=_always_fail,
        recovery_policy=CohortRecoveryPolicy(max_restarts=2, backoff_s=0.0),
    )

    controller.retire_member_group(0, 0, "initial fault")
    await _wait_for_retirement(controller)

    assert seen_generations == [1, 2]
    assert pool.is_stage_unavailable
    assert controller.cohort_states(0) == {"omni/s0/dp0": CohortState.FAILED}
    assert pool.live_replica_ids() == []
    with pytest.raises(StageUnavailableError):
        pool.select_replica_id("new")


@pytest.mark.asyncio
async def test_shutdown_during_recovery_cancels_and_cleans_up_new_cohort():
    old_clients = [_client(0, 0), _client(1, 0)]
    group0 = _cohort(0, "omni/s0/dp0", {0: old_clients[0], 1: old_clients[1]}, generation=0)
    started = threading.Event()
    release = threading.Event()
    orphan_clients = [_client(0, 1), _client(1, 1)]
    orphan_group = _cohort(0, "omni/s0/dp0", {0: orphan_clients[0], 1: orphan_clients[1]}, generation=1)

    def _slow_recover(stage_id: int, failed_group: DiffusionCohort, next_gen: int):
        del stage_id, failed_group, next_gen
        started.set()
        release.wait(timeout=2.0)
        return orphan_group, orphan_clients

    pool = StagePool(0, list(old_clients), prefer_idle_replica=True)
    controller = DiffusionCohortController(
        [pool],
        {0: [group0]},
        recovery_fn=_slow_recover,
        recovery_policy=CohortRecoveryPolicy(max_restarts=2, backoff_s=0.0),
    )

    controller.retire_member_group(0, 0, "fault")
    deadline = time.monotonic() + 2.0
    while not started.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert started.is_set()

    stop_future = controller.shutdown_async("server stopping")
    release.set()
    await asyncio.wait_for(stop_future, timeout=2.0)

    assert controller.cohort_states(0) == {"omni/s0/dp0": CohortState.FAILED}

    assert pool.live_replica_ids() == []
    assert not orphan_group.has_pending_exits
    for client in orphan_clients:
        client.shutdown.assert_called_once()


def test_async_omni_validate_cohort_control_delegates_to_controller():
    clients = [_client(0, 0), _client(1, 0)]
    group0 = _cohort(0, "omni/s0/dp0", {0: clients[0], 1: clients[1]}, generation=0)
    pool0 = StagePool(0, list(clients), prefer_idle_replica=True)
    pool1 = StagePool(1, [_client(0, 0)])
    controller = DiffusionCohortController([pool0, pool1], {0: [group0]})

    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(stage_pools=[pool0, pool1], cohort_controller=controller)

    omni._validate_cohort_control("sleep", stage_ids=[1])
    with pytest.raises(NotImplementedError, match="sleep"):
        omni._validate_cohort_control("sleep", stage_ids=[0])
    with pytest.raises(NotImplementedError, match="sleep"):
        omni._validate_cohort_control("sleep", stage_ids=None)


def test_stage_runtime_creates_cohort_controller_and_recovers_next_generation(monkeypatch):
    runtime = stage_runtime.StageRuntime(
        stage_configs=[], model="local-model", config_path=None, stage_init_timeout=10, async_chunk=False
    )
    assert runtime.create_cohort_controller() is None
    runtime._get_omni_master_server = lambda: None
    runtime._spawn_diffusion_cohort_member = Mock()

    plans = [
        ReplicaInitPlan(
            replica_id=rank,
            num_replicas=2,
            launch_mode="local",
            stage_cfg=SimpleNamespace(enable_distributed_layerwise_offload=True),
            metadata=make_stage_metadata(stage_id=0, stage_type="diffusion", replica_id=rank),
            stage_connector_spec={},
            omni_kv_connector=(None, None, None),
            bootstrap_spec=replace(
                BOOTSTRAP,
                generation=0,
                master_port=0,
                dp_rank=rank,
                visible_device=str(rank),
                store_prefix="omni/s0/c0/g0",
            ),
            dp_group_id="omni/s0/dp0",
        )
        for rank in range(2)
    ]

    started_generations: list[tuple[int, list[str], list[int]]] = []

    class FakeCohort:
        def __init__(self, stage_id, group_id=None, *, generation=0):
            self.stage_id = stage_id
            self.group_id = group_id
            self.generation = generation
            self.has_pending_exits = False
            self.replica_ids: tuple[int, ...] = ()

        def start(self, group_plans, *_args):
            self.generation = group_plans[0].bootstrap_spec.generation
            self.replica_ids = tuple(p.replica_id for p in group_plans)
            started_generations.append(
                (
                    self.generation,
                    [p.bootstrap_spec.store_prefix for p in group_plans],
                    [p.bootstrap_spec.master_port for p in group_plans],
                )
            )
            return [_client(p.replica_id, self.generation) for p in group_plans]

        def shutdown(self):
            pass

    @contextmanager
    def _noop_guard(*_a, **_k):
        yield

    monkeypatch.setattr(stage_runtime, "DiffusionCohort", FakeCohort)
    monkeypatch.setattr(stage_runtime, "host_memory_guard", _noop_guard)

    initial_clients = runtime._initialize_local_diffusion_cohort(plans, 10)
    runtime._finalize_initialized_stages(
        [LogicalStageInitPlan(stage_idx=0, stage_id=0, replicas=plans)], {0: initial_clients}
    )
    controller = runtime.create_cohort_controller()
    assert isinstance(controller, DiffusionCohortController)
    assert controller.owns_stage(0)

    assert runtime.create_cohort_controller() is controller
    gen0 = controller.cohorts_for_stage(0)[0]
    assert gen0.generation == 0

    gen1, recovered = runtime.recover_diffusion_cohort(0, gen0, 1)
    assert gen1.generation == 1
    assert len(recovered) == 2
    assert runtime._diffusion_cohorts == {}
    assert started_generations == [
        (0, ["omni/s0/c0/g0", "omni/s0/c0/g0"], [0, 0]),
        (1, ["omni/s0/c0/g1", "omni/s0/c0/g1"], [0, 0]),
    ]


def _recoverable_pair(*, backoff_s=0, max_restarts=1):
    old = [_client(i) for i in range(2)]
    new = [_client(i, 1) for i in range(2)]
    pool = StagePool(0, old, prefer_idle_replica=True)
    origin = _cohort(0, "dp", dict(enumerate(old)))
    replacement = _cohort(0, "dp", dict(enumerate(new)), generation=1)
    rebuild = Mock(return_value=(replacement, new))
    controller = DiffusionCohortController(
        [pool],
        {0: [origin]},
        recovery_fn=rebuild,
        recovery_policy=CohortRecoveryPolicy(max_restarts=max_restarts, backoff_s=backoff_s),
    )
    return pool, controller, rebuild, old, new


async def _wait_for_retirement(controller):
    task = controller._stage_records[0][0].task
    assert task is not None
    await asyncio.wait_for(task, timeout=2)


@pytest.mark.asyncio
async def test_unconfirmed_old_exit_prevents_restart_and_sync_shutdown_retries():
    pool, controller, rebuild, old, _ = _recoverable_pair()
    old[0].shutdown_async.side_effect = RuntimeError("still alive")
    controller.retire_member_group(0, 0, "fault")
    await _wait_for_retirement(controller)
    assert pool.is_stage_unavailable and pool.live_replica_ids() == []
    assert controller.cohort_states(0) == {"dp": CohortState.FAILED}
    rebuild.assert_not_called()
    controller.shutdown_sync()
    old[0].shutdown.assert_called_once()
    old[1].shutdown.assert_not_called()


@pytest.mark.asyncio
async def test_unconfirmed_replacement_exit_stops_retries_and_remains_owned():
    pool, controller, rebuild, _, new = _recoverable_pair(max_restarts=2)
    replacement, _ = rebuild.return_value
    rebuild.side_effect = UnconfirmedCohortExitError(replacement)
    controller.retire_member_group(0, 0, "fault")
    await _wait_for_retirement(controller)
    rebuild.assert_called_once()
    assert pool.is_stage_unavailable and not pool.live_replica_ids()
    assert controller.cohort_states(0) == {"dp": CohortState.FAILED}
    controller.shutdown_sync()
    assert not replacement.has_pending_exits
    for client in new:
        client.shutdown.assert_called_once()


@pytest.mark.asyncio
async def test_shutdown_interrupts_active_backoff():
    _, controller, rebuild, _, _ = _recoverable_pair(backoff_s=30)
    controller.retire_member_group(0, 0, "fault")

    async def wait_for_backoff():
        while controller.cohort_states(0)["dp"] is CohortState.RETIRING:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_backoff(), timeout=2)
    assert controller.cohort_states(0) == {"dp": CohortState.RECOVERING}
    await asyncio.wait_for(controller.shutdown_async(), timeout=2)
    assert controller.cohort_states(0) == {"dp": CohortState.FAILED}
    rebuild.assert_not_called()


@pytest.mark.asyncio
async def test_orchestrator_shutdown_joins_retirement_before_other_stages():
    pool, controller, rebuild, old, _ = _recoverable_pair(backoff_s=30)
    started, release = asyncio.Event(), asyncio.Event()

    async def stop():
        started.set()
        await release.wait()

    old[0].shutdown_async.side_effect = stop
    ordinary = _client(0)
    orch = Orchestrator(
        asyncio.Queue(),
        asyncio.Queue(),
        asyncio.Queue(),
        [pool, StagePool(1, [ordinary])],
        stage_metadata=[_metadata(0), _metadata(1)],
        cohort_controller=controller,
    )
    controller.retire_member_group(0, 0, "fault")
    await asyncio.wait_for(started.wait(), timeout=2)
    closing = asyncio.create_task(orch._shutdown_stages())
    await asyncio.sleep(0)
    assert not closing.done()
    release.set()
    await asyncio.wait_for(closing, timeout=2)
    rebuild.assert_not_called()
    assert not controller.cohorts_for_stage(0)[0].has_pending_exits
    ordinary.shutdown.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["wrong_generation", "partial_attach"])
async def test_invalid_publication_leaves_no_visible_slots(monkeypatch, failure):
    pool, controller, rebuild, _, new = _recoverable_pair()
    replacement, _ = rebuild.return_value
    if failure == "wrong_generation":
        replacement.generation = 0
    else:
        attach = pool.attach_replica_slot

        def fail_second(member, client):
            if member == 1:
                raise ValueError("invalid client")
            attach(member, client)

        monkeypatch.setattr(pool, "attach_replica_slot", fail_second)
    visible = []
    pool.membership_listener = lambda: visible.append(pool.live_replica_ids())
    controller.retire_member_group(0, 0, "fault")
    await _wait_for_retirement(controller)
    assert visible == [[]]
    assert pool.live_replica_ids() == [] and pool.is_stage_unavailable
    assert not replacement.has_pending_exits
    for client in new:
        client.shutdown_async.assert_awaited_once()
        assert pool.get_client_by_addr(client.request_address) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("event_driven", [False, True])
async def test_only_current_generation_outputs_and_deaths_reach_dispatcher(monkeypatch, event_driven):
    pool, controller, rebuild, old, new = _recoverable_pair()
    orch = Orchestrator(
        asyncio.Queue(),
        asyncio.Queue(),
        asyncio.Queue(),
        [pool],
        stage_metadata=[_metadata()],
        cohort_controller=controller,
    )
    # The first payload stalls inside processing. The event-driven poller
    # queues a peer death and another old payload before the new group appears.
    stale = SimpleNamespace(request_id="stale")
    fresh = SimpleNamespace(request_id="fresh")
    old[0].get_diffusion_output_nowait.side_effect = chain([stale, stale], repeat(None))
    old[1].get_diffusion_output_nowait.side_effect = EngineDeadError("late peer error")
    new[0].get_diffusion_output_nowait.side_effect = chain([fresh], repeat(None))
    new[1].get_diffusion_output_nowait.return_value = None
    delivered = []

    async def process(output):
        if output is stale:
            controller.retire_member_group(0, 0, "fault")
            await _wait_for_retirement(controller)
        return output

    async def deliver(stage_id, replica_id, outputs):
        delivered.extend(outputs)
        orch._shutdown_event.set()

    monkeypatch.setattr(pool, "process_diffusion_output", process)
    monkeypatch.setattr(pool, "record_output_timestamps", Mock())
    monkeypatch.setattr(orch, "_handle_processed_outputs", deliver)
    loop = orch._orchestration_loop_event_driven if event_driven else orch._orchestration_loop
    try:
        await asyncio.wait_for(loop(), timeout=2)
        assert delivered == [fresh]
        assert pool.clients == new
        rebuild.assert_called_once()
    finally:
        await controller.shutdown_async()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover_during_cleanup", [True, False])
async def test_duplex_recovery_reopens_placement_without_reviving_old_sessions(monkeypatch, recover_during_cleanup):
    pool, controller, _, _, new = _recoverable_pair()
    plugin = Mock()
    plugin.configure_sampling_params.side_effect = lambda *, runtime_config, defaults: defaults
    orch = DuplexOrchestrator(
        asyncio.Queue(),
        asyncio.Queue(),
        asyncio.Queue(),
        [pool],
        stage_metadata=[_metadata()],
        cohort_controller=controller,
        plugin=plugin,
        duplex_session_config=DuplexSessionRuntimeConfig(
            replica_policy="least_sessions", max_sessions=4, max_sessions_per_replica=2
        ),
    )
    placement = orch.replica_placement
    assert placement is not None
    placement.reserve("owner-0")
    placement.reserve("owner-1")
    fail = AsyncMock()
    monkeypatch.setattr(orch.session_manager, "fail_sessions", fail)

    async def cleanup(*args, **kwargs):
        assert placement.live_group_count == 0
        if recover_during_cleanup:
            await _wait_for_retirement(controller)

    monkeypatch.setattr(orch, "_fail_coupled_requests", cleanup)
    await orch._handle_dead_replica(0, 0, EngineDeadError("peer died"))
    await _wait_for_retirement(controller)
    fail.assert_awaited_once()
    assert fail.await_args is not None
    assert fail.await_args.args[0] == {"owner-0", "owner-1"}
    assert pool.clients == new
    assert placement.live_group_count == 2
    for owner in ("owner-0", "owner-1"):
        with pytest.raises(DuplexSessionError):
            placement.route(owner, 0)
        placement.release(owner)
    placement.reserve("new")
    assert placement.route("new", 0) in (0, 1)
    await controller.shutdown_async()
